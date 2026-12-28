"""Group 8 training loop using the original project modules."""

import json
import math
import os
import time
import subprocess, re, shutil
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import torch

from resources import bert_files, digest
from src.data.dataset import load_split
from src.evaluation.metrics import compute_metrics
from src.losses.losses import get_loss
from src.models.distilbert import DistilBertRater
from src.models.textcnn import TextCNN, encode
from src.train import predict, set_seed


def atomic(path, write):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        write(f)
    tmp.replace(path)


def save_json(path, data):
    atomic(
        path, lambda f: f.write(json.dumps(data, indent=2, allow_nan=False).encode())
    )


def save_predictions(path, y, p, probs):
    atomic(
        path,
        lambda f: np.savez_compressed(
            f, y_true=y, y_pred=p, probs=probs.astype(np.float16)
        ),
    )


def load_data(name):
    cnn = name == "textcnn"
    if cnn:
        for line in Path("assets/checksums.txt").read_text().splitlines():
            sha, file = line.split()
            if digest(file) != sha:
                raise ValueError("Asset mismatch: " + file)
        vocab = json.loads(Path("assets/vocab.json").read_text())
    else:
        from transformers import AutoTokenizer

        bert_files()
        tokenizer = AutoTokenizer.from_pretrained(
            "cache/distilbert", local_files_only=True
        )
    parts = []
    signatures = []
    for split, n in zip(
        ("train", "val", "test"), (314504 if cnn else 100000, 39171, 39460)
    ):
        print("Preparing", name, split, flush=True)
        # Fix sampling independently of model initialization, matching the original seed 0.
        df = load_split(
            split, limit=100000 if not cnn and split == "train" else None, seed=0
        )
        y = df.label.to_numpy(dtype=np.int64)
        if len(df) != n or np.bincount(y, minlength=5).min() < 1:
            raise ValueError("Unexpected split size or missing class")
        if split != "train":
            with np.load(
                "../results/runs/" + name + "_ce_s0_v2/" + split + "_preds.npz"
            ) as ref:
                np.testing.assert_array_equal(y, ref["y_true"])
        fingerprint = digest(Path("data/processed") / (split + ".csv"))
        signatures.append(fingerprint)
        cache = Path("cache") / f"{name}_{split}_{fingerprint[:16]}_v1.npy"
        if not cache.exists():
            x = np.empty((n, 256), dtype=np.int32)
            if cnn:
                for i, t in enumerate(df.text):
                    x[i] = encode(t, vocab, 256)
            else:
                for i in range(0, n, 1024):
                    x[i : i + 1024] = tokenizer(
                        df.text.iloc[i : i + 1024].tolist(),
                        max_length=256,
                        truncation=True,
                        padding="max_length",
                    )["input_ids"]
            atomic(cache, lambda f: np.save(f, x, allow_pickle=False))
            del x
        x = np.load(cache, mmap_mode="c", allow_pickle=False)
        assert x.shape == (n, 256) and x.dtype == np.int32
        parts.append((torch.from_numpy(x), torch.from_numpy(y.copy())))
    return parts, signatures


def forward(model, batch):
    x = batch[0].long()
    if isinstance(model, TextCNN):
        return model(x)
    mask = x.ne(0)
    return model(x, mask.long())


def cropped(x, cnn):
    if cnn:
        return x
    return x[:, : 32*math.ceil(int(x.ne(0).sum(1).max())/32)].contiguous()


def evaluate(model, part, mb, dev):
    cnn = isinstance(model, TextCNN)

    def batches():
        x, y = part
        for i in range(0, len(y), mb):
            yield cropped(x[i : i + mb], cnn), y[i : i + mb]

    y, p, prob = predict(model, batches(), forward, dev)
    if not np.isfinite(prob).all():
        raise FloatingPointError("Invalid probabilities")
    np.testing.assert_array_equal(y, part[1].numpy())
    return y, p, prob


def train(cfg, parts, dev, folder, stop_at=None):
    folder.mkdir(parents=True, exist_ok=True)
    status = folder / "metrics.json"
    resume = folder / "resume.pt"
    best = folder / "model.pt"
    if status.exists():
        old = json.loads(status.read_text())
        if old["args"] != cfg:
            raise ValueError("Settings changed for " + str(folder))
        if old["status"] == "complete":
            if not (best.exists() and (folder / "test_preds.npz").exists()):
                raise FileNotFoundError("Incomplete output: " + str(folder))
            print("SKIP", folder, flush=True)
            return
    seed = cfg["seed"]
    set_seed(seed)
    cnn = cfg["model"] == "textcnn"
    if cnn:
        model = TextCNN(
            torch.from_numpy(np.load("assets/embedding.npy", allow_pickle=False))
        )
    else:
        model = DistilBertRater(name="cache/distilbert")
    model.to(dev)
    assert all(p.device.type == dev.type for p in model.parameters())
    x, y = parts[0]
    n = len(y)
    batch = cfg["batch_size"]
    micro = cfg["micro"]
    counts = torch.bincount(y, minlength=5).float()
    weight = (n / (5 * counts)).to(dev)
    if cfg["loss"] == "wce":
        loss_fn = torch.nn.CrossEntropyLoss(weight=weight, reduction="sum")
    else:
        loss_fn = get_loss(cfg["loss"], 5, cfg["alpha"], cfg["lam"]).to(dev)
    amp = dev.type == "cuda" and not cnn
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=cfg["lr"], foreach=False
    )
    st = dict(
        epoch=0,
        offset=0,
        steps=0,
        history=[],
        best_f1=-1.0,
        best_epoch=0,
        train_s=0.0,
        epoch_s=0.0,
        loss_sum=0.0,
        started=time.strftime("%Y-%m-%d %H:%M:%S"),
    )

    def report(state, **extra):
        save_json(
            status,
            dict(
                name=folder.name,
                args=cfg,
                started=st["started"],
                torch=str(torch.__version__),
                gpu=torch.cuda.get_device_name() if dev.type == "cuda" else str(dev),
                peak_gpu_mem_gb=torch.cuda.max_memory_allocated() / 1e9
                if dev.type == "cuda"
                else None,
                n_train=n,
                n_val=len(parts[1][1]),
                n_test=len(parts[2][1]),
                best_epoch=st["best_epoch"],
                status=state,
                history=st["history"],
                step=st["steps"],
                train_time_s=st["train_s"],
                **extra,
            ),
        )

    def checkpoint():
        # Recreate the frozen embedding matrix from the verified asset on resume.
        data = dict(
            cfg=cfg,
            state=st,
            weights={
                k: p.detach().cpu()
                for k, p in model.named_parameters()
                if p.requires_grad
            },
            optimizer=opt.state_dict(),
            cpu_rng=torch.get_rng_state(),
            gpu_rng=torch.mps.get_rng_state(),
            scaler=scaler.state_dict(),
        )
        atomic(resume, lambda f: torch.save(data, f))
        report("running")
        print("Checkpoint", folder.name, "step", st["steps"], flush=True)

    if resume.exists():
        data = torch.load(resume, map_location="cpu", weights_only=True)
        if data["cfg"] != cfg:
            raise ValueError("Checkpoint mismatch")
        st = data["state"]
        missing, extra = model.load_state_dict(data["weights"], strict=False)
        if extra or any(
            k in missing for k, p in model.named_parameters() if p.requires_grad
        ):
            raise ValueError("Missing model parameters")
        opt.load_state_dict(data["optimizer"])
        torch.set_rng_state(data["cpu_rng"])
        torch.mps.set_rng_state(data["gpu_rng"])
        if dev.type == "cuda":
            torch.cuda.set_rng_state(data["gpu_rng"])
            scaler.load_state_dict(data["scaler"])
        del data
        print("RESUME", folder.name, "step", st["steps"], flush=True)
    print(
        "START",
        folder.name,
        "device:",
        next(model.parameters()).device,
        "train:",
        n,
        flush=True,
    )
    last = time.monotonic()
    while st["epoch"] < cfg["epochs"]:
        ep = st["epoch"]
        order = torch.randperm(
            n, generator=torch.Generator().manual_seed(seed + 10000 * ep)
        )
        model.train()
        for i in range(st["offset"], n, batch):
            if st["steps"]%50==0:
                paused=False
                while True:
                    out=subprocess.check_output(["/usr/bin/pmset","-g","batt"],text=True)
                    pct=re.search(r"(\d+)%",out)
                    battery="Battery Power" in out and pct and int(pct[1])<=(35 if paused else 25)
                    if not (battery or Path("PAUSE").exists() or shutil.disk_usage(".").free<4*1024**3):break
                    if not paused:
                        checkpoint()
                        print("Paused: check battery, disk, PAUSE file",flush=True)
                    paused=True
                    time.sleep(45)
            t = time.monotonic()
            ids = order[i : i + batch]
            targets = y[ids].to(dev)
            denom = weight[targets].sum() if cfg["loss"] == "wce" else len(ids)
            opt.zero_grad(set_to_none=True)
            value = 0
            for j in range(0, len(ids), micro):
                sub = ids[j : j + micro]
                inp = cropped(x[sub], cnn).to(dev)
                with torch.autocast(
                    device_type=dev.type, dtype=torch.bfloat16, enabled=not cnn
                ):
                    logits = forward(model, [inp])
                loss = loss_fn(logits.float(), targets[j : j + len(sub)])
                loss = (
                    loss / denom if cfg["loss"] == "wce" else loss * (len(sub) / denom)
                )
                scaler.scale(loss).backward()
                value = value + loss.detach()
            scalar = value.item()
            if not math.isfinite(scalar):
                raise FloatingPointError("Nonfinite training loss")
            scaler.step(opt)
            scaler.update()
            if dev.type == "cuda":
                torch.cuda.synchronize()
            dt = time.monotonic() - t
            st["epoch_s"] += dt
            st["train_s"] += dt
            st["loss_sum"] += scalar
            st["steps"] += 1
            st["offset"] = i + len(ids)
            if (
                st["steps"] in (1, 10, 100)
                or st["steps"] % 250 == 0
                or st["offset"] == n
            ):
                rate = st["offset"] / st["epoch_s"]
                left = ((cfg["epochs"] - ep) * n - st["offset"]) / rate / 3600
                print(
                    f"Epoch {ep + 1}/{cfg['epochs']} | {st['offset']}/{n} | step {st['steps']} | loss {scalar:.4f} | {rate:.1f} reviews/s | training left ~{left:.2f} h (+ evaluation)",
                    flush=True,
                )
            if (
                st["steps"] == 100
                or time.monotonic() - last >= 300
                or st["steps"] == stop_at
            ) and st["offset"] < n:
                checkpoint()
                last = time.monotonic()
                if st["steps"] == stop_at:
                    return
        print("Validation", ep + 1, flush=True)
        t = time.monotonic()
        yt, p, probs = evaluate(model, parts[1], micro, dev)
        scores = compute_metrics(yt, p)
        elapsed = time.monotonic() - t
        st["train_s"] += elapsed
        row = dict(
            epoch=ep + 1,
            epoch_time_s=st["epoch_s"] + elapsed,
            train_loss=st["loss_sum"] / math.ceil(n / batch),
            **{"val_" + k: v for k, v in scores.items()},
        )
        st["history"].append(row)
        print(row, flush=True)
        if scores["macro_f1"] > st["best_f1"]:
            st.update(best_epoch=ep + 1, best_f1=scores["macro_f1"])
            atomic(
                best,
                lambda f: torch.save(
                    {k: v.cpu() for k, v in model.state_dict().items()}, f
                ),
            )
            save_predictions(folder / "val_preds.npz", yt, p, probs)
        st.update(epoch=ep + 1, offset=0, loss_sum=0.0, epoch_s=0.0)
        checkpoint()
        last = time.monotonic()
    opt.state.clear()
    model.zero_grad(set_to_none=True)
    model.load_state_dict(torch.load(best, map_location="cpu", weights_only=True))
    out = folder / "test_preds.npz"
    if out.exists():
        with np.load(out) as a:
            yt, p = a["y_true"], a["y_pred"]
            np.testing.assert_array_equal(yt, parts[2][1].numpy())
    else:
        print("Test with best epoch", st["best_epoch"], flush=True)
        yt, p, probs = evaluate(model, parts[2], micro, dev)
        save_predictions(out, yt, p, probs)
    result = compute_metrics(yt, p)
    report("complete", test=result, finished=time.strftime("%Y-%m-%d %H:%M:%S"))
    resume.unlink(missing_ok=True)
    print("DONE", folder.name, result, flush=True)


def config(name, loss, seed, signatures):
    cnn = name == "textcnn"
    return dict(
        model=name,
        loss=loss,
        seed=seed,
        epochs=6 if cnn else 2,
        batch_size=64 if cnn else 32,
        micro=64 if cnn else 32,
        lr=0.001 if cnn else 0.00003,
        max_len=256,
        vocab_size=50000,
        alpha=1.0,
        lam=0.5,
        limit=None if cnn else 100000,
        subset_seed=0,
        hashes=signatures,
        precision="float32" if cnn else "bf16_amp",
        device="mps",
        torch=str(torch.__version__),
        tag="_mps",
        prediction="argmax",
    )
