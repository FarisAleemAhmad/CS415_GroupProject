"""Evaluate the saved checkpoint of a finished run on the test set.

    python -m src.evaluation.evaluate_test results/final/textcnn_ce_s1

Only meant for the chosen configurations (`python -m src.tune test` calls it for those).
Adds "test" to metrics.json and writes test_preds.npz. With --check nothing is written; the
result is compared with the test metrics already stored in the run folder.
"""
import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from src.data.dataset import load_split
from src.evaluation.metrics import compute_metrics
from src.train import BUILD, predict, save_test


def predict_test(run_dir: Path, meta: dict, data=None):
    args = SimpleNamespace(**meta["args"])
    data = data or args.data
    subset_seed = getattr(args, "subset_seed", args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # TextCNN needs the training texts to rebuild its vocabulary, DistilBERT does not
    tr = load_split("train", data, args.limit, subset_seed) if args.model == "textcnn" else None
    te = load_split("test", data, args.eval_limit, subset_seed)
    model, _, (te_l,), fwd = BUILD[args.model](args, tr, [te], from_checkpoint=True)
    model.load_state_dict(torch.load(run_dir / "model.pt", map_location="cpu", weights_only=True))
    return predict(model.to(dev), te_l, fwd, dev)


def evaluate_run(run_dir, data=None):
    run_dir = Path(run_dir)
    path = run_dir / "metrics.json"
    meta = json.loads(path.read_text())
    if meta.get("status") != "complete":
        raise SystemExit(f"{run_dir} is not complete")
    if "test" in meta and (run_dir / "test_preds.npz").exists():
        print(f"SKIP {run_dir}: test results already there")
        return
    meta.update(save_test(run_dir, *predict_test(run_dir, meta, data)))
    meta["test_evaluated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    path.write_text(json.dumps(meta, indent=2))


def check_run(run_dir, data=None):
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "metrics.json").read_text())
    y, pred, _ = predict_test(run_dir, meta, data)
    new = compute_metrics(y, pred)
    for k, v in new.items():
        print(f"{k:18s} saved {meta['test'][k]:.6f}  recomputed {v:.6f}")
    ok = all(abs(v - meta["test"][k]) < 5e-4 for k, v in new.items())
    print("OK" if ok else "DIFFERENT", run_dir)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--data", default=None, help="default: the folder used in training")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if args.check:
        raise SystemExit(0 if all([check_run(r, args.data) for r in args.runs]) else 1)
    for r in args.runs:
        evaluate_run(r, args.data)


if __name__ == "__main__":
    main()
