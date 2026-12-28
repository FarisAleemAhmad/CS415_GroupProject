"""Tuning and final runs, driven by configs/tuning.json.

    python -m src.tune run   --model textcnn      # all trials, seed 0, validation only
    python -m src.tune pick  --model textcnn      # best trial per loss -> results/tuning/selected.json
    python -m src.tune seeds --model textcnn      # seeds 1 and 2 of the chosen settings
    python -m src.tune test  --model textcnn      # test set, chosen settings only

Finished runs are skipped, so every command can be stopped and started again (a run that was
interrupted starts over). Add --dry_run to see what would be run.

Folders: results/tuning/<run>/ for the trials, results/final/<run>/ for seeds 1 and 2.
Seed 0 of a chosen setting is its tuning trial.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from src.train import run_settings

LOSSES = ["ce", "wce", "oll", "mll"]
SHORT = {"lr": "lr", "weight_decay": "wd", "alpha": "a", "lam": "lam"}
MODEL_DEFAULTS = {"textcnn": {"batch_size": 64}, "distilbert": {"batch_size": 32}}
DEFAULTS = {"max_len": 256, "vocab_size": 50000, "alpha": 1.0, "lam": 0.5, "limit": None, "eval_limit": None,
            "weight_decay": 0.01, "patience": None, "subset_seed": 0, "glove": None}


def settings(model, loss, base, trial, seed):
    s = {**DEFAULTS, **MODEL_DEFAULTS[model], **base, **trial, "model": model, "loss": loss, "seed": seed}
    s.pop("reuse", None)
    return s


def tag_of(trial):
    return "".join(f"_{SHORT[k]}{trial[k]:g}" for k in SHORT if k in trial)


def saved(run_dir):
    p = Path(run_dir) / "metrics.json"
    return json.loads(p.read_text()) if p.exists() else None


def is_done(run_dir, s):
    """Complete with exactly these settings. Same folder but other settings is an error."""
    m = saved(run_dir)
    if not m or m.get("status") != "complete":
        return False
    if run_settings(m["args"]) != run_settings(s):
        raise SystemExit(f"{run_dir} is complete but was run with other settings than configs/tuning.json")
    return True


def trials(cfg, model, loss, out):
    """[(trial, settings, run_dir)], with a progress report run in place of an identical trial."""
    res = []
    for t in cfg[model]["trials"][loss]:
        s = settings(model, loss, cfg[model]["base"], t, 0)
        d = Path(out) / "tuning" / f"{model}_{loss}_s0{tag_of(t)}"
        old = saved(t["reuse"]) if "reuse" in t else None
        if old and old.get("status") == "complete" and run_settings(old["args"]) == run_settings(s):
            d = Path(t["reuse"])
        res.append((t, s, d))
    return res


def launch(s, run_dir, dry_run):
    prefix = f"{s['model']}_{s['loss']}_s{s['seed']}"
    cmd = [sys.executable, "-m", "src.train", "--out", run_dir.parent.as_posix(),
           "--tag", run_dir.name[len(prefix):]]
    for k, v in s.items():
        if v is not None:
            cmd += [f"--{k}", str(v)]
    print(f"[{time.strftime('%H:%M:%S')}] RUN {run_dir.as_posix()}", flush=True)
    if dry_run:
        return True
    log = Path("results/logs") / f"{run_dir.parent.name}_{run_dir.name}.out"
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w", encoding="utf8") as f:
        code = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
    if code:
        print(f"  FAILED (exit code {code}), see {log.as_posix()}", flush=True)
    return code == 0


def run_all(jobs, dry_run):
    todo = [(s, d) for s, d in jobs if not is_done(d, s)]
    print(f"{len(jobs)} runs, {len(jobs) - len(todo)} already done, {len(todo)} to do", flush=True)
    failed = [d.name for s, d in todo if not launch(s, d, dry_run)]
    if failed:
        raise SystemExit(f"{len(failed)} failed: {failed}")


def best_val(run_dir):
    m = saved(run_dir)
    h = max(m["history"], key=lambda e: e["val_macro_f1"])
    return h, m


def cmd_pick(cfg, args, sel_path):
    sel = json.loads(sel_path.read_text()) if sel_path.exists() else {}
    if args.model in sel and any("test" in (saved(d) or {}) for l in sel[args.model].values()
                                 for d in l["runs"] if Path(d).parent.name == "final"):
        raise SystemExit("the test set was already evaluated for this model; the choice is final")
    chosen, rows = {}, []
    for loss in args.losses:
        cand = []
        for t, s, d in trials(cfg, args.model, loss, args.out):
            if not is_done(d, s):
                raise SystemExit(f"{d} is not finished; all trials are needed for an equal budget")
            h, m = best_val(d)
            cand.append((h["val_macro_f1"], t, d, h, m))
        # max() keeps the first trial of the config file if two are exactly equal
        best = max(cand, key=lambda c: c[0])
        for c in cand:
            _, t, d, h, m = c
            rows.append({"loss": loss, **{k: t.get(k) for k in SHORT}, "best_epoch": h["epoch"],
                         "epochs_run": len(m["history"]),
                         **{k: h[f"val_{k}"] for k in ("macro_f1", "mae", "large_error_rate", "accuracy")},
                         "chosen": c is best, "run": d.as_posix()})
        t = {k: v for k, v in best[1].items() if k != "reuse"}
        chosen[loss] = {"settings": t, "best_epoch": best[3]["epoch"], "val_macro_f1": best[0],
                        "runs": [best[2].as_posix()] + [(Path(args.out) / "final" / f"{args.model}_{loss}_s{i}").as_posix()
                                                        for i in args.seeds]}
        print(f"{loss:4s} {t}  epoch {best[3]['epoch']}  val Macro F1 {best[0]:.4f}  MAE {best[3]['val_mae']:.4f}")
    import pandas as pd
    pd.DataFrame(rows).to_csv(sel_path.parent / f"trials_{args.model}.csv", index=False, lineterminator="\n")
    sel[args.model] = {**sel.get(args.model, {}), **chosen}
    sel_path.write_text(json.dumps(sel, indent=2))
    print("saved", sel_path.as_posix())


def final_jobs(cfg, args, sel_path):
    if not sel_path.exists() or args.model not in (sel := json.loads(sel_path.read_text())):
        raise SystemExit(f"no choice for {args.model} in {sel_path}; run `pick` first")
    jobs = []
    for loss in args.losses:
        c = sel[args.model][loss]
        for seed, d in enumerate(c["runs"]):
            jobs.append((settings(args.model, loss, cfg[args.model]["base"], c["settings"], seed), Path(d)))
    return jobs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["run", "pick", "seeds", "test"])
    ap.add_argument("--model", choices=["textcnn", "distilbert"], required=True)
    ap.add_argument("--losses", nargs="+", choices=LOSSES, default=LOSSES)
    ap.add_argument("--config", default="configs/tuning.json")
    ap.add_argument("--out", default="results")
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()
    args.seeds = [1, 2]
    cfg = json.loads(Path(args.config).read_text())
    sel_path = Path(args.out) / "tuning" / "selected.json"

    if args.command == "run":
        run_all([(s, d) for l in args.losses for _, s, d in trials(cfg, args.model, l, args.out)], args.dry_run)
    elif args.command == "pick":
        cmd_pick(cfg, args, sel_path)
    elif args.command == "seeds":
        run_all(final_jobs(cfg, args, sel_path), args.dry_run)
    else:
        jobs = final_jobs(cfg, args, sel_path)
        missing = [d.as_posix() for s, d in jobs if not is_done(d, s)]
        if missing:
            raise SystemExit(f"not evaluating test, these runs are not finished: {missing}")
        from src.evaluation.evaluate_test import evaluate_run
        for _, d in jobs:
            print(d.as_posix(), flush=True)
            if not args.dry_run:
                evaluate_run(d)


if __name__ == "__main__":
    main()
