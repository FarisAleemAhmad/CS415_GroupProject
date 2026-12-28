"""Find finished runs and load their saved predictions. Shared by all analysis scripts.

Three ways to say which runs to use:
    --tag _v2                                    results/runs/<model>_<loss>_s*_v2 (progress report)
    --selected results/tuning/selected.json      the chosen settings with all their seeds (tuned)
    --fixed                                      progress report settings with three seeds: seed 0 from
                                                 results/runs, the rest from fixed_settings/results/runs
"""
import json
from pathlib import Path

import numpy as np

MODELS = [("textcnn", "TextCNN"), ("distilbert", "DistilBERT")]
LOSSES = [("ce", "CE"), ("wce", "CE, weighted"), ("oll", "OLL"), ("mll", "MLL")]
METRICS = ["accuracy", "macro_f1", "mae", "large_error_rate"]


def add_run_args(ap):
    ap.add_argument("--runs", default="results/runs")
    ap.add_argument("--tag", default="_v2")
    ap.add_argument("--selected", default=None, help="selected.json from src.tune; replaces --runs/--tag")
    ap.add_argument("--fixed", action="store_true", help="three-seed runs at the progress report settings")


def run_dirs(args) -> dict:
    """{(model, loss): [run folders in seed order]}"""
    if getattr(args, "fixed", False):
        new = "fixed_settings/results/runs/{}_{}_s{}_mps"
        return {(m, l): [Path(f"results/runs/{m}_{l}_s0_v2" if s == 0 and l != "wce" else new.format(m, l, s))
                         for s in range(3)] for m, _ in MODELS for l, _ in LOSSES}
    if args.selected:
        sel = json.loads(Path(args.selected).read_text())
        return {(m, l): [Path(d) for d in sel[m][l]["runs"]]
                for m, _ in MODELS for l, _ in LOSSES if l in sel.get(m, {})}
    return {(m, l): sorted(Path(args.runs).glob(f"{m}_{l}_s*{args.tag}")) for m, _ in MODELS for l, _ in LOSSES}


def load_runs(args, split="test") -> dict:
    """{(model, loss): [{"meta", "y", "p", "probs"}, ...]} for complete runs with saved predictions.

    With --selected or --fixed a missing run is an error, because a mean over fewer seeds would go unnoticed.
    """
    out = {}
    for key, dirs in run_dirs(args).items():
        for d in dirs:
            mp, pp = d / "metrics.json", d / f"{split}_preds.npz"
            meta = json.loads(mp.read_text()) if mp.exists() else {}
            if meta.get("status") != "complete" or not pp.exists():
                if args.selected or getattr(args, "fixed", False):
                    raise SystemExit(f"{d} has no finished {split} predictions")
                continue
            z = np.load(pp)
            out.setdefault(key, []).append({"meta": meta, "y": z["y_true"], "p": z["y_pred"],
                                            "probs": z["probs"], "dir": d})
    if not out:
        raise SystemExit("no finished runs found")
    return out


def write_table(path, spec, header, rows):
    """Small LaTeX table. A row that is a plain string is written as it is (e.g. \\midrule)."""
    end = " " + chr(92) * 2
    body = [r if isinstance(r, str) else " & ".join(r) + end for r in rows]
    lines = [chr(92) + "begin{tabular}{" + spec + "}", chr(92) + "toprule", " & ".join(header) + end,
             chr(92) + "midrule", *body, chr(92) + "bottomrule", chr(92) + "end{tabular}"]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf8")
