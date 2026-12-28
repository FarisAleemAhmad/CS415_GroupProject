"""Precision, recall and F1 of every rating on the test set (mean over the seeds).

    python -m src.evaluation.per_class

Output: results/analysis/per_class.csv and results/tables/per_class_{f1,precision,recall}.tex
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

from src.evaluation.runs import LOSSES, MODELS, add_run_args, load_runs, write_table


def main():
    ap = argparse.ArgumentParser()
    add_run_args(ap)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    runs, out = load_runs(args), Path(args.out)

    recs, vals = [], {}
    for (m, l), rs in runs.items():
        # (seeds, 3, 5): precision, recall, F1 for the ratings 1..5
        a = np.array([precision_recall_fscore_support(r["y"], r["p"], labels=range(5), zero_division=0)[:3]
                      for r in rs])
        support = np.bincount(rs[0]["y"], minlength=5)
        vals[(m, l)] = a.mean(0)
        for c in range(5):
            rec = {"model": m, "loss": l, "rating": c + 1, "reviews": support[c], "seeds": len(rs)}
            for i, k in enumerate(["precision", "recall", "f1"]):
                rec[k] = a[:, i, c].mean()
                rec[f"{k}_std"] = a[:, i, c].std(ddof=1) if len(rs) > 1 else None
            recs.append(rec)
    (out / "analysis").mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(recs)
    df.to_csv(out / "analysis" / "per_class.csv", index=False, lineterminator="\n")

    for i, k in enumerate(["precision", "recall", "f1"]):
        rows = []
        for m, mname in MODELS:
            present = [(l, n) for l, n in LOSSES if (m, l) in vals]
            if present and rows:
                rows.append(chr(92) + "midrule")
            rows += [[mname if j == 0 else "", n, *(f"{v:.3f}" for v in vals[(m, l)][i])]
                     for j, (l, n) in enumerate(present)]
        write_table(out / "tables" / f"per_class_{k}.tex", "llccccc",
                    ["Model", "Loss", *(f"{c} star" + ("s" if c > 1 else "") for c in range(1, 6))], rows)
    print(df.pivot_table(index=["model", "loss"], columns="rating", values=["recall", "f1"], sort=False).round(3))


if __name__ == "__main__":
    main()
