"""Check: predict the median of the predicted distribution instead of the most likely rating.

    python -m src.evaluation.median_decoding                # validation set
    python -m src.evaluation.median_decoding --split test   # only once the final settings are fixed

The median minimises the expected absolute error, so it can lower the MAE of any model without
retraining. It shows how much of an ordinal loss's gain could be had from decoding alone.
The main results always use the most likely rating.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.metrics import compute_metrics
from src.evaluation.runs import METRICS, add_run_args, load_runs


def median_decode(probs):
    """Smallest rating with cumulative probability >= 0.5 (rows are renormalised: saved as float16)."""
    c = np.cumsum(probs.astype("float64"), axis=1)
    return (c / c[:, -1:] >= 0.5).argmax(1)


def main():
    ap = argparse.ArgumentParser()
    add_run_args(ap)
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    recs = []
    for (m, l), rs in load_runs(args, args.split).items():
        for name, f in [("argmax", lambda r: r["p"]), ("median", lambda r: median_decode(r["probs"]))]:
            ms = [compute_metrics(r["y"], f(r)) for r in rs]
            recs.append({"model": m, "loss": l, "decoding": name, "seeds": len(rs),
                         **{k: np.mean([x[k] for x in ms]) for k in METRICS}})
    df = pd.DataFrame(recs)
    out = Path(args.out) / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"median_decoding_{args.split}.csv", index=False, lineterminator="\n")
    print(args.split)
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
