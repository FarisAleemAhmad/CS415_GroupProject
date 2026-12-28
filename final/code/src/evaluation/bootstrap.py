"""Paired bootstrap intervals for the difference between a loss and cross entropy.

    python -m src.evaluation.bootstrap                                   # progress report runs
    python -m src.evaluation.bootstrap --selected results/tuning/selected.json --baseline ce

Whole PRODUCTS are resampled, not single reviews, because reviews of the same product are not
independent. Every resample uses the same products for both losses (paired). With several seeds the
metric is averaged over the seeds inside each resample. The intervals cover which products are
in the test set; they do not cover the variation between training seeds.

Output: results/analysis/bootstrap_vs_<baseline>.json and results/tables/bootstrap_vs_<baseline>.tex
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.metrics import compute_metrics
from src.evaluation.runs import LOSSES, METRICS, MODELS, add_run_args, load_runs, write_table

DIST = np.abs(np.arange(5)[:, None] - np.arange(5)[None, :]).ravel()  # |true - pred| of the 25 cells


def metrics_from_cells(c):
    """Metrics from flattened confusion matrices. c: (..., 25), cell = 5 * true + pred."""
    c = np.asarray(c, dtype=float)
    n = c.sum(-1)
    m = c.reshape(*c.shape[:-1], 5, 5)
    tp = np.diagonal(m, axis1=-2, axis2=-1)
    denom = m.sum(-1) + m.sum(-2)
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    return {"accuracy": tp.sum(-1) / n, "macro_f1": f1.mean(-1),
            "mae": (c * DIST).sum(-1) / n, "large_error_rate": (c * (DIST >= 2)).sum(-1) / n}


def cells_per_product(y, p, prod, n_prod):
    out = np.zeros((n_prod, 25))
    np.add.at(out, (prod, 5 * y.astype(int) + p.astype(int)), 1)
    return out


def bootstrap(runs, prod, n_boot, seed):
    """{(model, loss): {metric: (point, samples)}}; the same resampled products everywhere."""
    n_prod = prod.max() + 1
    rng = np.random.default_rng(seed)
    w = rng.multinomial(n_prod, np.full(n_prod, 1 / n_prod), size=n_boot).astype(float)
    res = {}
    for key, rs in runs.items():
        point, samples = [], []
        for r in rs:
            c = cells_per_product(r["y"], r["p"], prod, n_prod)
            pt = metrics_from_cells(c.sum(0))
            ref = compute_metrics(r["y"], r["p"])
            assert all(abs(pt[k] - ref[k]) < 1e-9 for k in METRICS), "metric definitions differ"
            point.append(pt)
            samples.append(metrics_from_cells(w @ c))
        res[key] = {k: (np.mean([x[k] for x in point]), np.mean([x[k] for x in samples], axis=0)) for k in METRICS}
    return res


def main():
    ap = argparse.ArgumentParser()
    add_run_args(ap)
    ap.add_argument("--baseline", choices=[l for l, _ in LOSSES], default="ce")
    ap.add_argument("--n_boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    runs = load_runs(args)
    te = pd.read_csv(Path(args.data) / "test.csv", usecols=["product_id", "label"])
    for rs in runs.values():
        for r in rs:
            if len(r["y"]) != len(te) or not (r["y"] == te["label"].values).all():
                raise SystemExit(f"{r['dir']}: predictions are not in the order of test.csv")
    prod = pd.factorize(te["product_id"])[0]
    res = bootstrap(runs, prod, args.n_boot, args.seed)

    out, rows = [], []
    for m, mname in MODELS:
        if (m, args.baseline) not in res:
            continue
        base, first = res[(m, args.baseline)], True
        for l, lname in LOSSES:
            if l == args.baseline or (m, l) not in res:
                continue
            if len(runs[(m, l)]) != len(runs[(m, args.baseline)]):
                raise SystemExit(f"{m}: {l} and {args.baseline} have a different number of seeds")
            cells = []
            for k in METRICS:
                (pt, s), (bpt, bs) = res[(m, l)][k], base[k]
                d = s - bs
                lo, hi = np.percentile(d, [2.5, 97.5])
                rlo, rhi = np.percentile(100 * d / bs, [2.5, 97.5])
                out.append({"model": m, "loss": l, "baseline": args.baseline, "metric": k,
                            "seeds": len(runs[(m, l)]), "value": pt, "baseline_value": bpt, "diff": pt - bpt,
                            "ci95": [lo, hi], "rel_diff_pct": 100 * (pt - bpt) / bpt, "rel_ci95_pct": [rlo, rhi],
                            "excludes_zero": bool(lo > 0 or hi < 0)})
                cells.append(f"${pt - bpt:+.3f}$ [${lo:+.3f}$, ${hi:+.3f}$]")
                print(f"{m:10s} {l:3s} - {args.baseline} {k:16s} {pt - bpt:+.4f} [{lo:+.4f}, {hi:+.4f}]"
                      f"  {100 * (pt - bpt) / bpt:+6.1f}% [{rlo:+.1f}, {rhi:+.1f}]"
                      f"{'' if lo > 0 or hi < 0 else '   includes 0'}")
            if first and rows:
                rows.append(chr(92) + "midrule")
            rows.append([mname if first else "", lname, *cells])
            first = False

    o = Path(args.out)
    (o / "analysis").mkdir(parents=True, exist_ok=True)
    name = f"bootstrap_vs_{args.baseline}"
    (o / "analysis" / f"{name}.json").write_text(json.dumps(
        {"n_boot": args.n_boot, "n_products": int(prod.max() + 1), "seed": args.seed, "results": out}, indent=2))
    write_table(o / "tables" / f"{name}.tex", "llcccc",
                ["Model", "Loss", "Accuracy", "Macro F1", "MAE", "Large Err."], rows)
    print("saved", (o / "analysis" / f"{name}.json").as_posix())


if __name__ == "__main__":
    main()
