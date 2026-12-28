"""Run from the repository root with python -m fixed_settings.verify."""
import json
from pathlib import Path

import numpy as np

from src.evaluation.metrics import compute_metrics


HERE = Path(__file__).resolve().parent


def check():
    summary = json.loads((HERE / "analysis/summary.json").read_text())
    reference_labels = {}
    for model in ("textcnn", "distilbert"):
        for loss in ("ce", "oll", "mll", "wce"):
            scores = []
            for seed in range(3):
                initial = seed == 0 and loss != "wce"
                base = HERE.parent if initial else HERE
                suffix = "v2" if initial else "mps"
                folder = base / "results/runs" / f"{model}_{loss}_s{seed}_{suffix}"
                run = json.loads((folder / "metrics.json").read_text())
                if run["status"] != "complete":
                    raise ValueError(f"Incomplete run: {folder.name}")
                best = max(run["history"], key=lambda row: row["val_macro_f1"])
                if best["epoch"] != run["best_epoch"]:
                    raise ValueError(f"Unexpected best epoch: {folder.name}")
                for split, size in (("val", 39171), ("test", 39460)):
                    with np.load(folder / f"{split}_preds.npz", allow_pickle=False) as z:
                        y, pred = z["y_true"], z["y_pred"]
                    if y.shape != (size,) or pred.shape != y.shape:
                        raise ValueError(f"Unexpected {split} shape in {folder.name}")
                    np.testing.assert_array_equal(reference_labels.setdefault(split, y), y)
                    metrics = compute_metrics(y, pred)
                    for name, score in metrics.items():
                        expected = best["val_" + name] if split == "val" else run["test"][name]
                        np.testing.assert_allclose(score, expected, atol=1e-8, rtol=0)
                    if split == "test":
                        scores.append(metrics)
            result = summary["results"][model + "_" + loss]
            for name in scores[0]:
                values = [row[name] for row in scores]
                observed = [np.mean(values), np.std(values, ddof=1)]
                expected = [result[name], result[name + "_sd"]]
                np.testing.assert_allclose(observed, expected, atol=1e-8, rtol=0)
            print(f"{model:10} {loss:3}  MAE {result['mae']:.3f}  "
                  f"large errors {result['large_error_rate']:.2%}")
    print("Verified 24 runs and all eight mean and sample SD rows.")


if __name__ == "__main__":
    check()
