"""Load SNAP's original archive and apply the project's cleaning and product split."""

import gzip
import json
from pathlib import Path
import numpy as np
import pandas as pd
from resources import fetch_checked
from src.data.prepare import clean, split_by_product, summarize


def rows(path):
    with gzip.open(path, "rt", encoding="latin-1") as stream:
        for line in stream:
            if line.startswith("product/productId:"):
                product = line.partition(":")[2].strip()
            elif line.startswith("review/score:"):
                score = float(line.partition(":")[2])
            elif line.startswith("review/text:"):
                yield product, score, line.partition(":")[2].strip()


def prepare():
    raw = fetch_checked(
        Path("cache/finefoods.txt.gz"),
        "https://snap.stanford.edu/data/finefoods.txt.gz",
        "03bbbe147814be08a945501ef867795a8ad535385341e71f0d56a0c7d9daf1b4",
    )
    frame = pd.DataFrame.from_records(rows(raw), columns=["ProductId", "Score", "Text"])
    frame, stats = clean(frame)
    frame = split_by_product(frame, seed=42)
    assert stats["raw_rows"] == 568454 and len(frame) == 393135
    assert (
        frame.groupby("product_id").split.nunique().max() == 1 and frame.text.is_unique
    )
    assert frame.split.value_counts().to_dict() == {
        "train": 314504,
        "val": 39171,
        "test": 39460,
    }
    out = Path("data/processed")
    out.mkdir(parents=True, exist_ok=True)
    stats.update(seed=42, splits=summarize(frame))
    for name, part in frame.groupby("split"):
        if name in ("val", "test"):
            files = sorted(Path("../results/runs").glob("*_s0_v2/" + name + "_preds.npz"))
            assert len(files) == 6
            for p in files:
                with np.load(p, allow_pickle=False) as data:
                    np.testing.assert_array_equal(part.label.to_numpy(), data["y_true"])
        temp = out / (name + ".tmp")
        part.drop(columns="split").to_csv(temp, index=False)
        temp.replace(out / (name + ".csv"))
        print(name, len(part), flush=True)
    (out / "prep_stats.json").write_text(json.dumps(stats, indent=2))
    print("Product split and saved label sequences verified.", flush=True)


if __name__ == "__main__":
    prepare()
