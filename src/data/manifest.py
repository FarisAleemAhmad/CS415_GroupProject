"""Checksums of the split, so that anyone can confirm they have the same data.

    python -m src.data.manifest          # compare data/processed with data/split_manifest.json
    python -m src.data.manifest --write  # create the manifest

The checksums are computed over the content of the rows (product, label, text, in file order) and
not over the file bytes, because the line endings of the CSV files differ between Windows and Linux.
"""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from src.data.dataset import load_split

MANIFEST = Path("data/split_manifest.json")


def sha(lines) -> str:
    h = hashlib.sha256()
    for x in lines:
        h.update(x.encode("utf8") + b"\n")
    return h.hexdigest()


def rows(df):
    return (f"{p}\t{l}\t{t}" for p, l, t in zip(df["product_id"], df["label"], df["text"]))


def build(data):
    m, prods = {"splits": {}, "subsets": {}}, {}
    for s in ("train", "val", "test"):
        df = pd.read_csv(Path(data) / f"{s}.csv", dtype={"product_id": str}, keep_default_na=False)
        prods[s] = set(df["product_id"])
        m["splits"][s] = {"reviews": len(df), "products": len(prods[s]),
                          "labels": df["label"].value_counts().sort_index().tolist(),
                          "sha256_rows": sha(rows(df)), "sha256_products": sha(sorted(prods[s]))}
    assert not (prods["train"] & prods["val"] or prods["train"] & prods["test"] or prods["val"] & prods["test"]), \
        "a product is in two splits"
    sub = load_split("train", data, 100000, 0)
    m["subsets"]["train_100000_subset_seed_0"] = {"reviews": len(sub), "sha256_rows": sha(rows(sub))}
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    m = build(args.data)
    if args.write:
        MANIFEST.write_text(json.dumps(m, indent=2) + "\n")
        print("saved", MANIFEST.as_posix())
        return
    ref, ok = json.loads(MANIFEST.read_text()), True
    for part in ("splits", "subsets"):
        for name, want in ref[part].items():
            same = m[part].get(name) == want
            ok &= same
            print(f"{'OK       ' if same else 'DIFFERENT'} {name}")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
