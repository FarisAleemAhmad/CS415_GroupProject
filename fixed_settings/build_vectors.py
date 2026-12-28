"""Rebuild the compact frozen matrix using glove.840B.300d.zip and the original tokenizer."""

import json, zipfile, sys
from pathlib import Path
import numpy as np
from src.data.dataset import load_split
from src.models.textcnn import build_vocab, load_glove


def main(archive):
    vocab = build_vocab(load_split("train")["text"])
    print("Vocabulary size", len(vocab), flush=True)
    Path("assets").mkdir(exist_ok=True)
    Path("cache").mkdir(exist_ok=True)
    Path("assets/vocab.json").write_text(json.dumps(vocab))
    subset = Path("cache/glove_subset.txt")
    with (
        zipfile.ZipFile(archive) as z,
        z.open("glove.840B.300d.txt") as inp,
        subset.open("wb") as out,
    ):
        for line in inp:
            if line.partition(b" ")[0].decode("utf8") in vocab:
                out.write(line)
    matrix, n = load_glove(subset, vocab)
    print("GloVe found", n, "out of", len(vocab))
    np.save("assets/embedding.npy", matrix.numpy())
    Path("assets/matches.txt").write_text(str(n))


if __name__ == "__main__":
    main(sys.argv[1])
