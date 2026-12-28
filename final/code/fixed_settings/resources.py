"""Public resources, pinned by SHA-256. No user credentials needed."""

import hashlib
import subprocess
from pathlib import Path


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch_checked(path, url, sha):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and digest(path) == sha:
        return path
    temp = path.with_name(path.name + ".part")
    print("Downloading", path, flush=True)
    for attempt in range(2):
        proc = subprocess.run(
            [
                "curl",
                "-fL",
                "--progress-bar",
                "--retry",
                "3",
                "--connect-timeout",
                "40",
                "-C",
                "-",
                "-o",
                str(temp),
                url,
            ]
        )
        if proc.returncode == 0 and digest(temp) == sha:
            temp.replace(path)
            return path
        if proc.returncode in (0, 33, 36) or attempt == 0:
            temp.unlink(missing_ok=True)
    raise RuntimeError(
        "Download failed or wrong file: " + str(path) + ". Check internet and retry."
    )


def bert_files():
    files = {
        "config.json": "69c94b0222d5d1f4b0ad027ca7416cdafb98378cbbb8305d0bf47c9365c60c83",
        "model.safetensors": "5e3f1108e3cb34ee048634875d8482665b65ac713291a7e32396fb18f6ff0063",
        "tokenizer.json": "ce64fce797c24f68df90b40a3f74f579b336a493db14bd583fd520ea0d8c9a98",
        "tokenizer_config.json": "a025160ef0431f1a392f6f050c1310f4c5d9fb6f275932dbccba73c4d214bf10",
        "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
    }
    for name, sha in files.items():
        url = (
            "https://huggingface.co/distilbert/distilbert-base-uncased/resolve/main/"
            + name
        )
        fetch_checked(Path("cache/distilbert") / name, url, sha)
