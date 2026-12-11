#!/usr/bin/env python
"""Write small CSV manifests (file names, labels, checksums) that ARE committed to git.

The audio itself stays out of the repository (IRMAS licence forbids redistribution), but these
manifests record exactly which test excerpts and labels the reported numbers were computed on,
so anyone can re-download IRMAS, verify checksums, and reproduce the evaluation.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import pandas as pd

import data


def md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-dir", required=True)
    ap.add_argument("--test-dirs", nargs="+", required=True)
    ap.add_argument("--out", default="manifest")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    tr = data.index_training(args.train_dir)
    tr["file"] = tr["path"].map(lambda p: Path(p).name)
    tr["md5"] = tr["path"].map(md5)
    tr[["file", "instrument", "group", "md5"]].to_csv(out / "train_manifest.csv", index=False)

    te = data.index_testing(args.test_dirs)
    te["file"] = te["path"].map(lambda p: Path(p).name)
    te["md5"] = te["path"].map(md5)
    te["labels"] = te["labels"].map(lambda l: " ".join(l))
    te[["file", "labels", "n_labels", "md5"]].to_csv(out / "test_manifest.csv", index=False)
    print(f"Wrote {len(tr)} training rows and {len(te)} test rows to {out}/")


if __name__ == "__main__":
    main()
