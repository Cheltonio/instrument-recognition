#!/usr/bin/env python
"""Download and unzip IRMAS from Zenodo (about 11 GB). Safe to re-run: finished files are skipped.

IRMAS: Bosch, Janer, Fuhrmann & Herrera (2012/2014), https://doi.org/10.5281/zenodo.1290750
License: CC BY-NC-SA 3.0 -- free for non-commercial use. This script downloads it to your own
machine; the audio is NOT committed to the git repository.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
import zipfile
from pathlib import Path

BASE = "https://zenodo.org/records/1290750/files/"
FILES = {
    "IRMAS-TrainingData.zip": "4fd9f5ed5a18d8e2687e6360b5f60afe",
    "IRMAS-TestingData-Part1.zip": "5a2e65520dcedada565dff2050bb2a56",
    "IRMAS-TestingData-Part2.zip": "afb0c8ea92f34ee653693106be95c895",
    "IRMAS-TestingData-Part3.zip": "9b3fb2d0c89cdc98037121c25bd5b556",
}
KNOWN_MD5S = set(FILES.values())  # checksums come from the Zenodo record listing


def md5(path: Path, chunk=1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def download(url: str, dest: Path):
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "irmas-hw4/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        done = 0
        while block := r.read(1 << 20):
            f.write(block)
            done += len(block)
            if total:
                print(f"\r  {dest.name}: {done / 1e9:.2f} / {total / 1e9:.2f} GB", end="", flush=True)
    print()
    tmp.replace(dest)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data", help="folder to download into")
    ap.add_argument("--only", nargs="*", choices=list(FILES), help="download just these files")
    ap.add_argument("--skip-md5", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in args.only or FILES:
        dest = out / name
        if not dest.exists():
            print(f"Downloading {name} ...")
            try:
                download(BASE + name + "?download=1", dest)
            except Exception as e:
                sys.exit(f"Download failed for {name}: {e}\nYou can also download it by hand from "
                         f"https://zenodo.org/records/1290750 and put the zip in {out}/")
        if not args.skip_md5:
            digest = md5(dest)
            if digest not in KNOWN_MD5S:
                print(f"  WARNING: checksum {digest} for {name} is not one of the published ones. "
                      "The download may be corrupted; delete it and retry.")
            else:
                print(f"  checksum OK for {name}")
        target = out / name.replace(".zip", "")
        marker = out / f".{name}.extracted"
        if not marker.exists():
            print(f"  unzipping {name} ...")
            with zipfile.ZipFile(dest) as z:
                z.extractall(out)
            marker.write_text("done")
    print(f"Done. Look for IRMAS-TrainingData and IRMAS-TestingData-Part* inside {out}/")


if __name__ == "__main__":
    main()
