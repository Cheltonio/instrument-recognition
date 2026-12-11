"""Indexing the IRMAS dataset (training + testing) into tidy tables.

IRMAS facts this file relies on (see https://www.upf.edu/web/mtg/irmas and the
Zenodo record 10.5281/zenodo.1290750):

* Training data: 3-second single-label excerpts, stored in one folder per
  instrument (cel, cla, flu, gac, gel, org, pia, sax, tru, vio, voi).
* Testing data: variable-length excerpts, each with a .txt file that lists one
  predominant instrument per line (an excerpt can have several).
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

INSTRUMENTS = ["cel", "cla", "flu", "gac", "gel", "org", "pia", "sax", "tru", "vio", "voi"]
INSTRUMENT_NAMES = {
    "cel": "cello",
    "cla": "clarinet",
    "flu": "flute",
    "gac": "acoustic guitar",
    "gel": "electric guitar",
    "org": "organ",
    "pia": "piano",
    "sax": "saxophone",
    "tru": "trumpet",
    "vio": "violin",
    "voi": "voice",
}
INST_INDEX = {c: i for i, c in enumerate(INSTRUMENTS)}
N_CLASSES = len(INSTRUMENTS)

# e.g. "[cel][cla]0001__1.wav"  or  "008__[cel][nod][cla]0058__1.wav"
#        tags = [instrument][drums?][genre], then a recording number, then an
#        excerpt number. Excerpts that share a recording number (within an
#        instrument folder) come from the same song, so they must stay together
#        when we split train/validation.
_GROUP_RE = re.compile(r"^(?P<pre>.*?)(?P<tags>(\[[^\]]+\])+)(?P<num>\d+)__(?P<seg>\d+)\.wav$", re.I)


def _is_junk(p: Path) -> bool:
    """macOS zips can contain `__MACOSX/` folders and `._name.wav` resource-fork stubs; ignore them."""
    return p.name.startswith("._") or "__MACOSX" in p.parts


def group_id(filename: str, instrument: str) -> str:
    """Best-effort recording id for a training excerpt (used to avoid leakage)."""
    m = _GROUP_RE.match(filename)
    if not m:  # unknown pattern -> treat the file as its own group (safe, just less strict)
        return f"{instrument}:{filename}"
    return f"{instrument}:{m.group('pre')}{m.group('num')}"


def index_training(train_dir: str | Path) -> pd.DataFrame:
    """One row per training excerpt: path, instrument code, class index, group."""
    train_dir = Path(train_dir)
    if not train_dir.exists():
        raise FileNotFoundError(
            f"Training folder not found: {train_dir}. Run `python src/download_data.py` first."
        )
    rows = []
    for p in sorted(train_dir.rglob("*.wav")):
        if _is_junk(p):
            continue
        inst = p.parent.name
        if inst not in INST_INDEX:
            continue  # ignore stray files outside the 11 instrument folders
        rows.append(
            {"path": str(p), "instrument": inst, "y": INST_INDEX[inst], "group": group_id(p.name, inst)}
        )
    if not rows:
        raise FileNotFoundError(f"No IRMAS training .wav files found under {train_dir}.")
    return pd.DataFrame(rows)


def read_labels(txt_path: Path) -> list[str]:
    """Read the instrument codes from an IRMAS test annotation file."""
    labels = []
    for line in txt_path.read_text(errors="ignore").splitlines():
        code = line.strip().split()[0] if line.strip() else ""
        if code in INST_INDEX and code not in labels:
            labels.append(code)
    return labels


def index_testing(test_dirs: list[str | Path]) -> pd.DataFrame:
    """One row per test excerpt: path, list of instrument codes, multi-hot vector."""
    rows = []
    for d in test_dirs:
        d = Path(d)
        if not d.exists():
            raise FileNotFoundError(f"Testing folder not found: {d}. Run `python src/download_data.py` first.")
        for wav in sorted(d.rglob("*.wav")):
            if _is_junk(wav):
                continue
            txt = wav.with_suffix(".txt")
            if not txt.exists():
                continue
            labels = read_labels(txt)
            if not labels:
                continue
            rows.append({"path": str(wav), "labels": labels, "n_labels": len(labels)})
    if not rows:
        raise FileNotFoundError("No IRMAS testing .wav/.txt pairs found.")
    df = pd.DataFrame(rows)
    return df


def multi_hot(label_lists: list[list[str]]) -> np.ndarray:
    Y = np.zeros((len(label_lists), N_CLASSES), dtype=int)
    for i, labs in enumerate(label_lists):
        for c in labs:
            Y[i, INST_INDEX[c]] = 1
    return Y
