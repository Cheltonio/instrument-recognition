"""Make a tiny fake IRMAS-shaped dataset so the pipeline can be smoke-tested without the real data.

The "instruments" are synthetic tones with different harmonic recipes, so a working
pipeline should beat chance easily. This is ONLY for testing the code; it says nothing
about real instrument recognition.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.io import wavfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from data import INSTRUMENTS  # noqa: E402

SR = 44100
# per-instrument: (harmonic decay, vibrato depth, noise level, base-pitch range Hz)
RECIPES = {
    c: r
    for c, r in zip(
        INSTRUMENTS,
        [
            (1.0, 0.004, 0.01, (100, 200)),
            (2.5, 0.000, 0.01, (200, 400)),
            (3.0, 0.003, 0.03, (500, 900)),
            (1.6, 0.000, 0.02, (150, 300)),
            (0.6, 0.002, 0.10, (150, 300)),
            (0.8, 0.000, 0.00, (100, 250)),
            (1.3, 0.000, 0.01, (200, 500)),
            (1.1, 0.006, 0.05, (200, 350)),
            (0.7, 0.003, 0.02, (350, 600)),
            (0.9, 0.007, 0.02, (400, 800)),
            (1.2, 0.010, 0.06, (150, 400)),
        ],
    )
}


def tone(code: str, seconds: float, f0: float, rng) -> np.ndarray:
    decay, vib, noise, _ = RECIPES[code]
    t = np.arange(int(seconds * SR)) / SR
    f = f0 * (1 + vib * np.sin(2 * np.pi * 5.0 * t))
    phase = 2 * np.pi * np.cumsum(f) / SR
    x = sum((1.0 / (h**decay)) * np.sin(h * phase) for h in range(1, 12))
    x = x + noise * rng.standard_normal(len(t)) * np.abs(x).max()
    return x / (np.abs(x).max() + 1e-9)


def write_wav(path: Path, x: np.ndarray, stereo=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    y = (0.6 * x * 32767).astype(np.int16)
    if stereo:
        y = np.stack([y, y], axis=1)
    wavfile.write(str(path), SR, y)


def make(root: Path, n_recordings=6, clips_per_rec=2, n_test=40, seed=0):
    rng = np.random.default_rng(seed)
    train = root / "IRMAS-TrainingData"
    for code in INSTRUMENTS:
        lo, hi = RECIPES[code][3]
        for r in range(n_recordings):
            f0 = rng.uniform(lo, hi)
            for s in range(clips_per_rec):
                name = f"[{code}][nod][cla]{r:04d}__{s + 1}.wav"
                write_wav(train / code / name, tone(code, 3.0, f0 * rng.uniform(0.9, 1.1), rng))
    test = root / "IRMAS-TestingData-Part1" / "Part1"
    for i in range(n_test):
        k = 1 if rng.random() < 0.7 else 2
        codes = list(rng.choice(INSTRUMENTS, size=k, replace=False))
        secs = float(rng.choice([3.0, 6.0, 9.0]))
        x = sum(tone(c, secs, rng.uniform(*RECIPES[c][3]), rng) * (1.0 if j == 0 else 0.6) for j, c in enumerate(codes))
        x = x / np.abs(x).max()
        write_wav(test / f"clip{i:03d}.wav", x)
        (test / f"clip{i:03d}.txt").write_text("".join(f"{c}\t\n" for c in codes))
    # one deliberately broken file and one empty annotation, to exercise error handling
    (train / "cel" / "[cel][nod][cla]9999__1.wav").write_bytes(b"not a wav file")
    return train, [root / "IRMAS-TestingData-Part1"]


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "synthetic_irmas")
    tr, te = make(out)
    print("wrote", tr, [str(t) for t in te])
