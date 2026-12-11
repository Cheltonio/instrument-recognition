"""Audio feature extraction using only numpy + scipy (no librosa needed).

Each 3-second window of audio is turned into one fixed-length feature vector:
MFCCs (timbre), spectral shape (centroid, bandwidth, rolloff, flatness,
contrast), how fast the spectrum changes (flux), zero-crossing rate, loudness
variation, and how much energy sits in the bass range. We summarise each
frame-level curve with its mean and standard deviation across the window.
"""
from __future__ import annotations

import hashlib
import traceback
from concurrent.futures import ProcessPoolExecutor
from math import gcd
from pathlib import Path

import numpy as np
from scipy.fft import dct
from scipy.io import wavfile
from scipy.signal import resample_poly

TARGET_SR = 22050
WIN_SECONDS = 3.0
WIN = int(TARGET_SR * WIN_SECONDS)
N_FFT = 2048
HOP = 512
N_MELS = 64
N_MFCC = 20
EPS = 1e-10

_HANN = np.hanning(N_FFT).astype(np.float32)
_FREQS = np.fft.rfftfreq(N_FFT, 1.0 / TARGET_SR)


# ---------------------------------------------------------------- audio loading
def load_audio(path: str | Path, target_sr: int = TARGET_SR) -> np.ndarray:
    """Read a WAV file as mono float32 at `target_sr`. Raises ValueError on bad files."""
    sr, x = wavfile.read(str(path))
    if x.size == 0:
        raise ValueError("empty audio file")
    if x.dtype == np.int16:
        x = x.astype(np.float32) / 32768.0
    elif x.dtype == np.int32:
        x = x.astype(np.float32) / 2147483648.0
    elif x.dtype == np.uint8:
        x = (x.astype(np.float32) - 128.0) / 128.0
    else:
        x = x.astype(np.float32)
    if x.ndim == 2:  # stereo -> mono
        x = x.mean(axis=1)
    if not np.all(np.isfinite(x)):
        raise ValueError("audio contains NaN/inf")
    if int(sr) != target_sr:
        g = gcd(int(sr), target_sr)
        x = resample_poly(x, target_sr // g, int(sr) // g).astype(np.float32)
    return x


def split_windows(x: np.ndarray, max_windows: int | None = None) -> list[np.ndarray]:
    """Cut audio into consecutive 3 s windows (zero-pad if shorter than one window)."""
    if len(x) < WIN:
        return [np.pad(x, (0, WIN - len(x)))]
    n = len(x) // WIN
    if max_windows is not None:
        n = min(n, max_windows)
    return [x[i * WIN : (i + 1) * WIN] for i in range(n)]


# ---------------------------------------------------------------- spectral helpers
def _hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f) / 700.0)


def _mel_to_hz(m):
    return 700.0 * (10.0 ** (np.asarray(m) / 2595.0) - 1.0)


def _mel_filterbank(n_mels: int = N_MELS, fmin: float = 20.0) -> np.ndarray:
    mels = np.linspace(_hz_to_mel(fmin), _hz_to_mel(TARGET_SR / 2), n_mels + 2)
    hz = _mel_to_hz(mels)
    fb = np.zeros((n_mels, len(_FREQS)), dtype=np.float32)
    for i in range(n_mels):
        lo, ce, hi = hz[i], hz[i + 1], hz[i + 2]
        up = (_FREQS - lo) / (ce - lo)
        down = (hi - _FREQS) / (hi - ce)
        fb[i] = np.maximum(0.0, np.minimum(up, down))
    return fb


_MEL_FB = _mel_filterbank()
_CONTRAST_EDGES_HZ = [0, 200, 400, 800, 1600, 3200, TARGET_SR / 2]
_CONTRAST_BINS = [int(np.searchsorted(_FREQS, e)) for e in _CONTRAST_EDGES_HZ]
_CONTRAST_BINS[-1] = len(_FREQS)


def _frames(x: np.ndarray) -> np.ndarray:
    xp = np.pad(x, (N_FFT // 2, N_FFT // 2), mode="reflect")
    n = 1 + (len(xp) - N_FFT) // HOP
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n)[:, None]
    return xp[idx]


def _mean_std(name: str, v: np.ndarray, out: dict, std_only: bool = False):
    if not std_only:
        out[f"{name}_mean"] = float(np.mean(v))
    out[f"{name}_std"] = float(np.std(v))


def window_features(x: np.ndarray) -> dict:
    """Feature dictionary for one 3-second window (ordered, so names are stable)."""
    peak = np.max(np.abs(x))
    if peak > 0:
        x = x / peak  # level-normalise so loudness of the recording doesn't matter
    fr = _frames(x)  # (T, N_FFT) raw frames
    S = np.abs(np.fft.rfft(fr * _HANN, axis=1)).astype(np.float64)  # (T, F)
    P = S**2
    mag_sum = S.sum(axis=1) + EPS

    centroid = (S * _FREQS).sum(axis=1) / mag_sum
    bandwidth = np.sqrt((((_FREQS[None, :] - centroid[:, None]) ** 2) * S).sum(axis=1) / mag_sum)
    cum = np.cumsum(S, axis=1)
    rolloff = _FREQS[(cum >= 0.85 * cum[:, -1:]).argmax(axis=1)]
    flatness = np.exp(np.mean(np.log(S + EPS), axis=1)) / (S.mean(axis=1) + EPS)
    Sn = S / mag_sum[:, None]
    flux = np.r_[0.0, np.sqrt((np.diff(Sn, axis=0) ** 2).sum(axis=1))]
    rms = np.sqrt(np.mean(fr**2, axis=1))
    zcr = 0.5 * np.mean(np.abs(np.diff(np.sign(fr), axis=1)), axis=1)
    low_ratio = P[:, _FREQS < 250].sum(axis=1) / (P.sum(axis=1) + EPS)

    mel = _MEL_FB @ P.T  # (n_mels, T)
    logmel = 10.0 * np.log10(mel + EPS)
    logmel = np.maximum(logmel - logmel.max(), -80.0)
    mfcc = dct(logmel, type=2, axis=0, norm="ortho")[:N_MFCC]  # (n_mfcc, T)
    d_mfcc = np.gradient(mfcc, axis=1)

    contrast = []
    for a, b in zip(_CONTRAST_BINS[:-1], _CONTRAST_BINS[1:]):
        band = np.sort(S[:, a:b], axis=1)
        q = max(1, int(0.2 * band.shape[1]))
        contrast.append(np.log(band[:, -q:].mean(axis=1) + EPS) - np.log(band[:, :q].mean(axis=1) + EPS))

    out: dict = {}
    for i in range(N_MFCC):
        _mean_std(f"mfcc{i}", mfcc[i], out)
    for i in range(N_MFCC):
        _mean_std(f"dmfcc{i}", d_mfcc[i], out, std_only=True)
    for i, c in enumerate(contrast):
        _mean_std(f"contrast{i}", c, out)
    for name, v in [
        ("centroid", centroid),
        ("bandwidth", bandwidth),
        ("rolloff", rolloff),
        ("flatness", flatness),
        ("flux", flux),
        ("rms", rms),
        ("zcr", zcr),
        ("low_ratio", low_ratio),
    ]:
        _mean_std(name, v, out)
    vec = np.array(list(out.values()), dtype=np.float64)
    if not np.all(np.isfinite(vec)):  # last-resort guard so one weird clip can't poison training
        out = {k: (v if np.isfinite(v) else 0.0) for k, v in out.items()}
    return out


FEATURE_NAMES: list[str] = list(window_features(np.zeros(WIN, dtype=np.float32)).keys())


def file_features(path: str | Path, max_windows: int | None = None) -> np.ndarray:
    """(n_windows, n_features) array for one audio file."""
    wins = split_windows(load_audio(path), max_windows)
    return np.stack([np.fromiter(window_features(w).values(), dtype=np.float64) for w in wins])


def _safe_file_features(args):
    path, max_windows = args
    try:
        return path, file_features(path, max_windows), None
    except Exception as e:  # corrupt/unsupported file: report it, keep going
        return path, None, f"{type(e).__name__}: {e}"


# ---------------------------------------------------------------- dataset-level extraction
def extract_dataset(paths: list[str], max_windows: int | None, n_jobs: int, cache_file: str | Path | None, log=print):
    """Extract features for many files (with on-disk caching).

    Returns (X, file_idx, ok_paths, failed) where row r of X belongs to
    ok_paths[file_idx[r]] and `failed` is a list of (path, error message).
    """
    key = hashlib.md5(("|".join(paths) + f"|{max_windows}|{len(FEATURE_NAMES)}").encode()).hexdigest()
    if cache_file and Path(cache_file).exists():
        z = np.load(cache_file, allow_pickle=True)
        if str(z["key"]) == key:
            log(f"  loaded cached features from {cache_file}")
            return z["X"], z["file_idx"], list(z["ok_paths"]), [tuple(f) for f in z["failed"]]

    work = [(p, max_windows) for p in paths]
    if n_jobs > 1:
        with ProcessPoolExecutor(max_workers=n_jobs) as ex:
            results = list(ex.map(_safe_file_features, work, chunksize=16))
    else:
        results = [_safe_file_features(w) for w in work]

    Xs, idx, ok_paths, failed = [], [], [], []
    for p, arr, err in results:
        if arr is None:
            failed.append((p, err))
            continue
        idx.extend([len(ok_paths)] * len(arr))
        Xs.append(arr)
        ok_paths.append(p)
    if not Xs:
        raise RuntimeError("Feature extraction failed for every file. First error: " + (failed[0][1] if failed else "?"))
    X = np.vstack(Xs)
    file_idx = np.array(idx)
    if failed:
        log(f"  WARNING: skipped {len(failed)} unreadable file(s); first: {failed[0]}")
    if cache_file:
        Path(cache_file).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cache_file, key=key, X=X, file_idx=file_idx, ok_paths=np.array(ok_paths, dtype=object),
            failed=np.array(failed, dtype=object).reshape(-1, 2),
        )
    return X, file_idx, ok_paths, failed
