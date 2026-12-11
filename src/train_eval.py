#!/usr/bin/env python
"""Train and evaluate instrument-recognition models on IRMAS.

Pipeline
  1. Index the IRMAS training and testing folders.
  2. Turn every 3-second window of audio into a feature vector (cached on disk).
  3. Split TRAINING songs into train/validation *by recording*, so excerpts from one
     song never appear on both sides.
  4. Fit non-AI baselines (majority class, hand-written rules) and three ML models.
     Pick the best ML model using the validation set only.
  5. Refit on all training data and evaluate ONCE on the official IRMAS test set
     (different recordings, never used for any decision).
  6. Extras: bootstrap confidence intervals, learning curve, error analysis, figures.

Run:  python src/train_eval.py --train-dir data/IRMAS-TrainingData --test-dirs data/IRMAS-TestingData-Part1 ...
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import data
import features
import plots
from rules import RuleBasedClassifier

N = data.N_CLASSES
CLASSES = np.arange(N)


# ------------------------------------------------------------------ helpers
def proba_full(model, X) -> np.ndarray:
    """predict_proba aligned to all 11 classes (even if one is missing from training)."""
    p = model.predict_proba(X)
    full = np.zeros((len(X), N))
    full[:, model.classes_] = p
    return full


def onehot(pred) -> np.ndarray:
    out = np.zeros((len(pred), N))
    out[np.arange(len(pred)), pred] = 1.0
    return out


def aggregate_windows(P_win: np.ndarray, file_idx: np.ndarray, n_files: int) -> np.ndarray:
    """Average window-level class scores into one score vector per audio file."""
    out = np.zeros((n_files, N))
    np.add.at(out, file_idx, P_win)
    counts = np.bincount(file_idx, minlength=n_files).reshape(-1, 1)
    return out / np.maximum(counts, 1)


def make_models(seed: int, n_jobs: int, fast: bool) -> dict:
    return {
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000)),
        "Random forest": RandomForestClassifier(
            n_estimators=60 if fast else 500, class_weight="balanced_subsample", n_jobs=n_jobs, random_state=seed
        ),
        "Gradient boosting": HistGradientBoostingClassifier(
            max_iter=30 if fast else 250, learning_rate=0.08, class_weight="balanced", random_state=seed
        ),
    }


def macro_f1(y, pred) -> float:
    """Macro-F1 over the classes that actually occur in `y` (a class with no examples can't be scored)."""
    return float(f1_score(y, pred, labels=np.unique(y), average="macro", zero_division=0))


def single_label_metrics(y_true, P) -> dict:
    pred = P.argmax(axis=1)
    p, r, f, s = precision_recall_fscore_support(y_true, pred, labels=CLASSES, zero_division=0)
    return {
        "accuracy": float((pred == y_true).mean()),
        "macro_f1": macro_f1(y_true, pred),
        "per_class": {
            data.INSTRUMENTS[i]: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
            for i in range(N)
        },
        "confusion": confusion_matrix(y_true, pred, labels=CLASSES).tolist(),
    }


def multilabel_metrics(Y, P) -> dict:
    """Threshold-free scores for test excerpts that may contain several instruments."""
    top1 = P.argmax(axis=1)
    hit = float(Y[np.arange(len(Y)), top1].mean())  # predicted top instrument is one of the annotated ones
    aps = [average_precision_score(Y[:, k], P[:, k]) for k in range(N) if Y[:, k].sum() > 0]
    return {"top1_hit_rate": hit, "mean_average_precision": float(np.mean(aps))}


def bootstrap_ci(y_true, pred, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    accs, f1s = [], []
    for _ in range(n_boot):
        ix = rng.integers(0, n, n)
        accs.append((pred[ix] == y_true[ix]).mean())
        f1s.append(macro_f1(y_true[ix], pred[ix]))
    q = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]  # noqa: E731
    return {"accuracy": q(accs), "macro_f1": q(f1s)}


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-dir", required=True)
    ap.add_argument("--test-dirs", nargs="+", required=True)
    ap.add_argument("--cache-dir", default="cache")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--figures-dir", default="docs/figures")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--fast", action="store_true", help="tiny models, for smoke tests only")
    ap.add_argument("--lc-repeats", type=int, default=3, help="repeats per learning-curve point")
    args = ap.parse_args()

    t0 = time.time()
    res_dir, fig_dir = Path(args.results_dir), Path(args.figures_dir)
    res_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    log = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)  # noqa: E731

    # 1. index ---------------------------------------------------------------
    log("Indexing IRMAS ...")
    tr = data.index_training(args.train_dir)
    te = data.index_testing(args.test_dirs)
    log(f"  training excerpts: {len(tr)} | testing excerpts: {len(te)}")

    # 2. features ------------------------------------------------------------
    log("Extracting training features (first 3 s of every excerpt) ...")
    Xtr, tr_fi, tr_ok, tr_failed = features.extract_dataset(
        list(tr.path), 1, args.n_jobs, Path(args.cache_dir) / "train_features.npz", log
    )
    tr = tr.set_index("path").loc[tr_ok].reset_index()
    y = tr["y"].to_numpy()
    groups = tr["group"].to_numpy()

    log("Extracting test features (all full 3 s windows of every excerpt) ...")
    Xte_w, te_fi, te_ok, te_failed = features.extract_dataset(
        list(te.path), None, args.n_jobs, Path(args.cache_dir) / "test_features.npz", log
    )
    te = te.set_index("path").loc[te_ok].reset_index()
    Yte = data.multi_hot(te["labels"].tolist())
    single_mask = Yte.sum(axis=1) == 1
    y_te_single = Yte[single_mask].argmax(axis=1)
    log(f"  test excerpts usable: {len(te)} (single-instrument: {int(single_mask.sum())}, multi-instrument: {int((~single_mask).sum())})")

    # 3. group-aware train/validation split ----------------------------------
    n_groups = len(np.unique(groups))
    log(f"Splitting training songs: {len(tr)} excerpts from {n_groups} recordings (group ids guessed from filenames)")
    if n_groups > 0.9 * len(tr):
        log("  WARNING: nearly every excerpt is its own group; the filename pattern may not have parsed. "
            "Validation scores may then be optimistic (test scores are unaffected).")
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=args.seed)
    tr_idx, va_idx = next(sgkf.split(Xtr, y, groups))
    assert not set(groups[tr_idx]) & set(groups[va_idx]), "recording leaked across train/validation"
    log(f"  train split {len(tr_idx)} | validation split {len(va_idx)}")

    results: dict = {
        "data": {
            "n_train_excerpts": int(len(tr)),
            "n_train_recordings_est": int(n_groups),
            "n_test_excerpts": int(len(te)),
            "n_test_single": int(single_mask.sum()),
            "n_test_multi": int((~single_mask).sum()),
            "n_test_windows": int(len(Xte_w)),
            "train_per_class": {c: int((y == i).sum()) for i, c in enumerate(data.INSTRUMENTS)},
            "test_single_per_class": {c: int((y_te_single == i).sum()) for i, c in enumerate(data.INSTRUMENTS)},
            "unreadable_train_files": [list(f) for f in tr_failed],
            "unreadable_test_files": [list(f) for f in te_failed],
            "n_features": int(Xtr.shape[1]),
        },
        "validation": {},
        "test": {},
    }

    # helper: scores of any "scorer" on test --------------------------------
    def test_scores(win_scorer):
        P_file = aggregate_windows(win_scorer(Xte_w), te_fi, len(te))
        out = single_label_metrics(y_te_single, P_file[single_mask])
        out.update(multilabel_metrics(Yte, P_file))
        return out, P_file

    # 4a. non-AI baselines ----------------------------------------------------
    log("Fitting non-AI baselines ...")
    majority = int(np.bincount(y[tr_idx], minlength=N).argmax())
    rules = RuleBasedClassifier().fit(Xtr[tr_idx])
    results["validation"]["Majority class"] = macro_f1(y[va_idx], np.full(len(va_idx), majority))
    results["validation"]["Hand-written rules"] = macro_f1(y[va_idx], rules.predict(Xtr[va_idx]))
    results["test"]["Majority class"], _ = test_scores(lambda X: onehot(np.full(len(X), majority)))
    results["test"]["Hand-written rules"], P_rules = test_scores(lambda X: onehot(rules.predict(X)))

    # 4b. ML models: choose on validation ------------------------------------
    log("Training ML models on the training split ...")
    models = make_models(args.seed, args.n_jobs, args.fast)
    fit_times = {}
    for name, m in models.items():
        s = time.time()
        m.fit(Xtr[tr_idx], y[tr_idx])
        fit_times[name] = time.time() - s
        results["validation"][name] = macro_f1(y[va_idx], proba_full(m, Xtr[va_idx]).argmax(axis=1))
        log(f"  {name}: validation macro-F1 = {results['validation'][name]:.3f}  (fit {fit_times[name]:.1f}s)")
    results["fit_seconds"] = fit_times
    best_name = max(models, key=lambda n: results["validation"][n])
    results["best_model"] = best_name
    log(f"Best on validation: {best_name}")

    # 5. refit on ALL training data, evaluate on the official test set ---------
    log("Refitting on all training data and evaluating on the held-out test set ...")
    final = make_models(args.seed, args.n_jobs, args.fast)
    P_by_model = {}
    for name, m in final.items():
        m.fit(Xtr, y)
        results["test"][name], P_by_model[name] = test_scores(lambda X, m=m: proba_full(m, X))
        log(f"  {name}: test accuracy {results['test'][name]['accuracy']:.3f}, macro-F1 {results['test'][name]['macro_f1']:.3f}")

    # 6a. uncertainty ----------------------------------------------------------
    log("Bootstrapping confidence intervals ...")
    ci = {}
    preds_single = {
        "Majority class": np.full(int(single_mask.sum()), majority),
        "Hand-written rules": P_rules[single_mask].argmax(axis=1),
        **{n: P[single_mask].argmax(axis=1) for n, P in P_by_model.items()},
    }
    for name, pred in preds_single.items():
        ci[name] = bootstrap_ci(y_te_single, pred, seed=args.seed)
    results["bootstrap_ci_95"] = ci

    # 6b. learning curve (does more data help? lecture theme) ------------------
    log("Learning curve ...")
    rng = np.random.default_rng(args.seed)
    tr_groups = np.unique(groups[tr_idx])
    curve = {"val": {}, "test": {}}
    for frac in [0.1, 0.25, 0.5, 1.0]:
        vs, ts = [], []
        for rep in range(1 if frac == 1.0 else args.lc_repeats):
            keep = set(rng.choice(tr_groups, size=max(2, int(frac * len(tr_groups))), replace=False))
            ix = np.array([i for i in tr_idx if groups[i] in keep])
            rf = RandomForestClassifier(
                n_estimators=40 if args.fast else 200, class_weight="balanced_subsample",
                n_jobs=args.n_jobs, random_state=args.seed + rep,
            ).fit(Xtr[ix], y[ix])
            vs.append(macro_f1(y[va_idx], proba_full(rf, Xtr[va_idx]).argmax(axis=1)))
            Pw = aggregate_windows(proba_full(rf, Xte_w), te_fi, len(te))
            ts.append(macro_f1(y_te_single, Pw[single_mask].argmax(axis=1)))
        curve["val"][frac] = (float(np.mean(vs)), float(np.std(vs)))
        curve["test"][frac] = (float(np.mean(ts)), float(np.std(ts)))
    results["learning_curve"] = {k: {str(f): v for f, v in d.items()} for k, d in curve.items()}

    # 6c. error analysis ---------------------------------------------------------
    best_cm = np.array(results["test"][best_name]["confusion"])
    conf = [
        (data.INSTRUMENT_NAMES[data.INSTRUMENTS[i]], data.INSTRUMENT_NAMES[data.INSTRUMENTS[j]], int(best_cm[i, j]))
        for i in range(N) for j in range(N) if i != j and best_cm[i, j] > 0
    ]
    conf.sort(key=lambda t: -t[2])
    results["top_confusions"] = [{"actual": a, "predicted": p, "count": c} for a, p, c in conf[:8]]

    pred_rows = []
    P_best = P_by_model[best_name]
    for i, row in te.iterrows():
        top = np.argsort(P_best[i])[::-1][:3]
        pred_rows.append(
            {
                "path": row["path"],
                "true_labels": " ".join(row["labels"]),
                "top1": data.INSTRUMENTS[top[0]],
                "top1_prob": round(float(P_best[i][top[0]]), 3),
                "top2": data.INSTRUMENTS[top[1]],
                "top3": data.INSTRUMENTS[top[2]],
                "top1_correct": bool(Yte[i, top[0]]),
            }
        )
    pd.DataFrame(pred_rows).to_csv(res_dir / "test_predictions.csv", index=False)

    # 7. save results, then draw every figure from them ------------------------------
    log("Writing results and figures ...")
    rf_final = final["Random forest"]
    top = np.argsort(rf_final.feature_importances_)[::-1][:15]
    results["feature_importance_top"] = [[features.FEATURE_NAMES[i], float(rf_final.feature_importances_[i])] for i in top]
    results["top_features"] = [features.FEATURE_NAMES[i] for i in top[:8]]
    results["settings"] = {"seed": args.seed, "fast_mode": args.fast, "sample_rate": features.TARGET_SR,
                           "window_seconds": features.WIN_SECONDS, "n_jobs": args.n_jobs}
    with open(res_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2)
    plots.make_all(results, fig_dir)
    log(f"Done. Wrote {res_dir / 'results.json'}")


if __name__ == "__main__":
    main()
