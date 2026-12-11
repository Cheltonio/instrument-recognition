"""Figures for the webpage (matplotlib only), styled to sit on the dark page.

Everything can be regenerated from results/results.json with `python src/make_figures.py`.
Colours: a fixed, colour-blind-checked order (blue, orange, aqua) stepped for dark backgrounds.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from data import INSTRUMENT_NAMES, INSTRUMENTS

BG = "#161a20"
BLUE, ORANGE, AQUA, GREY = "#338ced", "#e76624", "#00a888", "#7d8590"
INK, INK2, GRID = "#e6e9ee", "#9aa3b0", "#2a303a"
LABELS = [INSTRUMENT_NAMES[c] for c in INSTRUMENTS]
CMAP = LinearSegmentedColormap.from_list("dark_blue", [BG, BLUE])

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 150,
        "figure.facecolor": BG,
        "axes.facecolor": BG,
        "savefig.facecolor": BG,
        "font.size": 10,
        "text.color": INK,
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK2,
        "axes.titlecolor": INK,
        "axes.titleweight": "bold",
        "axes.titlesize": 11,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.7,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "legend.labelcolor": INK2,
    }
)


def _save(fig, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, facecolor=BG)
    plt.close(fig)


def class_balance(train_counts, path):
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    x = np.arange(len(LABELS))
    ax.bar(x, train_counts, width=0.8, color=BLUE)
    ax.set_xticks(x, LABELS, rotation=40, ha="right")
    ax.set_ylabel("training excerpts")
    ax.grid(axis="x", visible=False)
    for i, v in enumerate(train_counts):
        ax.text(i, v + max(train_counts) * 0.01, str(int(v)), ha="center", fontsize=8, color=INK2)
    ax.set_title("Training data: excerpts per instrument")
    _save(fig, path)


def model_comparison(rows, ci, path):
    """rows: (name, macro_f1, kind) with kind in {'baseline-trivial','baseline-rules','ai'}; ci: name -> (lo, hi)."""
    rows = sorted(rows, key=lambda r: r[1])
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    colors = {"baseline-trivial": GREY, "baseline-rules": ORANGE, "ai": BLUE}
    for i, (name, v, kind) in enumerate(rows):
        ax.barh(i, v, color=colors[kind], height=0.62)
        right = v
        if name in ci:
            lo, hi = ci[name]
            ax.plot([lo, hi], [i, i], color=INK, lw=1.2)
            right = max(v, hi)
        ax.text(right + 0.015, i, f"{v:.2f}", va="center", fontsize=9, color=INK)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set_xlim(0, 1.12)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("average score per instrument (macro-F1), single-instrument test clips")
    ax.set_title("Models vs. simple baselines on unseen test music")
    ax.grid(axis="y", visible=False)
    _save(fig, path)


def confusion(cm, title, path):
    cm = np.asarray(cm)
    cmn = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(6.6, 5.6))
    im = ax.imshow(cmn, cmap=CMAP, vmin=0, vmax=1)
    ax.set_xticks(range(len(LABELS)), LABELS, rotation=45, ha="right")
    ax.set_yticks(range(len(LABELS)), LABELS)
    ax.set_xlabel("predicted instrument")
    ax.set_ylabel("actual instrument")
    ax.grid(False)
    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            if cm[i, j] > 0:
                ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if cmn[i, j] > 0.45 else INK2)
    ax.set_title(title)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("share of the actual class", color=INK2)
    cb.ax.yaxis.set_tick_params(color=INK2)
    cb.outline.set_edgecolor(GRID)
    plt.setp(cb.ax.get_yticklabels(), color=INK2)
    _save(fig, path)


def per_class_f1(f1_ai, f1_rules, ai_name, path):
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    x = np.arange(len(LABELS))
    w = 0.38
    ax.bar(x - w / 2, f1_rules, w, color=ORANGE, label="hand-written rules")
    ax.bar(x + w / 2, f1_ai, w, color=BLUE, label=ai_name)
    ax.set_xticks(x, LABELS, rotation=40, ha="right")
    ax.set_ylabel("F1 score")
    ax.set_ylim(0, 1.18)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.legend(loc="upper left", ncol=2)
    ax.set_title("F1 by instrument (single-instrument test excerpts)")
    ax.grid(axis="x", visible=False)
    _save(fig, path)


def learning_curve(curve, path):
    """curve: {'val': {frac: (mean, std)}, 'test': {...}}; keys may be floats or strings."""
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    fr = sorted(curve["test"].keys(), key=float)
    for key, color, label in [("val", AQUA, "validation (held-out training songs)"), ("test", BLUE, "held-out test music")]:
        m = np.array([curve[key][f][0] for f in fr])
        s = np.array([curve[key][f][1] for f in fr])
        xs = [float(f) * 100 for f in fr]
        ax.plot(xs, m, marker="o", color=color, lw=2, label=label)
        ax.fill_between(xs, m - s, m + s, color=color, alpha=0.18, lw=0)
    ax.set_xlabel("share of training songs used (%)")
    ax.set_ylabel("avg. score per instrument (macro-F1)")
    ax.set_ylim(0, 1)
    ax.legend(loc="lower right")
    ax.set_title("Does more training data close the gap?")
    _save(fig, path)


def importances(pairs, path):
    """pairs: list of (feature name, importance), any order."""
    pairs = sorted(pairs, key=lambda t: t[1])
    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    ax.barh(range(len(pairs)), [p[1] for p in pairs], color=BLUE, height=0.65)
    ax.set_yticks(range(len(pairs)), [p[0] for p in pairs])
    ax.set_xlabel("random-forest importance")
    ax.set_title("Which audio features matter most?")
    ax.grid(axis="y", visible=False)
    _save(fig, path)


def make_all(results: dict, fig_dir) -> None:
    """Draw every figure from a results dict (the contents of results.json)."""
    fig_dir = Path(fig_dir)
    d, test, best = results["data"], results["test"], results["best_model"]
    class_balance([d["train_per_class"][c] for c in INSTRUMENTS], fig_dir / "class_balance.png")
    kinds = {"Majority class": "baseline-trivial", "Hand-written rules": "baseline-rules"}
    order = ["Majority class", "Hand-written rules", "Logistic regression", "Random forest", "Gradient boosting"]
    shown = {"Majority class": "Always guess most common"}
    rows = [(shown.get(n, n), test[n]["macro_f1"], kinds.get(n, "ai")) for n in order if n in test]
    ci = {shown.get(n, n): tuple(v["macro_f1"]) for n, v in results["bootstrap_ci_95"].items()}
    model_comparison(rows, ci, fig_dir / "model_comparison.png")
    confusion(test[best]["confusion"], f"{best}: confusion matrix on test music", fig_dir / "confusion_matrix.png")
    per_class_f1(
        [test[best]["per_class"][c]["f1"] for c in INSTRUMENTS],
        [test["Hand-written rules"]["per_class"][c]["f1"] for c in INSTRUMENTS],
        best, fig_dir / "per_class_f1.png",
    )
    learning_curve(results["learning_curve"], fig_dir / "learning_curve.png")
    if results.get("feature_importance_top"):
        importances([tuple(p) for p in results["feature_importance_top"]], fig_dir / "feature_importance.png")
