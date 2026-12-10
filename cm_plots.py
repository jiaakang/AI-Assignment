"""
cm_plots.py
Confusion-matrix charts built from confusion_counts.csv
(columns: preprocess, model, features, subset, TN, FP, FN, TP, neg_recall, neg_precision, pos_recall).
Used by the notebook AND by app.py.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cv_plots import NAMES, ORDER

SUBSETS = {"negated": "negated test reviews only", "all": "all test reviews"}


def get_cm(df, prep, model, features, subset):
    r = df[(df["preprocess"] == prep) & (df["model"] == model)
           & (df["features"] == features) & (df["subset"] == subset)].iloc[0]
    return np.array([[r["TN"], r["FP"]], [r["FN"], r["TP"]]])   # rows = true, cols = predicted


def _draw(ax, cm, title):
    rowsum = cm.sum(axis=1, keepdims=True)
    pct = np.divide(cm, rowsum, out=np.zeros(cm.shape, dtype=float), where=rowsum > 0)
    ax.imshow(pct, vmin=0, vmax=1, cmap="Blues")
    for r in range(2):
        for c in range(2):
            ax.text(c, r, f"{int(cm[r, c]):,}\n({pct[r, c]:.0%})", ha="center", va="center",
                    color="white" if pct[r, c] > 0.5 else "black", fontsize=9)
    ax.set_xticks([0, 1], ["Neg", "Pos"])
    ax.set_yticks([0, 1], ["Neg", "Pos"])
    ax.set_xlabel("Predicted", fontsize=8)
    ax.set_ylabel("True", fontsize=8)
    ax.set_title(title, fontsize=9)


def plot_cm_row(df, model, features, subset="negated"):
    """The three negation methods side by side for one classifier + feature set."""
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
    for ax, prep in zip(axes, ORDER):
        _draw(ax, get_cm(df, prep, model, features, subset), NAMES[prep])
    fig.suptitle(f"{model} + {features}: {SUBSETS[subset]}", fontsize=11)
    fig.tight_layout()
    return fig


def plot_cm_grid(df, prep, subset="negated"):
    """All classifier x feature combinations for one negation method."""
    models = list(dict.fromkeys(df["model"]))
    feats = list(dict.fromkeys(df["features"]))
    fig, axes = plt.subplots(len(models), len(feats), figsize=(11, 10))
    for i, m in enumerate(models):
        for j, f in enumerate(feats):
            _draw(axes[i, j], get_cm(df, prep, m, f, subset), f"{m} + {f}")
    fig.suptitle(f"{NAMES[prep]}: {SUBSETS[subset]}", fontsize=12)
    fig.tight_layout()
    return fig


def recall_table(df, subset="negated"):
    """Share of truly negative reviews that were caught (negative-class recall)."""
    return (df[df["subset"] == subset]
            .pivot_table(index=["model", "features"], columns="preprocess", values="neg_recall")
            [ORDER].rename(columns=NAMES).round(3))