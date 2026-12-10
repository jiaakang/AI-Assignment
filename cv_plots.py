"""
cv_plots.py
Charts for the cross-validation results (results_cv.csv). Used by the notebook AND by app.py.

    from cv_plots import cv_ttests, plot_cv_means, plot_cv_gains
    cv = pd.read_csv("results_cv.csv")
    plot_cv_means(cv); tt = cv_ttests(cv); plot_cv_gains(tt)
"""
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import ttest_rel

ORDER = ["baseline", "nwn_prefix", "contextual_opposite"]
NAMES = {
    "baseline": "No negation handling",
    "nwn_prefix": "Next-word negation (paper)",
    "contextual_opposite": "Contextual opposite (ours)",
}


def stars(p):
    if pd.isna(p):
        return "n.s."
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."


def cv_ttests(cv, metric="f1_negated"):
    """Paired t-test across folds: contextual opposite vs baseline and vs next-word negation."""
    wide = cv.pivot_table(index=["model", "features", "fold"], columns="preprocess", values=metric)
    rows = []
    for (m, f), g in wide.groupby(level=["model", "features"]):
        for other in ["baseline", "nwn_prefix"]:
            diff = g["contextual_opposite"] - g[other]
            p = ttest_rel(g["contextual_opposite"], g[other]).pvalue
            rows.append({"model": m, "features": f, "vs": other,
                         "mean_gain": diff.mean(), "p_value": p, "significance": stars(p)})
    return pd.DataFrame(rows)


def plot_cv_means(cv, metric="f1_negated"):
    """Grouped bars: mean macro-F1 over the folds, error bars = standard deviation."""
    g = cv.groupby(["model", "features", "preprocess"])[metric].agg(["mean", "std"])
    mean = g["mean"].unstack("preprocess")[ORDER].rename(columns=NAMES)
    std = g["std"].unstack("preprocess")[ORDER].rename(columns=NAMES)
    fig, ax = plt.subplots(figsize=(11, 5))
    mean.plot(kind="bar", yerr=std, capsize=2, width=0.8, ax=ax)
    ax.set_xticklabels([f"{m}\n{f}" for m, f in mean.index], rotation=0, fontsize=8)
    ax.set_xlabel("")
    ax.set_ylabel("macro-F1 (mean ± std over folds)")
    ax.set_ylim(0.4, 1.05)                       # truncated axis: say so in the caption
    ax.set_title(f"{cv['fold'].nunique()}-fold cross-validation: macro-F1 on negated reviews")
    ax.legend(title="Negation method", loc="upper center", ncol=3)
    fig.tight_layout()
    return fig


def plot_cv_gains(tt):
    """Gain of contextual opposite over each other method, with significance marks."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, other in zip(axes, ["baseline", "nwn_prefix"]):
        d = tt[tt["vs"] == other].copy()
        d["label"] = d["model"] + " + " + d["features"]
        d = d.sort_values("mean_gain")
        ax.barh(d["label"], d["mean_gain"],
                color=["tab:green" if g > 0 else "tab:red" for g in d["mean_gain"]])
        ax.axvline(0, color="black", linewidth=0.8)
        ax.margins(x=0.25)
        span = d["mean_gain"].abs().max()
        for y, (g, s) in enumerate(zip(d["mean_gain"], d["significance"])):
            ax.text(g + (0.02 * span if g >= 0 else -0.02 * span), y, s, va="center",
                    ha="left" if g >= 0 else "right", fontsize=9)
        ax.set_title(f"Contextual opposite minus\n{NAMES[other]}", fontsize=10)
        ax.set_xlabel("mean macro-F1 gain (negated reviews)")
    fig.text(0.5, -0.02, "* p<0.05   ** p<0.01   *** p<0.001   n.s. = not significant "
             "(paired t-test across folds)", ha="center", fontsize=9)
    fig.tight_layout()
    return fig