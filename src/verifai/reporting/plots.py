from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np


def bar_with_ci(labels, values, lo=None, hi=None, title="", ylabel="", highlight=None, figsize=(9, 4)):
    fig, ax = plt.subplots(figsize=figsize)
    x = np.arange(len(labels))
    colors = ["#1F77B4" if (highlight is None or l == highlight) else "#8C8C8C" for l in labels]
    ax.bar(x, values, color=colors)
    if lo is not None and hi is not None:
        v, lo, hi = np.asarray(values), np.asarray(lo), np.asarray(hi)
        ax.errorbar(x, v, yerr=[v - lo, hi - v], fmt="none", ecolor="black", capsize=3)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def grouped_bars(categories, series: dict, title="", ylabel="", figsize=(9, 4)):
    fig, ax = plt.subplots(figsize=figsize)
    x, w = np.arange(len(categories)), 0.8 / max(1, len(series))
    for i, (name, vals) in enumerate(series.items()):
        ax.bar(x + i * w - 0.4 + w / 2, vals, w, label=name)
    ax.set_xticks(x)
    ax.set_xticklabels(categories, rotation=30, ha="right", fontsize=8)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig