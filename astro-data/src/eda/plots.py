"""Matplotlib figures for the EDA report (light mode, reference palette, fixed source order).

Colour rules: sources use categorical slots 1-4 in fixed order (never re-ordered by rank); magnitude uses the
single-hue blue ramp; ordinal levels use blue steps 250/450/650. Overlapping distributions are faceted into
small multiples. Every figure has a markdown table next to it in the report (the table view).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SOURCES = ["wikipedia", "nasa", "arxiv", "orbit"]
SRC_COLOR = {"wikipedia": "#257de0", "nasa": "#f47230", "arxiv": "#00b894", "orbit": "#f2a600"}
SERIES2 = ["#257de0", "#f47230"]
ORDINAL3 = ["#84b9f3", "#257de0", "#0f4a96"]
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlecolor": TEXT, "legend.frameon": False, "figure.dpi": 110, "savefig.bbox": "tight",
    "savefig.facecolor": "white"})


def _save(fig, out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def funnel(fun: pd.DataFrame, out: Path) -> Path:
    """fun: index = steps, columns = sources, values = docs remaining. Plots % of input retained."""
    pct = fun.div(fun.iloc[0]) * 100
    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(len(pct.index))
    w = 0.2
    for i, s in enumerate([s for s in SOURCES if s in pct.columns]):
        ax.bar(x + (i - 1.5) * w, pct[s], width=w - 0.02, color=SRC_COLOR[s], label=s)
    ax.set_xticks(x, [i.split("_", 1)[1].replace("_", " ") for i in pct.index], rotation=15)
    ax.set_ylabel("% of input docs remaining")
    ax.set_ylim(min(80, pct.min().min() - 5), 101)
    ax.set_title("Cleaning funnel: share of each source surviving each step")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    return _save(fig, out)


def token_hist(df: pd.DataFrame, out: Path) -> Path:
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.2), sharey=False)
    for ax, s in zip(axes, SOURCES):
        v = df.loc[df.source == s, "n_tokens"].to_numpy()
        if len(v) == 0:
            ax.set_title(f"{s} (no docs)")
            continue
        bins = np.logspace(np.log10(max(v.min(), 10)), np.log10(v.max() + 1), 40)
        ax.hist(v, bins=bins, color=SRC_COLOR[s], edgecolor="white", linewidth=0.5)
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ps = {q: np.percentile(v, q) for q in (50, 90, 99)}
        for q, ls in ((50, "-"), (90, "--"), (99, ":")):
            ax.axvline(ps[q], color=TEXT, lw=1, ls=ls, label=f"p{q}")
        ax.set_title(f"{s}  (n={len(v):,})\np50 {ps[50]:,.0f} · p90 {ps[90]:,.0f} · p99 {ps[99]:,.0f}",
                     fontsize=9.5)
        ax.set_xlabel("tokens per doc (log scale)")
    axes[0].set_ylabel("docs")
    axes[-1].legend(loc="upper right", fontsize=8, handlelength=2.2)
    fig.suptitle("Token length distribution per source (Qwen3.5-2B tokenizer)", fontweight="bold", color=TEXT,
                 y=1.08)
    return _save(fig, out)


def heatmap(mat: pd.DataFrame, out: Path, title: str, fmt: str = "{:.0f}%") -> Path:
    fig, ax = plt.subplots(figsize=(1.0 + 0.85 * mat.shape[1], 0.6 + 0.5 * mat.shape[0]))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blue", SEQ)
    vmax = max(float(np.nanmax(mat.to_numpy())), 1e-9)
    ax.imshow(mat.to_numpy(), cmap=cmap, vmin=0, vmax=vmax, aspect="auto")
    ax.set_xticks(range(mat.shape[1]), [c.replace("_", " ") for c in mat.columns], rotation=35, ha="right")
    ax.set_yticks(range(mat.shape[0]), mat.index)
    ax.grid(False)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat.iat[i, j]
            ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=8,
                    color="white" if v > 0.55 * vmax else TEXT)
    ax.set_title(title)
    return _save(fig, out)


def stacked_levels(tab: pd.DataFrame, out: Path) -> Path:
    """tab: index = sources, columns = beginner/intermediate/research (percent)."""
    fig, ax = plt.subplots(figsize=(9, 2.8))
    left = np.zeros(len(tab))
    for col, color in zip(["beginner", "intermediate", "research"], ORDINAL3):
        vals = tab[col].to_numpy()
        ax.barh(tab.index, vals, left=left, color=color, edgecolor="white", linewidth=2, label=col)
        for y, (l, v) in enumerate(zip(left, vals)):
            if v >= 7:
                ax.text(l + v / 2, y, f"{v:.0f}%", ha="center", va="center", fontsize=8,
                        color="white" if color != ORDINAL3[0] else TEXT)
        left += vals
    ax.set_xlim(0, 100)
    ax.invert_yaxis()
    ax.set_xlabel("% of docs (Flesch-Kincaid grade: beginner <= 9, intermediate <= 13, research > 13)")
    ax.set_title("Reading level by source")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.32))
    return _save(fig, out)


def grouped_bars(tab: pd.DataFrame, out: Path, title: str, ylabel: str, fmt="{:.1f}") -> Path:
    """tab: index = categories (x), columns = 1-2 series."""
    fig, ax = plt.subplots(figsize=(max(6, 0.9 * len(tab) + 2), 3.6))
    x = np.arange(len(tab))
    n = len(tab.columns)
    w = 0.8 / n
    for i, col in enumerate(tab.columns):
        bars = ax.bar(x + (i - (n - 1) / 2) * w, tab[col], width=w - 0.03, color=SERIES2[i % 2], label=col)
        for b, v in zip(bars, tab[col]):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), fmt.format(v), ha="center", va="bottom",
                    fontsize=7, color=TEXT2)
    ax.set_xticks(x, [str(i).replace("_", " ") for i in tab.index], rotation=30, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if n > 1:
        ax.legend()
    return _save(fig, out)


def hbar(series: pd.Series, out: Path, title: str, xlabel: str, fmt="{:,.0f}", color="#257de0") -> Path:
    s = series.sort_values()
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(s) + 1))
    bars = ax.barh([str(i) for i in s.index], s.to_numpy(), color=color, height=0.6)
    for b, v in zip(bars, s.to_numpy()):
        ax.text(b.get_width(), b.get_y() + b.get_height() / 2, " " + fmt.format(v), va="center", fontsize=8,
                color=TEXT2)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.grid(axis="y", visible=False)
    return _save(fig, out)


def eval_answer_lengths(ev: pd.DataFrame, out: Path) -> Path:
    types = [t for t in ev.question_type.unique() if ev.loc[ev.question_type == t, "answer_words"].notna().any()]
    fig, axes = plt.subplots(1, len(types), figsize=(2.6 * len(types), 2.8), sharey=False)
    axes = np.atleast_1d(axes)
    for ax, t in zip(axes, types):
        v = ev.loc[ev.question_type == t, "answer_words"].dropna()
        ax.hist(v, bins=25, color="#257de0", edgecolor="white", linewidth=0.5)
        ax.set_title(f"{t}\nmedian {v.median():.0f} words", fontsize=9)
        ax.set_xlabel("answer words")
    fig.suptitle("Eval answer length by question type (answer-key items only)", fontweight="bold", color=TEXT,
                 y=1.08)
    return _save(fig, out)
