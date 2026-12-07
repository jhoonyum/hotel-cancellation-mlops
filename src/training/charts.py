"""Validation charts for a candidate model, logged to its MLflow run as PNG files.

    pr_curve.png                precision against recall; the chosen threshold is marked
    cost_by_threshold.png       cost per 1,000 bookings at r = 2 for every threshold on the grid
    confusion_matrix.png        validation counts at the chosen threshold
    permutation_importance.png  drop in validation PR-AUC when one input column is shuffled

Figures are built with matplotlib's object interface (no pyplot), so no display is needed.
Colors are the repo palette (src/eda/run_eda.py), checked for color-vision deficiency.
"""

from __future__ import annotations

import mlflow
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from sklearn.base import BaseEstimator
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, precision_recall_curve

from src.training.evaluate import GRID, summary

BLUE, ORANGE = "#2a78d6", "#eb6834"
BG, INK, INK2, MUTED, GRIDLINE, AXIS = (
    "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
)  # fmt: skip
PERMUTATION_REPEATS = 5


def _axes(title: str, xlabel: str, ylabel: str, size=(6.4, 4.4)):
    fig = Figure(figsize=size, dpi=150, facecolor=BG, layout="constrained")
    ax = fig.subplots()
    ax.set_facecolor(BG)
    ax.set_title(title, color=INK, loc="left", fontsize=11)
    ax.set_xlabel(xlabel, color=INK2)
    ax.set_ylabel(ylabel, color=INK2)
    ax.tick_params(colors=INK2)
    ax.grid(color=GRIDLINE, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    return fig, ax


def _point(ax, x, y, label, offset=(8, 8), ha="left"):
    """The operating point: a marker with a surface ring and a direct label."""
    ax.scatter([x], [y], s=64, color=ORANGE, edgecolors=BG, linewidths=2, zorder=3)
    ax.annotate(label, (x, y), xytext=offset, textcoords="offset points", ha=ha, va="center",
                color=INK2, fontsize=9)


def pr_curve_figure(y: np.ndarray, p: np.ndarray, threshold: float) -> Figure:
    precision, recall, _ = precision_recall_curve(y, p)
    at = summary(y, p >= threshold, r=1.0)
    fig, ax = _axes(
        f"Precision-recall on validation (PR-AUC {average_precision_score(y, p):.3f})",
        "recall (share of cancellations flagged)",
        "precision (share of flags that cancel)",
    )
    ax.plot(recall, precision, color=BLUE, linewidth=2)
    ax.axhline(y.mean(), color=MUTED, linestyle="--", linewidth=1)
    ax.annotate(f"no skill: cancellation rate {y.mean():.2f}", (0.98, y.mean()),
                xytext=(0, 4), textcoords="offset points", ha="right", color=MUTED, fontsize=9)
    if at["precision"] is not None:
        _point(ax, at["recall"], at["precision"],
               f"threshold {threshold:.2f}: precision {at['precision']:.2f}, "
               f"recall {at['recall']:.2f}")
    ax.set(xlim=(0, 1), ylim=(0, 1.02))
    return fig


def cost_figure(y: np.ndarray, p: np.ndarray, threshold: float, r: float) -> Figure:
    costs = [summary(y, p >= t, r)["cost_per_1000"] for t in GRID]
    nothing = summary(y, np.zeros(len(y), dtype=bool), r)["cost_per_1000"]
    fig, ax = _axes(
        f"Cost per 1,000 validation bookings at r = {r:g} (lower is better)",
        "decision threshold (flag when probability is at or above it)",
        "cost (empty-room units)",
    )
    ax.plot(GRID, costs, color=BLUE, linewidth=2)
    ax.axhline(nothing, color=MUTED, linestyle="--", linewidth=1)
    ax.annotate(f"flag nothing: {nothing:.1f}", (GRID[0], nothing), xytext=(0, 4),
                textcoords="offset points", color=MUTED, fontsize=9)
    at = summary(y, p >= threshold, r)["cost_per_1000"]
    # Label below the point (the curve is flat around its minimum), with room above the axis.
    ax.set_ylim(bottom=min(costs) - 0.15 * (max(costs) - min(costs)))
    _point(ax, threshold, at, f"threshold {threshold:.2f}: {at:.1f}", offset=(0, -16), ha="center")
    return fig


def confusion_figure(y: np.ndarray, p: np.ndarray, threshold: float) -> Figure:
    s = summary(y, p >= threshold, r=1.0)
    counts = np.array([[s["tn"], s["fp"]], [s["fn"], s["tp"]]])
    fig, ax = _axes(f"Validation bookings at threshold {threshold:.2f}", "predicted", "actual",
                    size=(4.8, 4.0))
    ax.grid(False)
    cmap = LinearSegmentedColormap.from_list("blue", [BG, BLUE])
    ax.imshow(counts, cmap=cmap, vmin=0, vmax=counts.max())
    for (i, j), n in np.ndenumerate(counts):
        dark = n > counts.max() / 2
        ax.text(j, i, f"{n:,}", ha="center", va="center", fontsize=12,
                color=BG if dark else INK)
    ax.set_xticks([0, 1], ["kept", "canceled (flagged)"])
    ax.set_yticks([0, 1], ["kept", "canceled"])
    return fig


def importance_figure(
    model: BaseEstimator, x: pd.DataFrame, y: np.ndarray, seed: int = 0
) -> Figure:
    result = permutation_importance(
        model, x, y, scoring="average_precision", n_repeats=PERMUTATION_REPEATS,
        random_state=seed,
    )
    order = np.argsort(result.importances_mean)
    fig, ax = _axes(
        f"Permutation importance on validation ({PERMUTATION_REPEATS} shuffles)",
        "drop in PR-AUC when the column is shuffled",
        "",
        size=(7.2, 5.2),
    )
    ax.barh(np.array(x.columns)[order], result.importances_mean[order], height=0.6,
            color=BLUE, xerr=result.importances_std[order], ecolor=MUTED)
    ax.axvline(0, color=INK2, linewidth=1)
    ax.grid(axis="y", visible=False)
    return fig


def log_charts(
    model: BaseEstimator, x: pd.DataFrame, y: np.ndarray, threshold: float, r: float
) -> None:
    """Log the four charts to the active MLflow run."""
    p = model.predict_proba(x)[:, 1]
    mlflow.log_figure(pr_curve_figure(y, p, threshold), "pr_curve.png")
    mlflow.log_figure(cost_figure(y, p, threshold, r), "cost_by_threshold.png")
    mlflow.log_figure(confusion_figure(y, p, threshold), "confusion_matrix.png")
    mlflow.log_figure(importance_figure(model, x, y), "permutation_importance.png")
