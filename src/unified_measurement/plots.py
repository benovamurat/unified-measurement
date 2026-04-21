"""Minimal plotting helpers for the reconciler's outputs.

Two plots that directly correspond to the article:

* :func:`channel_contribution_waterfall` - side-by-side bars comparing
  pre-reconciliation (MMM and MTA) to the reconciled estimate, with SE
  whiskers. The visual echoes the article's ``Facebook CPA Estimates``
  chart.
* :func:`disagreement_heatmap` - grid colored by the absolute MMM-vs-
  MTA difference, mirroring the Measurement Discrepancy Register.

These functions build a Matplotlib figure and return it; they do not
call ``plt.show`` so they compose cleanly in scripts or tests.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import matplotlib

matplotlib.use("Agg")  # non-interactive default, overridable by callers

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from .reconciler import ReconciliationReport


def channel_contribution_waterfall(
    report: ReconciliationReport,
    title: str = "Channel contribution: pre vs post reconciliation",
    figsize: tuple[float, float] = (10, 5),
) -> plt.Figure:
    """Grouped bar chart of MMM, MTA, geo, and reconciled shares."""

    frame = report.to_frame()
    channels = frame.index.tolist()
    n = len(channels)
    xs = np.arange(n)
    width = 0.22

    fig, ax = plt.subplots(figsize=figsize)
    ax.bar(
        xs - 1.5 * width,
        frame["mmm_mean"].fillna(0.0),
        width,
        yerr=frame["mmm_se"].fillna(0.0),
        label="MMM",
        color="#6b7280",
        capsize=3,
    )
    ax.bar(
        xs - 0.5 * width,
        frame["mta_mean"].fillna(0.0),
        width,
        yerr=frame["mta_se"].fillna(0.0),
        label="MTA (Markov)",
        color="#9ca3af",
        capsize=3,
    )
    ax.bar(
        xs + 0.5 * width,
        frame["geo_mean"].fillna(0.0),
        width,
        yerr=frame["geo_se"].fillna(0.0),
        label="Geo prior",
        color="#2d6a4f",
        capsize=3,
    )
    ax.bar(
        xs + 1.5 * width,
        frame["reconciled_mean"].fillna(0.0),
        width,
        yerr=frame["reconciled_se"].fillna(0.0),
        label="Reconciled",
        color="#1e3a5f",
        capsize=3,
    )
    ax.set_xticks(xs)
    ax.set_xticklabels(channels, rotation=20)
    ax.set_ylabel("Share of incremental conversions")
    ax.set_title(title)
    ax.legend(loc="upper right")
    fig.tight_layout()
    return fig


def disagreement_heatmap(
    disagreement: pd.DataFrame,
    value_column: str = "abs_diff",
    title: str = "Measurement disagreement register",
    figsize: tuple[float, float] = (6, 4),
) -> plt.Figure:
    """Heatmap of the flag table from :func:`flag_disagreements`.

    Expects a DataFrame indexed by channel with at least
    ``value_column`` numeric. Annotates each cell with the raw value.
    """

    if value_column not in disagreement.columns:
        raise KeyError(
            f"Disagreement frame missing column {value_column!r}; "
            f"available: {list(disagreement.columns)}"
        )
    values = disagreement[[value_column]].to_numpy()
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(values, aspect="auto", cmap="Reds")
    ax.set_yticks(np.arange(len(disagreement)))
    ax.set_yticklabels(disagreement.index.tolist())
    ax.set_xticks([0])
    ax.set_xticklabels([value_column])
    for i, v in enumerate(values.flatten()):
        ax.text(
            0,
            i,
            f"{v:.3f}",
            ha="center",
            va="center",
            color="black" if v < values.max() * 0.6 else "white",
            fontsize=9,
        )
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label=value_column)
    fig.tight_layout()
    return fig
