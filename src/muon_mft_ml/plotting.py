from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator


def make_edges(pt_min: float, pt_max: float, width: float) -> np.ndarray:
    return np.arange(pt_min, pt_max + width, width)


def _draw_step_with_errors(ax, edges, y, sig, *, label, marker, color, lw=2.8, ms=7.0):
    centers = 0.5 * (edges[:-1] + edges[1:])
    for left, right, yi in zip(edges[:-1], edges[1:], y):
        if not np.isnan(yi):
            ax.plot([left, right], [yi, yi], color=color, linewidth=lw, alpha=0.95)
    ax.plot(centers, y, linestyle="None", marker=marker, markersize=ms, color=color, alpha=0.95, label=label)
    for xc, yc, sc in zip(centers, y, sig):
        if np.isnan(yc) or np.isnan(sc):
            continue
        ax.plot([xc, xc], [max(0.0, yc - sc), min(1.0, yc + sc)], color=color, linewidth=2.0, alpha=0.9)


def plot_metrics(
    edges: np.ndarray,
    series: Dict[str, Dict[str, np.ndarray]],
    xlabel: str,
    ylabel: str,
    outpath: Path | None = None,
):
    fig, ax = plt.subplots(figsize=(11.0, 5.2))

    for name, payload in series.items():
        _draw_step_with_errors(
            ax,
            edges,
            payload["y"],
            payload["sig"],
            label=name,
            marker=payload["marker"],
            color=payload["color"],
        )

    ax.set_xlim(edges[0], edges[-1])
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel(xlabel, fontsize=28)
    ax.set_ylabel(ylabel, fontsize=28)
    ax.tick_params(axis="both", which="major", labelsize=24)
    ax.xaxis.set_major_locator(MultipleLocator(1.0))
    ax.xaxis.set_minor_locator(MultipleLocator(0.25))
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", framealpha=0.95, fontsize=22)
    fig.tight_layout()

    if outpath is not None:
        outpath.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(outpath, dpi=200)
        plt.close(fig)
    return fig
