#!/usr/bin/env python3
"""Shared matplotlib style for the active-learning figures.

Purpose
-------
One place for the palette, the figure size and the axis styling so that every figure in
this folder looks like it belongs to the same report.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

PALETTE = {
    "blue": "#2f6fbf",
    "red": "#d1495b",
    "orange": "#edae49",
    "green": "#3b8c6e",
    "purple": "#8e6cbb",
    "grey": "#6b6b6b",
}

SPLIT_COLORS = {
    "train": PALETTE["green"],
    "val": PALETTE["orange"],
    "test": PALETTE["red"],
}

DPI = 150

# Sequential ramp for the heatmaps: white -> blue -> dark blue.
HEAT_CMAP = LinearSegmentedColormap.from_list(
    "deskcheck_blue", ["#f4f7fb", "#bcd3ec", "#6f9fd6", "#2f6fbf", "#1c4478"]
)


def setup():
    """Apply the shared rcParams."""
    plt.rcParams.update({
        "figure.dpi": DPI,
        "savefig.dpi": DPI,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linestyle": "-",
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.autolayout": False,
        "savefig.bbox": "tight",
    })


def tidy(ax, grid_axis="y"):
    """Remove the top/right spine and keep the grid on one axis only."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis=grid_axis, alpha=0.3)
    if grid_axis == "y":
        ax.grid(False, axis="x")
    else:
        ax.grid(False, axis="y")
