#!/usr/bin/env python3
"""Figure 3: the B1 learning curve and the same-desk control experiment.

Purpose
-------
Show how much annotated data the detector needs, where the curve saturates, and
that adding more photos of the SAME desk does not help -- i.e. the gain comes
from new capture groups / new scenes, not from more views of one desk.

Input
-----
analysis/results/b1_learning_curve.csv       main curve: 38 / 74 / 148 train images
analysis/results/b1_decoupled_curve.csv     same-desk control: 4 / 10 / 20 images on G10
analysis/training_side/learning_curve_fit.csv  the power-law fits

Output
------
analysis/figures/fig_learning_curves.png

Usage
-----
    python3 tools/figs/fig_learning_curves.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import figlib as F  # noqa: E402

PANELS = [
    ("test_ap50", "test AP50"),
    ("state_macro_f1", "state macro-F1"),
]


def main() -> None:
    F.apply_style()
    main_curve, dec_curve = F.learning_curves()
    main_x = [float(r["n_images"]) for r in main_curve]
    dec_x = [float(r["n_images"]) for r in dec_curve]

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6))
    fig.subplots_adjust(left=0.075, right=0.985, top=0.86, bottom=0.20, wspace=0.22)

    for ax, (key, title) in zip(axes, PANELS):
        my = [float(r[key]) for r in main_curve]
        dy = [float(r[key]) for r in dec_curve]

        # --- main curve + power-law fit ---
        fit = F.fit_power_law(main_x, my)
        grid = np.logspace(np.log10(min(main_x)), np.log10(max(main_x)), 60)
        ax.plot(grid, fit["a"] * grid ** fit["b"], color=F.C_BLUE, linestyle="--",
                linewidth=1.5, zorder=3)
        ax.plot(main_x, my, marker="o", markersize=8, color=F.C_BLUE,
                markeredgecolor="white", markeredgewidth=1.0, linestyle="none",
                zorder=5, label="more capture groups (38 / 74 / 148 images)")
        for x, y in zip(main_x, my):
            ax.annotate(f"{y:.3f}", xy=(x, y), xytext=(0, -15),
                        textcoords="offset points", ha="center", fontsize=8.5,
                        color=F.C_BLUE, fontweight="bold")
        ax.annotate(f"fit: a*N^b\na = {fit['a']:.3f},  b = {fit['b']:.3f}",
                    xy=(0.03, 0.06), xycoords="axes fraction", fontsize=9,
                    color=F.C_BLUE)

        # --- same-desk control ---
        ax.plot(dec_x, dy, marker="s", markersize=7.5, color=F.C_RED,
                markeredgecolor="white", markeredgewidth=1.0, linestyle="none",
                zorder=5, label="same desk only (G10: 4 / 10 / 20 images)")
        for x, y in zip(dec_x, dy):
            ax.annotate(f"{y:.3f}", xy=(x, y), xytext=(0, 9),
                        textcoords="offset points", ha="center", fontsize=8,
                        color=F.C_RED)

        # --- saturation bracket on the main curve ---
        if key == "test_ap50":
            ax.annotate("", xy=(main_x[1], 0.16), xytext=(main_x[0], 0.16),
                        arrowprops=dict(arrowstyle="<->", color=F.C_GREY, lw=1.1))
            ax.annotate("", xy=(main_x[2], 0.16), xytext=(main_x[1], 0.16),
                        arrowprops=dict(arrowstyle="<->", color=F.C_GREY, lw=1.1))
            ax.annotate(f"+{my[1] - my[0]:.3f}", xy=(main_x[0], 0.16), xytext=(0, 6),
                        textcoords="offset points", ha="center", fontsize=8,
                        color=F.C_GREY)
            ax.annotate(f"+{my[2] - my[1]:.3f}", xy=(main_x[1], 0.16), xytext=(0, 6),
                        textcoords="offset points", ha="center", fontsize=8,
                        color=F.C_GREY)

        ax.set_xscale("log")
        ax.set_xlim(3.2, 200)
        ax.set_ylim(0, 1.05)
        ax.set_xticks([4, 10, 20, 38, 74, 148])
        ax.set_xticklabels(["4", "10", "20", "38", "74", "148"])
        ax.set_xlabel("labelled training images")
        ax.set_ylabel(title)
        ax.set_title(title)
        F.style_axes(ax)
        ax.legend(loc="upper left", fontsize=8)

    fig.suptitle("More annotated images help only when they come from new capture groups",
                 fontsize=12, fontweight="bold", y=0.965)
    fig.text(0.5, 0.015,
             "Same desk (G10): 5x more photos, test AP50 0.466 -> 0.293 and test recall 0.451 -> 0.146.  "
             "Main curve: the 2nd doubling of the data buys +0.019 AP50 instead of +0.214 -> saturated.",
             ha="center", fontsize=8.5, color="#333333")
    path = F.save(fig, "fig_learning_curves.png")
    print(f"written: {os.path.relpath(path, F.REPO)}")


if __name__ == "__main__":
    main()
