#!/usr/bin/env python3
"""Figure 2: the head learning-rate sweep (0.5x / 1.0x / 2.0x) of the 24-arm matrix.

Purpose
-------
Show that the learning rate of the detection head has an interior optimum: 0.5x
is too slow to learn, 1.0x is the best of the three, and 2.0x destroys the run.
Every individual seed is drawn, so the reader can see that the collapse at 2.0x
is one seed (cmp_lwhead2_s1) and not the whole arm.

Input
-----
analysis/training_side/arms_24.csv   (written by tools/figs/make_tables.py)

Output
------
analysis/figures/fig_head_lr_sweep.png

Usage
-----
    python3 tools/figs/fig_head_lr_sweep.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import figlib as F  # noqa: E402

# head learning-rate multiplier -> the arm that implements it.
# x = 1.0 is cmp_lwbb01: the only scheme that changes the backbone lr (0.1x),
# so it is the single-variable reference point of the sweep.
SWEEP = [
    (0.5, "cmp_lwhead05", "head 0.5x"),
    (1.0, "cmp_lwbb01", "head 1.0x (reference: bb 0.1x only)"),
    (2.0, "cmp_lwhead2", "head 2.0x"),
]

PANELS = [
    ("test_ap50", "test AP50"),
    ("state_macro_f1", "state macro-F1"),
]


def main() -> None:
    F.apply_style()
    rows = F.read_csv(os.path.join(F.TABLES, "arms_24.csv"))
    by_arm = {r["arm"]: r for r in rows}

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6))
    fig.subplots_adjust(left=0.075, right=0.985, top=0.86, bottom=0.20, wspace=0.22)

    for ax, (key, title) in zip(axes, PANELS):
        xs, means, stds = [], [], []
        for mult, scheme, _lab in SWEEP:
            vals = [float(by_arm[f"{scheme}_s{s}"][key])
                    for s in (0, 1, 2) if f"{scheme}_s{s}" in by_arm]
            m, sd, _n = F.mean_std(vals)
            xs.append(mult)
            means.append(m)
            stds.append(sd or 0.0)
            # one dot per individual seed, slightly jittered
            for i, v in enumerate(vals):
                jitter = (i - 1) * 0.035
                ax.plot([mult + jitter], [v], marker="o", markersize=6.5,
                        color=F.C_GREY, alpha=0.75, linestyle="none", zorder=4,
                        markeredgecolor="white", markeredgewidth=0.8)

        # mean line with error bars
        ax.errorbar(xs, means, yerr=stds, fmt="o-", markersize=9, capsize=4,
                    color=F.C_BLUE, ecolor=F.C_BLUE, linewidth=2.0, zorder=5)
        for x, m, sd in zip(xs, means, stds):
            ax.annotate(f"{m:.4f}", xy=(x, m + sd), xytext=(0, 8),
                        textcoords="offset points", ha="center", fontsize=8.5,
                        fontweight="bold", color=F.C_BLUE)

        # the collapsed seed of the 2.0x arm
        coll = by_arm.get("cmp_lwhead2_s1")
        if coll is not None and key == "test_ap50":
            ax.annotate("cmp_lwhead2_s1 collapsed: val AP50 0.9942,\ntrain/box_loss 0.131 (normal) -> test 0.1386",
                        xy=(2.0, float(coll[key])), xytext=(1.28, 0.33),
                        fontsize=8, color=F.C_RED,
                        arrowprops=dict(arrowstyle="->", color=F.C_RED, lw=1.1))

        # uniform-lr reference (no layer-wise lr at all)
        base = [float(by_arm[f"cmp_onestage_s{s}"][key]) for s in (0, 1, 2)
                if f"cmp_onestage_s{s}" in by_arm]
        bm, bsd, _ = F.mean_std(base)
        ax.axhline(bm, color=F.C_ORANGE, linestyle="--", linewidth=1.2, zorder=2)

        ax.set_xticks(xs)
        ax.set_xticklabels(["0.5x", "1.0x", "2.0x"], fontsize=10)
        ax.set_xlim(0.34, 2.18)
        ax.set_xlabel("head learning-rate multiplier (backbone stays at 0.1x)")
        ax.set_ylabel(f"{title} (3 seeds)")
        ax.set_title(title)
        F.style_axes(ax)

    axes[0].legend(handles=[
        plt.Line2D([], [], color=F.C_BLUE, marker="o", linewidth=2.0,
                   label="mean +/- std over 3 seeds"),
        plt.Line2D([], [], color=F.C_GREY, marker="o", linestyle="none",
                   markersize=6.5, label="individual seed"),
        plt.Line2D([], [], color=F.C_ORANGE, linestyle="--", linewidth=1.2,
                   label="uniform lr (cmp_onestage) mean"),
    ], loc="lower left", fontsize=8)

    fig.suptitle("The head learning rate has an interior optimum: 0.5x underfits, 2.0x collapses",
                 fontsize=12, fontweight="bold", y=0.965)
    path = F.save(fig, "fig_head_lr_sweep.png")
    print(f"written: {os.path.relpath(path, F.REPO)}")


if __name__ == "__main__":
    main()
