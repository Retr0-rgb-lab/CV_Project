#!/usr/bin/env python3
"""Figure 5: the cross-scene gap (val AP50 minus test AP50) of the 24-arm matrix.

Purpose
-------
The val split and the test split differ only in which capture groups they
contain, and the capture groups sit on just 3 physical desks. This figure shows
that every scheme is at ceiling on val while the test score varies wildly -- and
that the lwhead2 seed1 collapse is a pure cross-scene failure.

Input
-----
analysis/training_side/arms_24.csv
analysis/training_side/dataset_inventory.csv

Output
------
analysis/figures/fig_val_test_gap.png

Usage
-----
    python3 tools/figs/fig_val_test_gap.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import figlib as F  # noqa: E402


def main() -> None:
    F.apply_style()
    rows = F.read_csv(os.path.join(F.TABLES, "arms_24.csv"))
    by_arm = {r["arm"]: r for r in rows}
    schemes = [s for s in F.SCHEME_ORDER if any(a["scheme"] == s for a in rows)]

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6))
    fig.subplots_adjust(left=0.075, right=0.985, top=0.84, bottom=0.24, wspace=0.24)

    # ---- panel 1: the gap per scheme ----
    ax = axes[0]
    x = np.arange(len(schemes))
    gaps, stds = [], []
    for s in schemes:
        g = [float(by_arm[f"{s}_s{i}"]["val_ap50"]) - float(by_arm[f"{s}_s{i}"]["test_ap50"])
             for i in (0, 1, 2) if f"{s}_s{i}" in by_arm]
        m, sd, _n = F.mean_std(g)
        gaps.append(m)
        stds.append(sd or 0.0)
    colors = [F.SCHEME_COLOR[s] for s in schemes]
    ax.bar(x, gaps, yerr=stds, capsize=3, color=colors, edgecolor="#333333",
           linewidth=0.6, zorder=3)
    for xi, g, sd in zip(x, gaps, stds):
        ax.text(xi, g + sd + 0.008, f"{g:+.3f}", rotation=90, ha="center", va="bottom",
                fontsize=7.5, fontweight="bold", color="#333333")
    ax.set_xticks(x)
    ax.set_xticklabels([F.SCHEME_SHORT[s] for s in schemes], fontsize=7.5,
                       rotation=30, ha="right")
    ax.set_ylabel("val AP50 - test AP50")
    ax.set_title("cross-scene gap (mean +/- std over 3 seeds)")
    F.style_axes(ax)

    # ---- panel 2: val vs test, one dot per seed ----
    ax = axes[1]
    for s in schemes:
        for i in (0, 1, 2):
            r = by_arm.get(f"{s}_s{i}")
            if not r:
                continue
            v = float(r["val_ap50"])
            t = float(r["test_ap50"])
            ax.plot([v], [t], marker="o", markersize=7, color=F.SCHEME_COLOR[s],
                    alpha=0.85, linestyle="none", markeredgecolor="white",
                    markeredgewidth=0.7, zorder=4)
    ax.plot([0.90, 1.005], [0.90, 1.005], color=F.C_GREY, linestyle="--",
            linewidth=1.2, zorder=2)
    ax.annotate("y = x (no scene gap)", xy=(0.955, 0.955), xytext=(0.905, 0.93),
                fontsize=8, color=F.C_GREY,
                arrowprops=dict(arrowstyle="->", color=F.C_GREY, lw=0.9))
    coll = by_arm.get("cmp_lwhead2_s1")
    if coll:
        ax.plot([float(coll["val_ap50"])], [float(coll["test_ap50"])], marker="*",
                markersize=15, color=F.C_RED, linestyle="none", zorder=6)
        ax.annotate("cmp_lwhead2_s1: val 0.9942 / test 0.1386",
                    xy=(float(coll["val_ap50"]), float(coll["test_ap50"])),
                    xytext=(0.905, 0.42), fontsize=8, color=F.C_RED,
                    arrowprops=dict(arrowstyle="->", color=F.C_RED, lw=1.1))
    ax.set_xlabel("val AP50")
    ax.set_ylabel("test AP50")
    ax.set_title("every seed: val (ceiling) vs test (generalisation)")
    ax.set_xlim(0.89, 1.005)
    ax.set_ylim(0.05, 1.02)
    F.style_axes(ax)

    inv = F.read_csv(os.path.join(F.TABLES, "dataset_inventory.csv"))
    n_groups = len(inv)
    n_desks = len({r["desk"] for r in inv})
    footnote = (
        f"{n_groups} capture groups sit on only {n_desks} physical desks, so val and test differ only in "
        "capture group, not in scene. Every scheme is at ceiling on val; the ranking is decided entirely "
        "by cross-scene generalisation on test."
    )
    fig.text(0.5, 0.02, footnote, ha="center", fontsize=8.5, color="#333333")

    fig.suptitle("Val is saturated; only the test split (a different desk arrangement) separates the schemes",
                 fontsize=12, fontweight="bold", y=0.955)
    path = F.save(fig, "fig_val_test_gap.png")
    print(f"written: {os.path.relpath(path, F.REPO)}")


if __name__ == "__main__":
    main()
