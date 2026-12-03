#!/usr/bin/env python3
"""Figure 1: effect of the layer-wise fine-tuning scheme on all 24 arms (8 schemes x 3 seeds).

Purpose
-------
One overview of the fixed-length comparison matrix: every scheme, every metric
that the pre-registered decision rule uses, plus the hard constraint (the
false-alarm rate on the "no change" photo pairs must be 0 for every seed).

Input
-----
analysis/training_side/schemes_24_stats.csv  (written by tools/figs/make_tables.py)
analysis/results/cmp_full_24arms_stats.csv   (cross-checked there)

Output
------
analysis/figures/fig_layerwise_effects.png

Usage
-----
    python3 tools/figs/fig_layerwise_effects.py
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
    ("test_ap50_95", "test AP50-95"),
    ("test_recall_app", "test recall@0.25"),
    ("state_macro_f1", "state macro-F1"),
]

NOTES = """Decision rule (protocol section 8.1, pre-registered)
  1. hard constraint: false-alarm rate = 0 for every seed
  2. main metric: mean state macro-F1
  3. noise test: |mean difference| < 1 std  ->  tie
  4. tie-break: mean test AP50

All 24 arms ran exactly 60 epochs with early stopping
disabled (patience=1000), so "when it stopped" is not a
confounder in this matrix.

(*) marks cmp_lwneck05, the scheme the pre-registered
rule selects (it wins the tie-break on test AP50)."""


def main() -> None:
    F.apply_style()
    rows = F.read_csv(os.path.join(F.TABLES, "schemes_24_stats.csv"))
    by_scheme = {r["scheme"]: r for r in rows}
    schemes = [s for s in F.SCHEME_ORDER if s in by_scheme]
    x = np.arange(len(schemes))
    colors = [F.SCHEME_COLOR[s] for s in schemes]

    fig = plt.figure(figsize=(13.0, 7.6))
    gs = fig.add_gridspec(2, 3, hspace=0.46, wspace=0.26,
                          left=0.055, right=0.985, top=0.90, bottom=0.11)

    # ---- the four metric panels ----
    for k, (key, title) in enumerate(PANELS):
        ax = fig.add_subplot(gs[0, k] if k < 3 else gs[1, 0])
        means = [float(by_scheme[s][f"{key}_mean"]) for s in schemes]
        stds = [float(by_scheme[s][f"{key}_std"] or 0.0) for s in schemes]
        ax.bar(x, means, yerr=stds, capsize=3, color=colors,
               edgecolor="#333333", linewidth=0.6, zorder=3)
        for xi, m in zip(x, means):
            ax.text(xi, m - 0.035, f"{m:.4f}", rotation=90, ha="center", va="top",
                    fontsize=7.5, color="white", fontweight="bold", zorder=4)
        ax.set_xticks(x)
        ax.set_xticklabels([F.SCHEME_LABEL[s] for s in schemes], fontsize=8, rotation=25, ha="right")
        ax.set_ylim(0, max(m + s for m, s in zip(means, stds)) * 1.10)
        ax.set_title(title)
        ax.set_ylabel("mean +/- std over 3 seeds")
        F.style_axes(ax)
        if "cmp_lwneck05" in schemes:
            xi = schemes.index("cmp_lwneck05")
            ax.plot([xi], [means[xi] + stds[xi] + 0.025], marker="*", markersize=11,
                    color=F.C_RED, linestyle="none", zorder=6)

    # ---- hard-constraint panel: false-alarm rate per scheme ----
    ax = fig.add_subplot(gs[1, 1])
    means = [float(by_scheme[s]["fa_rate_mean"]) for s in schemes]
    stds = [float(by_scheme[s]["fa_rate_std"] or 0.0) for s in schemes]
    passes = [by_scheme[s]["fa_rate_all_seeds_zero"] == "True" for s in schemes]
    bar_colors = [F.C_GREEN if p else F.C_RED for p in passes]
    ax.bar(x, means, yerr=stds, capsize=3, color=bar_colors,
           edgecolor="#333333", linewidth=0.6, zorder=3)
    for xi, m, s, p in zip(x, means, stds, passes):
        ax.text(xi, m + s + 0.012, "PASS" if p else "FAIL",
                ha="center", va="bottom", fontsize=7.5, fontweight="bold",
                color=F.C_GREEN if p else F.C_RED, rotation=90, zorder=4)
    ax.set_xticks(x)
    ax.set_xticklabels([F.SCHEME_LABEL[s] for s in schemes], fontsize=8, rotation=25, ha="right")
    ax.set_ylim(0, max(m + s for m, s in zip(means, stds)) * 1.75 + 0.02)
    ax.set_title("hard constraint: false-alarm rate on 'no change' pairs")
    ax.set_ylabel("mean +/- std over 3 seeds")
    F.style_axes(ax)

    # ---- notes panel ----
    ax = fig.add_subplot(gs[1, 2])
    ax.axis("off")
    winner = by_scheme["cmp_lwneck05"]
    passing = [s for s in schemes if by_scheme[s]["fa_rate_all_seeds_zero"] == "True"]
    body = NOTES + "\n\n" + (
        f"Only {len(passing)} of {len(schemes)} schemes pass step 1: "
        + ", ".join(s.replace("cmp_", "") for s in passing) + "\n\n"
        + f"cmp_lwwd0    state macro-F1 {float(by_scheme['cmp_lwwd0']['state_macro_f1_mean']):.4f}"
        f" +/- {float(by_scheme['cmp_lwwd0']['state_macro_f1_std']):.4f}\n"
        + f"cmp_lwneck05 state macro-F1 {float(winner['state_macro_f1_mean']):.4f}"
        f" +/- {float(winner['state_macro_f1_std']):.4f}\n"
        + f"  difference {float(by_scheme['cmp_lwwd0']['state_macro_f1_mean']) - float(winner['state_macro_f1_mean']):+.4f}"
        " is inside 1 std -> tie\n"
        + f"  tie-break on test AP50: {float(winner['test_ap50_mean']):.4f}"
        f" vs {float(by_scheme['cmp_lwwd0']['test_ap50_mean']):.4f}"
    )
    ax.text(0.0, 0.99, body, va="top", ha="left", fontsize=8.2,
            family="DejaVu Sans", linespacing=1.45, transform=ax.transAxes)

    fig.suptitle("Fine-tuning method comparison (24 arms: 8 schemes x 3 seeds, fixed 60 epochs)",
                 fontsize=12.5, fontweight="bold", y=0.975)
    path = F.save(fig, "fig_layerwise_effects.png")
    print(f"written: {os.path.relpath(path, F.REPO)}")


if __name__ == "__main__":
    main()
