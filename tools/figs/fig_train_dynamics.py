#!/usr/bin/env python3
"""Figure 4: training dynamics of the 24-arm matrix.

Purpose
-------
Show what "training length" and "overfitting" look like in this project:
  * every arm runs exactly 60 epochs (early stopping disabled), so the curves
    are directly comparable;
  * the training-time val mAP50 saturates within a handful of epochs, so the
    training log cannot rank the schemes -- only the test split can;
  * the learning rate actually used, including the bias-group warm-up spike.

Input
-----
analysis/results/cmp_<scheme>_s<seed>_retr0/results_stage2.csv
analysis/training_side/train_dynamics_summary.csv

Output
------
analysis/figures/fig_train_dynamics.png

Usage
-----
    python3 tools/figs/fig_train_dynamics.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import figlib as F  # noqa: E402

NOTES = """What the training log does and does not show

1. All 24 arms ran exactly 60 epochs with patience=1000.
   The first (early-stopping) round stopped at 43-130 epochs
   depending on the seed, which is why it was replaced.

2. train/box_loss and val/box_loss end at the same place for
   every scheme (train ~0.126, val ~0.30, gap ~-0.17).
   The optimisation itself is not what separates the schemes.

3. The training-time val mAP50 saturates within a few epochs
   and cannot rank the schemes. The ranking comes from the
   test split, i.e. from cross-scene generalisation.

4. cmp_lwhead2_s1 trained perfectly (val mAP50 0.994) and still
   scores test AP50 0.1386. A healthy training curve is not
   evidence of a working model."""


def main() -> None:
    F.apply_style()
    fig = plt.figure(figsize=(13.0, 7.6))
    gs = fig.add_gridspec(2, 3, hspace=0.46, wspace=0.28,
                          left=0.055, right=0.985, top=0.90, bottom=0.11)

    # ---------------------------------------------------------------- losses
    for col, (key, title) in enumerate([("train/box_loss", "train/box_loss"),
                                         ("val/box_loss", "val/box_loss")]):
        ax = fig.add_subplot(gs[0, col])
        for scheme in F.SCHEME_ORDER:
            curves = []
            for seed in (0, 1, 2):
                rows = F.stage2_rows(f"{scheme}_s{seed}")
                if rows:
                    curves.append([float(r[key]) for r in rows])
            if not curves:
                continue
            n = min(len(c) for c in curves)
            mean = [sum(c[i] for c in curves) / len(curves) for i in range(n)]
            ax.plot(range(1, n + 1), mean, color=F.SCHEME_COLOR[scheme],
                    linewidth=1.8, label=F.SCHEME_LABEL[scheme], zorder=4)
        ax.set_xlabel("epoch")
        ax.set_ylabel(title)
        ax.set_title(f"{title} (mean of 3 seeds)")
        ax.set_xlim(1, 60)
        F.style_axes(ax)
    axes_losses = fig.axes
    axes_losses[0].legend(ncol=2, fontsize=7.5, loc="upper right")

    # ------------------------------------------------- training-time val mAP50
    ax = fig.add_subplot(gs[0, 2])
    for scheme in F.SCHEME_ORDER:
        curves = []
        for seed in (0, 1, 2):
            rows = F.stage2_rows(f"{scheme}_s{seed}")
            if rows:
                curves.append([float(r["metrics/mAP50(B)"]) for r in rows])
        if not curves:
            continue
        n = min(len(c) for c in curves)
        mean = [sum(c[i] for c in curves) / len(curves) for i in range(n)]
        ax.plot(range(1, n + 1), mean, color=F.SCHEME_COLOR[scheme],
                linewidth=1.8, zorder=4)
    coll = F.stage2_rows("cmp_lwhead2_s1")
    if coll:
        ax.plot(range(1, len(coll) + 1),
                [float(r["metrics/mAP50(B)"]) for r in coll],
                color=F.C_RED, linewidth=2.6, linestyle="--", zorder=6,
                label="cmp_lwhead2_s1 (the collapsed seed)")
        ax.annotate("cmp_lwhead2_s1: training-time val mAP50 0.994\nbut test AP50 0.1386",
                    xy=(22, 0.985), xytext=(5, 0.40), fontsize=8, color=F.C_RED,
                    arrowprops=dict(arrowstyle="->", color=F.C_RED, lw=1.1))
    ax.set_xlabel("epoch")
    ax.set_ylabel("training-time val mAP50")
    ax.set_title("training-time val mAP50 (ultralytics)")
    ax.set_xlim(1, 60)
    ax.set_ylim(0, 1.02)
    F.style_axes(ax)
    ax.legend(fontsize=7.5, loc="lower right")

    # ------------------------------------------------------- effective lr used
    ax = fig.add_subplot(gs[1, 0])
    lr_specs = [
        ("cmp_lwneck05_s0", "lr/pg1", "backbone 0.1x", F.C_GREY, "--"),
        ("cmp_lwhead05_s0", "lr/pg3", "head 0.5x", F.C_ORANGE, "-"),
        ("cmp_lwbb01_s0", "lr/pg3", "head 1.0x", F.C_BLUE, "-"),
        ("cmp_lwhead2_s0", "lr/pg3", "head 2.0x", F.C_RED, "-"),
        ("cmp_lwneck05_s0", "lr/pg0", "bias group (warmup_bias_lr)", F.C_PURPLE, ":"),
    ]
    for arm, col, label, color, ls in lr_specs:
        rows = F.stage2_rows(arm)
        if not rows or col not in rows[0]:
            continue
        ax.plot(range(1, len(rows) + 1), [float(r[col]) for r in rows],
                color=color, linestyle=ls, linewidth=1.6, label=label, zorder=4)
    ax.set_yscale("log")
    ax.set_xlabel("epoch")
    ax.set_ylabel("learning rate actually used")
    ax.set_title("effective learning rate per epoch")
    ax.set_xlim(1, 60)
    F.style_axes(ax)
    ax.legend(fontsize=7.5, loc="lower left")

    # --------------------------------------- epoch needed to saturate the val metric
    ax = fig.add_subplot(gs[1, 1])
    dyn = F.read_csv(os.path.join(F.TABLES, "train_dynamics_summary.csv"))
    schemes = [s for s in F.SCHEME_ORDER if any(d["scheme"] == s for d in dyn)]
    x = np.arange(len(schemes))
    for i, scheme in enumerate(schemes):
        eps = [int(d["epoch_reaching_val_map50_099"])
               for d in dyn if d["scheme"] == scheme
               and d["epoch_reaching_val_map50_099"] not in ("", "None")]
        ax.plot([i] * len(eps), eps, marker="o", markersize=6.5, color=F.C_GREY,
                alpha=0.8, linestyle="none", zorder=4)
        ax.plot([i], [sum(eps) / len(eps)] if eps else [60], marker="_",
                markersize=16, color=F.C_BLUE, linestyle="none", zorder=5)
    ax.set_xticks(x)
    ax.set_xticklabels([F.SCHEME_SHORT[s] for s in schemes], fontsize=7.5,
                       rotation=30, ha="right")
    ax.set_ylabel("epoch to reach val mAP50 >= 0.99")
    ax.set_title("epochs needed to saturate the val metric")
    ax.set_ylim(0, 55)
    F.style_axes(ax)

    # ---------------------------------------------------------------- notes
    ax = fig.add_subplot(gs[1, 2])
    ax.axis("off")
    ax.text(0.0, 0.99, NOTES, va="top", ha="left", fontsize=8.2,
            family="DejaVu Sans", linespacing=1.45, transform=ax.transAxes)

    fig.suptitle("Training dynamics of the 24-arm matrix (all arms: 60 epochs, early stopping disabled)",
                 fontsize=12.5, fontweight="bold", y=0.975)
    path = F.save(fig, "fig_train_dynamics.png")
    print(f"written: {os.path.relpath(path, F.REPO)}")


if __name__ == "__main__":
    main()
