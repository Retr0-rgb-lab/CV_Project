#!/usr/bin/env python3
"""Figure 6: how much the early stopping confounded the first round.

Purpose
-------
Compare the epoch a run stopped at with the score it reached, for the 9 runs of
the first (early-stopping) round. The point is NOT that stopping early hurt --
the correlation is weak -- but that an uncontrolled training length (43 to 130
epochs) was mixed into the seed-to-seed spread, so a method difference could not
be attributed. The fixed-length matrix removes that variable.

Input
-----
analysis/training_side/first_round_epochs.csv
analysis/training_side/first_round_correlation.csv

Output
------
analysis/figures/fig_epochs_vs_score.png

Usage
-----
    python3 tools/figs/fig_epochs_vs_score.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib.pyplot as plt  # noqa: E402

import figlib as F  # noqa: E402

FIRST_COLORS = {
    "baseline": F.C_BLUE,
    "lw_bb01": F.C_ORANGE,
    "lw_wd0": F.C_GREEN,
}

FIRST_LABEL = {
    "baseline": "two-stage baseline",
    "lw_bb01": "bb lr 0.1x",
    "lw_wd0": "bb weight decay 0",
}

PANELS = [
    ("test_ap50", "test AP50"),
    ("state_macro_f1", "state macro-F1"),
]


def main() -> None:
    F.apply_style()
    rows = F.read_csv(os.path.join(F.TABLES, "first_round_epochs.csv"))
    corr = {r["metric"]: r for r in
            F.read_csv(os.path.join(F.TABLES, "first_round_correlation.csv"))}

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6))
    fig.subplots_adjust(left=0.075, right=0.985, top=0.78, bottom=0.22, wspace=0.22)

    for ax, (key, title) in zip(axes, PANELS):
        for scheme, color in FIRST_COLORS.items():
            xs = [float(r["epochs_run"]) for r in rows if r["scheme"] == scheme]
            ys = [float(r[key]) for r in rows if r["scheme"] == scheme]
            ax.plot(xs, ys, marker="o", markersize=8, color=color, alpha=0.9,
                    linestyle="none", markeredgecolor="white", markeredgewidth=0.8,
                    label=FIRST_LABEL[scheme], zorder=5)
        ax.axvline(60, color=F.C_RED, linestyle="--", linewidth=1.4, zorder=3)
        c = corr.get(key)
        if c:
            rr = float(c["pearson_r"])
            r2 = float(c["r_squared"])
            n = int(c["n"])
            ax.set_title(f"{title} vs training length\n"
                         f"Pearson r = {rr:+.3f}  (R2 = {r2:.3f}, n = {n})",
                         fontsize=11)
        ax.set_xlabel("epochs actually run (early stopping)")
        ax.set_ylabel(title)
        ax.set_xlim(30, 140)
        F.style_axes(ax)

    for ax in axes:
        ax.axvline(60, color=F.C_RED, linestyle="--", linewidth=1.4, zorder=3)
        ax.annotate("60 ep (fixed length of the 24-arm matrix)",
                    xy=(60, 0.97), xycoords=("data", "axes fraction"),
                    xytext=(5, 0), textcoords="offset points", fontsize=8,
                    color=F.C_RED, va="center", ha="left")
    axes[0].legend(fontsize=8, loc="lower right")

    ep = [float(r["epochs_run"]) for r in rows]
    footnote = (
        f"First round (patience=20): training length ranged from {int(min(ep))} to {int(max(ep))} epochs "
        "depending on the seed, so the seed spread mixed in an uncontrolled variable. "
        "The score itself is only weakly related to the length, so early stopping was not the cause of "
        "the ranking -- it was the reason the ranking could not be attributed to the method."
    )
    fig.text(0.5, 0.02, footnote, ha="center", fontsize=8.5, color="#333333")

    fig.suptitle("Early stopping did not predict the score, but it made the comparison unreadable",
                 fontsize=12, fontweight="bold", y=0.975)
    path = F.save(fig, "fig_epochs_vs_score.png")
    print(f"written: {os.path.relpath(path, F.REPO)}")


if __name__ == "__main__":
    main()
