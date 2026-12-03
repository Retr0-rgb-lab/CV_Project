#!/usr/bin/env python3
"""Figure 1: how much of the error budget each active-learning signal can reach.

Purpose
-------
Every model-output signal that could be used to pick images for the next labeling round
is evaluated against the real error rows of the trained arms. A signal "catches" an error
when it fires on the before or the after photo of the pair the error belongs to.

Inputs
------
analysis/runs/retr0/<arm>__<ts>/preds_val.csv, preds_test.csv   raw detections
analysis/runs/retr0/<arm>__<ts>/state_errors_valtest.csv          per-error rows
splits/split.csv, annotations/events.csv                          ground truth

Outputs
------
analysis/figures/fig_al_signal_coverage.png
analysis/figures/fig_al_signal_coverage.csv   the same numbers, machine readable
"""
from __future__ import annotations

import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import al_common as A
import fig_style as S

import matplotlib.pyplot as plt

OUT_DIR = os.path.join(A.ROOT, "analysis", "figures")
ARMS = A.cmp_arms()
NL = chr(10)


def collect():
    rows = []
    for a in ARMS:
        rows += A.error_signals(A.load_arm(a))
    return rows


def main() -> None:
    S.setup()
    rows = collect()
    types = A.ERROR_TYPES
    row_keys = A.SIGNALS + ["no_signal"]

    matrix = np.zeros((len(row_keys), len(types)))
    counts = np.zeros((len(row_keys), len(types)), dtype=int)
    totals = np.zeros(len(types), dtype=int)
    for j, t in enumerate(types):
        sub = [r for r in rows if r["error_type"] == t]
        totals[j] = len(sub)
        for i, s in enumerate(row_keys):
            if s == "no_signal":
                hit = sum(1 for r in sub if r["no_signal"])
            else:
                hit = sum(1 for r in sub if r["fires"][s])
            counts[i, j] = hit
            matrix[i, j] = 100.0 * hit / max(len(sub), 1)

    any_hit = np.array([
        sum(1 for r in rows if r["error_type"] == t and any(r["fires"].values()))
        for t in types
    ])
    any_pct = 100.0 * any_hit / np.maximum(totals, 1)
    no_pct = 100.0 - any_pct
    n_any = int(any_hit.sum())
    n_all = int(totals.sum())

    fig = plt.figure(figsize=(14.0, 6.0))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.55, 1.0], wspace=0.32)
    ax = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    im = ax.imshow(matrix, cmap=S.HEAT_CMAP, vmin=0, vmax=100, aspect="auto")
    for i in range(len(row_keys)):
        for j in range(len(types)):
            v = matrix[i, j]
            ax.text(j, i, "%.0f%%" % v + NL + "%d/%d" % (counts[i, j], totals[j]),
                    ha="center", va="center", fontsize=9,
                    color="white" if v > 55 else "#1c1c1c")
    ax.set_xticks(range(len(types)))
    ax.set_xticklabels([t.replace("_", NL) for t in types], fontsize=9)
    ax.set_yticks(range(len(row_keys)))
    ax.set_yticklabels([A.SIGNAL_LABELS[k] for k in row_keys], fontsize=9)
    ax.set_xlabel("error type (pooled over %d trained arms)" % len(ARMS), fontsize=10)
    ax.set_title("Share of each error type that a selection signal reaches", fontsize=12)
    ax.grid(False)

    y = np.arange(len(types))
    ax2.barh(y, any_pct, color=S.PALETTE["blue"], label="reachable by >=1 signal")
    ax2.barh(y, no_pct, left=any_pct, color=S.PALETTE["grey"], label="no signal fires")
    for j in range(len(types)):
        if no_pct[j] > 12:
            x, col = any_pct[j] + no_pct[j] / 2, "white"
        else:
            x, col = min(any_pct[j] - 3, 97), "white"
        ax2.text(x, j, "%d" % totals[j], ha="center", va="center",
                 fontsize=9, color=col, fontweight="bold")
    ax2.set_yticks(y)
    ax2.set_yticklabels([t.replace("_", " ") for t in types], fontsize=9)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 100)
    ax2.set_xlabel("share of the error class (%)", fontsize=10)
    ax2.set_title("Error budget: %d of %d error rows are unreachable" % (n_all - n_any, n_all), fontsize=12)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False, fontsize=9)
    S.tidy(ax2, grid_axis="x")
    fig.suptitle("Active-learning signal coverage on the val+test errors of the %d comparison arms"
                 % len(ARMS), fontsize=13, y=0.995)
    fig.tight_layout(rect=[0, 0.02, 1, 0.94])
    cbar = fig.colorbar(im, ax=ax, fraction=0.032, pad=0.02)
    cbar.set_label("% of the error class", fontsize=9)
    cbar.outline.set_visible(False)

    os.makedirs(OUT_DIR, exist_ok=True)
    png = os.path.join(OUT_DIR, "fig_al_signal_coverage.png")
    fig.savefig(png)
    plt.close(fig)
    print("Wrote " + png)

    csv_path = os.path.join(OUT_DIR, "fig_al_signal_coverage.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["signal", "error_type", "n_errors", "n_caught", "coverage_pct"])
        for i, s in enumerate(row_keys):
            for j, t in enumerate(types):
                w.writerow([s, t, totals[j], counts[i, j], round(matrix[i, j], 2)])
        for j, t in enumerate(types):
            w.writerow(["any_signal", t, totals[j], any_hit[j], round(any_pct[j], 2)])
    print("Wrote " + csv_path)


if __name__ == "__main__":
    main()
