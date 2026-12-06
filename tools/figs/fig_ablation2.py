#!/usr/bin/env python3
"""Figure: Round-2 single-variable ablation summary (24 arms relative to cmp_lwneck05).

Purpose
-------
Visualizes the four Round-2 ablations on top of the delivered recipe
`cmp_lwneck05` (post-reannotation convention, n=3 seeds):
  (a) Input resolution sweep: 640 / 960 / 1280 (baseline) / 1600* (*batch=4, nbs=8)
  (b) Augmentation (scale=0, hsv=0), loss weights (cls x2, box x2), and raw-label
      deduplication control (rawlabels, 567 duplicate boxes restored)

Inputs
------
analysis/results/abl2_stats.csv
analysis/results/abl2_change_only_and_nochange.csv
analysis/results/cmp_lwneck05_s{0,1,2}_retr0/{eval_test.csv,states_valtest.csv}

Output
------
analysis/figures/fig_ablation2.png

Usage
-----
    python3 tools/figs/fig_ablation2.py
"""
from __future__ import annotations

import argparse
import csv
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import figlib as F  # noqa: E402


def load_baseline_post_reannot() -> dict:
    """Load post-reannotation 3-seed baseline stats for cmp_lwneck05."""
    ap50, ap50_95, recall, macro_f1, fa_sum = [], [], [], [], 0
    for s in (0, 1, 2):
        d = os.path.join(F.RESULTS, f"cmp_lwneck05_s{s}_retr0")
        with open(os.path.join(d, "eval_test.csv"), encoding="utf-8") as f:
            r = [x for x in csv.DictReader(f) if x["class"] == "ALL(macro)"][0]
        with open(os.path.join(d, "states_valtest.csv"), encoding="utf-8") as f:
            st = list(csv.DictReader(f))[0]
        ap50.append(float(r["ap50"]))
        ap50_95.append(float(r["ap50_95"]))
        recall.append(float(r["recall_at_app_conf"]))
        macro_f1.append(float(st["macro_f1"]))
        fa_sum += int(st["false_alarm_pairs"])
    return {
        "test_ap50_mean": statistics.mean(ap50),
        "test_ap50_std": statistics.stdev(ap50),
        "test_ap50_95_mean": statistics.mean(ap50_95),
        "test_ap50_95_std": statistics.stdev(ap50_95),
        "test_recall_app_mean": statistics.mean(recall),
        "test_recall_app_std": statistics.stdev(recall),
        "state_macro_f1_mean": statistics.mean(macro_f1),
        "state_macro_f1_std": statistics.stdev(macro_f1),
        "fa_sum": fa_sum,
        "fa_den": 54,
    }


def load_abl2_stats() -> dict[str, dict]:
    """Load 3-seed summary rows and pooled false-alarm counts for abl2 variants."""
    rows = F.read_csv(os.path.join(F.RESULTS, "abl2_stats.csv"))
    by_scheme: dict[str, dict] = {}
    for r in rows:
        sc = r["scheme"]
        by_scheme[sc] = {
            k: float(v) if k.endswith(("_mean", "_std")) else v
            for k, v in r.items()
        }
        by_scheme[sc]["fa_sum"] = 0
        by_scheme[sc]["fa_den"] = 54

    co_rows = F.read_csv(os.path.join(F.RESULTS, "abl2_change_only_and_nochange.csv"))
    for r in co_rows:
        if r["metric"] == "all_n_alarm":
            sc = "_".join(r["arm"].split("_")[:2])
            if sc in by_scheme:
                by_scheme[sc]["fa_sum"] += int(float(r["value"]))
    return by_scheme


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate Round-2 ablation summary figure")
    ap.add_argument("--out", default=os.path.join(F.FIGDIR, "fig_ablation2.png"),
                    help="Output PNG path")
    args = ap.parse_args()

    F.apply_style()
    base = load_baseline_post_reannot()
    abl = load_abl2_stats()

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.2, 5.2),
        gridspec_kw={"width_ratios": [1.0, 1.35], "wspace": 0.24},
    )
    fig.subplots_adjust(left=0.06, right=0.985, top=0.83, bottom=0.18)

    # ---- Panel (a): Resolution sweep ----
    res_entries = [
        ("640", abl["abl2_imgsz640"]),
        ("960", abl["abl2_imgsz960"]),
        ("1280\n(baseline)", base),
        ("1600*", abl["abl2_imgsz1600"]),
    ]
    rx = np.arange(len(res_entries))
    series = [
        ("test_ap50", "test AP50", F.PALETTE["blue"], "o", "-"),
        ("test_ap50_95", "test AP50-95", F.PALETTE["green"], "s", "-"),
        ("state_macro_f1", "state macro-F1", F.PALETTE["orange"], "^", "--"),
    ]
    for key, label, color, marker, ls in series:
        ys = [e[1][f"{key}_mean"] for e in res_entries]
        es = [e[1][f"{key}_std"] for e in res_entries]
        ax1.errorbar(
            rx, ys, yerr=es, label=label, color=color, marker=marker,
            linestyle=ls, linewidth=2.0, markersize=6.5, capsize=3.5, zorder=4,
        )

    ax1.axvline(2, color="#666666", linestyle=":", linewidth=1.1, zorder=2)
    for i, (_, entry) in enumerate(res_entries):
        fa_txt = f"FA {entry['fa_sum']}/54"
        y_top = max(
            entry["test_ap50_mean"] + entry["test_ap50_std"],
            entry["state_macro_f1_mean"] + entry["state_macro_f1_std"],
        )
        y_pos = min(1.06, y_top + 0.025) if i != 0 else 0.72
        badge_color = F.PALETTE["green"] if entry["fa_sum"] == 0 else F.PALETTE["red"]
        ax1.text(
            i, y_pos, fa_txt, ha="center", va="bottom", fontsize=8.0,
            fontweight="bold", color=badge_color,
            bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": badge_color, "lw": 0.7, "alpha": 0.9},
        )
    ax1.annotate(
        "static p95 = 0.0395 > tau",
        xy=(0, 0.4624), xytext=(0.15, 0.36),
        arrowprops={"arrowstyle": "->", "color": F.PALETTE["red"], "lw": 1.0},
        fontsize=8.0, color=F.PALETTE["red"], fontweight="bold",
    )

    ax1.set_xticks(rx)
    ax1.set_xticklabels([e[0] for e in res_entries], fontsize=9)
    ax1.set_xlabel("Input resolution (imgsz)", fontsize=9.5)
    ax1.set_ylabel("Score (mean +/- std, n=3)", fontsize=9.5)
    ax1.set_ylim(0.32, 1.135)
    ax1.set_title("(a) Input resolution sweep", fontsize=11, pad=8)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.9, fontsize=8.2)
    ax1.grid(False, axis="x")

    # ---- Panel (b): Augmentation, loss weights, and dedup control ----
    var_entries = [
        ("Baseline\n(1280)", base),
        ("scale=0\n(no geom.)", abl["abl2_scale0"]),
        ("hsv=0\n(no photo.)", abl["abl2_hsv0"]),
        ("cls x2\n(cls=1.0)", abl["abl2_cls1"]),
        ("box x2\n(box=15)", abl["abl2_box15"]),
        ("rawlabels\n(+567 dups)", abl["abl2_rawlabels"]),
    ]
    vx = np.arange(len(var_entries))
    w = 0.25
    metrics_b = [
        ("test_ap50", "test AP50", F.PALETTE["blue"], -w),
        ("test_ap50_95", "test AP50-95", F.PALETTE["green"], 0.0),
        ("state_macro_f1", "state macro-F1", F.PALETTE["orange"], w),
    ]
    for key, label, color, offset in metrics_b:
        ys = [e[1][f"{key}_mean"] for e in var_entries]
        es = [e[1][f"{key}_std"] for e in var_entries]
        ax2.bar(
            vx + offset, ys, width=w, yerr=es, capsize=2.5,
            label=label, color=color, edgecolor="#333333", linewidth=0.5, zorder=3,
        )

    ax2.axhline(base["test_ap50_mean"], color=F.PALETTE["blue"], linestyle=":", linewidth=0.9, alpha=0.6)
    for i, (_, entry) in enumerate(var_entries):
        fa_sum = entry["fa_sum"]
        badge_color = F.PALETTE["green"] if fa_sum == 0 else F.PALETTE["red"]
        top = max(
            entry[f"{k}_mean"] + entry[f"{k}_std"]
            for k, _, _, _ in metrics_b
        )
        y_badge = min(1.055, max(1.015, top + 0.012))
        ax2.text(
            i, y_badge, f"FA {fa_sum}/54", ha="center", va="bottom",
            fontsize=7.8, fontweight="bold", color=badge_color,
        )

    ax2.set_xticks(vx)
    ax2.set_xticklabels([e[0] for e in var_entries], fontsize=8.5)
    ax2.set_xlabel("Single-variable perturbation from cmp_lwneck05", fontsize=9.5)
    ax2.set_ylim(0.76, 1.09)
    ax2.set_title("(b) Augmentation, loss weights, and raw-label control", fontsize=11, pad=8)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.9, fontsize=8.2)
    ax2.grid(False, axis="x")

    fig.suptitle(
        "Round-2 Single-Variable Ablations on the Delivered Recipe (cmp_lwneck05, fixed 60 epochs)",
        fontsize=12.5, fontweight="bold", y=0.95,
    )
    fig.text(
        0.5, 0.025,
        "Post-reannotation GT convention (n=3 seeds). *imgsz=1600 forced batch=4, nbs=8 due to 8 GB VRAM. "
        "Pooled FA denominator = 3 seeds x 18 unchanged pairs = 54.",
        ha="center", fontsize=8.2, color="#444444",
    )

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, dpi=180)
    plt.close(fig)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
