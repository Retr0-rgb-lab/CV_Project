#!/usr/bin/env python3
"""Report-sized figures: one chart per file, full text width, no internal arm ids.

The combined sheets (2x3 grids, side-by-side panels) become unreadable once a
page-height limit scales them down. This script writes the same measurements
as separate wide figures for the individual report.

Input: the CSV tables already produced by the training and evaluation runs.
Output: analysis/figures/fig_report_*.png
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import fig_ablation2 as A  # noqa: E402
import figlib as F  # noqa: E402

DISPLAY = {
    "cmp_onestage": "Uniform LR",
    "cmp_lwbb01": "Backbone 0.1x",
    "cmp_lwneck05": "Layerwise-LR",
    "cmp_lwhead2": "Head 2.0x",
    "cmp_lwhead05": "Head 0.5x",
    "cmp_lwwd0": "Backbone WD 0",
    "cmp_lwbb01wd0": "0.1x + WD 0",
    "cmp_twostage": "Two-stage",
}


def _bar(title: str, ylabel: str, labels: list[str], means: list[float],
         stds: list[float], colors: list[str], star_at: int | None, name: str,
         ylim_top: float | None = None) -> None:
    fig, ax = plt.subplots(figsize=(11.4, 4.8))
    x = np.arange(len(labels))
    ax.bar(x, means, yerr=stds, capsize=4, color=colors,
           edgecolor="#333333", linewidth=0.6, zorder=3)
    for xi, m, s in zip(x, means, stds):
        ax.text(xi, m + s + 0.008, f"{m:.3f}", ha="center", va="bottom",
                fontsize=9, color="#222222")
    if star_at is not None:
        m, s = means[star_at], stds[star_at]
        ax.plot([star_at], [m + s + 0.045], marker="*", markersize=16,
                color=F.C_RED, linestyle="none", zorder=6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10, rotation=18, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=13, pad=10)
    top = ylim_top or max(m + s for m, s in zip(means, stds)) * 1.18
    ax.set_ylim(0, top)
    F.style_axes(ax)
    fig.tight_layout()
    print("wrote", F.save(fig, name, dpi=160))


def layerwise() -> None:
    rows = F.read_csv(os.path.join(F.TABLES, "schemes_24_stats.csv"))
    by = {r["scheme"]: r for r in rows}
    schemes = [s for s in F.SCHEME_ORDER if s in by]
    labels = [DISPLAY[s] for s in schemes]
    colors = [F.SCHEME_COLOR[s] for s in schemes]
    star = schemes.index("cmp_lwneck05")
    specs = [
        ("test_ap50", "Test AP50", "fig_report_ap50.png"),
        ("test_ap50_95", "Test AP50-95", "fig_report_ap5095.png"),
        ("state_macro_f1", "State macro-F1", "fig_report_f1.png"),
    ]
    for key, title, name in specs:
        means = [float(by[s][f"{key}_mean"]) for s in schemes]
        stds = [float(by[s][f"{key}_std"] or 0) for s in schemes]
        _bar(f"{title} across eight fine-tuning schemes (3 seeds, 60 epochs)",
             "mean +/- std", labels, means, stds, colors, star, name, ylim_top=1.15)
    means = [float(by[s]["fa_rate_mean"]) for s in schemes]
    stds = [float(by[s]["fa_rate_std"] or 0) for s in schemes]
    passes = [by[s]["fa_rate_all_seeds_zero"] == "True" for s in schemes]
    _bar("Unchanged-pair false-alarm rate (green passes the zero-alarm rule)",
         "mean +/- std", labels, means, stds,
         [F.C_GREEN if p else F.C_RED for p in passes], None,
         "fig_report_fa.png", ylim_top=max(means) * 1.8 + 0.02)


def head_sweep() -> None:
    rows = F.read_csv(os.path.join(F.TABLES, "arms_24.csv"))
    by_arm = {r["arm"]: r for r in rows}
    sweep = [(0.5, "cmp_lwhead05"), (1.0, "cmp_lwbb01"), (2.0, "cmp_lwhead2")]
    fig, ax = plt.subplots(figsize=(11.4, 5.0))
    xs, means, stds = [], [], []
    for mult, scheme in sweep:
        vals = [float(by_arm[f"{scheme}_s{s}"]["test_ap50"])
                for s in (0, 1, 2) if f"{scheme}_s{s}" in by_arm]
        m, sd, _n = F.mean_std(vals)
        xs.append(mult)
        means.append(m)
        stds.append(sd or 0.0)
        for i, v in enumerate(vals):
            ax.plot([mult + (i - 1) * 0.04], [v], marker="o", markersize=8,
                    color=F.C_GREY, linestyle="none", zorder=4)
    ax.errorbar(xs, means, yerr=stds, fmt="o-", markersize=10, capsize=5,
                color=F.C_BLUE, linewidth=2.2, zorder=5)
    coll = by_arm.get("cmp_lwhead2_s1")
    if coll is not None:
        ax.annotate("Head 2.0x, seed 1: validation AP50 0.994,\n"
                    "training looks healthy, test AP50 falls to 0.139",
                    xy=(2.0, float(coll["test_ap50"])), xytext=(1.15, 0.28),
                    fontsize=11, color=F.C_RED,
                    arrowprops=dict(arrowstyle="->", color=F.C_RED, lw=1.2))
    ax.set_xticks(xs)
    ax.set_xticklabels(["0.5x", "1.0x", "2.0x"], fontsize=12)
    ax.set_xlim(0.3, 2.25)
    ax.set_ylim(0, 1.08)
    ax.set_xlabel("Head learning-rate multiplier (backbone stays at 0.1x)")
    ax.set_ylabel("Test AP50")
    ax.set_title("Head learning rate: 0.5x under-trains, 2.0x collapses one seed",
                 fontsize=13)
    F.style_axes(ax)
    fig.tight_layout()
    print("wrote", F.save(fig, "fig_report_head.png", dpi=160))


def learning_rate_curves() -> None:
    specs = [
        ("cmp_lwneck05_s0", "lr/pg1", "Layerwise-LR backbone 0.1x", F.C_GREY, "--"),
        ("cmp_lwneck05_s0", "lr/pg2", "Layerwise-LR neck 0.5x", F.C_GREEN, "-"),
        ("cmp_lwbb01_s0", "lr/pg3", "Head 1.0x", F.C_BLUE, "-"),
        ("cmp_lwhead05_s0", "lr/pg3", "Head 0.5x", F.C_ORANGE, "-"),
        ("cmp_lwhead2_s0", "lr/pg3", "Head 2.0x", F.C_RED, "-"),
    ]
    fig, ax = plt.subplots(figsize=(11.4, 5.0))
    for arm, col, label, color, ls in specs:
        rows = F.stage2_rows(arm)
        if not rows or col not in rows[0]:
            continue
        xs = list(range(1, len(rows) + 1))
        ys = [float(r[col]) for r in rows]
        # Neck 0.5x and Head 0.5x share the same numeric schedule, so mark the neck.
        mark = "o" if "neck" in label else None
        ax.plot(xs, ys, color=color, linestyle=ls, linewidth=2.4, label=label,
                marker=mark, markevery=8, markersize=6, zorder=5 if mark else 3)
    ax.set_yscale("log")
    ax.set_xlim(1, 60)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Learning rate actually used")
    ax.set_title("The three modules keep different learning rates after warmup",
                 fontsize=13)
    ax.legend(fontsize=11, loc="lower left")
    F.style_axes(ax)
    fig.tight_layout()
    print("wrote", F.save(fig, "fig_report_lr.png", dpi=160))


def learning_curves() -> None:
    main_curve, dec_curve = F.learning_curves()
    main_x = [float(r["n_images"]) for r in main_curve]
    dec_x = [float(r["n_images"]) for r in dec_curve]
    for key, title, name in (
        ("test_ap50", "Test AP50", "fig_report_learn_ap50.png"),
        ("state_macro_f1", "State macro-F1", "fig_report_learn_f1.png"),
    ):
        fig, ax = plt.subplots(figsize=(11.4, 5.0))
        my = [float(r[key]) for r in main_curve]
        dy = [float(r[key]) for r in dec_curve]
        fit = F.fit_power_law(main_x, my)
        grid = np.logspace(np.log10(min(main_x)), np.log10(max(main_x)), 60)
        ax.plot(grid, fit["a"] * grid ** fit["b"], color=F.C_BLUE, linestyle="--",
                linewidth=1.6, zorder=3)
        ax.plot(main_x, my, marker="o", markersize=10, color=F.C_BLUE,
                linestyle="none", zorder=5, label="More capture groups")
        ax.plot(dec_x, dy, marker="s", markersize=9, color=F.C_RED,
                linestyle="none", zorder=5, label="Same desk only (G10)")
        for x, y in zip(main_x, my):
            ax.annotate(f"{y:.3f}", xy=(x, y), xytext=(0, -16),
                        textcoords="offset points", ha="center", fontsize=10,
                        color=F.C_BLUE, fontweight="bold")
        ax.set_xscale("log")
        ax.set_xlim(3.2, 200)
        ax.set_ylim(0, 1.08)
        ax.set_xticks([4, 10, 20, 38, 74, 148])
        ax.set_xticklabels(["4", "10", "20", "38", "74", "148"])
        ax.set_xlabel("Labelled training images")
        ax.set_ylabel(title)
        ax.set_title(title + ": extra photos help only when they come from new groups",
                     fontsize=13)
        ax.legend(fontsize=11, loc="upper left")
        F.style_axes(ax)
        fig.tight_layout()
        print("wrote", F.save(fig, name, dpi=160))


def ablation() -> None:
    base = A.load_baseline_post_reannot()
    abl = A.load_abl2_stats()
    # Resolution: one wide line chart.
    res = [("640", abl["abl2_imgsz640"]), ("960", abl["abl2_imgsz960"]),
           ("1280", base), ("1600", abl["abl2_imgsz1600"])]
    fig, ax = plt.subplots(figsize=(11.4, 5.2))
    rx = np.arange(len(res))
    for key, label, color, marker in (
        ("test_ap50", "test AP50", F.PALETTE["blue"], "o"),
        ("test_ap50_95", "test AP50-95", F.PALETTE["green"], "s"),
        ("state_macro_f1", "state macro-F1", F.PALETTE["orange"], "^"),
    ):
        ys = [e[1][f"{key}_mean"] for e in res]
        es = [e[1][f"{key}_std"] for e in res]
        ax.errorbar(rx, ys, yerr=es, label=label, color=color, marker=marker,
                    linewidth=2.2, markersize=8, capsize=4)
    ax.axvline(2, color="#666666", linestyle=":", linewidth=1.1)
    ax.set_xticks(rx)
    ax.set_xticklabels(["640", "960", "1280\nLayerwise-LR", "1600"], fontsize=12)
    ax.set_ylim(0.30, 1.12)
    ax.set_ylabel("Score (mean +/- std, 3 seeds)")
    ax.set_title("Input size: 1280 is the working point; 640 breaks the movement threshold",
                 fontsize=13)
    ax.legend(fontsize=11, loc="lower right")
    F.style_axes(ax)
    fig.tight_layout()
    print("wrote", F.save(fig, "fig_report_ablation_res.png", dpi=160))

    var = [("Layerwise-LR", base), ("scale 0", abl["abl2_scale0"]),
           ("HSV off", abl["abl2_hsv0"]), ("cls x2", abl["abl2_cls1"]),
           ("box x2", abl["abl2_box15"]), ("raw duplicates", abl["abl2_rawlabels"])]
    fig, ax = plt.subplots(figsize=(11.4, 5.2))
    vx = np.arange(len(var))
    w = 0.25
    for key, label, color, offset in (
        ("test_ap50", "test AP50", F.PALETTE["blue"], -w),
        ("test_ap50_95", "test AP50-95", F.PALETTE["green"], 0.0),
        ("state_macro_f1", "state macro-F1", F.PALETTE["orange"], w),
    ):
        ys = [e[1][f"{key}_mean"] for e in var]
        es = [e[1][f"{key}_std"] for e in var]
        ax.bar(vx + offset, ys, width=w, yerr=es, capsize=3, label=label,
               color=color, edgecolor="#333333", linewidth=0.5)
    ax.axhline(base["test_ap50_mean"], color=F.PALETTE["blue"], linestyle=":", linewidth=1.0)
    ax.set_xticks(vx)
    ax.set_xticklabels([e[0] for e in var], fontsize=11)
    ax.set_ylim(0.75, 1.08)
    ax.set_title("Controls on augmentation, loss weights, and duplicate labels", fontsize=13)
    ax.legend(fontsize=11, loc="lower right")
    F.style_axes(ax)
    fig.tight_layout()
    print("wrote", F.save(fig, "fig_report_ablation_ctrl.png", dpi=160))


def split_missing_review() -> None:
    """Cut the 3-row contact sheet into three full-width strips."""
    src = os.path.join(F.REPO, "analysis", "label_audit", "missing_label_review.png")
    if not os.path.exists(src):
        print("missing review sheet not found, skipped")
        return
    from PIL import Image
    im = Image.open(src).convert("RGB")
    w, h = im.size
    # The sheet is three stacked pairs. Split on the dark divider bands.
    pixels = im.load()
    dark_rows = []
    for y in range(h):
        dark = 0
        for x in range(0, w, 8):
            r, g, b = pixels[x, y][:3]
            if r < 40 and g < 40 and b < 40:
                dark += 1
        if dark > (w / 8) * 0.6:
            dark_rows.append(y)
    # Group consecutive dark rows into cuts, then take the midpoint of each band
    # that is not at the very top or bottom.
    bands = []
    if dark_rows:
        start = prev = dark_rows[0]
        for y in dark_rows[1:]:
            if y == prev + 1:
                prev = y
            else:
                bands.append((start, prev))
                start = prev = y
        bands.append((start, prev))
    cuts = [ (a + b) // 2 for a, b in bands if 20 < (a + b) // 2 < h - 20 and (b - a) > 4]
    # Expect two internal cuts for three rows. Fall back to equal thirds.
    if len(cuts) < 2:
        cuts = [h // 3, 2 * h // 3]
    edges = [0] + cuts[:2] + [h]
    for i in range(3):
        crop = im.crop((0, edges[i], w, edges[i + 1]))
        out = os.path.join(F.FIGDIR, f"fig_report_missing_{i + 1}.png")
        crop.save(out)
        print("wrote", out, crop.size)


def main() -> None:
    F.apply_style()
    layerwise()
    head_sweep()
    learning_rate_curves()
    learning_curves()
    ablation()
    split_missing_review()


if __name__ == "__main__":
    main()
