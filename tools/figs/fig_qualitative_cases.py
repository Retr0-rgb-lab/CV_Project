#!/usr/bin/env python3
"""Figure: Qualitative before/after desk examples (successes, no-change, and failures).

Purpose
-------
Renders four representative before/after pairs with actual predicted boxes, class
labels, confidence/displacement readouts, and ground-truth failure annotations
from `cmp_lwneck05`:
  Row 1: Success (mixed changes)          -- G1_P10 (seed 0)
  Row 2: Dedicated no-change (0 alarms)   -- G2_P01 (seed 0)
  Row 3: Failure (occlusion miss)         -- HK_P20 (seed 0, laptop under keyboard)
  Row 4: Failure (cross-class confusion)  -- G2_P07 (seed 1, keyboard -> laptop)

Inputs
------
data/images/<group>/*.jpg
annotations/events.csv
analysis/results/cmp_lwneck05_s0_retr0/pred_events_valtest.csv
analysis/results/cmp_lwneck05_s1_retr0/pred_events_valtest.csv

Output
------
analysis/figures/fig_qualitative_cases.png

Usage
-----
    python3 tools/figs/fig_qualitative_cases.py
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib.patches as patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

import figlib as F  # noqa: E402

STATUS_EN = {
    "新增": "added",
    "移除": "removed",
    "移动": "moved",
    "不变": "unchanged",
}

STATUS_COLOR = {
    "unchanged": "#3b8c6e",
    "moved": "#d98218",
    "added": "#2f6fbf",
    "removed": "#d1495b",
    "missed": "#b81d24",
}

CASES = [
    {
        "pair_id": "G1_P10",
        "seed": 0,
        "title": "Case A (Success, s0): G1_P10 -- mixed changes (bottle unchanged, calculator removed, mouse moved d=0.0671)",
        "missed_gt": [],
    },
    {
        "pair_id": "G2_P01",
        "seed": 0,
        "title": "Case B (Dedicated no-change, s0): G2_P01 -- all 6 classes unchanged (max d=0.0021, 0 false alarms)",
        "missed_gt": [],
    },
    {
        "pair_id": "HK_P20",
        "seed": 0,
        "title": "Case C (Failure: occlusion miss, s0): HK_P20 -- keyboard covers laptop (GT IoU=0.559); laptop missed on both sides",
        "missed_gt": ["laptop"],
    },
    {
        "pair_id": "G2_P07",
        "seed": 1,
        "title": "Case D (Failure: cross-class confusion, s1): G2_P07 -- moved keyboard missed in after & misclassified as laptop (s0 succeeds)",
        "missed_gt": [],
    },
]


def parse_box(raw: str) -> list[float] | None:
    """Parse semicolon-separated xyxy pixel coordinates."""
    if not raw or not raw.strip():
        return None
    return [float(x) for x in raw.split(";")]


def load_events_by_pair(csv_path: str) -> dict[str, list[dict]]:
    """Group event rows by pair_id."""
    out: dict[str, list[dict]] = {}
    with open(csv_path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out.setdefault(r["pair_id"], []).append(r)
    return out


def draw_box(ax, box: list[float], label: str, color: str, img_w: int, img_h: int,
             dashed: bool = False, label_bottom: bool = False) -> None:
    """Draw a bounding box and legible pill label within image bounds."""
    x1, y1, x2, y2 = box
    rect = patches.Rectangle(
        (x1, y1), x2 - x1, y2 - y1,
        linewidth=1.8, edgecolor=color, facecolor="none",
        linestyle="--" if dashed else "-", zorder=3,
    )
    ax.add_patch(rect)
    ty = y2 - 12 if label_bottom else (y1 - 14 if y1 > img_h * 0.08 else y1 + 14)
    va = "bottom" if (not label_bottom and y1 > img_h * 0.08) else ("bottom" if label_bottom else "top")
    if x1 > img_w * 0.58:
        tx = min(x2 - 6, img_w * 0.985)
        ha = "right"
    else:
        tx = max(img_w * 0.015, x1 + 6)
        ha = "left"
    ax.text(
        tx, ty, label, color="white", fontsize=12, fontweight="bold", va=va, ha=ha,
        bbox={"boxstyle": "round,pad=0.18", "fc": color, "ec": "white", "lw": 0.5, "alpha": 0.90},
        zorder=4,
    )


def load_thumb(img_path: str, max_w: int = 1800) -> tuple[Image.Image, int, int]:
    """Load an image and resize for plotting while returning original (W, H)."""
    im = Image.open(img_path).convert("RGB")
    w, h = im.size
    if w > max_w:
        nh = int(round(h * max_w / w))
        im_small = im.resize((max_w, nh), Image.Resampling.BILINEAR)
        return im_small, w, h
    return im, w, h


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate qualitative before/after comparison figure")
    ap.add_argument("--out", default=os.path.join(F.FIGDIR, "fig_qualitative_cases.png"),
                    help="Output PNG path")
    args = ap.parse_args()

    gt_by_pair = load_events_by_pair(os.path.join(F.REPO, "annotations", "events.csv"))
    preds_by_seed = {
        0: load_events_by_pair(os.path.join(F.RESULTS, "cmp_lwneck05_s0_retr0", "pred_events_valtest.csv")),
        1: load_events_by_pair(os.path.join(F.RESULTS, "cmp_lwneck05_s1_retr0", "pred_events_valtest.csv")),
    }

    # One before/after pair per file. A 4x2 sheet shrinks each photo below
    # reading size once the page height limit is applied.
    letters = ["a", "b", "c", "d"]
    for row_idx, case in enumerate(CASES):
        pid = case["pair_id"]
        gt_rows = gt_by_pair[pid]
        pred_rows = preds_by_seed[case["seed"]][pid]
        group = gt_rows[0]["group"]
        before_path = os.path.join(F.REPO, "data", "images", group, gt_rows[0]["before"])
        after_path = os.path.join(F.REPO, "data", "images", group, gt_rows[0]["after"])

        fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.9))
        fig.subplots_adjust(left=0.015, right=0.985, top=0.86, bottom=0.02, wspace=0.04)

        for col_idx, (side, path) in enumerate([("before", before_path), ("after", after_path)]):
            ax = axes[col_idx]
            thumb, w, h = load_thumb(path)
            ax.imshow(thumb, extent=[0, w, h, 0])
            ax.set_xlim(0, w)
            ax.set_ylim(h, 0)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#444444")
                sp.set_linewidth(0.8)

            box_col = "bbox_before" if side == "before" else "bbox_after"
            for pr in pred_rows:
                box = parse_box(pr[box_col])
                if box is None:
                    continue
                st_en = STATUS_EN[pr["status"]]
                d_str = f" d={float(pr['d']):.3f}" if pr["d"] else ""
                lbl = f"{pr['class']}: {st_en}{d_str}"
                use_bottom = (
                    (pid == "G2_P07" and pr["class"] == "calculator")
                    or (pid == "HK_P20" and pr["class"] in ("pen", "calculator"))
                )
                draw_box(ax, box, lbl, STATUS_COLOR[st_en], w, h, label_bottom=use_bottom)

            for m_cls in case["missed_gt"]:
                for gr in gt_rows:
                    if gr["class"] == m_cls:
                        gbox = parse_box(gr[box_col])
                        if gbox is not None:
                            draw_box(
                                ax, gbox, f"MISSED GT: {m_cls}",
                                STATUS_COLOR["missed"], w, h,
                                dashed=True, label_bottom=True,
                            )

            side_lbl = "Before" if side == "before" else "After"
            ax.set_title(side_lbl, fontsize=13, pad=6)

        fig.suptitle(case["title"], fontsize=12.5, fontweight="bold", y=0.98)
        out = os.path.join(F.FIGDIR, f"fig_case_{letters[row_idx]}.png")
        os.makedirs(F.FIGDIR, exist_ok=True)
        fig.savefig(out, dpi=140, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
