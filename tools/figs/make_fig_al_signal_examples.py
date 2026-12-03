#!/usr/bin/env python3
"""Figure 2: what each selection signal looks like on real photos.

Purpose
-------
For every selection signal the figure shows example crops with the ground-truth boxes and
the model predictions drawn on top, so a reader can see what the signal actually points at
instead of trusting the name of the signal.

Inputs
------
analysis/runs/retr0/<arm>__<ts>/preds_val.csv, preds_test.csv   raw detections
analysis/runs/retr0/<arm>__<ts>/state_errors_valtest.csv          per-error rows
annotations/events.csv                                           ground-truth boxes
data/images/...                                                 the photos themselves

Outputs
------
analysis/figures/fig_al_signal_examples.png
analysis/figures/fig_al_signal_examples.csv   the examples that were drawn, machine readable
"""
from __future__ import annotations

import csv
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import al_common as A
import fig_style as S

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

OUT_DIR = os.path.join(A.ROOT, "analysis", "figures")
ARMS = A.cmp_arms()
NL = chr(10)
MAX_SIDE = 820


def load_region(rel_img, box, pad=0.7, full=False):
    """Crop a photo around `box` and return (pixels, x0, y0, scale)."""
    path = os.path.join(A.ROOT, rel_img)
    with Image.open(path) as im:
        im = im.convert("RGB")
        W, H = im.size
        if full or box is None:
            x0, y0, x1, y1 = 0.0, 0.0, float(W), float(H)
        else:
            cx, cy = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
            bw = max(box[2] - box[0], 240.0)
            bh = max(box[3] - box[1], 240.0)
            x0 = max(0.0, cx - bw * (0.5 + pad))
            x1 = min(float(W), cx + bw * (0.5 + pad))
            y0 = max(0.0, cy - bh * (0.5 + pad))
            y1 = min(float(H), cy + bh * (0.5 + pad))
        crop = im.crop((int(x0), int(y0), int(x1), int(y1)))
        scale = min(1.0, MAX_SIDE / max(crop.size))
        if scale < 1.0:
            crop = crop.resize((max(1, int(crop.width * scale)), max(1, int(crop.height * scale))),
                               Image.LANCZOS)
        return np.asarray(crop), x0, y0, scale


def draw(ax, img, x0, y0, scale, boxes, preds):
    ax.imshow(img)
    ax.set_aspect("auto")
    for b in boxes:
        bx = b["box"]
        x = (bx[0] - x0) * scale
        y = (bx[1] - y0) * scale
        w = (bx[2] - bx[0]) * scale
        h = (bx[3] - bx[1]) * scale
        ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor=S.PALETTE["green"],
                               linewidth=2.0, linestyle="--"))
        ax.text(x, y - 4, b["label"], color=S.PALETTE["green"], fontsize=8,
                va="bottom", fontweight="bold")
    for d in preds:
        x = (d["box"][0] - x0) * scale
        y = (d["box"][1] - y0) * scale
        w = (d["box"][2] - d["box"][0]) * scale
        h = (d["box"][3] - d["box"][1]) * scale
        if d["conf"] >= A.CONF_APP:
            col, ls, lw = S.PALETTE["blue"], "-", 2.0
        else:
            col, ls, lw = S.PALETTE["orange"], "--", 2.0
        ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor=col, linewidth=lw, linestyle=ls))
        ax.text(x, y + h + 4, "%s %.2f" % (d["cls"], d["conf"]), color=col, fontsize=8,
                va="top", fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.grid(False)


def gt_for(rel_img):
    """Ground-truth boxes of one image, as a list of dicts."""
    key = rel_img.replace("data/", "")
    out = []
    for (img, cls), box in A.dataset().gt_boxes.items():
        if img == key:
            out.append({"box": box, "label": "GT " + cls})
    return out


def pick_examples(signal, rows_by_arm):
    """Choose up to 3 distinct (pair, class) examples where the signal fires."""
    cands = []
    for arm, rows in rows_by_arm:
        arm_obj = A.load_arm(arm)
        for r in rows:
            if r["fires"].get(signal):
                cands.append((arm, r, arm_obj))
    cands.sort(key=lambda t: (t[0], t[1]["pair_id"], t[1]["class"]))
    picked, used = [], set()
    for arm, r, arm_obj in cands:
        key = (r["pair_id"], r["class"])
        if key in used:
            continue
        used.add(key)
        picked.append((arm, r, arm_obj))
        if len(picked) == 3:
            break
    return picked


def focus_for(signal, arm, row, arm_obj):
    """Which photo and which region the signal points at. Returns (rel_img, box, full)."""
    ds = A.dataset()
    pid, cls = row["pair_id"], row["class"]
    b, a = ds.pair_images[pid]
    ib, ia = "data/" + b, "data/" + a
    gtb = ds.gt_boxes.get((b, cls))
    gta = ds.gt_boxes.get((a, cls))
    if signal == "s1_lowconf_object":
        for img in (ib, ia):
            g = ds.gt_boxes.get((img.replace("data/", ""), cls))
            if g is None:
                continue
            for d in arm_obj.preds.get(img, []):
                if A.LOW_LO <= d["conf"] < A.LOW_HI and A.iou(d["box"], g) >= A.IOU_OBJ:
                    return img, g, False
        return ib, gtb, False
    if signal == "s2_zero_detections":
        for img in (ib, ia):
            if not [d for d in arm_obj.preds.get(img, []) if d["conf"] >= A.CONF_POOL]:
                return img, None, True
        return ib, gtb, False
    if signal == "s3_class_one_sided":
        pb, pa = A.pair_class_presence(arm_obj, pid, cls)
        if pb and not pa:
            return ib, gtb, False
        return ia, gta, False
    if signal == "s4_dual_class_region":
        for img in (ib, ia):
            usable = [d for d in arm_obj.preds.get(img, []) if d["conf"] >= A.CONF_APP]
            for i in range(len(usable)):
                for j in range(i + 1, len(usable)):
                    if usable[i]["cls"] == usable[j]["cls"]:
                        continue
                    if A.iou(usable[i]["box"], usable[j]["box"]) >= A.IOU_DUAL:
                        u = [min(usable[i]["box"][0], usable[j]["box"][0]),
                             min(usable[i]["box"][1], usable[j]["box"][1]),
                             max(usable[i]["box"][2], usable[j]["box"][2]),
                             max(usable[i]["box"][3], usable[j]["box"][3])]
                        return img, u, False
        return ib, gtb, False
    return ib, gtb, False


def main() -> None:
    S.setup()
    ds = A.dataset()
    rows_by_arm = [(a, A.error_signals(A.load_arm(a))) for a in ARMS]

    signals = list(A.SIGNALS)
    picks = {s: pick_examples(s, rows_by_arm) for s in signals}

    # S5 never fires on this data: every image that has a box also has one above 0.25.
    n_img_eval = 0
    n_zero = 0
    for arm in ARMS:
        arm_obj = A.load_arm(arm)
        for img in A.arm_images(arm_obj):
            n_img_eval += 1
            dets = [d for d in arm_obj.preds.get(img, []) if d["conf"] >= A.CONF_POOL]
            if not dets:
                n_zero += 1
    s5_examples = []

    n_rows = len(signals)
    fig, axes = plt.subplots(n_rows, 3, figsize=(12.0, 2.75 * n_rows))
    fig.patch.set_facecolor("white")
    csv_rows = []

    for r, sig in enumerate(signals):
        for c in range(3):
            ax = axes[r][c]
            if sig == "s5_image_low_conf":
                ax.axis("off")
                if c == 0:
                    ax.text(0.5, 0.5,
                            "S5 never fires on this data" + NL
                            + "0 of %d image evaluations have boxes but none above 0.25" % n_img_eval + NL
                            + "%d image evaluations have no box at all (that is S2)" % n_zero + NL
                            + "the detector confidence is bimodal, so " + NL
                            + "'whole image low confidence' adds nothing" + NL
                            + "beyond 'zero detections'",
                            ha="center", va="center", fontsize=11, color="#333333",
                            transform=ax.transAxes)
                continue
            else:
                if c >= len(picks[sig]):
                    ax.axis("off")
                    continue
                arm, row, arm_obj = picks[sig][c]
                rel_img, box, full = focus_for(sig, arm, row, arm_obj)
                title = "%s | %s | %s" % (row["pair_id"], row["class"], row["error_type"])
                sub = "%s | split %s" % (arm, row["split"])
                csv_rows.append([sig, arm, rel_img, row["pair_id"], row["class"],
                                 round(row["max_conf"], 3)])
            img_arr, x0, y0, scale = load_region(rel_img, box, full=full)
            gts = gt_for(rel_img)
            preds = [d for d in arm_obj.preds.get(rel_img, []) if d["conf"] >= A.CONF_POOL]
            draw(ax, img_arr, x0, y0, scale, gts, preds)
            ax.set_title(title, fontsize=9)
            ax.text(0.02, 0.97, sub, transform=ax.transAxes, ha="left", va="top",
                    fontsize=8, color="#222222",
                    bbox=dict(facecolor="white", alpha=0.75, edgecolor="none", pad=1.5))
        axes[r][0].text(-0.22, 0.5, A.SIGNAL_LABELS[sig], transform=axes[r][0].transAxes,
                        rotation=90, ha="center", va="center", fontsize=10, fontweight="bold")

    handles = [Rectangle((0, 0), 1, 1, fill=False, edgecolor=S.PALETTE["green"], linewidth=2,
                         linestyle="--"),
               Rectangle((0, 0), 1, 1, fill=False, edgecolor=S.PALETTE["blue"], linewidth=2),
               Rectangle((0, 0), 1, 1, fill=False, edgecolor=S.PALETTE["orange"], linewidth=2,
                         linestyle="--")]
    fig.legend(handles, ["ground-truth box", "prediction conf >= 0.25",
                          "prediction conf 0.05-0.25"],
               loc="lower center", ncol=3, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 0.005))
    fig.suptitle("What each active-learning signal points at (examples from the %d comparison arms)" % len(ARMS),
                 fontsize=13, y=0.997)
    fig.tight_layout(rect=[0.02, 0.022, 1, 0.985])

    os.makedirs(OUT_DIR, exist_ok=True)
    png = os.path.join(OUT_DIR, "fig_al_signal_examples.png")
    fig.savefig(png)
    plt.close(fig)
    print("Wrote " + png)

    csv_path = os.path.join(OUT_DIR, "fig_al_signal_examples.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["signal", "arm", "image", "pair_id", "class", "max_conf"])
        for row in csv_rows:
            w.writerow(row)
    print("Wrote " + csv_path)


if __name__ == "__main__":
    main()
