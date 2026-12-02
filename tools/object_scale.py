#!/usr/bin/env python3
"""Measure the actual pixel width of the 6 object classes at different input resolutions.

Purpose: how large the input resolution imgsz should be depends on how many pixels an object keeps after scaling.
      This script converts every annotation box of every image to the target imgsz using the letterbox
      single-side ratio, reports the pixel-size distribution per class, and counts the small-object bins.

Scaling rule (same as the ultralytics letterbox):
    scale = imgsz / max(W, H)          # single-side ratio, the long side is scaled to imgsz
    box_width_px = box_width_normalized * W * scale

Outputs:
  analysis/object_scale.csv      statistics per class x per imgsz
  analysis/object_scale_raw.csv  raw per-box values (for plotting distributions)
"""
from __future__ import annotations

import argparse
import csv
import os
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset_format import CLASS_CN, CLASSES

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMGSZ_LIST = [640, 1280, 1600]
BINS = [(0, 8), (8, 16), (16, 24), (24, 32), (32, 64), (64, 10 ** 9)]
BIN_LABELS = ["<8px", "8-16px", "16-24px", "24-32px", "32-64px", ">64px"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="analysis")
    ap.add_argument("--split-manifest", default="splits/split.csv")
    args = ap.parse_args()
    os.chdir(ROOT)

    # Split of each image (by pair), used to tally train/val/test separately
    split_of_img: dict[str, str] = {}
    if os.path.exists(args.split_manifest):
        with open(args.split_manifest, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                for k in ("before", "after"):
                    fn = os.path.basename(r[k])
                    split_of_img[fn] = r["split"]

    from PIL import Image
    rows = []
    n_img = n_box = 0
    for group in sorted(os.listdir(os.path.join(args.data, "labels"))):
        ldir = os.path.join(args.data, "labels", group)
        idir = os.path.join(args.data, "images", group)
        if not os.path.isdir(ldir):
            continue
        for fn in sorted(os.listdir(ldir)):
            if not fn.endswith(".txt"):
                continue
            img = os.path.join(idir, fn[:-4] + ".jpg")
            if not os.path.exists(img):
                continue
            with Image.open(img) as im:
                W, H = im.size
            n_img += 1
            split = split_of_img.get(fn[:-4] + ".jpg", "unknown")
            for line in open(os.path.join(ldir, fn), encoding="utf-8"):
                line = line.strip()
                if not line:
                    continue
                p = line.split()
                cid = int(p[0])
                if cid >= len(CLASSES):
                    continue
                fw, fh = float(p[3]), float(p[4])     # normalized width/height
                rec = {"image": fn, "group": group, "split": split,
                       "class": CLASSES[cid], "class_cn": CLASS_CN[CLASSES[cid]],
                       "img_w": W, "img_h": H}
                for s in IMGSZ_LIST:
                    scale = s / max(W, H)
                    rec[f"w_{s}"] = round(fw * W * scale, 2)
                    rec[f"h_{s}"] = round(fh * H * scale, 2)
                    # Short side: for slender objects (the pen) the short side, not the width, is the real bottleneck
                    rec[f"short_{s}"] = round(min(fw * W, fh * H) * scale, 2)
                rows.append(rec)
                n_box += 1

    print(f"Scanned {n_img} images, {n_box} boxes")

    # ---- Summary table ----
    os.makedirs(args.out, exist_ok=True)
    out_rows = []
    for cls in CLASSES:
        sub = [r for r in rows if r["class"] == cls]
        if not sub:
            continue
        orig_w = [r["img_w"] for r in sub]
        # Original pixel width (normalized width * that image's width)
        raw_w = []
        for r in sub:
            raw_w.append(r["w_640"] / (640 / max(r["img_w"], r["img_h"])))
        for s in IMGSZ_LIST:
            ws = sorted(r[f"w_{s}"] for r in sub)
            n = len(ws)
            bins = {lab: 0 for lab in BIN_LABELS}
            for w in ws:
                for (lo, hi), lab in zip(BINS, BIN_LABELS):
                    if lo <= w < hi:
                        bins[lab] += 1
                        break
            out_rows.append({
                "class": cls, "class_cn": CLASS_CN[cls], "imgsz": s, "n_boxes": n,
                "w_median": round(st.median(ws), 1),
                "w_p05": round(ws[int(n * 0.05)], 1),
                "w_p95": round(ws[min(n - 1, int(n * 0.95))], 1),
                "w_min": round(min(ws), 1),
                "w_max": round(max(ws), 1),
                **{f"n_{lab.replace('-', '_').replace('<', 'lt').replace('>', 'gt')}": v
                   for lab, v in bins.items()},
                "pct_lt16": round(sum(1 for w in ws if w < 16) / n * 100, 1),
                "pct_lt32": round(sum(1 for w in ws if w < 32) / n * 100, 1),
                "short_median": round(st.median(sorted(r[f"short_{s}"] for r in sub)), 1),
                "short_min": round(min(r[f"short_{s}"] for r in sub), 1),
            })
    # All classes pooled
    for s in IMGSZ_LIST:
        ws = sorted(r[f"w_{s}"] for r in rows)
        n = len(ws)
        bins = {lab: 0 for lab in BIN_LABELS}
        for w in ws:
            for (lo, hi), lab in zip(BINS, BIN_LABELS):
                if lo <= w < hi:
                    bins[lab] += 1
                    break
        out_rows.append({
            "class": "ALL", "class_cn": "全部", "imgsz": s, "n_boxes": n,
            "w_median": round(st.median(ws), 1),
            "w_p05": round(ws[int(n * 0.05)], 1),
            "w_p95": round(ws[min(n - 1, int(n * 0.95))], 1),
            "w_min": round(min(ws), 1), "w_max": round(max(ws), 1),
            **{f"n_{lab.replace('-', '_').replace('<', 'lt').replace('>', 'gt')}": v
               for lab, v in bins.items()},
            "pct_lt16": round(sum(1 for w in ws if w < 16) / n * 100, 1),
            "pct_lt32": round(sum(1 for w in ws if w < 32) / n * 100, 1),
            "short_median": round(st.median(sorted(r[f"short_{s}"] for r in rows)), 1),
            "short_min": round(min(r[f"short_{s}"] for r in rows), 1),
        })

    cols = list(out_rows[0].keys())
    with open(os.path.join(args.out, "object_scale.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(out_rows)
    with open(os.path.join(args.out, "object_scale_raw.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # ---- Console summary ----
    print("\n=== Median input width per class (p05~p95) ===")
    hdr = f"{'class':<6}" + "".join(f"{s:>22}" for s in IMGSZ_LIST)
    print(hdr)
    for cls in CLASSES:
        line = f"{CLASS_CN[cls]:<6}"
        for s in IMGSZ_LIST:
            r = next(x for x in out_rows if x["class"] == cls and x["imgsz"] == s)
            line += f"{r['w_median']:>7.0f} ({r['w_p05']:.0f}~{r['w_p95']:.0f})".rjust(22)
        print(line)
    print()
    print("=== Short-side median (the real bottleneck for slender objects) and tau pixel budget ===")
    print(f"{'class':<6}" + "".join(f"{s:>18}" for s in IMGSZ_LIST))
    for cls in CLASSES:
        line = f"{CLASS_CN[cls]:<6}"
        for s in IMGSZ_LIST:
            r = next(x for x in out_rows if x["class"] == cls and x["imgsz"] == s)
            line += f"{r['short_median']:>7.0f} / min{r['short_min']:.0f}".rjust(18)
        print(line)
    # tau converted to model input pixels: image 4:3 -> diagonal/long side = 1.25
    print("  tau budget" + "".join(f"{0.03*1.25*s:>18.1f}" for s in IMGSZ_LIST) + "   (center-error budget implied by tau=0.03)")
    print()
    print("=== Small-object share (<16px / <32px) ===")
    for s in IMGSZ_LIST:
        r = next(x for x in out_rows if x["class"] == "ALL" and x["imgsz"] == s)
        print(f"  imgsz={s:5d}: <16px {r['pct_lt16']:5.1f}%   <32px {r['pct_lt32']:5.1f}%   "
              f"median {r['w_median']:.0f}px  min {r['w_min']:.0f}px")
    print(f"\n-> {args.out}/object_scale.csv")
    print(f"-> {args.out}/object_scale_raw.csv")


if __name__ == "__main__":
    main()
