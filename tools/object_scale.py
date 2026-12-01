#!/usr/bin/env python3
"""统计 6 类物体在不同输入分辨率下的实际像素宽度。

用途: 输入分辨率 imgsz 该定多大, 取决于物体缩放后还剩多少像素。
      本脚本把每张图的每个标注框按 letterbox 单边比换算到目标 imgsz,
      统计各类物体的像素尺寸分布, 并给出小目标分档计数。

缩放规则(与 ultralytics letterbox 一致):
    scale = imgsz / max(W, H)          # 单边比, 长边缩到 imgsz
    框宽_px = 框宽_归一化 × W × scale

输出:
  analysis/object_scale.csv      每类 × 每个 imgsz 的统计
  analysis/object_scale_raw.csv  每个框的原始数值(便于画分布图)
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

    # 每张图所属 split(按 pair), 用于分别统计 train/val/test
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
                fw, fh = float(p[3]), float(p[4])     # 归一化宽高
                rec = {"image": fn, "group": group, "split": split,
                       "class": CLASSES[cid], "class_cn": CLASS_CN[CLASSES[cid]],
                       "img_w": W, "img_h": H}
                for s in IMGSZ_LIST:
                    scale = s / max(W, H)
                    rec[f"w_{s}"] = round(fw * W * scale, 2)
                    rec[f"h_{s}"] = round(fh * H * scale, 2)
                    # 短边: 细长物体(笔)的真正瓶颈是短边而非宽度
                    rec[f"short_{s}"] = round(min(fw * W, fh * H) * scale, 2)
                rows.append(rec)
                n_box += 1

    print(f"扫描 {n_img} 张图, {n_box} 个框")

    # ---- 汇总表 ----
    os.makedirs(args.out, exist_ok=True)
    out_rows = []
    for cls in CLASSES:
        sub = [r for r in rows if r["class"] == cls]
        if not sub:
            continue
        orig_w = [r["img_w"] for r in sub]
        # 原始像素宽度(用归一化宽 × 该图宽)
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
    # 全体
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

    # ---- 控制台摘要 ----
    print("\n=== 各类物体输入宽度中位数(p05~p95) ===")
    hdr = f"{'类别':<6}" + "".join(f"{s:>22}" for s in IMGSZ_LIST)
    print(hdr)
    for cls in CLASSES:
        line = f"{CLASS_CN[cls]:<6}"
        for s in IMGSZ_LIST:
            r = next(x for x in out_rows if x["class"] == cls and x["imgsz"] == s)
            line += f"{r['w_median']:>7.0f} ({r['w_p05']:.0f}~{r['w_p95']:.0f})".rjust(22)
        print(line)
    print()
    print("=== 短边中位(细长物体的真实瓶颈) 与 τ 像素预算 ===")
    print(f"{'类别':<6}" + "".join(f"{s:>18}" for s in IMGSZ_LIST))
    for cls in CLASSES:
        line = f"{CLASS_CN[cls]:<6}"
        for s in IMGSZ_LIST:
            r = next(x for x in out_rows if x["class"] == cls and x["imgsz"] == s)
            line += f"{r['short_median']:>7.0f} / min{r['short_min']:.0f}".rjust(18)
        print(line)
    # τ 折算到模型输入像素: 图像 4:3 -> 对角线/长边 = 1.25
    print("  τ预算" + "".join(f"{0.03*1.25*s:>18.1f}" for s in IMGSZ_LIST) + "   (τ=0.03 换算的中心误差上限)")
    print()
    print("=== 小目标占比(<16px / <32px) ===")
    for s in IMGSZ_LIST:
        r = next(x for x in out_rows if x["class"] == "ALL" and x["imgsz"] == s)
        print(f"  imgsz={s:5d}: <16px {r['pct_lt16']:5.1f}%   <32px {r['pct_lt32']:5.1f}%   "
              f"中位 {r['w_median']:.0f}px  最小 {r['w_min']:.0f}px")
    print(f"\n-> {args.out}/object_scale.csv")
    print(f"-> {args.out}/object_scale_raw.csv")


if __name__ == "__main__":
    main()
