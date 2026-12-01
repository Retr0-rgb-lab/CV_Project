#!/usr/bin/env python3
"""去除标签文件里的同类重复框。

背景: 组员 ck 的 Roboflow 导出里, 每个物体被标了两次(一次贴合、一次略松),
      同类框对的 IoU 中位 0.987, 全部 > 0.75, 无一例是真正的不同实例。
      YOLO 训练会把这两行当成两个实例, 相当于教检测器重复输出同一个物体。

规则: 同类别、IoU > --iou 阈值 时只保留第一个出现的框。
      不同类别的框一律保留(遮挡关系下的同名不同物是合法的)。

用法:
  python3 tools/dedup_labels.py --data data --apply
  python3 tools/dedup_labels.py --data data          # 只检查不写入
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset_format import CLASSES

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / ua if ua > 0 else 0.0


def to_xyxy(parts, W, H):
    _, cx, cy, w, h = parts[:5]
    cx, cy, w, h = float(cx), float(cy), float(w), float(h)
    return ((cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--iou", type=float, default=0.7)
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--out", default="analysis/label_dedup.json")
    args = ap.parse_args()
    os.chdir(ROOT)

    report = []
    n_removed = n_files = 0
    for group in sorted(os.listdir(os.path.join(args.data, "labels"))):
        gdir = os.path.join(args.data, "labels", group)
        if not os.path.isdir(gdir):
            continue
        for fn in sorted(os.listdir(gdir)):
            if not fn.endswith(".txt"):
                continue
            path = os.path.join(gdir, fn)
            lines = [l for l in open(path, encoding="utf-8").read().split("\n") if l.strip()]
            if not lines:
                continue
            img = os.path.join(args.data, "images", group, fn[:-4] + ".jpg")
            if not os.path.exists(img):
                continue
            from PIL import Image
            with Image.open(img) as im:
                W, H = im.size
            kept, dropped = [], []
            for l in lines:
                parts = l.split()
                cls = int(parts[0])
                box = to_xyxy(parts, W, H)
                dup = False
                for k in kept:
                    if int(k.split()[0]) == cls and iou(to_xyxy(k.split(), W, H), box) > args.iou:
                        dup = True
                        break
                (dropped if dup else kept).append(l)
            if dropped:
                n_removed += len(dropped)
                n_files += 1
                report.append({"group": group, "file": fn, "before": len(lines),
                               "after": len(kept), "dropped": len(dropped)})
                if args.apply:
                    backup = path + ".dup"
                    if not os.path.exists(backup):
                        shutil.copy2(path, backup)
                    with open(path, "w", encoding="utf-8") as f:
                        f.write("\n".join(kept) + "\n")

    print(f"同类重复框(IoU > {args.iou}): {n_removed} 个, 分布在 {n_files} 个标签文件")
    for r in report[:10]:
        print(f"  {r['group']}/{r['file']}: {r['before']} -> {r['after']} 行")
    if len(report) > 10:
        print(f"  ... 其余 {len(report)-10} 个文件")
    if report and not args.apply:
        print("(检查模式, 未写入)")
    elif report:
        print("原文件已备份为 *.txt.dup")
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"iou_threshold": args.iou, "files_changed": n_files,
                   "boxes_removed": n_removed, "detail": report},
                  f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
