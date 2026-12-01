#!/usr/bin/env python3
"""从标注框自动推导采集日志(每个 pair 里哪些类别发生了变化), 并追加进 collection_log.csv。

判据(与标签噪声无关, 只用物体间的相对关系):
  对每个 pair, 取所有"两图都有"的类别的 d, 算中位数 m;
  变化类 = d > max(0.006, 2.5 * m) 的类别。
  中位数同时充当"相机是否移动"的判据: m 很大说明整幅画面在动。
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_changes import build_pairs
from dataset_format import CLASS_CN, CLASSES, read_yolo

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def pair_displacements(before_lab, after_lab, aspect):
    """返回 {class: d}"""
    out = {}
    for c in set(before_lab) & set(after_lab):
        dx = after_lab[c][0]["cx"] - before_lab[c][0]["cx"]
        dy = after_lab[c][0]["cy"] - before_lab[c][0]["cy"]
        d = math.hypot(dx, dy * aspect) / math.sqrt(1 + aspect ** 2)
        out[c] = d
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--groups", default="G6,G7,G8,G9,G10")
    ap.add_argument("--log", default="annotations/collection_log.csv")
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()
    os.chdir(ROOT)

    from PIL import Image
    groups = args.groups.split(",")
    pairs = [p for p in build_pairs(args.data) if p["group"] in groups]

    existing = set()
    if os.path.exists(args.log):
        with open(args.log, encoding="utf-8") as f:
            existing = {r["pair_id"] for r in csv.DictReader(f)}

    rows = []
    print(f"推导 {len(pairs)} 个 pair 的采集日志")
    for p in pairs:
        if p["pair_id"] in existing:
            continue
        W, H = Image.open(p["before_path"]).size
        aspect = H / W
        A = read_yolo(p["before_path"].replace("/images/", "/labels/").replace(".jpg", ".txt"))
        B = read_yolo(p["after_path"].replace("/images/", "/labels/").replace(".jpg", ".txt"))
        ds = pair_displacements(A, B, aspect)
        if ds:
            m = sorted(ds.values())[len(ds) // 2]
            thr = max(0.006, 2.5 * m)
            changed = [c for c, v in ds.items() if v > thr]
        else:
            m = 0.0
            changed = []
        # 新增/移除的类别也算"发生了变化"
        for c in set(A) - set(B):
            changed.append(c)
        for c in set(B) - set(A):
            changed.append(c)
        ch = ";".join(sorted({CLASS_CN[c] for c in changed}))
        rows.append((p["pair_id"], ch, f"自动推导(相机残差中位 {m:.4f})"))
        print(f"  {p['pair_id']:9s} 变化: {ch or '无'}   [相机残差中位 {m:.4f}]")

    if not args.apply:
        print("(检查模式, 未写入)")
        return
    with open(args.log, "a", encoding="utf-8") as f:
        for pid, ch, note in rows:
            f.write(f"{pid},{ch},{note}\n")
    print(f"\n追加 {len(rows)} 行 -> {args.log}")


if __name__ == "__main__":
    main()
