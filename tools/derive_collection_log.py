#!/usr/bin/env python3
"""Derive the collection log automatically from the annotation boxes (which classes changed
in each pair) and append it to collection_log.csv.

Criterion (independent of label noise, it only uses the relative relation between objects):
  for each pair take the d of all classes present in both images and compute the median m;
  a changed class is one with d > max(0.006, 2.5 * m).
  The median doubles as the criterion for "did the camera move": a large m means the whole
  frame is moving.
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
    """Returns {class: d}"""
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
    print(f"deriving the collection log of {len(pairs)} pairs")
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
        # Added / removed classes also count as "changed"
        for c in set(A) - set(B):
            changed.append(c)
        for c in set(B) - set(A):
            changed.append(c)
        ch = ";".join(sorted({CLASS_CN[c] for c in changed}))
        rows.append((p["pair_id"], ch, f"自动推导(相机残差中位 {m:.4f})"))
        print(f"  {p['pair_id']:9s} changed: {ch or 'none'}   [camera residual median {m:.4f}]")

    if not args.apply:
        print("(check mode, nothing written)")
        return
    with open(args.log, "a", encoding="utf-8") as f:
        for pid, ch, note in rows:
            f.write(f"{pid},{ch},{note}\n")
    print(f"\nappended {len(rows)} rows -> {args.log}")


if __name__ == "__main__":
    main()
