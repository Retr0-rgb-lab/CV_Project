#!/usr/bin/env python3
"""Audit the ground-truth boxes for physically impossible overlaps.

Why this exists
---------------
Two boxes of *different* classes cannot describe the same physical object.
If the keyboard box and the laptop box overlap by 30% or more, at least one of
them is wrong. Such an error is invisible to the label-jitter metric (which
only compares before/after of the *same* class) but it actively teaches the
detector that "keyboard area is also a laptop" -- which shows up later as
class confusion and missed detections.

This is the first output of the "model-assisted QC" direction: a purely
geometric check that needs no model and no GPU, and that catches annotation
errors the jitter metric cannot.

Inputs
------
    annotations/events.csv   derived ground-truth event table (per pair/class)

Outputs
-------
    stdout                  human-readable report
    --out                   CSV of the offending overlaps
    --min-iou               overlap threshold (default 0.3)

Usage
-----
    python3 tools/audit_gt_overlap.py
    python3 tools/audit_gt_overlap.py --out analysis/label_audit/gt_overlap.csv
"""
from __future__ import annotations

import argparse
import collections
import csv
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def box_iou(a: list[float], b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / ua if ua > 0 else 0.0


def load_events(path: str) -> dict:
    """Return {(pair_id, side): {class: [x1,y1,x2,y2]}} plus pair -> group."""
    boxes: dict = collections.defaultdict(dict)
    group: dict = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            group[r["pair_id"]] = r["group"]
            for side in ("before", "after"):
                raw = r.get(f"bbox_{side}") or ""
                if raw:
                    boxes[(r["pair_id"], side)][r["class"]] = [float(v) for v in raw.split(";")]
    return boxes, group


def find_overlaps(boxes: dict, min_iou: float) -> list[dict]:
    hits = []
    for (pair_id, side), classes in boxes.items():
        names = list(classes)
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = names[i], names[j]
                v = box_iou(classes[a], classes[b])
                if v >= min_iou:
                    hits.append({
                        "pair_id": pair_id, "side": side,
                        "class_a": a, "class_b": b, "iou": round(v, 4),
                        "box_a": ";".join(str(x) for x in classes[a]),
                        "box_b": ";".join(str(x) for x in classes[b]),
                    })
    return sorted(hits, key=lambda h: -h["iou"])


def main() -> None:
    ap = argparse.ArgumentParser(description="Audit GT boxes for impossible cross-class overlaps")
    ap.add_argument("--events", default=os.path.join(REPO, "annotations", "events.csv"))
    ap.add_argument("--min-iou", type=float, default=0.3,
                    help="minimum IoU to report (default 0.3)")
    ap.add_argument("--out", help="write the offending overlaps to this CSV")
    args = ap.parse_args()

    if not os.path.exists(args.events):
        raise SystemExit(f"not found: {args.events}")
    boxes, group = load_events(args.events)
    hits = find_overlaps(boxes, args.min_iou)

    print(f"Cross-class GT box overlaps with IoU >= {args.min_iou}: {len(hits)} found")
    if not hits:
        print("OK - no physically impossible overlaps")
        return

    by_group = collections.Counter()
    by_pair = collections.Counter()
    by_pairclass = collections.Counter()
    for h in hits:
        by_group[group[h["pair_id"]]] += 1
        by_pair[h["pair_id"]] += 1
        by_pairclass[tuple(sorted((h["class_a"], h["class_b"])))] += 1

    print("\nBy group:")
    for g, n in by_group.most_common():
        print(f"  {g:<6}{n:>4}")
    print("\nBy class pair:")
    for k, n in by_pairclass.most_common():
        print(f"  {' vs '.join(k):<32}{n:>4}")
    print("\nAffected pairs: " + ", ".join(sorted(by_pair)))
    print("\nDetails:")
    for h in hits:
        print(f"  {h['pair_id']:<10}{h['side']:<8}{h['class_a']:<12}vs {h['class_b']:<12}"
              f"IoU={h['iou']:.3f}  group={group[h['pair_id']]}")

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        cols = ["pair_id", "side", "class_a", "class_b", "iou", "box_a", "box_b"]
        with open(args.out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for h in hits:
                h["group"] = group[h["pair_id"]]
                w.writerow({k: h[k] for k in cols})
        print(f"\nWritten: {os.path.relpath(args.out, REPO)}")


if __name__ == "__main__":
    main()
