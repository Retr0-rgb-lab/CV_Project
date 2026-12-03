#!/usr/bin/env python3
"""Report ground-truth boxes of different classes that overlap heavily.

Why this exists
---------------
The label-jitter metric only compares the before/after boxes of the *same*
class, so it cannot see two different classes being annotated onto the same
physical region. Overlapping boxes of different classes are worth a look --
but they are NOT automatically wrong, and this script must not claim they are.

Why they are often legitimate
-----------------------------
On a desk, objects overlap all the time:
  - a wireless keyboard lies ON TOP of a closed laptop -> the two boxes
    overlap heavily while both annotations are correct (measured on
    HK_P19 / HK_P20 / HK_P40 / HK_P41 / HK_P42, all verified by eye);
  - a laptop *contains* its own keyboard -> the boxes are nested by
    construction (a fully contained box is a different situation from a
    partial overlap).

So the output of this script is a **review list**, not a verdict. Each hit is
classified as
  nested   -- one box fully inside the other: usually legitimate (an object
              and one of its parts);
  overlap  -- partial overlap: the usual cause is objects stacked on a desk;
              **also** the signature of one annotation being drawn onto
              another object, so it does need a human look.

Inputs
------
    annotations/events.csv   derived ground-truth event table (per pair/class)

Outputs
-------
    stdout                  report with the two classes above
    --out                   CSV of the overlaps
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


def is_nested(a: list[float], b: list[float], tol: float = 2.0) -> bool:
    """True when box `a` lies (almost) completely inside box `b`."""
    return (a[0] >= b[0] - tol and a[1] >= b[1] - tol
            and a[2] <= b[2] + tol and a[3] <= b[3] + tol)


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
                    kind = "nested" if (is_nested(classes[a], classes[b])
                                        or is_nested(classes[b], classes[a])) else "overlap"
                    hits.append({
                        "pair_id": pair_id, "side": side,
                        "class_a": a, "class_b": b, "iou": round(v, 4), "kind": kind,
                        "box_a": ";".join(str(x) for x in classes[a]),
                        "box_b": ";".join(str(x) for x in classes[b]),
                    })
    return sorted(hits, key=lambda h: -h["iou"])


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Report cross-class GT box overlaps (a REVIEW list, not a verdict)")
    ap.add_argument("--events", default=os.path.join(REPO, "annotations", "events.csv"))
    ap.add_argument("--min-iou", type=float, default=0.3,
                    help="minimum IoU to report (default 0.3)")
    ap.add_argument("--out", help="write the overlaps to this CSV")
    args = ap.parse_args()

    if not os.path.exists(args.events):
        raise SystemExit(f"not found: {args.events}")
    boxes, group = load_events(args.events)
    hits = find_overlaps(boxes, args.min_iou)

    print(f"Cross-class GT box overlaps with IoU >= {args.min_iou}: {len(hits)} found")
    print("NOTE: objects on a desk may legitimately overlap (one lying on another, "
          "or one containing another). This is a REVIEW list, not a list of errors.")
    if not hits:
        print("OK - no cross-class overlaps")
        return

    by_kind = collections.Counter(h["kind"] for h in hits)
    by_group = collections.Counter(group[h["pair_id"]] for h in hits)
    by_pair = collections.Counter(h["pair_id"] for h in hits)
    by_pairclass = collections.Counter(tuple(sorted((h["class_a"], h["class_b"]))) for h in hits)

    print("\nBy kind (nested = one box inside the other, usually an object and its part):")
    for k, n in by_kind.most_common():
        print(f"  {k:<10}{n:>4}")
    print("\nBy group:")
    for g, n in by_group.most_common():
        print(f"  {g:<10}{n:>4}")
    print("\nBy class pair:")
    for k, n in by_pairclass.most_common():
        print(f"  {' vs '.join(k):<32}{n:>4}")
    print("\nPairs to look at: " + ", ".join(f"{p}({n})" for p, n in by_pair.most_common()))
    print("\nDetails:")
    for h in hits:
        print(f"  {h['pair_id']:<10}{h['side']:<8}{h['class_a']:<12}vs {h['class_b']:<12}"
              f"IoU={h['iou']:.3f}  {h['kind']}  group={group[h['pair_id']]}")

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        cols = ["pair_id", "side", "class_a", "class_b", "iou", "kind", "box_a", "box_b"]
        with open(args.out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for h in hits:
                h["group"] = group[h["pair_id"]]
                w.writerow({k: h[k] for k in cols})
        print(f"\nWritten: {os.path.relpath(args.out, REPO)}")


if __name__ == "__main__":
    main()
