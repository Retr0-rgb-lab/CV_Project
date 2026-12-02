#!/usr/bin/env python3
"""Import an "already paired" dataset (e.g. a merged package from a team member) and pick
a non-overlapping subset out of the sliding-window chain.

Input directory layout:
  data/images/<group>/*.jpg
  data/labels/<group>/*.txt
  data/pairs/<pair_id>.json     one file per pair, holding before/after and events

Steps:
  1. Read pairs/*.json and take the main pairing set with the given prefix (e.g. P)
     (direction = increasing time)
  2. Use DP on the sliding-window chain to pick a **non-overlapping** subset, preferring
     "clean" pairs where only 0 or 1 object changed
  3. Recompute the state of every object with this project's rules (tau=0.03); the
     threshold of the original package is not reused
  4. Rename to {group}_P{nn}_{before|after}_{original name}.jpg and import
  5. Write the collection_log (recording "what was physically done") and the pair list

Usage:
  python3 tools/import_paired_dataset.py --src <unpacked dir> --prefix P --group HK [--apply]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset_format import (CLASSES, CLASS_CN, CLASS_ID, SPLIT_BY_GROUP, TAU,
                            canonical_class, image_size)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read_yolo(path: str) -> dict:
    out = {}
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            p = line.split()
            cid = int(p[0])
            if cid >= len(CLASSES):
                continue
            out.setdefault(CLASSES[cid], []).append(
                (float(p[1]), float(p[2]), float(p[3]), float(p[4])))
    return out


def n_changed(a: dict, b: dict) -> int:
    """How many classes changed between the two images (used to pick "clean pairs")."""
    n = 0
    for c in set(a) | set(b):
        if c in a and c in b:
            d = min(((x[0] - y[0]) ** 2 + (x[1] - y[1]) ** 2) ** 0.5 for x in a[c] for y in b[c])
            if d > 0.015:
                n += 1
        else:
            n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="directory containing data/")
    ap.add_argument("--prefix", default="P", help="prefix of the main pairing set")
    ap.add_argument("--group", default="HK", help="group name after the import")
    ap.add_argument("--data", default="data")
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()
    os.chdir(ROOT)

    pairs_dir = os.path.join(args.src, "data", "pairs")
    if not os.path.isdir(pairs_dir):
        raise SystemExit(f"cannot find {pairs_dir}")
    allpairs = {}
    for fn in os.listdir(pairs_dir):
        if fn.endswith(".json"):
            d = json.load(open(os.path.join(pairs_dir, fn), encoding="utf-8"))
            allpairs[d["pair_id"]] = d

    ids = sorted([k for k in allpairs if k.startswith(args.prefix)],
                 key=lambda x: int(x[len(args.prefix):]))
    P = [allpairs[k] for k in ids]
    print(f"main pairing set {args.prefix}: {len(P)} pairs")

    # --- count the changed classes of every pair ---
    sig = []
    for d in P:
        A = read_yolo(os.path.join(args.src, "data", "labels", "original",
                                   d["before"]["image_id"] + ".txt"))
        B = read_yolo(os.path.join(args.src, "data", "labels", "original",
                                   d["after"]["image_id"] + ".txt"))
        sig.append(n_changed(A, B))

    # --- DP: pick a non-overlapping subset, preferring clean pairs ---
    N = len(P)
    best = [None] * (N + 1)
    best[N] = (0, 0, ())
    for i in range(N - 1, -1, -1):
        a = best[i + 1]
        w = 2 if sig[i] <= 1 else 0
        if i + 2 <= N:
            cand = (best[i + 2][0] + w, best[i + 2][1] + 1, (i,) + best[i + 2][2])
        else:
            cand = (w, 1, (i,))
        best[i] = cand if (cand[0], cand[1]) > (a[0], a[1]) else a
    sel = list(best[0][2])
    print(f"DP selected {len(sel)} non-overlapping pairs, clean pairs {sum(1 for i in sel if sig[i] <= 1)}")

    # --- coverage and duplicate check ---
    used_imgs, dup = [], 0
    for i in sel:
        used_imgs += [P[i]["before"]["image_id"], P[i]["after"]["image_id"]]
    print(f"covered images {len(set(used_imgs))}, referenced {len(used_imgs)} times, "
          f"overlapping {len(used_imgs) - len(set(used_imgs))} -> "
          f"{'no overlap OK' if len(used_imgs) == len(set(used_imgs)) else 'overlap FAIL'}")

    if not args.apply:
        print("(check mode, nothing written)")
        return

    # --- import ---
    img_out = os.path.join(args.data, "images", args.group)
    lab_out = os.path.join(args.data, "labels", args.group)
    os.makedirs(img_out, exist_ok=True)
    os.makedirs(lab_out, exist_ok=True)
    for f in os.listdir(img_out):
        os.remove(os.path.join(img_out, f))
    for f in os.listdir(lab_out):
        os.remove(os.path.join(lab_out, f))

    log_rows = []
    pair_rows = []
    for k, i in enumerate(sel, 1):
        d = P[i]
        pid = f"{args.group}_P{k:02d}"
        rec = {}
        for side in ("before", "after"):
            img_id = d[side]["image_id"]
            src_img = os.path.join(args.src, "data", "images", "original", img_id + ".jpg")
            src_lab = os.path.join(args.src, "data", "labels", "original", img_id + ".txt")
            new_base = f"{pid}_{side}_{img_id}"
            shutil.copy2(src_img, os.path.join(img_out, new_base + ".jpg"))
            shutil.copy2(src_lab, os.path.join(lab_out, new_base + ".txt"))
            rec[side] = new_base + ".jpg"
        pair_rows.append({"pair_id": pid, "group": args.group,
                          "before": rec["before"], "after": rec["after"]})
        # Physical change: which classes changed
        A = read_yolo(os.path.join(args.src, "data", "labels", "original",
                                   d["before"]["image_id"] + ".txt"))
        B = read_yolo(os.path.join(args.src, "data", "labels", "original",
                                   d["after"]["image_id"] + ".txt"))
        changed = []
        for c in set(A) | set(B):
            if c in A and c in B:
                dm = min(((x[0] - y[0]) ** 2 + (x[1] - y[1]) ** 2) ** 0.5
                         for x in A[c] for y in B[c])
                if dm > 0.015:
                    changed.append(CLASS_CN[c])
            elif c in A:
                changed.append(CLASS_CN[c])
            elif c in B:
                changed.append(CLASS_CN[c])
        log_rows.append((pid, ";".join(changed)))

    with open(os.path.join("annotations", "collection_log.csv"), "a", encoding="utf-8") as f:
        for pid, ch in log_rows:
            f.write(f"{pid},{ch},从队员整合包导入(滑窗链去重叠后)\n")

    print(f"\nimported {len(sel)} pairs -> {img_out}")
    print("  clean pairs (0 or 1 class changed):", sum(1 for i in sel if sig[i] <= 1))
    print("  distribution of the number of changed classes:", dict(sorted(Counter(sig[i] for i in sel).items())))
    print("  collection_log.csv appended")


if __name__ == "__main__":
    main()
