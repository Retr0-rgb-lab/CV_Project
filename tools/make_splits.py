#!/usr/bin/env python3
"""Split train/val/test by capture group, with completeness and coverage checks.

Principles (matching the spec requirements):
  - the splitting unit is the capture group; pairs of one group are never split apart
  - the same image must not appear in two splits
  - every split must cover all 6 classes and all 4 states
  - the ratio target is 60/20/20; group integrity comes before an exact ratio

The HK group comes from a burst chain and is cut into several capture groups at a
"reset" (>=4 classes changing at once).

Usage: python3 tools/make_splits.py [--apply]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import math
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_changes import build_pairs
from dataset_format import CLASSES, CLASS_CN, read_yolo

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TARGET = {"train": 0.60, "val": 0.20, "test": 0.20}
RESET_THRESH = 4          # >=4 classes changing at once -> treat it as a reset, cut the capture group


def group_of(pairs, events_by_pair, boxes_by_img):
    """Group the pairs into capture groups."""
    groups = defaultdict(list)
    for p in pairs:
        groups[p["group"]].append(p)

    out = []
    for g, ps in groups.items():
        ps.sort(key=lambda p: p["pair_id"])
        if g != "HK":
            out.append((f"{g}", ps))          # each of G1..G5 is one capture group
            continue
        # HK: cut the sequence into segments at resets
        seg = [ps[0]]
        segs = []
        for i in range(len(ps) - 1):
            a_img = ps[i]["after"]
            b_img = ps[i + 1]["before"]
            A = boxes_by_img.get(a_img, {})
            B = boxes_by_img.get(b_img, {})
            n = 0
            for c in set(A) | set(B):
                if c in A and c in B:
                    d = min(((x["cx"] - y["cx"]) ** 2 + (x["cy"] - y["cy"]) ** 2) ** 0.5
                            for x in A[c] for y in B[c])
                    if d > 0.015:
                        n += 1
                else:
                    n += 1
            if n >= RESET_THRESH:      # reset happened -> close the current segment, the next pair starts a new one
                segs.append(seg)
                seg = []
            seg.append(ps[i + 1])
        segs.append(seg)
        for k, s in enumerate(segs, 1):
            out.append((f"{g}_c{k}", s))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--drop-mixed", default="analysis/excluded_pairs.csv",
                    help="list of excluded pairs (written to this file)")
    args = ap.parse_args()
    os.chdir(ROOT)

    pairs = build_pairs(args.data)
    events = list(csv.DictReader(open("annotations/events.csv", encoding="utf-8")))
    ev_by_pair = defaultdict(list)
    for e in events:
        ev_by_pair[e["pair_id"]].append(e)

    # Load the labels (used for the segment cut decision)
    boxes = {}
    for g in os.listdir(os.path.join(args.data, "labels")):
        gd = os.path.join(args.data, "labels", g)
        if not os.path.isdir(gd):
            continue
        for fn in sorted(os.listdir(gd)):
            if not fn.endswith(".txt"):
                continue
            boxes[fn[:-4] + ".jpg"] = read_yolo(os.path.join(gd, fn))

    # QC: exclude pairs whose before/after resolutions differ
    # The spec requires "unchanged camera position, orientation, framing, and image dimensions";
    # a pair shot with another device changed both the camera position and the resolution:
    # the median residual of static objects is 27px (only 8px at equal resolution), so it is non-compliant
    from PIL import Image
    excluded = []
    keep = []
    for p in pairs:
        try:
            sb = Image.open(p["before_path"]).size
            sa = Image.open(p["after_path"]).size
        except Exception:
            keep.append(p)
            continue
        if sb != sa:
            excluded.append((p, sb, sa))
        else:
            keep.append(p)
    if excluded:
        print(f"QC excluded {len(excluded)} pairs (before/after resolution differs -> the camera position also changed):")
        for p, sb, sa in excluded[:6]:
            print(f"    {p['pair_id']}: {sb} vs {sa}")
        if len(excluded) > 6:
            print(f"    ... and {len(excluded)-6} more")
    pairs = keep

    # Exclude pairs with a hand in frame (spec: avoid identifiable people)
    hand_pairs = set()
    hp = "analysis/hand_pairs.txt"
    if os.path.exists(hp):
        hand_pairs = {l.strip() for l in open(hp, encoding="utf-8") if l.strip()}
    if hand_pairs:
        n0 = len(pairs)
        pairs = [p for p in pairs if p["pair_id"] not in hand_pairs]
        print(f"QC excluded {n0 - len(pairs)} pairs (a hand was detected in frame): {sorted(hand_pairs)}")

    groups = group_of(pairs, ev_by_pair, boxes)

    # Annotation jitter: the d of the least-moved object in each pair, then the median
    # per group. A large box offset for the same object between before/after means the
    # human annotation is inconsistent -> the event GT would be polluted
    def jitter_of(p):
        W, H = Image.open(p["before_path"]).size
        aspect = H / W
        A = boxes.get(p["before"], {}); B = boxes.get(p["after"], {})
        ds = []
        for c in set(A) & set(B):
            dx = B[c][0]["cx"] - A[c][0]["cx"]
            dy = B[c][0]["cy"] - A[c][0]["cy"]
            ds.append(math.hypot(dx, dy * aspect) / math.sqrt(1 + aspect ** 2))
        return min(ds) if ds else 0.0

    grp_jit = {}
    for name, ps in groups:
        vals = [jitter_of(p) for p in ps]
        grp_jit[name] = sum(vals) / len(vals) if vals else 0.0
    # Camera-moved groups: already confirmed by the team member as "the camera was moved
    # while shooting" (not a box-drawing error). Such pairs violate the "fixed camera"
    # requirement of the spec, their event GT (especially "unchanged") is unreliable, so
    # they may only serve as extra detector training data and must never enter val/test.
    CAMERA_MOVED = {"G6", "G7", "G8", "G9", "G10"}
    JIT_MAX = 0.005      # about 23px: above this the group may not enter val/test
    print("annotation jitter per capture group (smaller is more consistent):")
    for name, _ in groups:
        j = grp_jit[name]
        print(f"  {name:8s} {j:.4f} ({j*4624:5.0f}px)  {'<-- train only' if j > JIT_MAX else ''}")

    print("capture group details:")
    for name, ps in groups:
        ncls = set()
        nst = set()
        for p in ps:
            for e in ev_by_pair[p["pair_id"]]:
                ncls.add(e["class"]); nst.add(e["status"])
        print(f"  {name:8s} {len(ps):3d} pairs  classes {len(ncls)}/6  states {len(nst)}/4")

    total = len(pairs)
    quota = {k: v * total for k, v in TARGET.items()}
    cur = {k: 0 for k in TARGET}
    assign = {}
    # High-jitter groups (inconsistent human annotation) may only enter train: their box
    # noise acts as data augmentation in train, but in val/test it would directly pollute
    # the event GT
    train_only = {name for name, _ in groups
                  if grp_jit[name] > JIT_MAX or name.split("_c")[0] in CAMERA_MOVED}
    for name, ps in sorted(groups, key=lambda g: -len(g[1])):
        opts = [k for k in TARGET if not (k != "train" and name in train_only)] or ["train"]
        sp = max(opts, key=lambda k: quota[k] - cur[k])
        assign[name] = sp
        cur[sp] += len(ps)
    print(f"\nGroups with too much jitter, forced to train only: {sorted(train_only) or 'none'}")
    with open("analysis/group_jitter.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["capture_group", "group", "n_pairs", "jitter", "role"])
        for name, ps in groups:
            base = name.split("_c")[0]
            if base in CAMERA_MOVED:
                role = "detector-only(相机移动)"
            elif name in train_only:
                role = "detector-only(标注抖动大)"
            else:
                role = "full"
            w.writerow([name, base, len(ps), round(grp_jit[name], 5), role])
    print("\ninitial greedy assignment:", dict(cur), f"(total {sum(cur.values())}/{total})")

    # Coverage check: every split must have all 6 classes and all 4 states
    def coverage():
        bad = []
        for sp in TARGET:
            cls, st = set(), set()
            for name, ps in groups:
                if assign.get(name) != sp:
                    continue
                for p in ps:
                    for e in ev_by_pair[p["pair_id"]]:
                        cls.add(e["class"]); st.add(e["status"])
            miss_c = [CLASS_CN[c] for c in CLASSES if c not in cls]
            miss_s = [s for s in ("不变", "移动", "新增", "移除") if s not in st]
            if miss_c or miss_s:
                bad.append((sp, miss_c, miss_s))
        return bad

    # Local search: swap groups until the coverage is complete
    def score():
        c = Counter()
        for name, ps in groups:
            c[assign[name]] += len(ps)
        dev = sum(abs(c[k] - quota[k]) for k in TARGET)
        pen = sum((6 - len({e["class"] for p in ps for e in ev_by_pair[p["pair_id"]]})) +
                  (4 - len({e["status"] for p in ps for e in ev_by_pair[p["pair_id"]]}))
                  for name, ps in groups)
        # Hard constraint: a camera-moved / high-jitter group that lands in val or test is
        # penalized heavily (far more than the other terms)
        viol = sum(len(ps) for name, ps in groups
                   if name in train_only and assign[name] != "train")
        return dev + pen * 1000 + viol * 10000

    cur_score = score()
    for _ in range(400):
        improved = False
        for a, b in [(x, y) for x in assign for y in assign if x != y]:
            if (a in train_only and assign[a] != "train") or (b in train_only and assign[b] != "train"):
                continue
            old_a, old_b = assign[a], assign[b]
            assign[a], assign[b] = old_b, old_a
            s = score()
            if s < cur_score:
                cur_score = s; improved = True
            else:
                assign[a], assign[b] = old_a, old_b
        if not improved:
            break

    bad = coverage()
    counts = Counter()
    for name, ps in groups:
        counts[assign[name]] += len(ps)
    print(f"final assignment: {dict(counts)}  ratio " +
          " ".join(f"{k}={counts[k]/total*100:.0f}%" for k in ("train", "val", "test")))
    if bad:
        print("splits with insufficient coverage:")
        for sp, mc, ms in bad:
            print(f"  {sp}: missing classes {mc} missing states {ms}")
    else:
        print("coverage check: all three splits have all 6 classes and 4 states")

    # Check that no image spans two splits
    img_split = {}
    conflict = 0
    for name, ps in groups:
        for p in ps:
            for f in (p["before"], p["after"]):
                if f in img_split and img_split[f] != assign[name]:
                    conflict += 1
                img_split[f] = assign[name]
    print(f"images conflicting across splits: {conflict} {'OK' if conflict == 0 else 'FAIL'}")

    if not args.apply:
        print("\n(check mode, nothing written)")
        return

    if excluded:
        with open(args.drop_mixed, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["pair_id", "group", "before", "after",
                        "before_size", "after_size", "reason"])
            for p, sb, sa in excluded:
                w.writerow([p["pair_id"], p["group"], p["before"], p["after"],
                            f"{sb[0]}x{sb[1]}", f"{sa[0]}x{sa[1]}",
                            "before/after resolution differs, the camera position changed as well, the fixed camera requirement is not met"])
        print(f"\nexclusion list -> {args.drop_mixed}")

    with open("splits/split.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["pair_id", "group", "capture_group", "split", "before", "after"])
        for name, ps in groups:
            for p in ps:
                w.writerow([p["pair_id"], p["group"], name, assign[name],
                            f'images/{p["group"]}/{p["before"]}',
                            f'images/{p["group"]}/{p["after"]}'])
    for sp in TARGET:
        with open(f"splits/{sp}.txt", "w", encoding="utf-8") as f:
            for name, ps in groups:
                if assign[name] != sp:
                    continue
                for p in ps:
                    # Absolute paths are required: ultralytics resolves the manifest
                    # against the CWD, so relative paths would lead to 0 images being read
                    f.write(os.path.abspath(os.path.join("data", "images", p["group"], p["before"])) + "\n")
                    f.write(os.path.abspath(os.path.join("data", "images", p["group"], p["after"])) + "\n")
    print("\nwrote splits/{train,val,test}.txt and splits/split.csv")


if __name__ == "__main__":
    main()
