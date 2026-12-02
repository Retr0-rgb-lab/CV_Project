#!/usr/bin/env python3
"""Build the training subsets for the B1 learning curve (split by whole capture group).

Purpose
----
B1 answers the question "are 250 annotations enough". The approach is to split the training
set by **annotation count**, train on exactly the same validation set, and plot the
mAP/recall curve against the annotation count.

Why the split must keep the capture groups intact
--------------------------------
This dataset consists of "before/after photos of the same desk" pairs. If the images are
split at random, the before/after of the same pair may end up on both sides (training set
and validation set) -> the validation set then contains objects and scenes already seen
during training, the metrics are inflated and the curve is untrustworthy.
So a subset must take whole capture groups as its smallest unit, which keeps every pair
intact.

Note
----
The subsets are cut from **train** only (the camera-moved groups such as G6-G10 are in train
as well, they are still valuable for the detector). val/test take no part at all, so that
the learning curve stays a cross-comparison and not a data leak.

Input / Output
-----------
Input : splits/split.csv (the train pairs and groups) + splits/train.txt
Output : splits/subsets/train_25.txt / train_50.txt / train_100.txt
       (one absolute image path per line, the same format as the ultralytics train.txt)
       splits/subsets/summary.csv (subset composition table)

Examples
----
    python3 tools/make_subsets.py
    python3 tools/make_subsets.py --fractions 25 50 100 --dry-run
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPLITS = os.path.join(REPO, "splits")

# Camera-moved groups (kept consistent with the constant of tools/make_splits.py): the
# "unchanged" event GT of these groups is unreliable, they are only used for the detector
# training. Keep at least one clean group in the subset, otherwise the learning curve
# degenerates.
CAMERA_MOVED = {"G6", "G7", "G8", "G9", "G10"}


def load_train_pairs() -> list[dict]:
    """Read the pairs with split=train from splits/split.csv."""
    path = os.path.join(SPLITS, "split.csv")
    rows = []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["split"] == "train":
                # the before/after of split.csv are already relative paths under data/
                # (images/<group>/<image>.jpg)
                r["_abs_before"] = os.path.join(REPO, "data", r["before"])
                r["_abs_after"] = os.path.join(REPO, "data", r["after"])
                rows.append(r)
    return rows


def make_subsets(pairs: list[dict], fractions: list[int]) -> list[dict]:
    """Take whole capture groups to build the subset of each percentage.

    Rules (deterministic, reproducible):
      1. The smallest unit is a **capture group** (e.g. HK_c2 holds 7 pairs), not a group.
         The pairs of one capture group must enter and leave together, otherwise the
         before/after may be split apart.
      2. Enumerate every combination of capture groups (train has only 10 groups, 2^10
         combinations, the cost is negligible) and take the one whose "pair count is
         closest to the target".
      3. The subset must contain at least one **clean group** (a non camera-moved group),
         otherwise the learning curve degenerates into "a curve trained on shaky frames"
         and the conclusion is unusable.
      4. On ties take fewer groups first, then the lexicographically smaller group names,
         so that the result is unique.
    """
    by_cg: dict[str, list[dict]] = {}
    for p in pairs:
        by_cg.setdefault(p["capture_group"], []).append(p)
    cgs = sorted(by_cg)
    sizes = {g: len(by_cg[g]) for g in cgs}
    clean_cgs = [g for g in cgs if g.split("_c")[0] not in CAMERA_MOVED]

    total_pairs = len(pairs)
    out = []
    for frac in fractions:
        target = total_pairs * frac / 100.0
        best = None
        for mask in range(1 << len(cgs)):
            chosen = [cgs[i] for i in range(len(cgs)) if mask >> i & 1]
            if frac < 100 and not any(c in clean_cgs for c in chosen):
                continue
            n = sum(sizes[c] for c in chosen)
            key = (abs(n - target), len(chosen), chosen)
            if best is None or key < best[0]:
                best = (key, chosen, n)
        _, chosen, n = best
        sel = [p for c in chosen for p in by_cg[c]]
        images = []
        for p in sel:
            images.append(p["_abs_before"])
            images.append(p["_abs_after"])
        n_clean = sum(sizes[c] for c in chosen if c in clean_cgs)
        out.append({"fraction": frac, "groups": chosen, "pairs": sel, "images": images,
                    "n_clean_pairs": n_clean, "n_camera_moved_pairs": n - n_clean,
                    "target_pairs": target})
    return out


def make_single_group_subsets(pairs: list[dict], group: str,
                              counts: list[int]) -> list[dict]:
    """Build subsets that stay inside ONE capture group and only vary the pair count.

    The main curve (25% / 50% / 100%) cuts by whole capture groups, so the image
    count and the number of desks change together -- it cannot separate "more
    photos of the same desk" from "a new desk". These points hold the desk fixed
    and vary only the number of pairs, which isolates the first effect.
    """
    members = sorted((p for p in pairs if p["capture_group"] == group),
                     key=lambda p: p["pair_id"])
    out = []
    for n in counts:
        sel = members[:n]
        images = []
        for p in sel:
            images.append(p["_abs_before"])
            images.append(p["_abs_after"])
        out.append({"fraction": n, "groups": [group], "pairs": sel, "images": images,
                    "n_clean_pairs": len(sel), "n_camera_moved_pairs": 0,
                    "target_pairs": float(n), "kind": "one_group"})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Build the training subsets for the B1 learning curve")
    ap.add_argument("--fractions", nargs="+", type=int, default=[25, 50, 100])
    ap.add_argument("--one-group", help="also build single-group subsets of this capture group")
    ap.add_argument("--one-group-counts", nargs="+", type=int, default=[2, 5, 10],
                    help="pair counts for the single-group subsets")
    ap.add_argument("--out-dir", default=os.path.join(SPLITS, "subsets"))
    ap.add_argument("--dry-run", action="store_true", help="Only print the composition, do not write files")
    args = ap.parse_args()

    pairs = load_train_pairs()
    if not pairs:
        raise SystemExit("no train pair in splits/split.csv")
    subsets = make_subsets(pairs, args.fractions)
    if args.one_group:
        subsets += make_single_group_subsets(pairs, args.one_group, args.one_group_counts)

    total_pairs = len(pairs)
    for s in subsets:
        groups = ",".join(s["groups"])
        print(f"train_{s['fraction']}%: {len(s['pairs'])}/{total_pairs} pairs "
              f"(target {s['target_pairs']:.1f}), {len(s['images'])} images, "
              f"clean {s['n_clean_pairs']} pairs / camera-moved {s['n_camera_moved_pairs']} pairs")
        print(f"    groups = {groups}")
        # pair integrity self-check: the before/after of one pair must stay in the same subset
        imgs = set(s["images"])
        bad = [p for p in s["pairs"]
               if p["_abs_before"] not in imgs or p["_abs_after"] not in imgs]
        if bad:
            raise SystemExit(f"subset train_{s['fraction']}% has pairs split apart: {bad[:3]}")
        # consistency self-check against train.txt: the subset images must be a subset
        # of the original train list
        train_imgs = {l.strip() for l in open(os.path.join(SPLITS, "train.txt"), encoding="utf-8")
                      if l.strip()}
        outside = imgs - train_imgs
        if outside:
            raise SystemExit(f"subset contains images outside the train list: {sorted(outside)[:3]}")

    if args.dry_run:
        print("\n[dry-run] no file written")
        return

    os.makedirs(args.out_dir, exist_ok=True)
    summary = []
    for s in subsets:
        if s.get("kind") == "one_group":
            name = f"one_group_{s['groups'][0]}_{s['fraction']:02d}"
        else:
            name = f"train_{s['fraction']}"
        path = os.path.join(args.out_dir, f"{name}.txt")
        with open(path, "w", encoding="utf-8") as f:
            for ip in sorted(set(s["images"])):
                f.write(ip + "\n")
        print(f"written: {os.path.relpath(path, REPO)} ({len(set(s['images']))} lines)")
        summary.append({
            "subset": name, "fraction_pct": s["fraction"],
            "n_pairs": len(s["pairs"]), "n_images": len(set(s["images"])),
            "n_train_pairs_total": total_pairs,
            "target_pairs": round(s["target_pairs"], 1),
            "n_clean_pairs": s["n_clean_pairs"],
            "n_camera_moved_pairs": s["n_camera_moved_pairs"],
            "capture_groups": ",".join(s["groups"]),
            "path": os.path.relpath(path, REPO),
        })
    with open(os.path.join(args.out_dir, "summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    print(f"written: {os.path.relpath(os.path.join(args.out_dir, 'summary.csv'), REPO)}")


if __name__ == "__main__":
    main()
