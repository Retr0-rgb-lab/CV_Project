#!/usr/bin/env python3
"""Build the "raw labels" dataset variant for the annotation-cleanup ablation.

Purpose
-------
The report has to answer "did the annotation cleanup actually help?". The cleanup had three
parts: quality control, re-annotation, and duplicate-box removal. This script isolates the
part that touches the TRAINING data: duplicate-box removal.

`tools/dedup_labels.py` removed 567 duplicate boxes from 100 label files (all of G6-G10,
IoU >= 0.7). The pre-cleanup versions are still on disk as `analysis/label_backup/*.dup`,
so a controlled comparison is possible: train the same recipe on the labels as they were
exported (with duplicates) versus the cleaned labels.

What it produces
----------------
A mirrored tree OUTSIDE the repository (default `~/deskcheck_raw`) holding:
  images/<group>/<file>.jpg   real copies of the train-split images
  labels/<group>/<file>.txt   the *.dup content where a backup exists, the current labels
                              otherwise
plus a list file inside the repository (`splits/abl2_raw_train.txt`) holding the absolute
image paths of the mirrored tree, in the same order as `splits/train.txt`.

Why a mirrored tree: ultralytics derives the label path from the image path by replacing
the `images` directory with `labels`, so pointing the training list at the mirror is enough
to swap the labels. The tree lives outside the repo because it duplicates ~730 MB of images;
only the small list file is version-controlled.

Inputs
------
--train-list <file>   default: splits/train.txt
--backup-dir <dir>    default: analysis/label_backup
--labels-dir <dir>    default: data/labels  (the cleaned labels, used as fallback)
--out-root <dir>      default: $HOME/deskcheck_raw
--out-list <file>     default: splits/abl2_raw_train.txt
--force               rebuild even if the tree already exists

Outputs
-------
<out-root>/images, <out-root>/labels, <out-list>

Usage: python3 tools/make_raw_label_split.py
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-list", default=os.path.join(REPO, "splits", "train.txt"))
    ap.add_argument("--backup-dir", default=os.path.join(REPO, "analysis", "label_backup"))
    ap.add_argument("--labels-dir", default=os.path.join(REPO, "data", "labels"))
    ap.add_argument("--out-root",
                    default=os.path.join(os.path.expanduser("~"), "deskcheck_raw"))
    ap.add_argument("--out-list", default=os.path.join(REPO, "splits", "abl2_raw_train.txt"))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    with open(args.train_list, encoding="utf-8") as f:
        images = [ln.strip() for ln in f if ln.strip()]
    print(f"train images: {len(images)}")

    if os.path.exists(args.out_root) and args.force:
        shutil.rmtree(args.out_root)
    os.makedirs(os.path.join(args.out_root, "images"), exist_ok=True)
    os.makedirs(os.path.join(args.out_root, "labels"), exist_ok=True)

    backup_index = {}
    if os.path.isdir(args.backup_dir):
        for name in os.listdir(args.backup_dir):
            if name.endswith(".dup"):
                backup_index[name[:-4]] = os.path.join(args.backup_dir, name)
    print(f"*.dup backups found: {len(backup_index)}")

    out_paths = []
    n_from_dup = 0
    n_from_current = 0
    n_extra_boxes = 0
    for src in images:
        group = os.path.basename(os.path.dirname(src))
        base = os.path.basename(src)
        stem = os.path.splitext(base)[0]

        dst_dir_i = os.path.join(args.out_root, "images", group)
        dst_dir_l = os.path.join(args.out_root, "labels", group)
        os.makedirs(dst_dir_i, exist_ok=True)
        os.makedirs(dst_dir_l, exist_ok=True)

        dst_img = os.path.join(dst_dir_i, base)
        if not os.path.exists(dst_img):
            shutil.copy2(src, dst_img)

        dst_lbl = os.path.join(dst_dir_l, stem + ".txt")
        # the .dup files are named "<group>_<original name>.dup"
        dup_key = f"{group}_{stem}.txt"
        if dup_key in backup_index:
            shutil.copy2(backup_index[dup_key], dst_lbl)
            n_from_dup += 1
            n_extra_boxes += (len(open(dst_lbl, encoding="utf-8").read().strip().splitlines())
                              - len(open(os.path.join(args.labels_dir, group,
                                                      stem + ".txt"),
                                         encoding="utf-8").read().strip().splitlines()))
        else:
            shutil.copy2(os.path.join(args.labels_dir, group, stem + ".txt"), dst_lbl)
            n_from_current += 1
        out_paths.append(dst_img)

    os.makedirs(os.path.dirname(os.path.abspath(args.out_list)), exist_ok=True)
    with open(args.out_list, "w", encoding="utf-8") as f:
        for p in out_paths:
            f.write(p + "\n")

    print(f"  labels taken from *.dup : {n_from_dup}")
    print(f"  labels taken from cleaned: {n_from_current}")
    print(f"  extra boxes restored     : {n_extra_boxes}")
    print(f"  tree  : {args.out_root}")
    print(f"  list  : {args.out_list}")
    print()
    print("Sanity check: the restored box count should match the boxes removed by")
    print("tools/dedup_labels.py (567). Compare with analysis/label_dedup.json.")


if __name__ == "__main__":
    main()
