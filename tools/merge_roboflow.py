#!/usr/bin/env python3
"""Merge Roboflow-exported annotations and verify before/after alignment.

Input: a Roboflow YOLOv8 export zip (or an already unpacked directory)
       of the form train/images/*.jpg + train/labels/*.txt + data.yaml

Steps:
  1. Read data.yaml to get "class name -> id" and map by **name** to this project's
     canonical classes (renaming in the labelling tool does not scramble the ids)
  2. Strip the Roboflow hash suffix from the file names to restore the canonical name
     {group}_P{nn}_{before|after}_xxx.jpg
  3. Verify that the images are **byte identical** to the originals under data/images/
     (confirming the annotations were drawn on the very same pixels)
  4. Rewrite the YOLO labels to this project's canonical class ids
  5. Run an alignment check on every pair:
       - both the before and after image are present
       - the class sets can be paired up
       - the computed d and the threshold decision are as expected
  6. Summarize into pairs.csv / events.csv

Usage:
  python3 tools/merge_roboflow.py CV_Project.yolov8.zip
  python3 tools/merge_roboflow.py --dir /tmp/rf
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import math
import os
import re
import shutil
import sys
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset_format import (CLASSES, CLASS_CN, CLASS_ID, TAU, canonical_class,
                            write_events_csv, write_events_json, write_pairs_csv)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG_W, IMG_H = 4032, 3024
DIAG = math.sqrt(IMG_W ** 2 + IMG_H ** 2)
RF_HASH = re.compile(r"_jpg\.rf\.[A-Za-z0-9]+(\.(?:jpg|txt))$", re.I)
PAIR_NAME = re.compile(r"^(G\d+)_P(\d+)_(before|after)_(.+)\.jpg$", re.I)


def read_yolo(path: str) -> dict:
    """Read one YOLO label file -> {class name: center point (pixels)}."""
    out = {}
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            cid, cx, cy, w, h = line.split()[:5]
            cid = int(cid)
            if cid >= len(CLASSES):
                continue
            out[CLASSES[cid]] = (float(cx) * IMG_W, float(cy) * IMG_H)
    return out


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def parse_yaml_names(path):
    """Parse the names list from the Roboflow data.yaml (in id order)."""
    names, in_names = [], False
    with open(path, encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s.startswith("names:"):
                in_names = True
                rest = s[len("names:"):].strip()
                if rest.startswith("["):
                    import ast
                    names = ast.literal_eval(rest)
                    in_names = False
                continue
            if in_names:
                if s.startswith("- "):
                    names.append(s[2:].strip().strip("'\""))
                else:
                    in_names = False
    return names


def find_images(root):
    """Find every image under an images directory of the export, return {canonical name: actual path}."""
    out = {}
    for dirpath, _, files in os.walk(root):
        if os.path.basename(dirpath) != "images":
            continue
        for f in files:
            if not f.lower().endswith(".jpg"):
                continue
            canon = RF_HASH.sub(r"\1", f)
            out[canon] = os.path.join(dirpath, f)
    return out


def find_labels(root):
    out = {}
    for dirpath, _, files in os.walk(root):
        if os.path.basename(dirpath) != "labels":
            continue
        for f in files:
            if not f.lower().endswith(".txt"):
                continue
            canon = RF_HASH.sub(r"\1", f)
            out[canon] = os.path.join(dirpath, f)
    return out


def remap_label(src: str, dst: str, rf_names: list[str]) -> tuple[int, list[str]]:
    """Remap the ids by class name and write canonical YOLO labels. Returns (rows written, unknown classes)."""
    unknown = []
    rows = []
    with open(src, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            rid = int(parts[0])
            if rid >= len(rf_names):
                unknown.append(f"id={rid}")
                continue
            cls = canonical_class(rf_names[rid])
            if cls is None:
                unknown.append(rf_names[rid])
                continue
            rows.append(f"{CLASS_ID[cls]} " + " ".join(parts[1:]))
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst, "w", encoding="utf-8") as f:
        f.write("\n".join(rows) + ("\n" if rows else ""))
    return len(rows), unknown


def dedup_by_timestamp(images: dict[str, str]) -> tuple[dict[str, str], dict]:
    """Deduplicate by the camera timestamp.

    The Roboflow export sometimes contains the same frame more than once (with a _01
    suffix), and the same frame may even be stored at two different resolutions.
    Rule: keep one file per timestamp, preferring the higher resolution (more detail);
    at equal resolution keep the one without the _01 suffix.
    Returns ({canonical name: source path}, dedup report).
    """
    import re as _re
    from PIL import Image as _Image
    by: dict[str, list[str]] = {}
    for f in images:
        m = _re.search(r"IMG(\d{14})", f)
        if not m:
            by[f] = [f]
            continue
        by.setdefault(m.group(1), []).append(f)

    chosen: dict[str, str] = {}
    report = {"total_files": len(images), "unique_shots": 0, "dropped_dup": 0,
              "mixed_resolution": 0, "no_timestamp": 0}
    for ts, group in by.items():
        report["unique_shots"] += 1
        report["dropped_dup"] += len(group) - 1
        if len(group) > 1:
            sizes = {_Image.open(images[f]).size for f in group}
            if len(sizes) > 1:
                report["mixed_resolution"] += 1
        # Priority: larger file (higher resolution) -> no _01 -> shorter name
        best = sorted(group, key=lambda f: (
            -os.path.getsize(images[f]),
            "_01_" in f,
            len(f)))[0]
        m = _re.search(r"IMG(\d{14})", best)
        canon = (f"{m.group(1)}.jpg" if m else best)
        chosen[canon] = images[best]
    report["no_timestamp"] = sum(1 for f in images if not _re.search(r"IMG(\d{14})", f))
    return chosen, report


def merge_unpaired(args, root, images, labels, rf_names) -> None:
    """Data without before/after encoding: import one by one after dedup, no pairing yet."""
    prefix = args.prefix or "HK"
    # The labels have to be deduplicated by the same timestamp
    lab_by_ts: dict[str, str] = {}
    for canon, path in labels.items():
        m = re.search(r"IMG(\d{14})", canon)
        lab_by_ts[m.group(1) if m else canon] = path
    # The canon of the labels is the name after the hash was stripped; label content and
    # image correspond one to one, so indexing by timestamp is enough

    dedup, report = dedup_by_timestamp(images)
    print(f"\ndedup: {report['total_files']} files -> {report['unique_shots']} unique frames "
          f"({report['dropped_dup']} duplicate copies dropped, of which {report['mixed_resolution']} "
          f"groups share a timestamp but differ in resolution)")

    n = 0
    for canon, src in sorted(dedup.items(), key=lambda kv: kv[0]):
        ts = re.search(r"IMG(\d{14})", canon)
        ts = ts.group(1) if ts else canon.replace(".jpg", "")
        new_base = f"{prefix}_{n:03d}_IMG{ts}" if ts.startswith("IMG") else f"{prefix}_{n:03d}_{ts}"
        new_base = new_base.replace(".jpg", "")
        dst_img = os.path.join(args.data, "images", prefix, new_base + ".jpg")
        src_lab = lab_by_ts.get(ts)
        n_lab = 0
        if src_lab:
            dst_lab = os.path.join(args.data, "labels", prefix, new_base + ".txt")
            if args.apply:
                n_lab, _ = remap_label(src_lab, dst_lab, rf_names)
            else:
                n_lab = sum(1 for l in open(src_lab, encoding="utf-8") if l.strip())
        else:
            print(f"  ! {canon}: no matching label")
        if args.apply:
            os.makedirs(os.path.dirname(dst_img), exist_ok=True)
            shutil.copy2(src, dst_img)
        n += 1
    print(f"{prefix}: {n} unique frames" + ("" if args.apply else "  (check mode, nothing written)"))
    if args.apply:
        print(f"  wrote {args.data}/images/{prefix}/ and {args.data}/labels/{prefix}/")
        print("  note: this group has no before/after pairing yet, so splits/ is not written")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("zipfile", nargs="?", help="Roboflow export zip")
    ap.add_argument("--dir", help="unpacked export directory")
    ap.add_argument("--data", default="data", help="project data directory")
    ap.add_argument("--apply", action="store_true", help="really write (default: check only)")
    ap.add_argument("--prefix", help="group prefix used when there is no pairing encoding, e.g. HK")
    ap.add_argument("--unpaired", action="store_true",
                    help="treat file names without a pair encoding as independent samples "
                         "(import one by one after dedup)")
    args = ap.parse_args()
    os.chdir(ROOT)

    work = "/tmp/rf_merge"
    if args.zipfile:
        if os.path.exists(work):
            shutil.rmtree(work)
        os.makedirs(work)
        with zipfile.ZipFile(args.zipfile) as z:
            z.extractall(work)
        root = work
    elif args.dir:
        root = args.dir
    else:
        raise SystemExit("give a zipfile or --dir")

    yml = os.path.join(root, "data.yaml")
    if not os.path.exists(yml):
        raise SystemExit(f"cannot find {yml}")
    rf_names = parse_yaml_names(yml)
    print(f"Roboflow classes: {rf_names}")
    unknown_names = [n for n in rf_names if canonical_class(n) is None]
    if unknown_names:
        print(f"  ! unknown classes (they will be skipped): {unknown_names}")

    images = find_images(root)
    labels = find_labels(root)
    print(f"images: {len(images)}, labels: {len(labels)} in total")

    if args.unpaired:
        return merge_unpaired(args, root, images, labels, rf_names)

    # ---- process one by one ----
    n_identical = n_diff = n_new = 0
    total_rows = 0
    all_unknown = []
    for canon, src_img in sorted(images.items()):
        m = PAIR_NAME.match(canon)
        if not m:
            print(f"  ! cannot parse a pair from the file name: {canon}")
            continue
        group = m.group(1)
        dst_img = os.path.join(args.data, "images", group, canon)
        src_bytes_same = False
        if os.path.exists(dst_img):
            src_bytes_same = (md5(src_img) == md5(dst_img))
            if src_bytes_same:
                n_identical += 1
            else:
                n_diff += 1
        else:
            n_new += 1
            if args.apply:
                os.makedirs(os.path.dirname(dst_img), exist_ok=True)
                shutil.copy2(src_img, dst_img)

        lab_canon = canon[:-4] + ".txt"
        src_lab = labels.get(lab_canon)
        if src_lab and args.apply:
            dst_lab = os.path.join(args.data, "labels", group, lab_canon)
            rows, unk = remap_label(src_lab, dst_lab, rf_names)
            total_rows += rows
            all_unknown += unk
        elif src_lab:
            with open(src_lab, encoding="utf-8") as f:
                total_rows += len([l for l in f if l.strip()])

    print(f"\nimage comparison: byte identical to the original {n_identical} / different {n_diff} / new {n_new}")
    print(f"label rows in total {total_rows}")
    if all_unknown:
        print(f"  ! unknown classes: {sorted(set(all_unknown))}")
    if not args.apply:
        print("\n(check mode, nothing written. Add --apply to execute)")
        return

    # ---- alignment check ----
    print("\n=== before/after alignment check ===")
    groups = {}
    for canon in images:
        m = PAIR_NAME.match(canon)
        if m:
            groups.setdefault(m.group(1), {}).setdefault(m.group(2), {})[m.group(3)] = canon

    problems = []
    for g in sorted(groups):
        for pidx in sorted(groups[g]):
            slot = groups[g][pidx]
            pid = f"{g}_P{int(pidx):02d}"
            if "before" not in slot or "after" not in slot:
                problems.append(f"{pid}: before or after is missing")
                continue
            lb = read_yolo(os.path.join(args.data, "labels", g, slot["before"][:-4] + ".txt"))
            la = read_yolo(os.path.join(args.data, "labels", g, slot["after"][:-4] + ".txt"))
            if not lb or not la:
                problems.append(f"{pid}: labels are missing or empty")
                continue
            parts = []
            for cls in sorted(set(lb) | set(la)):
                if cls in lb and cls in la:
                    px = math.hypot(la[cls][0] - lb[cls][0], la[cls][1] - lb[cls][1])
                    d = px / DIAG
                    st = "移动" if d > TAU else "不变"
                    parts.append(f"{CLASS_CN[cls]}:{st}({px:.0f}px,d={d:.4f})")
                elif cls in lb:
                    parts.append(f"{CLASS_CN[cls]}:移除")
                else:
                    parts.append(f"{CLASS_CN[cls]}:新增")
            print(f"  {pid}  " + "  ".join(parts))
    if problems:
        print("  ! problems:")
        for p in problems:
            print("   ", p)
    else:
        print("  all pairs are complete, no missing images or labels")


if __name__ == "__main__":
    main()
