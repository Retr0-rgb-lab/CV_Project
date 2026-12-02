#!/usr/bin/env python3
"""Active-learning image selection: score the unlabeled pool and pick the N images most worth labeling this round.

Purpose
-------
One "query" round of pool-based active learning: score the unlabeled pool with the current model,
hand the most informative batch to a human annotator, add it to the training set and retrain.
This script only scores and selects images; it does not train or annotate.

Three explainable scores (mixed together, so that no single criterion dominates):
  1) Classification uncertainty cls_unc = 1 - max_conf, taken as 1.0 when there is no detection box at all
     -- same idea as the classification task (the official ultralytics Active Learning entry picks
        images by ascending average confidence).
  2) Localization uncertainty loc_unc: run inference on the same image at two input scales, pair the
     boxes of the same class, and take the median box-center displacement (normalized by the image
     diagonal).
     -- motivated by the localization stability of Kao et al. 2018: detection confidence comes from
        the classification branch, so a high confidence does not mean the box is well placed, so
        "is the box itself stable" adds a complementary signal.
     -- note: this implementation is a multi-scale consistency proxy, not the same quantity as the
        noise-perturbed consistency of the paper; it is an engineering approximation.
  3) Near-duplicate dedup: dHash (9x8 grayscale difference hash) Hamming distance <= --dup-hamming
     counts as a near-duplicate; the higher-scoring copy is kept and the rest record dup_of. This
     keeps one round's budget from being filled up by consecutive frames or near-identical views.

Inputs
------
--pool <dir | list file>     unlabeled images (a directory is scanned recursively for jpg/jpeg/png;
                             a list file holds one path per line)
--model <weights>            current model weights (should be the fine-tuned weights; COCO weights
                             are only for smoke tests)
--budget N                   labeling budget for this round (images), default 40
--exclude <file...>          exclusion list (e.g. splits/val.txt splits/test.txt -- validation/test
                             images do not take part in the selection)
--out <csv>                  output table, default analysis/al_pool.csv

Outputs
----
analysis/al_pool.csv  columns: rank,path,score,cls_unc,loc_unc,n_boxes,max_conf,mean_conf,
                             n_lowconf,hash,dup_of,selected
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")


# ----------------------------------------------------------------- image helpers

def dhash(path: str, size: tuple[int, int] = (9, 8)) -> int:
    """9x8 grayscale difference hash -> 64-bit integer. Used for near-duplicate detection."""
    with Image.open(path) as im:
        g = im.convert("L").resize(size, Image.Resampling.LANCZOS)
    a = np.asarray(g, np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()      # 8 rows x 8 cols = 64 bit
    v = 0
    for b in bits:
        v = (v << 1) | int(b)
    return v


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def diag_of(path: str) -> float:
    with Image.open(path) as im:
        w, h = im.size
    return float((w * w + h * h) ** 0.5)


# ----------------------------------------------------------------- scoring

def score_pool(model, paths: list[str], scales: list[int], conf: float,
               w_cls: float, w_loc: float) -> list[dict]:
    """Run inference on every image of the pool and compute its score. Returns one record per image."""
    records = []
    # Infer once per scale, aligned by path
    per_scale = []
    for s in scales:
        res = model.predict(paths, imgsz=s, conf=conf, iou=0.5, verbose=False)
        per_scale.append({r.path: r for r in res})

    for p in paths:
        rec = {"path": p, "n_boxes": 0, "max_conf": 0.0, "mean_conf": 0.0,
               "n_lowconf": 0, "loc_unc": 0.0}
        base = per_scale[0].get(p)
        if base is not None and base.boxes is not None and len(base.boxes):
            confs = base.boxes.conf.cpu().numpy()
            rec["n_boxes"] = int(len(confs))
            rec["max_conf"] = float(confs.max())
            rec["mean_conf"] = float(confs.mean())
            rec["n_lowconf"] = int((confs < 0.25).sum())
        # Classification uncertainty: no box = maximally uncertain
        rec["cls_unc"] = 1.0 - rec["max_conf"] if rec["n_boxes"] else 1.0

        # Localization uncertainty: median center displacement after pairing same-class boxes across the two scales
        offs = []
        a = per_scale[0].get(p)
        b = per_scale[1].get(p) if len(per_scale) > 1 else None
        if a is not None and b is not None and a.boxes is not None and b.boxes is not None:
            d = diag_of(p)
            for ba in a.boxes:
                ca = int(ba.cls)
                # Find the same-class box at the other scale, the one with the largest IoU against ba
                best, best_iou = None, 0.0
                for bb in b.boxes:
                    if int(bb.cls) != ca:
                        continue
                    iou = _iou(ba.xyxy.cpu().numpy(), bb.xyxy.cpu().numpy())
                    if iou > best_iou:
                        best, best_iou = bb, iou
                if best is not None and best_iou >= 0.5:
                    ca_xy = (ba.xyxy.cpu().numpy()[:2] + ba.xyxy.cpu().numpy()[2:]) / 2
                    cb_xy = (best.xyxy.cpu().numpy()[:2] + best.xyxy.cpu().numpy()[2:]) / 2
                    offs.append(float(np.hypot(*(ca_xy - cb_xy))) / d)
        if offs:
            rec["loc_unc"] = float(np.median(offs))
        rec["score"] = w_cls * rec["cls_unc"] + w_loc * rec["loc_unc"]
        records.append(rec)
    return records


def _iou(b1, b2) -> float:
    x1, y1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    x2, y2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
    u = a1 + a2 - inter
    return inter / u if u > 0 else 0.0


# ----------------------------------------------------------------- selection

def select(records: list[dict], budget: int, dup_hamming: int) -> list[dict]:
    """Greedy selection by descending score, skipping samples that are near-duplicates of an already picked image."""
    records = sorted(records, key=lambda r: -r["score"])
    picked, hashes = [], []
    for r in records:
        h = dhash(r["path"])
        r["hash"] = f"{h:016x}"
        r["dup_of"] = ""
        r["selected"] = 0
        dup = next((p for p, hp in zip(picked, hashes)
                    if hamming(h, hp) <= dup_hamming), None)
        if dup is not None:
            r["dup_of"] = dup["path"]
            continue
        r["selected"] = 1
        picked.append(r)
        hashes.append(h)
        if len(picked) >= budget:
            break
    # Also fill in the hash of the high-scoring images that were not picked, for later review
    for r in records:
        if "hash" not in r:
            r["hash"] = f"{dhash(r['path']):016x}"
    return picked


# ----------------------------------------------------------------- entry point

def collect_paths(pool: str) -> list[str]:
    if os.path.isdir(pool):
        out = []
        for root, _, files in os.walk(pool):
            for fn in sorted(files):
                if fn.lower().endswith(IMG_EXT):
                    out.append(os.path.join(root, fn))
        return sorted(out)
    out = []
    with open(pool, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                out.append(line)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Active learning: score the unlabeled pool and select this round's labeling budget")
    ap.add_argument("--pool", required=True, help="unlabeled image directory or list file")
    ap.add_argument("--model", default="models/yolov8n.pt", help="current model weights")
    ap.add_argument("--budget", type=int, default=40, help="labeling budget for this round (images)")
    ap.add_argument("--exclude", nargs="*", default=[], help="exclusion list (e.g. splits/val.txt)")
    ap.add_argument("--scales", default="640,960", help="the two input scales used for scoring")
    ap.add_argument("--conf", type=float, default=0.10, help="minimum inference confidence")
    ap.add_argument("--dup-hamming", type=int, default=5, help="dHash Hamming distance <= this value counts as a near-duplicate")
    ap.add_argument("--w-cls", type=float, default=0.6, help="weight of the classification uncertainty")
    ap.add_argument("--w-loc", type=float, default=0.4, help="weight of the localization uncertainty")
    ap.add_argument("--out", default="analysis/al_pool.csv", help="output CSV")
    args = ap.parse_args()

    paths = collect_paths(args.pool)
    # Exclude the validation/test splits
    excluded = set()
    for f in args.exclude:
        if os.path.exists(f):
            with open(f, encoding="utf-8") as fh:
                excluded |= {l.strip() for l in fh if l.strip()}
    paths = [p for p in paths if p not in excluded and os.path.basename(p) not in excluded]
    if not paths:
        print("The pool is empty (everything excluded?)", file=sys.stderr)
        return
    print(f"Unlabeled pool: {len(paths)} images, budget: {args.budget} images")

    from ultralytics import YOLO
    model = YOLO(args.model)
    scales = [int(s) for s in args.scales.split(",")]
    records = score_pool(model, paths, scales, args.conf, args.w_cls, args.w_loc)
    picked = select(records, args.budget, args.dup_hamming)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    cols = ["rank", "path", "score", "cls_unc", "loc_unc", "n_boxes", "max_conf",
            "mean_conf", "n_lowconf", "hash", "dup_of", "selected"]
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for i, r in enumerate(picked):
            w.writerow([i + 1, r["path"], round(r["score"], 4), round(r["cls_unc"], 4),
                        round(r["loc_unc"], 4), r["n_boxes"], round(r["max_conf"], 4),
                        round(r["mean_conf"], 4), r["n_lowconf"], r["hash"],
                        r["dup_of"], r["selected"]])
    print(f"Wrote {args.out}; selected {sum(r['selected'] for r in picked)} images this round")
    for r in picked[:10]:
        print(f"  {r['score']:.3f} {r['path']}  boxes={r['n_boxes']} maxconf={r['max_conf']:.2f}")


if __name__ == "__main__":
    main()
