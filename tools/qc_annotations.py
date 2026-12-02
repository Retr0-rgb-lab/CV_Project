#!/usr/bin/env python3
"""Annotation QC: locate missed detections / class confusion / loose-tight boxes / box jitter, and report dataset consistency metrics.

Purpose
-------
1) Label side (no model needed): use the collection log to decide which objects did not physically move,
   then report the median / p95 / max displacement of their before/after box centers and the number of
   samples above tau -- the state labels of those samples are polluted by annotation jitter.
2) Model side (weights needed): predict on the annotated images and match against the human boxes
   one-to-one per class (this project has at most one instance per class, so the match is almost
   unambiguous), reporting IoU / center displacement / area ratio / confidence, and use them to decide:
     - missing   missed detection: the model has a high-confidence box for that class
                  (conf>=--conf-miss) but there is no human box
     - wrongcls  class confusion: the model box has a high IoU with the human box but a different
                  class, and the model confidence is high
     - loose/tight  box tightness: the area ratio of the matched boxes deviates systematically from 1
                  (median offset > --area-tol)
     - jitter   position drift: the center difference between the human box and the model box is
                  > --jitter-thr-px
   Inside the same pair the model displacement also arbitrates: a large human displacement with a small
   model displacement means the human box is more likely drawn wrong than the object actually moving.

Inputs
------
--data data            dataset root (images/<group>/*.jpg + labels/<group>/*.txt)
--model <weights>      detector weights (optional; without them only the label-side statistics run)
--split train|val|test|all   restrict the image range (default all)
--out analysis         output directory

Outputs
------
analysis/qc_pair_jitter.csv   annotation displacement and above-tau flag per (pair, class)
analysis/qc_box_compare.csv   IoU / center displacement / area ratio / anomaly flag per matched box
analysis/qc_summary.json      per-group median/p95/max and anomaly counts
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dataset_format import (CLASSES, CLASS_CN, TAU, load_collection_log,   # noqa: E402
                            load_split_map, load_yolo_labels)

CN2ID = {v: k for k, v in CLASS_CN.items()}


# ----------------------------------------------------------------- helpers

def q(vals: list[float], p: float) -> float:
    """Quantile (linear interpolation)."""
    if not vals:
        return float("nan")
    s = sorted(vals)
    k = (len(s) - 1) * p
    f, c = math.floor(k), math.ceil(k)
    return s[f] if f == c else s[f] + (s[c] - s[f]) * (k - f)


def disp_d(a: dict, b: dict, W: int, H: int) -> float:
    """Normalized center displacement d under the frozen rule: use each image's own size, never mix coordinate systems."""
    aspect = H / W
    dx = b["cx"] - a["cx"]
    dy = b["cy"] - a["cy"]
    px_w = math.hypot(dx, dy * aspect) * W
    return px_w / (W * math.sqrt(1 + aspect ** 2))


def iou_xyxy(b1, b2) -> float:
    x1, y1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    x2, y2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
    u = a1 + a2 - inter
    return inter / u if u > 0 else 0.0


def load_pairs(data_root: str) -> list[dict]:
    import csv
    p = os.path.join(os.path.dirname(data_root.rstrip("/")), "annotations", "pairs.csv")
    if not os.path.exists(p):
        p = "annotations/pairs.csv"
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ----------------------------------------------------------------- Label side: box displacement statistics

def jitter_report(data_root: str, split_filter: str, out_dir: str) -> dict:
    labels = load_yolo_labels(data_root)
    log = load_collection_log("annotations/collection_log.csv")
    split_map = load_split_map("splits/split.csv")
    pairs = load_pairs(data_root)

    rows, group_vals = [], {}
    for pr in pairs:
        pid, group = pr["pair_id"], pr["group"]
        split = split_map.get(pid, "")
        if split_filter != "all" and split != split_filter:
            continue
        A, B = labels.get(pr["before"]), labels.get(pr["after"])
        if not A or not B:
            continue
        changed = {CN2ID.get(c) for c in (log.get(pid) or set())}
        W, H = A["size"]
        diag = math.sqrt(W * W + H * H)
        da = {i["class"]: i for i in A["items"]}
        db = {i["class"]: i for i in B["items"]}
        for c in CLASSES:
            if c in da and c in db:
                d = disp_d(da[c], db[c], W, H)
                physical = c in changed
                rows.append({
                    "pair_id": pid, "group": group, "split": split,
                    "class": c, "class_cn": CLASS_CN[c],
                    "d": round(d, 5), "px": round(d * diag, 1),
                    "above_tau": d > TAU,
                    "physical_change": physical,
                    "flag": ("state_flip_risk" if (d > TAU and not physical)
                             else "ok"),
                })
                if not physical:          # physically unchanged => the displacement comes only from annotation/camera micro-shift
                    group_vals.setdefault(group, []).append(d)

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "qc_pair_jitter.csv"), "w", newline="", encoding="utf-8") as f:
        cols = ["pair_id", "group", "split", "class", "class_cn", "d", "px",
                "above_tau", "physical_change", "flag"]
        f.write(",".join(cols) + "\n")
        for r in rows:
            f.write(",".join(str(r[c]) for c in cols) + "\n")

    # Same-class multi-box check: this project assumes "at most one instance per class", so two boxes mean a duplicate annotation
    dup_imgs, dup_gap = [], []
    for fn, rec in labels.items():
        by_c = {}
        for it in rec["items"]:
            by_c.setdefault(it["class"], []).append(it)
        for c, items in by_c.items():
            if len(items) < 2:
                continue
            W, H = rec["size"]
            for i in range(len(items) - 1):
                a, b = items[i], items[i + 1]
                gap = math.hypot((b["cx"] - a["cx"]) * W, (b["cy"] - a["cy"]) * H)
                dup_imgs.append(fn)
                dup_gap.append(gap)

    summary = {"tau": TAU, "groups": {}, "note": "static = objects with no physical change recorded in the collection log"}
    for g, v in sorted(group_vals.items()):
        summary["groups"][g] = {
            "n_static_objects": len(v),
            "d_median": round(q(v, .5), 5), "d_p95": round(q(v, .95), 5),
            "d_max": round(max(v), 5),
            "px_median": round(q(v, .5) * 5040, 1), "px_p95": round(q(v, .95) * 5040, 1),
            "px_max": round(max(v) * 5040, 1),
        }
    flips = [r for r in rows if r["flag"] == "state_flip_risk"]
    summary["state_flip_risk"] = {
        "n": len(flips),
        "pct_of_static": round(100 * len(flips) / max(1, sum(len(v) for v in group_vals.values())), 2),
        "by_group": {g: sum(1 for r in flips if r["group"] == g)
                     for g in sorted({r["group"] for r in flips})},
    }
    summary["duplicate_boxes"] = {
        "n_images_with_dup": len(set(dup_imgs)),
        "n_dup_pairs": len(dup_gap),
        "gap_px_median": round(q(dup_gap, .5), 1) if dup_gap else None,
        "gap_px_max": round(max(dup_gap), 1) if dup_gap else None,
        "note": "multiple boxes of the same class in one image; a small spacing => the same object is annotated twice and must be merged before training",
    }
    with open(os.path.join(out_dir, "qc_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)

    print("Box position consistency (physically unchanged objects):")
    for g, s in summary["groups"].items():
        print(f"  {g:6s} n={s['n_static_objects']:4d} d_median={s['d_median']:.4f} "
              f"d_p95={s['d_p95']:.4f} ({s['px_p95']:.0f}px) max={s['px_max']:.0f}px")
    print(f"State flip caused by annotation jitter (human d>tau while physically unchanged): "
          f"{summary['state_flip_risk']['n']} "
          f"({summary['state_flip_risk']['pct_of_static']}%) -> {summary['state_flip_risk']['by_group']}")
    d = summary["duplicate_boxes"]
    print(f"Same-class multi-box: {d['n_images_with_dup']} images / {d['n_dup_pairs']} pairs, "
          f"median box-center distance {d['gap_px_median']}px (max {d['gap_px_max']}px) -> duplicate annotation")
    return summary


# ----------------------------------------------------------------- Model side: comparison against human boxes

def model_qc(data_root: str, split_filter: str, weight: str, out_dir: str,
             conf_miss: float, jitter_thr: float, area_tol: float) -> dict:
    from ultralytics import YOLO
    labels = load_yolo_labels(data_root)
    split_map = load_split_map("splits/split.csv")
    pairs = load_pairs(data_root)

    # Images to check: filtered by split
    imgs = []
    for pr in pairs:
        sp = split_map.get(pr["pair_id"], "")
        if split_filter != "all" and sp != split_filter:
            continue
        for fn in (pr["before"], pr["after"]):
            p = os.path.join(data_root, "images", pr["group"], fn)
            if os.path.exists(p):
                imgs.append(p)
    imgs = sorted(set(imgs))
    print(f"Images to check: {len(imgs)}")

    model = YOLO(weight)
    results = model.predict(imgs, conf=0.05, iou=0.5, verbose=False)

    rows, pred_by_img = [], {}
    for r in results:
        path = r.path
        pred_by_img[path] = {"boxes": [], "conf": [], "cls": []}
        if r.boxes is None or not len(r.boxes):
            continue
        xy = r.boxes.xyxy.cpu().numpy()
        cf = r.boxes.conf.cpu().numpy()
        cl = r.boxes.cls.cpu().numpy().astype(int)
        pred_by_img[path] = {"boxes": xy.tolist(), "conf": cf.tolist(), "cls": cl.tolist()}

        group, fname = os.path.split(os.path.dirname(path))[1], os.path.basename(path)
        human = labels.get(fname, {"items": [], "size": (4032, 3024)})
        h_by_cls = {i["class"]: i for i in human["items"]}
        p_by_cls = {}
        for i, c in enumerate(cl):
            p_by_cls.setdefault(c, []).append(i)

        for ci, c in enumerate(CLASSES):
            pidx = p_by_cls.get(ci, [])
            best_i = max(pidx, key=lambda i: cf[i]) if pidx else None
            gt = h_by_cls.get(c)
            if gt is None:
                if best_i is not None and cf[best_i] >= conf_miss:
                    rows.append({"image": path, "group": group, "class": c,
                                 "flag": "missing", "iou": "", "center_dx_px": "",
                                 "center_dy_px": "", "area_ratio": "",
                                 "conf": round(float(cf[best_i]), 3)})
                continue
            if best_i is None:
                rows.append({"image": path, "group": group, "class": c,
                             "flag": "no_pred", "iou": "", "center_dx_px": "",
                             "center_dy_px": "", "area_ratio": "", "conf": ""})
                continue
            pb = pred_by_img[path]["boxes"][best_i]
            gb = gt["bbox"]
            i = iou_xyxy(pb, gb)
            gcx, gcy = (gb[0] + gb[2]) / 2, (gb[1] + gb[3]) / 2
            pcx, pcy = (pb[0] + pb[2]) / 2, (pb[1] + pb[3]) / 2
            ga = (gb[2] - gb[0]) * (gb[3] - gb[1])
            pa = (pb[2] - pb[0]) * (pb[3] - pb[1])
            flag = "ok"
            if math.hypot(pcx - gcx, pcy - gcy) > jitter_thr:
                flag = "jitter"
            elif ga > 0 and abs(pa / ga - 1) > area_tol:
                flag = "loose" if pa / ga > 1 else "tight"
            rows.append({"image": path, "group": group, "class": c, "flag": flag,
                         "iou": round(i, 3), "center_dx_px": round(pcx - gcx, 1),
                         "center_dy_px": round(pcy - gcy, 1),
                         "area_ratio": round(pa / ga, 3) if ga > 0 else "",
                         "conf": round(float(cf[best_i]), 3)})

            # Class confusion: a box of another class overlaps the human box heavily
            for cj in range(len(CLASSES)):
                if cj == ci:
                    continue
                for j in p_by_cls.get(cj, []):
                    if iou_xyxy(pred_by_img[path]["boxes"][j], gb) >= 0.5 and cf[j] >= conf_miss:
                        rows.append({"image": path, "group": group, "class": c,
                                     "flag": f"wrongcls:{CLASSES[cj]}", "iou": "",
                                     "center_dx_px": "", "center_dy_px": "",
                                     "area_ratio": "", "conf": round(float(cf[j]), 3)})

    os.makedirs(out_dir, exist_ok=True)
    cols = ["image", "group", "class", "flag", "iou", "center_dx_px", "center_dy_px",
            "area_ratio", "conf"]
    with open(os.path.join(out_dir, "qc_box_compare.csv"), "w", newline="", encoding="utf-8") as f:
        f.write(",".join(cols) + "\n")
        for r in rows:
            f.write(",".join(str(r.get(c, "")) for c in cols) + "\n")

    flags = {}
    for r in rows:
        flags[r["flag"]] = flags.get(r["flag"], 0) + 1
    ious = [r["iou"] for r in rows if r["flag"] == "ok" or r["flag"] in ("loose", "tight")]
    offs = [math.hypot(r["center_dx_px"], r["center_dy_px"]) for r in rows
            if r["center_dx_px"] != ""]
    out = {"n_rows": len(rows), "flags": flags,
           "iou_median": round(q(ious, .5), 3) if ious else None,
           "iou_p05": round(q(ious, .05), 3) if ious else None,
           "center_offset_px_median": round(q(offs, .5), 1) if offs else None,
           "center_offset_px_p95": round(q(offs, .95), 1) if offs else None}
    print("Model-vs-human box comparison:", json.dumps(out, ensure_ascii=False))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Annotation QC: missed detections / class confusion / loose-tight boxes / box jitter")
    ap.add_argument("--data", default="data", help="dataset root")
    ap.add_argument("--model", default="", help="detector weights (without them only the label-side statistics run)")
    ap.add_argument("--split", default="all", choices=["train", "val", "test", "all"])
    ap.add_argument("--out", default="analysis", help="output directory")
    ap.add_argument("--conf-miss", type=float, default=0.50, help="confidence threshold for missed detection / class confusion")
    ap.add_argument("--jitter-thr-px", type=float, default=25.0, help="center-difference threshold between human box and model box")
    ap.add_argument("--area-tol", type=float, default=0.15, help="allowed deviation of the box area ratio")
    args = ap.parse_args()

    summary = jitter_report(args.data, args.split, args.out)
    if args.model:
        mq = model_qc(args.data, args.split, args.model, args.out,
                      args.conf_miss, args.jitter_thr_px, args.area_tol)
        summary["model_qc"] = mq
        with open(os.path.join(args.out, "qc_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
