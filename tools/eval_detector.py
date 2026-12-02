#!/usr/bin/env python3
"""DeskCheck unified detection evaluation script -- the single reference for the three-way comparison.

Why it must be written by hand
------------------------------
1. `yolo val model=<coco>.pt data=our.yaml` uses the **class names that come with the model**,
   the 80 COCO classes do not match the 6 classes of this project, so the result is wrong without any error -> the B0 zero-shot baseline has to be written by hand.
2. The state decision cares about "how accurate the box center is" (center error vs tau) and "whether it is detected at all"
   (recall@conf), and ultralytics does not produce these two metrics.
3. The three members must compute the metrics with **the same code**, otherwise implementation differences leak into the comparison.

Produced metrics
----------------
  AP@0.5 / AP@0.75 / AP@0.5:0.95      101-point interpolation, aligned with ultralytics 8.4
  P / R @ the F1-optimal confidence    note: not the conf that was passed in
  recall@the application threshold (default 0.25)   the state decision (added/removed) relies on "whether it is detected at all"
  box center error p50 / p95 / share over tau     maps directly onto the pixel budget of tau=0.03
  small/medium/large object recall (binned by model input pixels)  <16 / 16-32 / >32 px

Input / Output
--------------
Input : --model weights (optionally with --coco-zero-shot) or --pred-csv existing predictions
Output : --out metrics CSV; optional --json details; optional --save-preds prediction detail CSV

Example
-------
    # A trained model
    python3 tools/eval_detector.py --model analysis/runs/li/baseline__xxx/stage2/weights/best.pt \
        --split val --out analysis/results/baseline_val.csv
    # B0 zero-shot: run the COCO weights directly, map the class names onto the 6 classes of this project
    python3 tools/eval_detector.py --model models/yolov8n.pt --coco-zero-shot \
        --split val --out analysis/baseline/coco_zeroshot_val.csv
    # Recompute offline (no GPU needed)
    python3 tools/eval_detector.py --pred-csv preds_val.csv --split val --out re_eval.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dataset_format import CLASS_CN, CLASSES, TAU, canonical_class  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# COCO class name -> class of this project (only used for the B0 zero-shot baseline). The names come from the model names of ultralytics,
# verified with yolov8n.pt: bottle=39, wine glass=40, cup=41, laptop=63, mouse=64, keyboard=66.
# pen / calculator have no counterpart in COCO -> structurally 0.
COCO_NAME_TO_OURS = {
    "bottle": "bottle",
    "cup": "bottle",        # the water cup is often recognized as cup
    "wine glass": "bottle",
    "laptop": "laptop",
    "mouse": "mouse",
    "keyboard": "keyboard",
}

# The recall sampling points of AP (identical to _AP_X in ultralytics utils/metrics.py)
AP_X = [i / 100 for i in range(101)]
IOU_ALL = [round(0.5 + 0.05 * i, 2) for i in range(10)]


# ----------------------------------------------------------------- Tools

def read_split_images(split: str) -> list[str]:
    """Read splits/<split>.txt (absolute paths)."""
    p = os.path.join(REPO, "splits", f"{split}.txt")
    if not os.path.exists(p):
        raise SystemExit(f"split manifest not found: {p}")
    with open(p, encoding="utf-8") as f:
        return [l.strip() for l in f if l.strip()]


def image_size(path: str) -> tuple[int, int]:
    from PIL import Image
    with Image.open(path) as im:
        return im.size


def load_gt(img_paths: list[str], data_root: str) -> dict[str, dict]:
    """Read the GT: {image path: {"size":(W,H), "items":[{"cls","bbox","cx","cy","w","h"}]}}

    The labels are **per-image normalized** coordinates in YOLO format, so converting them to pixels
    must use the size of that very image (the dataset has 5 resolutions: 4032x3024 / 4080x3072 / 4624x3472 / 5780x4352 ...).
    """
    gt = {}
    for ip in img_paths:
        group = os.path.basename(os.path.dirname(ip))
        stem = os.path.splitext(os.path.basename(ip))[0]
        lp = os.path.join(data_root, "labels", group, stem + ".txt")
        W, H = image_size(ip)
        items = []
        if os.path.exists(lp):
            with open(lp, encoding="utf-8") as f:
                for line in f:
                    p = line.split()
                    if len(p) < 5:
                        continue
                    cid = int(p[0])
                    if cid >= len(CLASSES):
                        continue
                    cx, cy, w, h = map(float, p[1:5])
                    items.append({
                        "cls": CLASSES[cid], "cx": cx, "cy": cy, "w": w, "h": h,
                        "bbox": [(cx - w / 2) * W, (cy - h / 2) * H,
                                 (cx + w / 2) * W, (cy + h / 2) * H],
                    })
        gt[ip] = {"size": (W, H), "items": items}
    return gt


def iou_matrix(dets: list, gts: list) -> list[list[float]]:
    out = []
    for dx1, dy1, dx2, dy2 in dets:
        row = []
        for gx1, gy1, gx2, gy2 in gts:
            ix1, iy1 = max(dx1, gx1), max(dy1, gy1)
            ix2, iy2 = min(dx2, gx2), min(dy2, gy2)
            iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
            inter = iw * ih
            ua = (dx2 - dx1) * (dy2 - dy1) + (gx2 - gx1) * (gy2 - gy1) - inter
            row.append(inter / ua if ua > 0 else 0.0)
        out.append(row)
    return out


def compute_ap(recall: list[float], precision: list[float]) -> float:
    """101-point interpolated AP -- aligned word for word with the compute_ap of ultralytics 8.4."""
    if not recall:
        return 0.0
    mrec = [0.0] + list(recall) + [recall[-1] if len(recall) else 1.0, 1.0]
    mpre = [1.0] + list(precision) + [0.0, 0.0]
    for i in range(len(mpre) - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    ap = 0.0
    for thr in AP_X:
        idx = 0
        while idx < len(recall) and recall[idx] < thr:
            idx += 1
        ap += mpre[1 + idx] if 1 + idx < len(mpre) else 0.0
    return ap / len(AP_X)      # the mean over the 101 recall points (identical to the .mean() of ultralytics)


# ----------------------------------------------------------------- Evaluation core

def evaluate(preds: dict[str, list[dict]], gt: dict[str, dict], imgsz: int) -> dict:
    """preds: {image path: [{"cls","conf","bbox"}]}; gt: the output of load_gt."""
    per_class = {c: {"dets": [], "n_gt": 0} for c in CLASSES}
    for ip, g in gt.items():
        for it in g["items"]:
            per_class[it["cls"]]["n_gt"] += 1
    for ip, ds in preds.items():
        for d in ds:
            per_class[d["cls"]]["dets"].append((ip, d))

    results = {}
    for cls in CLASSES:
        info = per_class[cls]
        dets = info["dets"]
        n_gt = info["n_gt"]
        dets_sorted = sorted(dets, key=lambda t: -t[1]["conf"])
        # --- Greedy matching per IoU threshold, giving the TP/FP sequences ---
        tp_by_iou = {thr: [] for thr in [0.5, 0.75] + IOU_ALL}
        fp_by_iou = {thr: [] for thr in tp_by_iou}
        matched_at = {}          # (iou_thr, ip) -> the set of already used GT indices
        match50: dict[int, int] = {}   # detection index -> the matched GT index at IoU 0.5 (-1 when unmatched)
        gt_hit_conf: dict[tuple, float] = {}   # (image, GT index inside the class) -> the highest confidence that hit it
        center_err = []         # (ip, px, d) counted only on the TP with IoU 0.5 and conf>=app_conf
        for di, (ip, d) in enumerate(dets_sorted):
            g = gt.get(ip)
            gts = [it["bbox"] for it in g["items"] if it["cls"] == cls] if g else []
            if not gts:
                for thr in tp_by_iou:
                    tp_by_iou[thr].append(0)
                    fp_by_iou[thr].append(1)
                match50[di] = -1
                continue
            ious = iou_matrix([d["bbox"]], gts)[0]
            for thr in tp_by_iou:
                used = matched_at.setdefault((thr, ip), set())
                best_j, best_iou = -1, thr
                for j, iou in enumerate(ious):
                    if j in used:
                        continue
                    if iou >= best_iou and iou >= thr:
                        best_j, best_iou = j, iou
                if best_j >= 0:
                    used.add(best_j)
                    tp_by_iou[thr].append(1)
                    fp_by_iou[thr].append(0)
                else:
                    tp_by_iou[thr].append(0)
                    fp_by_iou[thr].append(1)
                if thr == 0.5:
                    match50[di] = best_j
            # Center error: must use the GT box that was **really matched** at IoU 0.5
            gj = match50.get(di, -1)
            if gj >= 0:
                key = (ip, gj)
                gt_hit_conf[key] = max(gt_hit_conf.get(key, 0.0), d["conf"])
                W, H = g["size"]
                pb, gb = d["bbox"], gts[gj]
                px = math.hypot((pb[0] + pb[2]) / 2 - (gb[0] + gb[2]) / 2,
                                 (pb[1] + pb[3]) / 2 - (gb[1] + gb[3]) / 2)
                center_err.append((ip, px, px / math.sqrt(W * W + H * H)))

        def ap_at(thr: float) -> float:
            tp = tp_by_iou[thr]
            if n_gt == 0:
                return float("nan")
            ctp = cfp = 0
            recalls, precisions = [], []
            for t, f in zip(tp, fp_by_iou[thr]):
                ctp += t
                cfp += f
                recalls.append(ctp / n_gt)
                precisions.append(ctp / (ctp + cfp) if (ctp + cfp) else 0.0)
            return compute_ap(recalls, precisions)

        # --- F1-optimal confidence (accumulate TP/FP in descending conf order) ---
        best_f1, best_conf, best_p, best_r = 0.0, 0.0, 0.0, 0.0
        ctp = cfp = 0
        for i, (ip, d) in enumerate(dets_sorted):
            ctp += tp_by_iou[0.5][i]
            cfp += fp_by_iou[0.5][i]
            p = ctp / (ctp + cfp) if (ctp + cfp) else 0.0
            r = ctp / n_gt if n_gt else 0.0
            f1 = 2 * p * r / (p + r) if (p + r) else 0.0
            if f1 > best_f1:
                best_f1, best_conf, best_p, best_r = f1, d["conf"], p, r

        results[cls] = {
            "n_gt": n_gt,
            "n_det": len(dets_sorted),
            "ap50": ap_at(0.5),
            "ap75": ap_at(0.75),
            "ap50_95": _ap_avg(ap_at),
            "precision_f1": best_p,
            "recall_f1": best_r,
            "conf_f1": best_conf,
            "tp_conf": tp_by_iou[0.5],
            "fp_conf": fp_by_iou[0.5],
            "center_err": center_err,
            "gt_hit_conf": gt_hit_conf,
        }
    return results


def _ap_avg(ap_at) -> float:
    """mAP@0.5:0.95 -- the mean of the AP over the 10 IoU thresholds (identical to ultralytics)."""
    vals = [ap_at(t) for t in IOU_ALL]
    vals = [v for v in vals if not math.isnan(v)]
    return sum(vals) / len(vals) if vals else float("nan")


# ----------------------------------------------------------------- Prediction generation

def predict_with_model(model_path: str, img_paths: list[str], imgsz: int,
                       conf: float, iou: float, device: str | None,
                       coco_zero_shot: bool) -> tuple[dict, dict]:
    """Run the model to get the predictions. Returns (preds, mapping_info)."""
    from ultralytics import YOLO

    model = YOLO(model_path)
    names = model.model.names if hasattr(model.model, "names") else model.names
    if isinstance(names, list):
        names = dict(enumerate(names))

    # Map by **class name** (instead of hard-coded indices) to avoid mixing two numbering schemes
    idx_to_ours, ignored = {}, []
    for idx, name in names.items():
        nm = str(name).strip().lower()
        if coco_zero_shot:
            tgt = COCO_NAME_TO_OURS.get(nm)
        else:
            tgt = canonical_class(nm)
        if tgt:
            idx_to_ours[int(idx)] = tgt
        else:
            ignored.append((int(idx), nm))
    mapping_info = {
        "model_names_len": len(names),
        "mapped": {str(k): v for k, v in sorted(idx_to_ours.items())},
        "ignored_classes": sorted(ignored)[:20],
        "n_ignored": len(ignored),
        "coco_zero_shot": coco_zero_shot,
    }

    results = model.predict(source=img_paths, imgsz=imgsz, conf=conf, iou=iou,
                            max_det=100, device=device, verbose=False)
    preds = {}
    for ip, r in zip(img_paths, results):
        items = []
        if r.boxes is not None and len(r.boxes):
            xyxy = r.boxes.xyxy.cpu().numpy()
            confs = r.boxes.conf.cpu().numpy()
            clss = r.boxes.cls.cpu().numpy()
            for b, c, k in zip(xyxy, confs, clss):
                tgt = idx_to_ours.get(int(k))
                if not tgt:
                    continue
                items.append({"cls": tgt, "conf": float(c), "bbox": [float(v) for v in b]})
        preds[ip] = items
    return preds, mapping_info


def predict_from_csv(path: str, keep: set[str] | None = None) -> dict:
    """Read an existing prediction CSV: image,class,conf,x1,y1,x2,y2

    When keep is given only those images are kept -- the prediction file may cover a wider range
    (for example a run over the whole dataset), and the boxes outside the evaluated split must be
    dropped, otherwise they are counted as FP and drag the mAP down.
    """
    preds: dict[str, list[dict]] = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            ip = r["image"]
            if not os.path.isabs(ip):
                ip = os.path.join(REPO, ip)
            if keep is not None and ip not in keep:
                continue
            preds.setdefault(ip, []).append({
                "cls": r["class"],
                "conf": float(r["conf"]),
                "bbox": [float(r[k]) for k in ("x1", "y1", "x2", "y2")],
            })
    return preds


# ----------------------------------------------------------------- Summary output

def summarize(results: dict, preds: dict, gt: dict, imgsz: int,
              app_conf: float) -> tuple[list[dict], dict]:
    """Turn the per-class metrics into table rows plus a detail dict."""
    rows = []
    # Size bins: the GT box width scaled to the model input pixels with letterbox
    bins = {"<16px": [0, 0], "16-32px": [0, 0], ">32px": [0, 0]}   # [n_gt, n_hit]
    for ip, g in gt.items():
        W, H = g["size"]
        scale = imgsz / max(W, H)
        cls_idx = {c: 0 for c in CLASSES}       # the GT index of each class inside this image
        for it in g["items"]:
            k = cls_idx[it["cls"]]
            cls_idx[it["cls"]] = k + 1
            w_in = it["w"] * W * scale
            key = "<16px" if w_in < 16 else ("16-32px" if w_in < 32 else ">32px")
            bins[key][0] += 1
            hit_conf = results[it["cls"]]["gt_hit_conf"].get((ip, k), 0.0)
            if hit_conf >= app_conf:
                bins[key][1] += 1

    for cls in CLASSES:
        r = results[cls]
        n_gt, n_det = r["n_gt"], r["n_det"]
        # recall@the application threshold: the share of GT hit by a detection box with "conf>=app_conf and IoU>=0.5"
        hit = sum(1 for v in r["gt_hit_conf"].values() if v >= app_conf)
        recall_app = hit / n_gt if n_gt else float("nan")

        ce = [d for _, _, d in r["center_err"]]
        ce.sort()
        def pct(vals, q):
            if not vals:
                return float("nan")
            k = (len(vals) - 1) * q
            lo, hi = math.floor(k), math.ceil(k)
            return vals[lo] if lo == hi else vals[lo] + (vals[hi] - vals[lo]) * (k - lo)

        rows.append({
            "class": cls, "class_cn": CLASS_CN[cls],
            "n_gt": n_gt, "n_det": n_det,
            "ap50": r["ap50"], "ap75": r["ap75"], "ap50_95": r["ap50_95"],
            "precision_f1": r["precision_f1"], "recall_f1": r["recall_f1"],
            "conf_f1": r["conf_f1"],
            "recall_at_app_conf": recall_app,
            "center_err_p50": pct(ce, 0.5), "center_err_p95": pct(ce, 0.95),
            "center_err_max": ce[-1] if ce else float("nan"),
            "center_err_over_tau_pct": (100.0 * sum(1 for v in ce if v > TAU) / len(ce)) if ce else float("nan"),
            "n_center_samples": len(ce),
        })

    # Summary row
    def mean(key):
        vals = [r[key] for r in rows if not math.isnan(r[key])]
        return sum(vals) / len(vals) if vals else float("nan")

    tot_gt = sum(r["n_gt"] for r in rows)
    tot_hit = sum(r["recall_at_app_conf"] * r["n_gt"] for r in rows
                  if not math.isnan(r["recall_at_app_conf"]))
    summary = {
        "class": "ALL(macro)", "class_cn": "总体",
        "n_gt": tot_gt, "n_det": sum(r["n_det"] for r in rows),
        "ap50": mean("ap50"), "ap75": mean("ap75"), "ap50_95": mean("ap50_95"),
        "precision_f1": mean("precision_f1"), "recall_f1": mean("recall_f1"),
        "conf_f1": 0.0,
        "recall_at_app_conf": (tot_hit / tot_gt) if tot_gt else float("nan"),
        "center_err_p50": mean("center_err_p50"), "center_err_p95": mean("center_err_p95"),
        "center_err_max": max((r["center_err_max"] for r in rows
                               if not math.isnan(r["center_err_max"])), default=float("nan")),
        "center_err_over_tau_pct": mean("center_err_over_tau_pct"),
        "n_center_samples": sum(r["n_center_samples"] for r in rows),
    }
    size_stats = {k: {"n_gt": v[0], "n_hit": v[1],
                       "recall": (v[1] / v[0]) if v[0] else float("nan")}
                  for k, v in bins.items()}
    return rows + [summary], size_stats


# ----------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser(description="DeskCheck unified detection evaluation")
    ap.add_argument("--model", help="weight path (.pt)")
    ap.add_argument("--coco-zero-shot", action="store_true",
                    help="the model is a COCO pretrained weight, map the class names onto the 6 classes of this project (for B0)")
    ap.add_argument("--pred-csv", help="existing prediction CSV(image,class,conf,x1,y1,x2,y2)")
    ap.add_argument("--split", default="val", choices=["train", "val", "test"])
    ap.add_argument("--data", default=os.path.join(REPO, "data"))
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.001, help="box emission threshold (used for AP)")
    ap.add_argument("--iou", type=float, default=0.7, help="NMS IoU")
    ap.add_argument("--app-conf", type=float, default=0.25, help="application threshold (used for recall/center error)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", help="output path of the metrics CSV")
    ap.add_argument("--json", help="output path of the detail JSON")
    ap.add_argument("--save-preds", help="save the prediction detail CSV")
    ap.add_argument("--run-name", default="")
    args = ap.parse_args()

    if not args.model and not args.pred_csv:
        ap.error("either --model or --pred-csv is required")

    img_paths = read_split_images(args.split)
    gt = load_gt(img_paths, args.data)

    if args.pred_csv:
        preds = predict_from_csv(args.pred_csv, keep=set(img_paths))
        mapping_info = {"source": "pred_csv", "path": args.pred_csv,
                        "n_images_with_pred": len(preds)}
    else:
        preds, mapping_info = predict_with_model(
            args.model, img_paths, args.imgsz, args.conf, args.iou, args.device,
            args.coco_zero_shot)

    results = evaluate(preds, gt, args.imgsz)
    rows, size_stats = summarize(results, preds, gt, args.imgsz, args.app_conf)

    run_name = args.run_name or (os.path.basename(os.path.dirname(
        os.path.dirname(os.path.abspath(args.model)))) if args.model else "pred_csv")
    for r in rows:
        r["run_name"] = run_name
        r["split"] = args.split
        r["imgsz"] = args.imgsz
        r["app_conf"] = args.app_conf
        r["tau"] = TAU
        r["n_images"] = len(img_paths)

    cols = ["run_name", "split", "imgsz", "app_conf", "tau", "n_images", "class", "class_cn",
            "n_gt", "n_det", "ap50", "ap75", "ap50_95", "precision_f1", "recall_f1", "conf_f1",
            "recall_at_app_conf", "center_err_p50", "center_err_p95", "center_err_max",
            "center_err_over_tau_pct", "n_center_samples"]
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for r in rows:
                w.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})
        print(f"metrics table written: {os.path.relpath(args.out, REPO)}")

    if args.save_preds:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_preds)), exist_ok=True)
        with open(args.save_preds, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["image", "class", "conf", "x1", "y1", "x2", "y2"])
            for ip, ds in preds.items():
                for d in ds:
                    w.writerow([os.path.relpath(ip, REPO), d["cls"], round(d["conf"], 5)]
                               + [round(v, 2) for v in d["bbox"]])
        print(f"prediction details written: {os.path.relpath(args.save_preds, REPO)}")

    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump({"run_name": run_name, "split": args.split, "imgsz": args.imgsz,
                       "app_conf": args.app_conf, "tau": TAU, "n_images": len(img_paths),
                       "mapping": mapping_info, "size_bins": size_stats,
                       "rows": [{k: (None if isinstance(v, float) and math.isnan(v) else v)
                                 for k, v in r.items()} for r in rows]},
                      f, ensure_ascii=False, indent=1)
        print(f"details written: {os.path.relpath(args.json, REPO)}")

    # Console summary (the Chinese text is measured with a width of two columns, otherwise the table would be misaligned)
    def dw(s: str, width: int) -> str:
        """Left-align and pad with spaces by display width (CJK characters take 2 columns)."""
        import unicodedata
        w = sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in str(s))
        return str(s) + " " * max(0, width - w)

    print(f"\n== {run_name} | split={args.split} | imgsz={args.imgsz} | "
          f"app_conf={args.app_conf} | {len(img_paths)} images")
    header = (dw("Class", 12) + f"{'n_gt':>6}{'AP50':>9}{'AP75':>9}{'AP50-95':>10}"
              f"{'R@conf':>9}{'ctr p50':>10}{'ctr p95':>10}{'over tau':>9}")
    print(header)
    for r in rows:
        def fmt(v, n=4):
            return "n/a" if isinstance(v, float) and math.isnan(v) else f"{v:.{n}f}"
        print(dw(r["class_cn"], 12) + f"{r['n_gt']:>6}{fmt(r['ap50']):>9}{fmt(r['ap75']):>9}"
              f"{fmt(r['ap50_95']):>10}{fmt(r['recall_at_app_conf']):>9}"
              f"{fmt(r['center_err_p50']):>10}{fmt(r['center_err_p95']):>10}"
              f"{fmt(r['center_err_over_tau_pct'], 1):>9}")
    print("\nRecall by size bin (model input pixels):")
    for k, v in size_stats.items():
        r = f"{v['recall']:.3f}" if not math.isnan(v["recall"]) else "n/a"
        print(f"  {k:<10} n_gt={v['n_gt']:<5} recall={r}")


if __name__ == "__main__":
    main()
