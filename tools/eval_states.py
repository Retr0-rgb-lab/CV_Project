#!/usr/bin/env python3
"""DeskCheck state-level evaluation script -- system-level metrics (the Task 4 scope).

Why this script exists
----------------------
`tools/eval_detector.py` measures the **detection layer** (mAP / recall / box center error),
but the system-level metrics required by the scope are:
  - Precision / Recall / F1 for each state (added / removed / moved / unchanged)
  - State macro-F1
  - False alarm rate on "unchanged" photo pairs (counted per photo pair)
  - Diagnostics: center deviation of the predicted boxes of static objects
A perfect detection layer is useless if the state decision is wrong. These two layers must be reported separately.

Key principle: **exactly the same definitions as the scope**
------------------------------------------------------------
This script feeds the detector output straight into the frozen rule set of the scope (same confidence filter,
same pairing rule, same d definition, same tau), then compares it with the GT event table derived from the annotation boxes.
No special cases "to make the metrics look better".

Scope essentials (see docs/plans/final-project-scope-2026-11-19.md)
-------------------------------------------------------------------
  1. At most one instance per class -> one-to-one pairing inside a class
  2. present in before, absent in after -> removed; absent in before, present in after -> added; present in both -> d>tau moved, otherwise unchanged
  3. d = box center pixel distance / sqrt(W^2+H^2); the centers must be mapped back to the original image pixel coordinates
  4. tau = 0.03 (frozen)
  5. A class that appears in neither image -> no output record at all
  6. Scope section 5: spurious added/removed events caused by detection failure (missed detection) must be
     separated from "rule application errors" in the error analysis -> the error detail table carries a "possible cause" column

Input / Output
--------------
Input :
  --pred-csv  existing prediction detail CSV(image,class,conf,x1,y1,x2,y2), may be given several times
  --model      weight path (direct inference, mutually exclusive with --pred-csv)
  --split      val / test / train, multi-select
  --app-conf   application confidence threshold (default 0.25, the scope requires it to be selected on val and then frozen)
  --self-check feed the GT annotation boxes in as predictions -> expect 100% agreement on the state evaluation (script self-check)
Output :
  --out        metrics CSV (per-state P/R/F1 + summary)
  --errors-out error detail CSV (per (pair, class) GT vs prediction, for manual review)
  --json       detail JSON

Example
-------
    # Recompute offline from archived predictions (no GPU needed)
    python3 tools/eval_states.py --split val test \
        --pred-csv analysis/runs/retr0/baseline__*/preds_val.csv \
        --pred-csv analysis/runs/retr0/baseline__*/preds_test.csv \
        --out analysis/results/states_baseline_val.csv \
        --errors-out analysis/results/state_errors_baseline_val.csv
    # Sweep the threshold on val and pick the application threshold
    python3 tools/eval_states.py --split val --sweep-conf --out analysis/results/conf_sweep_val.csv
    # Self-check: GT as prediction
    python3 tools/eval_states.py --split val --self-check
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dataset_format import CLASSES, TAU  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATUSES = ["新增", "移除", "移动", "不变"]
NO_EVENT = "(无事件)"


# ----------------------------------------------------------------- Data loading

def load_pairs(splits: list[str]) -> list[dict]:
    """Read splits/split.csv and take the pairs of the given splits (with absolute image paths)."""
    path = os.path.join(REPO, "splits", "split.csv")
    out = []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["split"] not in splits:
                continue
            r["abs_before"] = os.path.join(REPO, "data", r["before"])
            r["abs_after"] = os.path.join(REPO, "data", r["after"])
            out.append(r)
    return out


def load_gt_events(splits: list[str]) -> dict:
    """Read annotations/events.csv (the GT event table derived from the annotation boxes).

    key = (pair_id, class); value = the state and d of that event.
    """
    path = os.path.join(REPO, "annotations", "events.csv")
    gt = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["split"] not in splits:
                continue
            gt[(r["pair_id"], r["class"])] = {
                "status": r["status"],
                "change": r["change"],
                "d": float(r["d"]) if r["d"] not in ("", None) else None,
                "deliberate": r.get("deliberate", ""),
                "bbox_before": r["bbox_before"],
                "bbox_after": r["bbox_after"],
            }
    return gt


def load_preds_from_csv(paths: list[str]) -> dict:
    """Read the prediction detail -> {absolute image path: [{"cls","conf","bbox"}]}"""
    preds: dict[str, list[dict]] = {}
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                ip = r["image"]
                if not os.path.isabs(ip):
                    ip = os.path.join(REPO, ip)
                preds.setdefault(ip, []).append({
                    "cls": r["class"],
                    "conf": float(r["conf"]),
                    "bbox": [float(r[k]) for k in ("x1", "y1", "x2", "y2")],
                })
    return preds


def preds_from_model(model_path: str, splits: list[str], imgsz: int,
                      conf: float, iou: float, device: str | None) -> dict:
    """Run the model to get predictions (same inference parameters as eval_detector.py)."""
    from ultralytics import YOLO

    pairs = load_pairs(splits)
    imgs = []
    for p in pairs:
        imgs += [p["abs_before"], p["abs_after"]]
    model = YOLO(model_path)
    names = model.model.names if hasattr(model.model, "names") else model.names
    if isinstance(names, list):
        names = dict(enumerate(names))
    idx_to_cls = {}
    for idx, name in names.items():
        nm = str(name).strip().lower()
        if nm in CLASSES:
            idx_to_cls[int(idx)] = nm

    results = model.predict(source=imgs, imgsz=imgsz, conf=conf, iou=iou,
                            max_det=100, device=device, verbose=False)
    preds: dict[str, list[dict]] = {}
    for ip, r in zip(imgs, results):
        items = []
        if r.boxes is not None and len(r.boxes):
            xyxy = r.boxes.xyxy.cpu().numpy()
            confs = r.boxes.conf.cpu().numpy()
            clss = r.boxes.cls.cpu().numpy()
            for b, c, k in zip(xyxy, confs, clss):
                tgt = idx_to_cls.get(int(k))
                if not tgt:
                    continue
                items.append({"cls": tgt, "conf": float(c),
                              "bbox": [float(v) for v in b]})
        preds[ip] = items
    return preds


def preds_from_gt(gt: dict, pairs: list[dict]) -> dict:
    """For the self-check: treat the GT annotation boxes as "perfect predictions"."""
    by_pair: dict[str, list[dict]] = {}
    for (pid, cls), ev in gt.items():
        by_pair.setdefault(pid, []).append((cls, ev))
    preds: dict[str, list[dict]] = {}
    for p in pairs:
        for side, key in (("abs_before", "bbox_before"), ("abs_after", "bbox_after")):
            items = []
            for cls, ev in by_pair.get(p["pair_id"], []):
                raw = ev.get(key) or ""
                if not raw:
                    continue
                bbox = [float(v) for v in raw.split(";")]
                items.append({"cls": cls, "conf": 1.0, "bbox": bbox})
            preds[p[side]] = items
    return preds


# ----------------------------------------------------------------- State derivation

def image_size(path: str) -> tuple[int, int]:
    from PIL import Image
    with Image.open(path) as im:
        return im.size


def displacement(bbox_b, bbox_a, size_b, size_a) -> tuple[float, float]:
    """Compute the displacement d according to the scope.

    It is computed in normalized coordinates, so it is immune to resolution changes:
        dx = cx_a - cx_b (each normalized by its own W)
        dy = cy_a - cy_b (each normalized by its own H)
        d  = hypot(dx, dy*aspect) / sqrt(1 + aspect^2), aspect = H_b/W_b
    For this dataset the before/after resolutions of all 125 pairs are identical, so this
    formula is equivalent to "pixel center distance / sqrt(W^2+H^2)".
    Returns (d, pixel displacement [measured with the before image size]).
    """
    W_b, H_b = size_b
    W_a, H_a = size_a
    cx_b = ((bbox_b[0] + bbox_b[2]) / 2) / W_b
    cy_b = ((bbox_b[1] + bbox_b[3]) / 2) / H_b
    cx_a = ((bbox_a[0] + bbox_a[2]) / 2) / W_a
    cy_a = ((bbox_a[1] + bbox_a[3]) / 2) / H_a
    aspect = H_b / W_b
    dx, dy = cx_a - cx_b, cy_a - cy_b
    d = math.hypot(dx, dy * aspect) / math.sqrt(1.0 + aspect ** 2)
    px = math.hypot((bbox_a[0] + bbox_a[2]) / 2 - (bbox_b[0] + bbox_b[2]) / 2,
                     (bbox_a[1] + bbox_a[3]) / 2 - (bbox_b[1] + bbox_b[3]) / 2)
    return d, px


def pick_best(items: list[dict], cls: str) -> dict | None:
    """At most one instance per class (basic scope range): take the one with the highest confidence."""
    same = [d for d in items if d["cls"] == cls]
    if not same:
        return None
    return max(same, key=lambda d: d["conf"])


def predict_events(pairs: list[dict], preds: dict, app_conf: float,
                   tau: float) -> dict:
    """Turn the predicted boxes into an event table following the scope rules: key=(pair_id, class) -> event."""
    events = {}
    for p in pairs:
        pb = preds.get(p["abs_before"], [])
        pa = preds.get(p["abs_after"], [])
        sb = image_size(p["abs_before"])
        sa = image_size(p["abs_after"])
        for cls in CLASSES:
            db = pick_best(pb, cls)
            da = pick_best(pa, cls)
            # The confidence filter runs before the pairing (scope section 1.2)
            db = db if (db and db["conf"] >= app_conf) else None
            da = da if (da and da["conf"] >= app_conf) else None
            if db and da:
                d, px = displacement(db["bbox"], da["bbox"], sb, sa)
                status = "移动" if d > tau else "不变"
                events[(p["pair_id"], cls)] = {
                    "status": status, "d": d, "px": px,
                    "bbox_before": db["bbox"], "bbox_after": da["bbox"],
                    "conf_before": db["conf"], "conf_after": da["conf"],
                    "n_det_before": len([x for x in pb if x["cls"] == cls]),
                    "n_det_after": len([x for x in pa if x["cls"] == cls]),
                }
            elif db:
                events[(p["pair_id"], cls)] = {
                    "status": "移除", "d": None, "px": None,
                    "bbox_before": db["bbox"], "bbox_after": None,
                    "conf_before": db["conf"], "conf_after": None,
                    "n_det_before": len([x for x in pb if x["cls"] == cls]),
                    "n_det_after": 0,
                }
            elif da:
                events[(p["pair_id"], cls)] = {
                    "status": "新增", "d": None, "px": None,
                    "bbox_before": None, "bbox_after": da["bbox"],
                    "conf_before": None, "conf_after": da["conf"],
                    "n_det_before": 0,
                    "n_det_after": len([x for x in pa if x["cls"] == cls]),
                }
            # Missing on both sides -> no output record at all (scope section 5)
    return events


# ----------------------------------------------------------------- Evaluation

def pct(vals: list[float], q: float) -> float:
    if not vals:
        return float("nan")
    s = sorted(vals)
    k = (len(s) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] if lo == hi else s[lo] + (s[hi] - s[lo]) * (k - lo)


def evaluate(pairs: list[dict], gt: dict, pred: dict, tau: float) -> tuple[dict, list[dict]]:
    """Compare GT with the predictions per (pair, class) and produce the system-level metrics and the error details."""
    confusion = {g: {p: 0 for p in STATUSES} for g in STATUSES}
    tp = {s: 0 for s in STATUSES}
    fp = {s: 0 for s in STATUSES}
    fn = {s: 0 for s in STATUSES}
    support = {s: 0 for s in STATUSES}
    n_records = n_correct = 0
    n_spurious = 0          # the class does not exist in GT but the prediction gives a state (spurious event)
    errors = []
    static_d, moving_d = [], []

    for p in pairs:
        pid = p["pair_id"]
        for cls in CLASSES:
            g = gt.get((pid, cls))
            pr = pred.get((pid, cls))
            gt_status = g["status"] if g else NO_EVENT
            pr_status = pr["status"] if pr else NO_EVENT
            n_records += 1
            if gt_status == pr_status:
                n_correct += 1
            if gt_status in confusion:
                support[gt_status] += 1
                confusion[gt_status][pr_status if pr_status in STATUSES else NO_EVENT] = \
                    confusion[gt_status].get(pr_status if pr_status in STATUSES else NO_EVENT, 0) + 1
            if gt_status == NO_EVENT and pr_status != NO_EVENT:
                n_spurious += 1
            if pr_status in STATUSES:
                if gt_status == pr_status:
                    tp[pr_status] += 1
                else:
                    fp[pr_status] += 1
            if gt_status in STATUSES and gt_status != pr_status:
                fn[gt_status] += 1

            # Diagnostics: center deviation of the predicted box of static objects (the quantity the criterion maps onto)
            if gt_status == "不变" and pr and pr.get("d") is not None:
                static_d.append(pr["d"])
            if gt_status == "移动" and pr and pr.get("d") is not None:
                moving_d.append(pr["d"])

            if gt_status != pr_status:
                reason = classify_error(gt_status, pr_status, g, pr)
                # One more check on a spurious event: is it "class confusion" (an object of another class judged as this one)?
                if gt_status == NO_EVENT and pr is not None:
                    conf_note = find_class_confusion(pid, cls, pr, gt)
                    if conf_note:
                        reason = conf_note
                errors.append({
                    "pair_id": pid, "group": p["group"], "split": p["split"],
                    "class": cls,
                    "gt_status": gt_status, "pred_status": pr_status,
                    "gt_d": (g or {}).get("d"), "pred_d": (pr or {}).get("d"),
                    "pred_conf_before": (pr or {}).get("conf_before"),
                    "pred_conf_after": (pr or {}).get("conf_after"),
                    "n_det_before": (pr or {}).get("n_det_before"),
                    "n_det_after": (pr or {}).get("n_det_after"),
                    "possible_cause": reason,
                })

    # Per-state P/R/F1
    per_status = {}
    for s in STATUSES:
        p_ = tp[s] / (tp[s] + fp[s]) if (tp[s] + fp[s]) else 0.0
        r_ = tp[s] / (tp[s] + fn[s]) if (tp[s] + fn[s]) else 0.0
        f_ = 2 * p_ * r_ / (p_ + r_) if (p_ + r_) else 0.0
        per_status[s] = {"precision": p_, "recall": r_, "f1": f_,
                         "support": support[s], "tp": tp[s], "fp": fp[s], "fn": fn[s]}

    # False alarm rate on "unchanged" photo pairs (counted per photo pair)
    nochange_pairs = 0
    false_alarm_pairs = 0
    for p in pairs:
        pid = p["pair_id"]
        gts = [gt[(pid, c)]["status"] for c in CLASSES if (pid, c) in gt]
        if not gts or any(s != "不变" for s in gts):
            continue
        nochange_pairs += 1
        bad = [c for c in CLASSES
               if (pid, c) in pred and pred[(pid, c)]["status"] != "不变"]
        if bad:
            false_alarm_pairs += 1

    metrics = {
        "n_pairs": len(pairs),
        "n_records": n_records,
        "accuracy": n_correct / n_records if n_records else float("nan"),
        "n_spurious_events": n_spurious,
        "per_status": per_status,
        "macro_f1": sum(per_status[s]["f1"] for s in STATUSES) / len(STATUSES),
        "confusion": confusion,
        "nochange_pairs": nochange_pairs,
        "false_alarm_pairs": false_alarm_pairs,
        "false_alarm_rate": (false_alarm_pairs / nochange_pairs) if nochange_pairs else float("nan"),
        "static_center_p50": pct(static_d, 0.5),
        "static_center_p95": pct(static_d, 0.95),
        "static_center_max": max(static_d) if static_d else float("nan"),
        "static_over_tau_pct": (100.0 * sum(1 for v in static_d if v > tau) / len(static_d)) if static_d else float("nan"),
        "n_static_samples": len(static_d),
        "moving_center_p50": pct(moving_d, 0.5),
        "moving_center_p95": pct(moving_d, 0.95),
        "n_moving_samples": len(moving_d),
    }
    return metrics, errors


def iou_box(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def find_class_confusion(pid: str, cls: str, pr: dict, gt: dict) -> str | None:
    """Is a spurious event actually "an object of another class judged as this one"?

    Observed case: for HK_P51 / HK_P52 the model judged the **physical keyboard** as a calculator
    (IoU 0.97 with the GT keyboard box), so the same spot produced two errors at once:
    a missed detection of the keyboard plus a spurious calculator event. The root cause is class confusion,
    neither a hallucination nor a missing annotation.
    Samples like this are the most valuable review targets for "model-assisted quality control".
    """
    for side in ("before", "after"):
        box = pr.get(f"bbox_{side}")
        if not box:
            continue
        for (p2, c2), ev in gt.items():
            if p2 != pid or c2 == cls:
                continue
            raw = ev.get(f"bbox_{side}") or ""
            if not raw:
                continue
            gbox = [float(v) for v in raw.split(";")]
            v = iou_box(box, gbox)
            if v >= 0.5:
                return f"class confusion: this box overlaps the GT {c2} box with IoU={v:.2f} ({side} image)"
    return None


def classify_error(gt_status: str, pr_status: str, g, pr) -> str:
    """Scope section 5: separate "spurious added/removed events caused by detection failure"
    from "rule application errors".

    Criteria:
      - GT says the object exists (state is unchanged/moved/removed) but the prediction says it appears only in after -> missed detection in before
      - GT says the object exists (state is unchanged/moved/added) but the prediction says it appears only in before -> missed detection in after
      - GT says the class does not exist at all (no event) but the prediction gives a state -> false positive (detected in both images or only in one of them)
      - Both sides say it exists, only the "moved/unchanged" decision is wrong -> localization problem (did the displacement exceed the threshold)
    """
    gt_has = gt_status in ("不变", "移动", "移除", "新增")
    if pr_status == "新增":
        if gt_status == "移除":
            return "suspected missed detection in the before image (GT has the object, detected in after but not in before)"
        if gt_status in ("不变", "移动"):
            return "suspected missed detection in the before image (GT has the object and the before image has a box, but it was not detected)"
        if gt_status == NO_EVENT:
            return "false positive (the class does not exist in GT, detected only in after)"
    if pr_status == "移除":
        if gt_status == "新增":
            return "suspected missed detection in the after image (GT has the object, detected in before but not in after)"
        if gt_status in ("不变", "移动"):
            return "suspected missed detection in the after image (GT has the object and the after image has a box, but it was not detected)"
        if gt_status == NO_EVENT:
            return "false positive (the class does not exist in GT, detected only in before)"
    if pr_status == "移动" and gt_status == "不变":
        d = (pr or {}).get("d")
        return f"box center displacement exceeds the threshold (d={d:.4f} > tau)" if d is not None else "judged as moved"
    if pr_status == "不变" and gt_status == "移动":
        d = (pr or {}).get("d")
        return f"displacement does not exceed the threshold (d={d:.4f} <= tau)" if d is not None else "judged as unchanged"
    if pr_status == "不变" and gt_status == NO_EVENT:
        return "false positive (the class does not exist in GT, detected in both images)"
    if pr_status == NO_EVENT and gt_has:
        return "missed detection (the class was not detected in either image)"
    return "class confusion or wrong state decision"


# ----------------------------------------------------------------- Threshold sweep

def sweep_conf(pairs, gt, preds, taus=None, confs=None) -> list[dict]:
    """Sweep the confidence threshold on the given splits -> state macro-F1, for "select on val and then freeze"."""
    taus = taus or [TAU]
    confs = confs or [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60]
    rows = []
    for c in confs:
        for tau in taus:
            pred = predict_events(pairs, preds, c, tau)
            m, _ = evaluate(pairs, gt, pred, tau)
            rows.append({
                "app_conf": c, "tau": tau,
                "macro_f1": round(m["macro_f1"], 4),
                "accuracy": round(m["accuracy"], 4),
                "false_alarm_rate": round(m["false_alarm_rate"], 4)
                if not math.isnan(m["false_alarm_rate"]) else "",
                "nochange_pairs": m["nochange_pairs"],
                "p_new": round(m["per_status"]["新增"]["precision"], 4),
                "r_new": round(m["per_status"]["新增"]["recall"], 4),
                "p_removed": round(m["per_status"]["移除"]["precision"], 4),
                "r_removed": round(m["per_status"]["移除"]["recall"], 4),
                "p_moved": round(m["per_status"]["移动"]["precision"], 4),
                "r_moved": round(m["per_status"]["移动"]["recall"], 4),
                "p_same": round(m["per_status"]["不变"]["precision"], 4),
                "r_same": round(m["per_status"]["不变"]["recall"], 4),
            })
    return rows


# ----------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser(description="DeskCheck state-level evaluation")
    ap.add_argument("--model", help="weight path (mutually exclusive with --pred-csv)")
    ap.add_argument("--pred-csv", action="append", default=[],
                    help="prediction detail CSV, may be given several times (one per val/test)")
    ap.add_argument("--split", nargs="+", default=["val"], choices=["train", "val", "test"])
    ap.add_argument("--app-conf", type=float, default=0.25, help="application confidence threshold")
    ap.add_argument("--tau", type=float, default=TAU, help="movement threshold (frozen value 0.03)")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.001, help="box emission threshold (used for inference)")
    ap.add_argument("--iou", type=float, default=0.7)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", help="metrics CSV")
    ap.add_argument("--errors-out", help="error detail CSV")
    ap.add_argument("--json", help="detail JSON")
    ap.add_argument("--sweep-conf", action="store_true", help="sweep the confidence threshold and write the threshold selection table")
    ap.add_argument("--self-check", action="store_true",
                    help="feed the GT annotation boxes in as predictions, expect 100%% agreement on the state evaluation")
    args = ap.parse_args()

    if not args.model and not args.pred_csv and not args.self_check:
        ap.error("one of --model / --pred-csv / --self-check is required")

    pairs = load_pairs(args.split)
    gt = load_gt_events(args.split)
    if args.self_check:
        preds = preds_from_gt(gt, pairs)
        print(f"[self-check] feeding the GT annotation boxes in as predictions, split={args.split}, "
              f"{len(pairs)} pairs / {len(gt)} GT events")
    elif args.model:
        preds = preds_from_model(args.model, args.split, args.imgsz, args.conf,
                                 args.iou, args.device)
    else:
        preds = load_preds_from_csv(args.pred_csv)

    if args.sweep_conf:
        rows = sweep_conf(pairs, gt, preds, taus=[args.tau])
        if args.out:
            os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
            with open(args.out, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
            print(f"threshold sweep table written: {os.path.relpath(args.out, REPO)}")
        best = max(rows, key=lambda r: (r["macro_f1"], -r["app_conf"]))
        print("\nconf   macro_f1  accuracy   unchanged-pair false alarm rate")
        for r in rows:
            mark = " <-best" if r is best else ""
            print(f"{r['app_conf']:<6}{r['macro_f1']:<10.4f}{r['accuracy']:<9.4f}"
                  f"{str(r['false_alarm_rate']):<12}{mark}")
        print(f"\nrecommended application threshold: conf={best['app_conf']} (macro_f1={best['macro_f1']})")
        return

    pred_events = predict_events(pairs, preds, args.app_conf, args.tau)
    metrics, errors = evaluate(pairs, gt, pred_events, args.tau)

    # --- Output ---
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        cols = ["split", "app_conf", "tau", "n_pairs", "n_records", "accuracy",
                "macro_f1", "n_spurious_events", "status", "precision", "recall",
                "f1", "support", "tp", "fp", "fn", "nochange_pairs", "false_alarm_pairs",
                "false_alarm_rate", "static_center_p50", "static_center_p95",
                "static_center_max", "static_over_tau_pct", "n_static_samples",
                "moving_center_p50", "moving_center_p95", "n_moving_samples"]
        with open(args.out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for s in STATUSES:
                ps = metrics["per_status"][s]
                w.writerow({
                    "split": ",".join(args.split), "app_conf": args.app_conf, "tau": args.tau,
                    "n_pairs": metrics["n_pairs"], "n_records": metrics["n_records"],
                    "accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"],
                    "n_spurious_events": metrics["n_spurious_events"],
                    "status": s, "precision": ps["precision"], "recall": ps["recall"],
                    "f1": ps["f1"], "support": ps["support"], "tp": ps["tp"],
                    "fp": ps["fp"], "fn": ps["fn"],
                    "nochange_pairs": metrics["nochange_pairs"],
                    "false_alarm_pairs": metrics["false_alarm_pairs"],
                    "false_alarm_rate": metrics["false_alarm_rate"],
                    "static_center_p50": metrics["static_center_p50"],
                    "static_center_p95": metrics["static_center_p95"],
                    "static_center_max": metrics["static_center_max"],
                    "static_over_tau_pct": metrics["static_over_tau_pct"],
                    "n_static_samples": metrics["n_static_samples"],
                    "moving_center_p50": metrics["moving_center_p50"],
                    "moving_center_p95": metrics["moving_center_p95"],
                    "n_moving_samples": metrics["n_moving_samples"],
                })
        print(f"metrics table written: {os.path.relpath(args.out, REPO)}")

    if args.errors_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.errors_out)), exist_ok=True)
        cols_e = ["pair_id", "group", "split", "class", "gt_status", "pred_status",
                  "gt_d", "pred_d", "pred_conf_before", "pred_conf_after",
                  "n_det_before", "n_det_after", "possible_cause"]
        with open(args.errors_out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols_e)
            w.writeheader()
            w.writerows(errors)
        print(f"error details written: {os.path.relpath(args.errors_out, REPO)} ({len(errors)} rows)")

    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump({"split": args.split, "app_conf": args.app_conf, "tau": args.tau,
                       "metrics": metrics, "n_errors": len(errors)},
                      f, ensure_ascii=False, indent=1, default=str)
        print(f"details written: {os.path.relpath(args.json, REPO)}")

    # --- Console summary ---
    print(f"\n== State-level evaluation | split={','.join(args.split)} | app_conf={args.app_conf} | "
          f"tau={args.tau} | {metrics['n_pairs']} pairs / {metrics['n_records']} (pair, class) decisions")
    print(f"{'state':<8}{'P':>8}{'R':>8}{'F1':>8}{'support':>9}{'TP':>6}{'FP':>6}{'FN':>6}")
    for s in STATUSES:
        ps = metrics["per_status"][s]
        print(f"{s:<8}{ps['precision']:>8.4f}{ps['recall']:>8.4f}{ps['f1']:>8.4f}"
              f"{ps['support']:>9}{ps['tp']:>6}{ps['fp']:>6}{ps['fn']:>6}")
    print(f"\nState macro-F1 : {metrics['macro_f1']:.4f}")
    print(f"Overall accuracy: {metrics['accuracy']:.4f}")
    print(f"Spurious events (a state was predicted although GT has no such class): {metrics['n_spurious_events']}")
    print(f"False alarm rate on \"unchanged\" photo pairs (counted per pair): {metrics['false_alarm_pairs']}/{metrics['nochange_pairs']}"
          f" = {metrics['false_alarm_rate']:.4f}")
    print(f"Center deviation of the predicted boxes of static objects: p50={metrics['static_center_p50']:.5f} "
          f"p95={metrics['static_center_p95']:.5f} max={metrics['static_center_max']:.5f} "
          f"share over tau={metrics['static_over_tau_pct']:.1f}% (n={metrics['n_static_samples']})")
    print(f"Predicted d for moved objects: p50={metrics['moving_center_p50']:.4f} "
          f"p95={metrics['moving_center_p95']:.4f} (n={metrics['n_moving_samples']})")
    print("\nConfusion matrix (rows=GT, columns=prediction):")
    hdr = "".join(f"{s:>8}" for s in STATUSES)
    print(f"{'':<8}{hdr}")
    for g in STATUSES:
        row = metrics["confusion"][g]
        cells = "".join(f"{(row.get(p, 0) if p in STATUSES else 0):>8}" for p in STATUSES)
        print(f"{g:<8}{cells}")
    if errors:
        print(f"\n{len(errors)} errors, first 10:")
        for e in errors[:10]:
            print(f"  {e['pair_id']:<10}{e['class']:<11}GT={e['gt_status']:<8}"
                  f"pred={e['pred_status']:<8}{e['possible_cause']}")

    if args.self_check:
        ok = (metrics["accuracy"] == 1.0 and len(errors) == 0)
        print("\n[self-check] " + ("✅ the state evaluation agrees with GT completely, the script logic is correct"
                                    if ok else "❌ self-check failed: does not agree with GT"))
        if not ok:
            sys.exit(1)


if __name__ == "__main__":
    main()
