#!/usr/bin/env python3
"""Write the prediction-side event table in the same schema as the annotation-side one.

Purpose
-------
Task 3 asks for a prediction-side result file with the same schema as the annotation-side
event table (`annotations/events.csv`). `tools/eval_states.py` currently only writes
metric tables (`states_valtest.csv`, 27 metric columns) and an error detail table, so
there is no per-event record of what the model actually predicted.

This script reuses the frozen state-derivation rules from `tools/eval_states.py`
(`predict_events` / `displacement` / `pick_best`) and re-shapes the result into the
19 columns of `dataset_format.EVENT_COLUMNS`, so that a prediction row and a ground-truth
row can be compared column by column.

The `deliberate` column records "what was physically done" (from
`annotations/collection_log.csv`). It has no meaning for a prediction, so it is left
empty here rather than faked.

Inputs
------
--pred-csv <file>...   prediction detail CSV, one per split (columns: image,class,conf,x1,y1,x2,y2)
                       (mutually exclusive with --model)
--model <weights>      run inference instead of reading a prediction CSV
--split <split>...     which splits to cover (default: val test)
--app-conf <float>     application confidence threshold (default: the frozen 0.25)
--tau <float>          movement threshold (default: the frozen 0.03)
--out <csv>            output CSV (default: analysis/pred_events.csv)
--json <json>          output JSON (default: analysis/pred_events.json)
--self-check           feed the GT boxes in as predictions and require an exact match with
                       annotations/events.csv on every column except `deliberate`

Outputs
-------
<out>    one row per predicted object event, columns = dataset_format.EVENT_COLUMNS
<json>   {"tau": ..., "app_conf": ..., "events": [...]}

Usage: python3 tools/write_pred_events.py --pred-csv a.csv b.csv --split val test
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset_format import (CHANGE_CN, CLASSES, CLASS_CN, EVENT_COLUMNS, TAU, is_change)
from eval_states import (displacement, image_size, load_pairs, load_preds_from_csv,
                         pick_best, predict_events, preds_from_model)

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# status -> the "change" key used by the annotation side
STATUS_TO_CHANGE = {"新增": "added", "移除": "removed", "移动": "moved", "不变": "moved"}


def _fmt_box(bbox) -> str:
    """Annotation-side format: ';' joined, one decimal."""
    return ";".join(f"{v:.1f}" for v in bbox) if bbox else ""


def _fmt_center(bbox) -> str:
    """Center of the box, computed from the box as it is written out (1 decimal).

    The annotation side rounds the box corners to one decimal first and then takes the
    center, so computing the center from unrounded corners differs by 0.1 in the last
    digit. Round the corners first to stay identical.
    """
    if not bbox:
        return ""
    x1, y1, x2, y2 = (round(v, 1) for v in bbox)
    return f"{(x1 + x2) / 2:.1f};{(y1 + y2) / 2:.1f}"


def self_check_predict_events(pairs: list[dict], preds: dict, app_conf: float,
                              tau: float) -> dict:
    """predict_events() but taking d from the unrounded box when one is available.

    Only used by --self-check: it reproduces the annotation side exactly, which derives d
    from the raw label coordinates while writing the box rounded to one decimal.
    """
    events = {}
    for p in pairs:
        pb = preds.get(p["abs_before"], [])
        pa = preds.get(p["abs_after"], [])
        for cls in CLASSES:
            db = pick_best(pb, cls)
            da = pick_best(pa, cls)
            db = db if (db and db["conf"] >= app_conf) else None
            da = da if (da and da["conf"] >= app_conf) else None
            if db and da:
                raw_b = db.get("bbox_raw", db["bbox"])
                raw_a = da.get("bbox_raw", da["bbox"])
                d, _ = displacement(raw_b, raw_a, image_size(p["abs_before"]),
                                    image_size(p["abs_after"]))
                _, px = displacement(db["bbox"], da["bbox"],
                                    image_size(p["abs_before"]), image_size(p["abs_after"]))
                events[(p["pair_id"], cls)] = {
                    "status": "移动" if d > tau else "不变", "d": d, "px": px,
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
    return events


def to_event_rows(pairs: list[dict], pred_events: dict, tau: float) -> list[dict]:
    """Reshape predict_events() output into annotation-side event dicts."""
    rows = []
    for p in pairs:
        pid = p["pair_id"]
        for cls in CLASSES:
            ev = pred_events.get((pid, cls))
            if ev is None:
                continue      # missing on both sides -> no record (scope section 5)
            status = ev["status"]
            change = STATUS_TO_CHANGE[status]
            d = ev["d"]
            rows.append({
                "pair_id": pid,
                "group": p["group"],
                "split": p["split"],
                "before": os.path.basename(p["abs_before"]),
                "after": os.path.basename(p["abs_after"]),
                "class": cls,
                "class_cn": CLASS_CN[cls],
                "change": change,
                "status": status,
                "is_change": is_change(status),
                "bbox_before": ev["bbox_before"],
                "bbox_after": ev["bbox_after"],
                "center_before": _fmt_center(ev["bbox_before"]),
                "center_after": _fmt_center(ev["bbox_after"]),
                "displacement_px": round(ev["px"], 1) if ev["px"] is not None else "",
                "d": round(d, 4) if d is not None else "",
                "above_tau": (d > tau) if d is not None else "",
                "matched": ev["bbox_before"] is not None and ev["bbox_after"] is not None,
                "deliberate": "",      # meaningless for a prediction -> left empty
                # kept for the JSON only, not part of EVENT_COLUMNS
                "conf_before": ev["conf_before"],
                "conf_after": ev["conf_after"],
                "n_det_before": ev["n_det_before"],
                "n_det_after": ev["n_det_after"],
            })
    # Same ordering as the annotation side: pairs in splits/split.csv order, then CLASSES
    # order inside a pair. A plain string sort would put G10_P01 before G1_P01.
    pair_order = {p["pair_id"]: i for i, p in enumerate(pairs)}
    rows.sort(key=lambda r: (pair_order[r["pair_id"]], CLASSES.index(r["class"])))
    return rows


def write_csv(path: str, rows: list[dict]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(EVENT_COLUMNS)
        for e in rows:
            w.writerow([
                e["pair_id"], e["group"], e["split"], e["before"], e["after"],
                e["class"], e["class_cn"], CHANGE_CN[e["change"]], e["status"],
                "是" if e["is_change"] else "否",
                _fmt_box(e["bbox_before"]), _fmt_box(e["bbox_after"]),
                e["center_before"], e["center_after"],
                e["displacement_px"], e["d"], e["above_tau"], e["matched"],
                e["deliberate"],
            ])


def write_json(path: str, rows: list[dict], tau: float, app_conf: float) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"tau": tau, "app_conf": app_conf, "events": rows},
                  f, ensure_ascii=False, indent=1)


def preds_from_yolo_labels(pairs: list[dict]) -> dict:
    """Read the YOLO label files directly and use them as "perfect predictions".

    This is the true end-to-end self-check: annotations/events.csv stores boxes already
    rounded to one decimal, so deriving d from it loses up to ~1e-5 and the 4th decimal of d
    can flip (0.002350 -> 0.0024 on the label side vs 0.002347 -> 0.0023 from the rounded
    box). Reading the labels keeps the full precision the annotation side used.
    """
    preds: dict[str, list[dict]] = {}
    for p in pairs:
        for side in ("abs_before", "abs_after"):
            path = p[side]
            lbl = os.path.join(REPO, "data", "labels", p["group"],
                               os.path.basename(path).replace(".jpg", ".txt"))
            items = []
            if os.path.exists(lbl):
                from PIL import Image
                with Image.open(path) as im:
                    W, H = im.size
                for line in open(lbl, encoding="utf-8").read().strip().splitlines():
                    parts = line.split()
                    if len(parts) < 5:
                        continue
                    cid = int(parts[0])
                    cx, cy, bw, bh = [float(v) for v in parts[1:5]]
                    # The annotation side writes the box rounded to one decimal but derives d
                    # from the unrounded label coordinates. Keep both: 'bbox' is the rounded
                    # box used for the written columns, 'bbox_raw' feeds the d computation.
                    raw = [(cx - bw / 2) * W, (cy - bh / 2) * H,
                           (cx + bw / 2) * W, (cy + bh / 2) * H]
                    items.append({
                        "cls": CLASSES[cid],
                        "conf": 1.0,
                        "bbox": [round(v, 1) for v in raw],
                        "bbox_raw": raw,
                    })
            preds[path] = items
    return preds


def self_check(tau: float, app_conf: float) -> int:
    """YOLO label boxes as predictions must reproduce annotations/events.csv exactly."""
    splits = ["train", "val", "test"]
    pairs = load_pairs(splits)
    preds = preds_from_yolo_labels(pairs)
    pred_events = self_check_predict_events(pairs, preds, app_conf, tau)
    rows = to_event_rows(pairs, pred_events, tau)

    gt_path = os.path.join(REPO, "annotations", "events.csv")
    with open(gt_path, encoding="utf-8") as f:
        gt_rows = list(csv.DictReader(f))

    print(f"self-check: predicted events {len(rows)} | annotation events {len(gt_rows)}")
    if len(rows) != len(gt_rows):
        print("FAIL: row count differs")
        return 1

    # every column except 'deliberate' (prediction-side has no physical intent)
    cols = [c for c in EVENT_COLUMNS if c != "deliberate"]
    n_bad = 0
    for i, (pr, gr) in enumerate(zip(rows, gt_rows)):
        for c in cols:
            if c in ("bbox_before", "bbox_after"):
                pv = _fmt_box(pr[c])
            elif c == "is_change":
                pv = "是" if pr[c] else "否"
            elif c == "change":
                pv = CHANGE_CN[pr[c]]
            else:
                pv = str(pr[c])
            if pv != gr[c]:
                if n_bad < 20:
                    print(f"  row {i} col {c}: predicted {pv!r} vs annotation {gr[c]!r}"
                          f"  ({pr['pair_id']}/{pr['class']})")
                n_bad += 1
    if n_bad:
        print(f"FAIL: {n_bad} cell mismatches")
        return 1
    print(f"PASS: all {len(rows)} rows x {len(cols)} columns match "
          f"(deliberate excluded: no physical intent on the prediction side)")
    return 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-csv", nargs="+")
    ap.add_argument("--model")
    ap.add_argument("--split", nargs="+", default=["val", "test"])
    ap.add_argument("--app-conf", type=float, default=0.25)
    ap.add_argument("--tau", type=float, default=TAU)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--iou", type=float, default=0.7)
    ap.add_argument("--device")
    ap.add_argument("--out", default=os.path.join(REPO, "analysis", "pred_events.csv"))
    ap.add_argument("--json", default=os.path.join(REPO, "analysis", "pred_events.json"))
    ap.add_argument("--self-check", action="store_true")
    args = ap.parse_args()
    os.chdir(REPO)

    if args.self_check:
        sys.exit(self_check(args.tau, args.app_conf))

    if bool(args.pred_csv) == bool(args.model):
        ap.error("give exactly one of --pred-csv / --model")

    pairs = load_pairs(args.split)
    if args.pred_csv:
        missing_files = [p for p in args.pred_csv if not os.path.exists(p)]
        if missing_files:
            ap.error("prediction CSV not found: " + ", ".join(missing_files))
        preds = load_preds_from_csv(args.pred_csv)
    else:
        if not os.path.exists(args.model):
            ap.error(f"model weights not found: {args.model}")
        preds = preds_from_model(args.model, args.split, args.imgsz,
                                 args.conf, args.iou, args.device)

    # Every image of every requested pair must be present in the predictions. A missing
    # image would otherwise be read as "nothing detected", silently turning into a fake
    # 移除 / 新增 event with exit code 0.
    missing_imgs = []
    for p in pairs:
        for side in ("abs_before", "abs_after"):
            if p[side] not in preds:
                missing_imgs.append(os.path.basename(p[side]))
            elif not os.path.exists(p[side]):
                missing_imgs.append(os.path.basename(p[side]) + " (image file missing)")
    if missing_imgs:
        ap.error(f"{len(missing_imgs)} image(s) have no predictions, which would be read as "
                 f"'nothing detected' and produce fake events: "
                 + ", ".join(missing_imgs[:10])
                 + (" ..." if len(missing_imgs) > 10 else ""))

    pred_events = predict_events(pairs, preds, args.app_conf, args.tau)
    rows = to_event_rows(pairs, pred_events, args.tau)
    write_csv(args.out, rows)
    write_json(args.json, rows, args.tau, args.app_conf)

    n_change = sum(1 for r in rows if r["is_change"])
    print(f"wrote {len(rows)} predicted events ({n_change} change / {len(rows) - n_change} unchanged)")
    print(f"  {args.out}")
    print(f"  {args.json}")
    print(f"  app_conf={args.app_conf} tau={args.tau} splits={args.split}")


if __name__ == "__main__":
    main()
