#!/usr/bin/env python3
"""DeskCheck dataset format definitions (single source of truth).

Design principles
-----------------
1. **The bounding box is the only thing a human or model has to produce.** Everything
   else (state, d, pairing, splitting, rendering) is derived by scripts.
2. **Annotations and predictions use the same schema.** Human-drawn boxes and detector
   boxes are written into the same boxes.json, so the downstream pipeline is identical --
   which is exactly what the spec requires:
   "Apply the same definitions to annotations, predictions, evaluation and application output".

Files
-----
annotations/boxes.json      single source of truth for boxes (one key per image)
annotations/pairs.csv       one row per pair (50 rows, no empty cells)
annotations/events.csv      one row per object event
labels/<group>/<image>.txt  YOLO format, one per image, used directly for training
splits/{train,val,test}.txt YOLO-convention lists of relative image paths
annotated/<group>/<image>.jpg rendered images with class boxes
"""
from __future__ import annotations

import csv
import json
import math
import os

# ----------------------------------------------------------------- Constants

# Class ids are fixed to the canonical order of this project (same as the Roboflow
# data.yaml). Note: the labelling tool calls the mug class "bottle"; the report uses
# the Chinese class name kept in CLASS_CN.
CLASSES = ["bottle", "calculator", "keyboard", "laptop", "mouse", "pen"]
CLASS_CN = {
    "bottle": "水杯", "calculator": "计算器", "keyboard": "键盘",
    "laptop": "电脑", "mouse": "鼠标", "pen": "笔",
}
CLASS_ID = {c: i for i, c in enumerate(CLASSES)}

# Compatibility map for renamed classes in the labelling tool (matched by name, so a
# change of class id order does not break it)
CLASS_ALIASES = {
    "cup": "bottle", "mug": "bottle", "water cup": "bottle", "bottle ": "bottle",
    "computer": "laptop",
    "calcualtor": "calculator",   # misspelled class name in the Roboflow project
    "calcultor": "calculator", "calculater": "calculator",
}


def canonical_class(name: str) -> str | None:
    """Map a class name from the labelling tool to a canonical class name; None if unknown."""
    n = name.strip().lower()
    n = CLASS_ALIASES.get(n, n)
    return n if n in CLASS_ID else None

TAU = 0.03                      # movement threshold (frozen, see docs/plans/final-project-scope-2026-11-19.md)
IMG_W, IMG_H = 4032, 3024          # defaults; in practice each image's own size is used
DIAG = math.sqrt(IMG_W ** 2 + IMG_H ** 2)      # 5040.0 (4032x3024)


def image_size(data_root: str, group: str, fname: str) -> tuple[int, int]:
    """Read the true image size (the dataset holds several resolutions, so it cannot be hard-coded)."""
    p = os.path.join(data_root, "images", group, fname)
    if not os.path.exists(p):
        return IMG_W, IMG_H
    from PIL import Image
    with Image.open(p) as im:
        return im.size

STATUSES = ["新增", "移除", "移动", "不变"]
CHANGE_CN = {"added": "新增", "removed": "移除", "moved": "移动"}

SPLIT_BY_GROUP = {"G1": "train", "G2": "train", "G3": "train",
                 "G4": "val", "G5": "test", "HK": "train"}
SPLIT_MAP: dict[str, str] = {}      # filled by load_split_map()


# ----------------------------------------------------------------- Geometry

def center(bbox) -> tuple[float, float]:
    """bbox = [x1, y1, x2, y2] (pixels) -> center point"""
    x1, y1, x2, y2 = bbox
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def displacement(before_bbox, after_bbox) -> tuple[float, float]:
    """Pixel length of the bbox center displacement and the normalized d."""
    cx_b, cy_b = center(before_bbox)
    cx_a, cy_a = center(after_bbox)
    px = math.hypot(cx_a - cx_b, cy_a - cy_b)
    return px, px / DIAG


# ----------------------------------------------------------------- State rules

def classify(change: str, d: float | None) -> str:
    """Derive the state from the physical change plus d, following the frozen rules.
    The rules match the spec document exactly.

    change: "added" | "removed" | "moved"
    returns: the frozen status vocabulary (added / removed / moved / unchanged)
    """
    if change == "added":
        return "新增"
    if change == "removed":
        return "移除"
    # moved
    return "移动" if (d is not None and d > TAU) else "不变"


def is_change(status: str) -> bool:
    return status in ("新增", "移除", "移动")


# ----------------------------------------------------------------- YOLO label reading

def read_yolo(path: str) -> dict:
    """Read one YOLO label file -> {class: [{cx,cy,w,h} (normalized), ...]}"""
    out: dict[str, list] = {}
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
                {"cx": float(p[1]), "cy": float(p[2]), "w": float(p[3]), "h": float(p[4])})
    return out


def load_yolo_labels(data_root: str) -> dict[str, dict]:
    """Read data_root/labels/<group>/<image>.txt.

    Returns {image name: {"items": [{class, bbox (pixels)}], "size": (W,H)}}
    YOLO line format: <class_id> <cx> <cy> <w> <h>, all normalized to 0-1, therefore
    resolution independent; when converting back to pixels use the image's **own** size.
    """
    out: dict[str, dict] = {}
    lab_root = os.path.join(data_root, "labels")
    if not os.path.isdir(lab_root):
        return out
    for group in sorted(os.listdir(lab_root)):
        gdir = os.path.join(lab_root, group)
        if not os.path.isdir(gdir):
            continue
        for fn in sorted(os.listdir(gdir)):
            if not fn.endswith(".txt"):
                continue
            jpg = fn[:-4] + ".jpg"
            W, H = image_size(data_root, group, jpg)
            items = []
            with open(os.path.join(gdir, fn), encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    cid, cx, cy, w, h = line.split()[:5]
                    cid = int(cid)
                    if cid >= len(CLASSES):
                        continue
                    cx, cy, w, h = float(cx), float(cy), float(w), float(h)
                    items.append({
                        "class": CLASSES[cid],
                        # normalized center and size -- resolution independent, required for d
                        "cx": cx, "cy": cy, "w": w, "h": h,
                        # pixel coordinates -- only for visualization and annotation
                        "bbox": [round((cx - w / 2) * W, 1), round((cy - h / 2) * H, 1),
                                 round((cx + w / 2) * W, 1), round((cy + h / 2) * H, 1)],
                        "source": "roboflow",
                    })
            out[jpg] = {"items": items, "size": (W, H), "group": group}
    return out


# ----------------------------------------------------------------- boxes.json

def load_boxes(path: str) -> dict[str, list[dict]]:
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_boxes(path: str, boxes: dict[str, list[dict]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(boxes, f, ensure_ascii=False, indent=1)


def normalize_box(bbox, w: int = IMG_W, h: int = IMG_H):
    """Clip to the image bounds."""
    x1, y1, x2, y2 = [float(v) for v in bbox]
    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))
    x1 = max(0.0, min(x1, w)); x2 = max(0.0, min(x2, w))
    y1 = max(0.0, min(y1, h)); y2 = max(0.0, min(y2, h))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    return [x1, y1, x2, y2]


# ----------------------------------------------------------------- Event derivation

def load_split_map(path: str = "splits/split.csv") -> dict[str, str]:
    """pair_id -> split. The split is generated by tools/make_splits.py; this only reads it."""
    out: dict[str, str] = {}
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out[r["pair_id"]] = r["split"]
    return out


def match_and_classify(pairs, boxes: dict[str, dict]) -> list[dict]:
    """Derive the pair-level event table from the boxes.

    Pairing rules (basic scope: at most one instance per class):
      - the same class has a box in both before and after -> pair them, compute d,
        decide the state
      - only before has a box -> removed
      - only after has a box -> added
    Output events are sorted by (pair_id, class).
    """
    events = []
    for p in pairs:
        pid, group = p["pair_id"], p["group"]
        rb = boxes.get(p["before"]) or {"items": [], "size": (IMG_W, IMG_H)}
        ra = boxes.get(p["after"]) or {"items": [], "size": rb["size"]}
        bb = {(b["class"]): b for b in rb["items"]}
        ab = {(b["class"]): b for b in ra["items"]}
        W, H = rb["size"]
        Wa, Ha = ra["size"]
        diag = math.sqrt(W * W + H * H)
        aspect = H / W                      # height / width aspect ratio
        same_aspect = abs((Ha / Wa) - aspect) < 1e-3
        for cls in CLASSES:
            if cls in bb and cls in ab:
                bbox_b, bbox_a = bb[cls]["bbox"], ab[cls]["bbox"]
                cx_b, cy_b = center(bbox_b); cx_a, cy_a = center(bbox_a)
                # d must be computed from normalized coordinates: before/after may have
                # different resolutions (same camera position, different quality), so
                # converting each box to pixels and subtracting would mistake a different
                # coordinate system for object movement
                dx_f = ab[cls]["cx"] - bb[cls]["cx"]
                dy_f = ab[cls]["cy"] - bb[cls]["cy"]
                px_w = math.hypot(dx_f, dy_f * aspect) * W      # displacement in image-width units
                d = px_w / (W * math.sqrt(1 + aspect ** 2))
                px = px_w * (diag / (W * math.sqrt(1 + aspect ** 2))) if False else px_w * math.sqrt(1 + aspect ** 2) / math.sqrt(1 + aspect ** 2)
                px = math.hypot(cx_a - cx_b, cy_a - cy_b) if same_aspect else float("nan")
                events.append({
                    "pair_id": pid, "group": group,
                    "split": SPLIT_MAP.get(pid, SPLIT_BY_GROUP.get(group, "")),
                    "before": p["before"], "after": p["after"],
                    "class": cls, "class_cn": CLASS_CN[cls],
                    "change": "moved",
                    "status": classify("moved", d),
                    "bbox_before": [round(v, 1) for v in bbox_b],
                    "bbox_after": [round(v, 1) for v in bbox_a],
                    "center_before": [round(v, 1) for v in center(bbox_b)],
                    "center_after": [round(v, 1) for v in center(bbox_a)],
                    "displacement_px": round(px, 1),
                    "d": round(d, 4),
                    "above_tau": d > TAU,
                    "image_size": [W, H], "after_size": [Wa, Ha],
                    "same_aspect": same_aspect,
                    "diagonal_px": round(diag, 1),
                    "matched": True,
                })
            elif cls in bb:
                events.append({
                    "pair_id": pid, "group": group,
                    "split": SPLIT_MAP.get(pid, SPLIT_BY_GROUP.get(group, "")),
                    "before": p["before"], "after": p["after"],
                    "class": cls, "class_cn": CLASS_CN[cls],
                    "change": "removed", "status": classify("removed", None),
                    "bbox_before": [round(v, 1) for v in bb[cls]["bbox"]], "bbox_after": None,
                    "center_before": [round(v, 1) for v in center(bb[cls]["bbox"])],
                    "center_after": None,
                    "displacement_px": "", "d": "", "above_tau": "",
                    "matched": False,
                })
            elif cls in ab:
                events.append({
                    "pair_id": pid, "group": group,
                    "split": SPLIT_MAP.get(pid, SPLIT_BY_GROUP.get(group, "")),
                    "before": p["before"], "after": p["after"],
                    "class": cls, "class_cN" if False else "class_cn": CLASS_CN[cls],
                    "change": "added", "status": classify("added", None),
                    "bbox_before": None, "bbox_after": [round(v, 1) for v in ab[cls]["bbox"]],
                    "center_before": None,
                    "center_after": [round(v, 1) for v in center(ab[cls]["bbox"])],
                    "displacement_px": "", "d": "", "above_tau": "",
                    "matched": False,
                })
    return events


# ----------------------------------------------------------------- Writing tables

EVENT_COLUMNS = [
    "pair_id", "group", "split", "before", "after",
    "class", "class_cn", "change", "status", "is_change",
    "bbox_before", "bbox_after", "center_before", "center_after",
    "displacement_px", "d", "above_tau", "matched", "deliberate",
]


def load_collection_log(path: str) -> dict[str, set[str]]:
    """Collection log -> {pair_id: set of deliberately changed classes}.

    This records "what was physically done" and is kept apart from the rule-derived status.
    """
    out: dict[str, set[str]] = {}
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            cls = {c.strip() for c in (r.get("changed_classes") or "").split(";") if c.strip()}
            out[r["pair_id"]] = cls
    return out

PAIR_COLUMNS = [
    "pair_id", "group", "split", "before", "after",
    "n_events", "n_changed", "changes", "statuses",
]


def write_pairs_csv(path: str, pairs, events: list[dict]) -> None:
    """One row per pair -- no more empty cells."""
    by_pair: dict[str, list[dict]] = {}
    for e in events:
        by_pair.setdefault(e["pair_id"], []).append(e)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(PAIR_COLUMNS)
        for p in pairs:
            es = by_pair.get(p["pair_id"], [])
            changes = ";".join(sorted({CHANGE_CN[e["change"]] for e in es if e["change"] != "moved"})) or ""
            changes = ";".join(sorted({CHANGE_CN[e["change"]] for e in es
                                        if e["status"] != "不变"})) or "无"
            statuses = ";".join(sorted({e["status"] for e in es})) or "无"
            w.writerow([
                p["pair_id"], p["group"], SPLIT_BY_GROUP.get(p["group"], ""),
                p["before"], p["after"],
                len(es), sum(1 for e in es if e["status"] != "不变"),
                changes, statuses,
            ])


def write_events_csv(path: str, events: list[dict], log: dict | None = None) -> None:
    log = log or {}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(EVENT_COLUMNS)
        for e in events:
            w.writerow([
                e["pair_id"], e["group"], e["split"], e["before"], e["after"],
                e["class"], e["class_cn"], CHANGE_CN[e["change"]], e["status"],
                "是" if is_change(e["status"]) else "否",
                ";".join(str(v) for v in e["bbox_before"]) if e["bbox_before"] else "",
                ";".join(str(v) for v in e["bbox_after"]) if e["bbox_after"] else "",
                ";".join(str(v) for v in e["center_before"]) if e["center_before"] else "",
                ";".join(str(v) for v in e["center_after"]) if e["center_after"] else "",
                e["displacement_px"], e["d"], e["above_tau"], e["matched"],
                "是" if e.get("deliberate") else "否",
            ])


def write_events_json(path: str, events: list[dict]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"tau": TAU, "diagonal_px": round(DIAG, 1), "events": events},
                  f, ensure_ascii=False, indent=1)


# ----------------------------------------------------------------- YOLO labels

def write_yolo_labels(out_root: str, pairs, boxes: dict[str, list[dict]]) -> int:
    """One YOLO-format .txt per image: `<class_id> <cx> <cy> <w> <h>` (normalized to 0-1).

    The same image may appear in several pairs (as before or after); the labels are
    written once per image.
    """
    written = 0
    for p in pairs:
        for fn in (p["before"], p["after"]):
            group = p["group"]
            out_path = os.path.join(out_root, group, os.path.splitext(fn)[0] + ".txt")
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            rows = []
            for b in boxes.get(fn, []):
                cls = b["class"]
                if cls not in CLASS_ID:
                    continue
                bb = normalize_box(b["bbox"])
                if bb is None:
                    continue
                cx, cy = center(bb)
                bw, bh = bb[2] - bb[0], bb[3] - bb[1]
                rows.append(f"{CLASS_ID[cls]} {cx/IMG_W:.6f} {cy/IMG_H:.6f} "
                            f"{bw/IMG_W:.6f} {bh/IMG_H:.6f}")
            with open(out_path, "w", encoding="utf-8") as f:
                f.write("\n".join(rows) + ("\n" if rows else ""))
            written += 1
    return written


def write_splits(out_dir: str, pairs, split_map: dict | None = None) -> None:
    """YOLO convention: one relative image path per line (relative to the data root).

    Paths are written as images/<group>/<image>.jpg; ultralytics maps 'images' -> 'labels'
    automatically to labels/<group>/<image>.txt.
    """
    os.makedirs(out_dir, exist_ok=True)
    by_split: dict[str, set] = {"train": set(), "val": set(), "test": set()}
    for p in pairs:
        sp = (split_map or SPLIT_MAP).get(p["pair_id"]) or SPLIT_BY_GROUP.get(p["group"], "train")
        for fn in (p["before"], p["after"]):
            # ultralytics resolves the manifest paths against the CWD, so full absolute
            # paths are required; relative paths (images/...) resolve to <CWD>/images/...
            # and no image would be read.
            by_split[sp].add(p["before_path"] if fn == p["before"] else p["after_path"])
    for sp, items in by_split.items():
        with open(os.path.join(out_dir, f"{sp}.txt"), "w", encoding="utf-8") as f:
            for it in sorted(items):
                f.write(it + "\n")
