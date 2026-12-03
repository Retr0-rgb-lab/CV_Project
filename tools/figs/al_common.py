#!/usr/bin/env python3
"""Shared data loading and signal computation for the active-learning / data-curation analysis.

Purpose
-------
One place where every number used by the figures in this folder is computed from the
files on disk (annotations/events.csv, splits/split.csv, analysis/group_jitter.csv and the
per-run prediction / error tables under analysis/runs/retr0/).
No figure script hard-codes a count.

Inputs
------
annotations/events.csv          ground-truth events (pair_id, class, status, bbox per side)
splits/split.csv                pair_id -> group, capture_group, split, before/after image path
analysis/group_jitter.csv       capture_group -> jitter, role (train-only groups)
analysis/runs/retr0/<arm>__<ts>/preds_val.csv, preds_test.csv
                               raw detections (image, class, conf, x1,y1,x2,y2)
analysis/runs/retr0/<arm>__<ts>/state_errors_valtest.csv
                               per-error rows with possible_cause

Outputs
-------
Nothing is written by this module; it only exposes functions to the figure scripts.
"""
from __future__ import annotations

import csv
import os
from collections import defaultdict
from dataclasses import dataclass, field

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

CLASSES = ["bottle", "calculator", "keyboard", "laptop", "mouse", "pen"]

# ----------------------------------------------------------------- thresholds
# Pool threshold: the lowest confidence we treat as "the model produced a box at all".
CONF_POOL = 0.05
# Application confidence (the frozen threshold used by tools/eval_states.py).
CONF_APP = 0.25
# Low-confidence band used by selection signal S1.
LOW_LO, LOW_HI = 0.05, 0.25
# IoU used both for "the box is on the object" and for "two classes on the same region".
IOU_OBJ = 0.5
IOU_DUAL = 0.5
# IoU used when matching a prediction to a ground-truth box (detector metric convention).
IOU_MATCH = 0.5

# Canonical error taxonomy derived from the free-text possible_cause column.
ERROR_TYPES = [
    "missed_both",      # GT has the object, the model produced no box in either image
    "missed_before",    # GT has the object, the before image lost it
    "missed_after",     # GT has the object, the after image lost it
    "false_positive",   # the class does not exist in GT but the model gave it a state
    "class_confusion",  # the model's box overlaps a GT box of a different class
    "state_rule",       # both sides detected, only the moved/unchanged decision is wrong
]

# The five selection signals evaluated in the coverage matrix.
SIGNALS = [
    "s1_lowconf_object",     # a 0.05-0.25 box sits on the object
    "s2_zero_detections",    # the image has no detection at all
    "s3_class_one_sided",    # the class is detected in only ONE of before/after
    "s4_dual_class_region",  # two different classes, both confident, on the same region
    "s5_image_low_conf",     # nothing in the image is confident enough to use
]

NL = chr(10)
SIGNAL_LABELS = {
    "s1_lowconf_object": "S1 low-conf box" + NL + "on the object",
    "s2_zero_detections": "S2 image with" + NL + "zero detections",
    "s3_class_one_sided": "S3 class detected" + NL + "in one side only",
    "s4_dual_class_region": "S4 two classes on" + NL + "the same region",
    "s5_image_low_conf": "S5 whole image" + NL + "low confidence",
    "no_signal": "no signal fires" + NL + "(model confident)",
}


# ----------------------------------------------------------------- small helpers

def _read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _f(v):
    if v is None or v == "" or v == "None":
        return None
    try:
        return float(v)
    except ValueError:
        return None


def iou(a, b):
    """IoU of two [x1, y1, x2, y2] boxes."""
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def canonical_cause(cause):
    """Map the free-text possible_cause string onto the canonical error taxonomy."""
    c = (cause or "").strip()
    if c.startswith("missed detection (the class was not detected in either image)"):
        return "missed_both"
    if "missed detection in the before image" in c:
        return "missed_before"
    if "missed detection in the after image" in c:
        return "missed_after"
    if c.startswith("false positive"):
        return "false_positive"
    if c.startswith("class confusion:"):
        return "class_confusion"
    return "state_rule"


# ----------------------------------------------------------------- static data

@dataclass
class Dataset:
    pairs: dict = field(default_factory=dict)        # pair_id -> split row
    pair_images: dict = field(default_factory=dict)   # pair_id -> (before_rel, after_rel)
    gt_boxes: dict = field(default_factory=dict)      # (image_rel, class) -> [x1,y1,x2,y2]
    events: list = field(default_factory=list)        # raw events.csv rows
    jitter: dict = field(default_factory=dict)        # capture_group -> jitter/role/group/n_pairs


_DS = None


def dataset():
    """Load the static dataset description (cached)."""
    global _DS
    if _DS is not None:
        return _DS
    ds = Dataset()
    for r in _read(os.path.join(ROOT, "splits", "split.csv")):
        ds.pairs[r["pair_id"]] = r
        ds.pair_images[r["pair_id"]] = (r["before"], r["after"])
    # events.csv names the two photos by file name only, split.csv by the relative path.
    # Ground-truth boxes are keyed by the split.csv relative path so that they can be joined
    # with the prediction files, which use "data/" + that relative path.
    rel_by_name = {}
    for p in ds.pairs.values():
        rel_by_name[os.path.basename(p["before"])] = p["before"]
        rel_by_name[os.path.basename(p["after"])] = p["after"]
    for r in _read(os.path.join(ROOT, "annotations", "events.csv")):
        ds.events.append(r)
        for side, key in (("before", "bbox_before"), ("after", "bbox_after")):
            raw = r[key]
            if not raw:
                continue
            rel = rel_by_name.get(r[side], r[side])
            ds.gt_boxes[(rel, r["class"])] = [float(v) for v in raw.split(";")]
    jp = os.path.join(ROOT, "analysis", "group_jitter.csv")
    if os.path.exists(jp):
        for r in _read(jp):
            ds.jitter[r["capture_group"]] = {
                "jitter": _f(r["jitter"]),
                "role": r["role"],
                "group": r["group"],
                "n_pairs": int(r["n_pairs"]),
            }
    _DS = ds
    return ds


# ----------------------------------------------------------------- per-arm data

@dataclass
class Arm:
    name: str
    run_dir: str
    preds: dict = field(default_factory=dict)    # image_rel -> list of detection dicts
    errors: list = field(default_factory=list)   # error rows with a canonical error type


def list_arms(require_preds=True):
    """Names of the trained arms under analysis/runs/retr0 (host copies excluded)."""
    base = os.path.join(ROOT, "analysis", "runs", "retr0")
    out = []
    for d in sorted(os.listdir(base)):
        if "__host__" in d or not os.path.isdir(os.path.join(base, d)):
            continue
        if require_preds and not os.path.exists(os.path.join(base, d, "preds_val.csv")):
            continue
        out.append(d.split("__")[0])
    return out


def arm_run_dir(arm):
    """Directory of one arm (host copies excluded)."""
    base = os.path.join(ROOT, "analysis", "runs", "retr0")
    for d in sorted(os.listdir(base)):
        if d.startswith(arm + "__") and "__host__" not in d and os.path.isdir(os.path.join(base, d)):
            return os.path.join(base, d)
    return None


def load_arm(arm):
    """Load predictions and error rows of one arm."""
    rd = arm_run_dir(arm)
    if rd is None:
        raise FileNotFoundError("no run directory for arm " + arm)
    a = Arm(name=arm, run_dir=rd)
    for split in ("val", "test"):
        p = os.path.join(rd, "preds_" + split + ".csv")
        if not os.path.exists(p):
            continue
        for r in _read(p):
            a.preds.setdefault(r["image"], []).append({
                "cls": r["class"],
                "conf": float(r["conf"]),
                "box": [float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"])],
            })
    ep = os.path.join(rd, "state_errors_valtest.csv")
    if os.path.exists(ep):
        for r in _read(ep):
            r["error_type"] = canonical_cause(r["possible_cause"])
            r["arm"] = arm
            a.errors.append(r)
    return a


def cmp_arms():
    """The controlled comparison arms (8 schemes x 3 seeds) of cmp_full_24arms_stats.csv."""
    p = os.path.join(ROOT, "analysis", "results", "cmp_full_24arms_stats.csv")
    available = list_arms()
    out = []
    for r in _read(p):
        for seed in (0, 1, 2):
            name = r["scheme"] + "_s" + str(seed)
            if name in available:
                out.append(name)
    return out


# ----------------------------------------------------------------- signals

def arm_images(arm, splits=("val", "test")):
    """Every image of the requested splits, as 'data/' + relative path.

    The prediction files only list images that produced at least one box, so the image
    universe must come from the split table, not from the prediction files.
    """
    ds = dataset()
    out = []
    for r in ds.pairs.values():
        if r["split"] not in splits:
            continue
        out.append("data/" + r["before"])
        out.append("data/" + r["after"])
    return out


def image_signals(arm):
    """Per-image signal flags for one arm.

    Returns {image_rel: {signal_name: bool, ...}}. S3 is a pair-level signal and is
    computed separately (see pair_class_presence).
    """
    out = {}
    for img in arm_images(arm):
        dets = sorted(arm.preds.get(img, []), key=lambda d: -d["conf"])
        pool = [d for d in dets if d["conf"] >= CONF_POOL]
        usable = [d for d in dets if d["conf"] >= CONF_APP]
        s4 = False
        for i in range(len(usable)):
            for j in range(i + 1, len(usable)):
                if usable[i]["cls"] == usable[j]["cls"]:
                    continue
                if iou(usable[i]["box"], usable[j]["box"]) >= IOU_DUAL:
                    s4 = True
                    break
            if s4:
                break
        out[img] = {
            "s2_zero_detections": len(pool) == 0,
            "s4_dual_class_region": s4,
            # S5: the image does have boxes, but none of them is confident enough to use.
            "s5_image_low_conf": (len(pool) > 0) and (len(usable) == 0),
            "max_conf": (dets[0]["conf"] if dets else 0.0),
            "n_pool": len(pool),
            "n_usable": len(usable),
        }
    return out


def s1_lowconf_on_object(arm, img, cls):
    """S1: a box with 0.05 <= conf < 0.25 overlaps the ground-truth box of cls in img."""
    gtb = dataset().gt_boxes.get((img.replace("data/", ""), cls))
    if gtb is None:
        return False
    for d in arm.preds.get(img, []):
        if LOW_LO <= d["conf"] < LOW_HI and iou(d["box"], gtb) >= IOU_OBJ:
            return True
    return False


def pair_class_presence(arm, pair_id, cls):
    """Whether cls is detected (conf >= CONF_POOL) in the before / after image of the pair."""
    b, a = dataset().pair_images[pair_id]
    pb = any(d["cls"] == cls and d["conf"] >= CONF_POOL for d in arm.preds.get("data/" + b, []))
    pa = any(d["cls"] == cls and d["conf"] >= CONF_POOL for d in arm.preds.get("data/" + a, []))
    return pb, pa


def error_signals(arm):
    """For every error row of one arm, which selection signals fire.

    A signal 'catches' an error when it fires on the before image or the after image of the
    pair the error belongs to (S3 is evaluated on the pair as a whole).
    """
    ds = dataset()
    sig = image_signals(arm)
    rows = []
    for e in arm.errors:
        pid = e["pair_id"]
        cls = e["class"]
        b, a = ds.pair_images[pid]
        ib, ia = "data/" + b, "data/" + a
        sb = sig.get(ib, {})
        sa = sig.get(ia, {})
        fires = {
            "s1_lowconf_object": (s1_lowconf_on_object(arm, ib, cls)
                                  or s1_lowconf_on_object(arm, ia, cls)),
            "s2_zero_detections": bool(sb.get("s2_zero_detections")) or bool(sa.get("s2_zero_detections")),
            "s3_class_one_sided": sum(pair_class_presence(arm, pid, cls)) == 1,
            "s4_dual_class_region": bool(sb.get("s4_dual_class_region")) or bool(sa.get("s4_dual_class_region")),
            "s5_image_low_conf": bool(sb.get("s5_image_low_conf")) or bool(sa.get("s5_image_low_conf")),
        }
        conf_vals = [v for v in (_f(e.get("pred_conf_before")), _f(e.get("pred_conf_after"))) if v is not None]
        max_conf = max(conf_vals) if conf_vals else 0.0
        rows.append({
            "arm": arm.name,
            "pair_id": pid,
            "group": e["group"],
            "split": e["split"],
            "class": cls,
            "gt_status": e["gt_status"],
            "pred_status": e["pred_status"],
            "error_type": e["error_type"],
            "max_conf": max_conf,
            "fires": fires,
            "no_signal": not any(fires.values()),
            "confident_miss": (max_conf >= CONF_APP) and not any(fires.values()),
        })
    return rows


# ----------------------------------------------------------------- detector-level matching

def match_predictions(arm):
    """Match every ground-truth box to the best prediction (IoU >= IOU_MATCH).

    Returns (confusion_counts, missed_counts):
      confusion_counts[(gt_class, pred_class)] = GT boxes matched to that prediction class
      missed_counts[gt_class]            = GT boxes with no matching prediction
    """
    ds = dataset()
    conf = defaultdict(int)
    missed = defaultdict(int)
    by_img_gt = defaultdict(list)
    for (img_rel, cls), box in ds.gt_boxes.items():
        by_img_gt[img_rel].append((cls, box))
    # Every image of the val + test splits carries a ground truth, also when the model
    # produced no box at all for it (that is exactly a missed detection).
    for img_rel in arm_images(arm):
        gts = by_img_gt.get(img_rel.replace("data/", ""), [])
        dets = [d for d in arm.preds.get(img_rel, []) if d["conf"] >= CONF_APP]
        for gt_cls, gtb in gts:
            best, best_iou = None, 0.0
            for d in dets:
                v = iou(d["box"], gtb)
                if v > best_iou:
                    best, best_iou = d, v
            if best is not None and best_iou >= IOU_MATCH:
                conf[(gt_cls, best["cls"])] += 1
            else:
                missed[gt_cls] += 1
    return conf, missed


def background_fp_count(arm):
    """Predictions above the application threshold that match no ground-truth box."""
    ds = dataset()
    by_img_gt = defaultdict(list)
    for (img_rel, cls), box in ds.gt_boxes.items():
        by_img_gt[img_rel].append((cls, box))
    n = 0
    for img_rel, dets in arm.preds.items():
        if not img_rel.startswith("data/"):
            continue
        gts = by_img_gt.get(img_rel.replace("data/", ""), [])
        for d in dets:
            if d["conf"] < CONF_APP:
                continue
            if not any(iou(d["box"], gtb) >= IOU_MATCH for _, gtb in gts):
                n += 1
    return n


def gt_instance_counts(splits=None):
    """Number of ground-truth box instances per class.

    With splits=None the whole dataset is counted; otherwise only the pairs of the
    requested splits are counted.
    """
    ds = dataset()
    counts = defaultdict(int)
    for (img_rel, cls) in ds.gt_boxes:
        if splits is not None:
            pair = next((p for p, r in ds.pairs.items()
                         if r["before"] == img_rel or r["after"] == img_rel), None)
            if pair is None or ds.pairs[pair]["split"] not in splits:
                continue
        counts[cls] += 1
    return dict(counts)


# ----------------------------------------------------------------- capture groups / desks

# Physical scene map. Derived from the image resolution of every group and from the fact
# that G6-G10 were shot while the camera was being moved (analysis/group_jitter.csv role).
DEVICE_BY_GROUP = {
    "G1": "A / 4032x3024", "G2": "A / 4032x3024", "G3": "A / 4032x3024",
    "G4": "A / 4032x3024", "G5": "A / 4032x3024",
    "G6": "B / 4624x3472", "G7": "B / 4624x3472", "G8": "B / 4624x3472",
    "G9": "B / 4624x3472", "G10": "B / 4624x3472",
    "HK": "C / 2 devices",
}
DESK_OF_GROUP = {g: ("A" if g in ("G1", "G2", "G3", "G4", "G5")
                     else "B" if g in ("G6", "G7", "G8", "G9", "G10")
                     else "C") for g in DEVICE_BY_GROUP}
DESK_LABEL = {
    "A": "Desk A (member 1, one phone)",
    "B": "Desk B (member 2, camera moved)",
    "C": "Desk C (member 3, two devices)",
}


def capture_group_rows():
    """One row per capture group: desk, device, split, pair count, jitter, role."""
    ds = dataset()
    agg = {}
    for r in ds.pairs.values():
        cg = r["capture_group"]
        d = agg.setdefault(cg, {
            "capture_group": cg, "group": r["group"], "split": r["split"],
            "n_pairs": 0, "desk": DESK_OF_GROUP[r["group"]],
            "device": DEVICE_BY_GROUP[r["group"]],
            "jitter": None, "role": "full",
        })
        d["n_pairs"] += 1
    for cg, info in ds.jitter.items():
        if cg in agg:
            agg[cg]["jitter"] = info["jitter"]
            agg[cg]["role"] = info["role"]
    order = {"train": 0, "val": 1, "test": 2}
    return sorted(agg.values(), key=lambda d: (d["desk"], order.get(d["split"], 9), d["capture_group"]))


def split_pair_counts():
    """Number of pairs per (desk, split)."""
    ds = dataset()
    counts = defaultdict(int)
    for r in ds.pairs.values():
        counts[(DESK_OF_GROUP[r["group"]], r["split"])] += 1
    return counts
