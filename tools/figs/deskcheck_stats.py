"""DeskCheck statistics: error decomposition, error-site confidence, active-learning
signal coverage and experiment statistical power.

Purpose
-------
Provide every number quoted in docs/progress/task2/2026-12-03-分析-统计侧.md from the
files that are already on disk. Nothing here trains a model or runs inference; all
predictions and state evaluations are read from analysis/.

Inputs (relative to the repository root)
----------------------------------------
  analysis/results/cmp_<scheme>_s<seed>_retr0/state_errors_valtest.csv
  analysis/results/cmp_<scheme>_s<seed>_retr0/states_valtest.csv
  analysis/results/cmp_<scheme>_s<seed>_retr0/eval_val.csv | eval_test.csv
  analysis/results/cmp_full_24arms_stats.csv
  analysis/results/shadow_missing_fix.csv
  analysis/results/<arm>__<ts>/preds_val.csv | preds_test.csv   (raw detections)
  analysis/label_audit/missing_labels.csv
  annotations/events.csv            (ground-truth event table)
  splits/split.csv                  (pair -> split -> image paths)

Outputs
-------
  analysis/figures/stats/*.csv | *.json   (machine-readable results)
  analysis/figures/*.png                  (publication figures, see make_figures.py)

Run from the repository root:
    python3 tools/figs/deskcheck_stats.py
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
from collections import Counter, defaultdict

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

CLASSES = ["bottle", "calculator", "keyboard", "laptop", "mouse", "pen"]
STATUSES = ["新增", "移除", "移动", "不变"]   # added / removed / moved / unchanged
NO_EVENT = "(无事件)"
TAU = 0.03
APP_CONF = 0.25
CONF_FLOOR = 0.05          # the lowest confidence an active-learning sampler would look at
IOU_MATCH = 0.5            # a prediction box is "at the GT site" when IoU >= this

ERR_TYPES = ["missed", "confusion", "false_positive", "other"]
ERR_TYPE_LABELS = {
    "missed": "Missed detection",
    "confusion": "Class confusion",
    "false_positive": "False positive",
    "other": "Other",
}
SIGNAL_LABELS = {
    "lowconf_box": "Low-confidence box at site (0.05-0.25)",
    "zero_det_image": "Zero-detection image",
    "one_sided": "Detection in one image only",
    "cross_class": "Cross-class high-confidence overlap",
    "whole_image_lowconf": "Whole-image low confidence",
}
SIGNAL_ORDER = ["lowconf_box", "zero_det_image", "one_sided", "cross_class",
                "whole_image_lowconf"]


# --------------------------------------------------------------------------- paths
def repo(*parts: str) -> str:
    return os.path.join(REPO, *parts)


def arm_dirs() -> list[str]:
    """The 24 canonical arms (8 schemes x 3 seeds) evaluated for the scheme comparison."""
    root = repo("analysis", "results")
    out = []
    for name in sorted(os.listdir(root)):
        d = os.path.join(root, name)
        if not os.path.isdir(d):
            continue
        if re.fullmatch(r"cmp_[a-z0-9]+_s\d_retr0", name):
            if os.path.isfile(os.path.join(d, "state_errors_valtest.csv")):
                out.append(d)
    return out


def run_dirs_with_preds() -> list[str]:
    """Every training run that has raw detections on disk (used for the pooled analysis)."""
    root = repo("analysis", "runs", "retr0")
    out = []
    for name in sorted(os.listdir(root)):
        d = os.path.join(root, name)
        if not os.path.isdir(d):
            continue
        if os.path.isfile(os.path.join(d, "preds_val.csv")):
            out.append(d)
    return out


def scheme_of(arm_dir: str) -> str:
    """cmp_lwhead2_s1_retr0 -> cmp_lwhead2 ; cmp_lwhead2_s1__20261202-212622 -> cmp_lwhead2."""
    base = os.path.basename(arm_dir.rstrip("/"))
    m = re.match(r"^(cmp_[a-z0-9]+)_s\d(_retr0)?(__.*)?$", base)
    if m:
        return m.group(1)
    m = re.match(r"^(.*?)_s\d(_retr0)?(__.*)?$", base)
    if m:
        return m.group(1)
    return base


def seed_of(arm_dir: str) -> int:
    m = re.search(r"_s(\d)(?:_retr0)?(?:__|\Z)", os.path.basename(arm_dir.rstrip("/")))
    return int(m.group(1)) if m else -1


# --------------------------------------------------------------------------- csv
def read_csv(path: str) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def to_float(v):
    if v is None:
        return None
    v = v.strip()
    if v == "" or v.lower() in ("nan", "none"):
        return None
    try:
        return float(v)
    except ValueError:
        return None


def write_csv(path: str, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not rows:
        rows = []
    fieldnames = fieldnames or list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def write_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2, default=_json_default)


def _json_default(o):
    if isinstance(o, (set, tuple)):
        return list(o)
    if isinstance(o, float):
        return o
    return str(o)


# --------------------------------------------------------------------------- iou
def iou_box(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)
    return inter / ua if ua > 0 else 0.0


def parse_bbox(s):
    if not s:
        return None
    parts = [p for p in str(s).split(";") if p != ""]
    if len(parts) != 4:
        return None
    try:
        return [float(p) for p in parts]
    except ValueError:
        return None


# --------------------------------------------------------------------------- loaders
def load_split() -> dict:
    """pair_id -> {group, capture_group, split, before, after} (image paths relative to data/)."""
    out = {}
    for r in read_csv(repo("splits", "split.csv")):
        out[r["pair_id"]] = r
    return out


def load_events() -> dict:
    """(pair_id, class) -> ground-truth event record."""
    out = {}
    for r in read_csv(repo("annotations", "events.csv")):
        out[(r["pair_id"], r["class"])] = {
            "pair_id": r["pair_id"],
            "split": r["split"],
            "class": r["class"],
            "status": r["status"],
            "is_change": r["is_change"],
            "bbox_before": parse_bbox(r["bbox_before"]),
            "bbox_after": parse_bbox(r["bbox_after"]),
            "d": to_float(r["d"]),
            "above_tau": r["above_tau"] == "True",
        }
    return out


def load_preds(run_dir: str, split: str) -> dict:
    """image path -> list of detection dicts. Paths in the CSV are 'data/images/...'."""
    path = os.path.join(run_dir, f"preds_{split}.csv")
    out = defaultdict(list)
    if not os.path.isfile(path):
        return out
    for r in read_csv(path):
        out[r["image"]].append({
            "cls": r["class"],
            "conf": float(r["conf"]),
            "bbox": [float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"])],
        })
    return out


def load_errors(run_dir: str) -> list[dict]:
    """One row per state error, with the run directory attached."""
    path = os.path.join(run_dir, "state_errors_valtest.csv")
    rows = []
    for r in read_csv(path):
        r = dict(r)
        r["_run"] = os.path.basename(run_dir.rstrip("/"))
        r["_dir"] = run_dir
        r["_scheme"] = scheme_of(run_dir)
        r["_seed"] = seed_of(run_dir)
        rows.append(r)
    return rows


def _states_meta(r: dict) -> dict:
    """The system level columns of states_valtest.csv (repeated on every status row)."""
    return {
        "n_pairs": int(r["n_pairs"]),
        "n_records": int(r["n_records"]),
        "accuracy": to_float(r["accuracy"]),
        "macro_f1": to_float(r["macro_f1"]),
        "n_spurious_events": int(r["n_spurious_events"]),
        "app_conf": to_float(r["app_conf"]),
        "tau": to_float(r["tau"]),
        "nochange_pairs": int(r["nochange_pairs"]),
        "false_alarm_pairs": int(r["false_alarm_pairs"]),
        "false_alarm_rate": to_float(r["false_alarm_rate"]),
        "static_center_p50": to_float(r["static_center_p50"]),
        "static_center_p95": to_float(r["static_center_p95"]),
        "static_center_max": to_float(r["static_center_max"]),
        "static_over_tau_pct": to_float(r["static_over_tau_pct"]),
        "n_static_samples": int(r["n_static_samples"]),
        "moving_center_p50": to_float(r["moving_center_p50"]),
        "moving_center_p95": to_float(r["moving_center_p95"]),
        "n_moving_samples": int(r["n_moving_samples"]),
    }


def load_states(run_dir: str) -> dict:
    """Per-status P/R/F1 plus the system level metrics of one evaluation."""
    path = os.path.join(run_dir, "states_valtest.csv")
    out = {"per_status": {}, "_meta": {}}
    if not os.path.isfile(path):
        return out
    for r in read_csv(path):
        if not out["_meta"]:
            out["_meta"] = _states_meta(r)
        if r["status"]:
            out["per_status"][r["status"]] = {
                "precision": to_float(r["precision"]),
                "recall": to_float(r["recall"]),
                "f1": to_float(r["f1"]),
                "support": int(r["support"]),
                "tp": int(r["tp"]), "fp": int(r["fp"]), "fn": int(r["fn"]),
            }
        else:
            out["_meta"] = _states_meta(r)
    return out


def load_eval(run_dir: str, split: str) -> dict:
    """class -> detection metrics of one evaluation."""
    path = os.path.join(run_dir, f"eval_{split}.csv")
    out = {}
    for r in read_csv(path):
        if not r["class"]:
            continue
        out[r["class"]] = {
            "n_gt": int(r["n_gt"]), "n_det": int(r["n_det"]),
            "ap50": to_float(r["ap50"]), "ap75": to_float(r["ap75"]),
            "ap50_95": to_float(r["ap50_95"]),
            "precision": to_float(r["precision_f1"]),
            "recall": to_float(r["recall_f1"]),
            "recall_at_app_conf": to_float(r["recall_at_app_conf"]),
            "center_err_p95": to_float(r["center_err_p95"]),
        }
    for r in read_csv(path):
        if r["class"].startswith("ALL"):
            out["ALL"] = {
                "n_gt": int(r["n_gt"]), "n_det": int(r["n_det"]),
                "ap50": to_float(r["ap50"]), "ap75": to_float(r["ap75"]),
                "ap50_95": to_float(r["ap50_95"]),
                "precision": to_float(r["precision_f1"]),
                "recall": to_float(r["recall_f1"]),
                "recall_at_app_conf": to_float(r["recall_at_app_conf"]),
                "center_err_p95": to_float(r["center_err_p95"]),
            }
    return out


# --------------------------------------------------------------------------- errors
# The error tables were written by two generations of eval_states.py: the older
# runs use Chinese cause strings, the cmp_* runs use English ones. Both are mapped
# onto the same four error types here.
CAUSE_RULES = [
    (re.compile(r"^(missed detection|suspected missed detection|\u6f0f\u68c0|\u7591\u4f3c)"), "missed"),
    (re.compile(r"^(class confusion|\u7c7b\u95f4\u6df7\u6dc6|\u7c7b\u522b\u9519\u5224)"), "confusion"),
    (re.compile(r"^(false positive|\u8bef\u68c0)"), "false_positive"),
]
THRESHOLD_CAUSE_RE = re.compile(r"^(box center displacement exceeds the threshold|\u6846\u4e2d\u5fc3\u4f4d\u79fb\u8d85\u9608)")
NO_THRESHOLD_CAUSE_RE = re.compile(r"^displacement does not exceed the threshold")


def error_type(cause: str) -> str:
    """Map the possible_cause string of an error row onto one of the four error types."""
    c = (cause or "").strip()
    for rx, t in CAUSE_RULES:
        if rx.search(c):
            return t
    return "other"


def is_threshold_error(cause: str) -> bool:
    """True when the error is a centre-displacement decision (predicted moved / unchanged)."""
    c = (cause or "").strip()
    return bool(THRESHOLD_CAUSE_RE.search(c) or NO_THRESHOLD_CAUSE_RE.search(c))


CAUSE_GT_CLASS_RE = re.compile(r"overlaps the GT (\w+) box")
CAUSE_GT_CLASS_CN_RE = re.compile(r"GT \u7684 (\w+) \u6846")


def cause_gt_class(cause: str):
    """The ground-truth class that a predicted box was confused with, if stated."""
    m = CAUSE_GT_CLASS_RE.search(cause or "")
    if m:
        return m.group(1)
    m = CAUSE_GT_CLASS_CN_RE.search(cause or "")
    return m.group(1) if m else None


def relevant_sides(err: dict) -> list[str]:
    """Which image(s) of the pair the error happened in.

    When the ground truth contains the object, the error sits on the side that failed:
    '新增' means "seen only in after" -> the before detection is the one that failed;
    '移除' means "seen only in before" -> the after detection failed.
    When the ground truth has no such object at all (a false positive), the error sits
    where the model produced its own box instead.
    """
    ps, gs = err["pred_status"], err["gt_status"]
    gt_has = gs in ("新增", "移除", "移动", "不变")
    if gt_has:
        if ps == "新增":
            return ["before"]
        if ps == "移除":
            return ["after"]
        return ["before", "after"]
    if ps == "新增":
        return ["after"]
    if ps == "移除":
        return ["before"]
    return ["before", "after"]


# --------------------------------------------------------------------------- site analysis
def abs_image(split_row: dict, side: str) -> str:
    """The image path as it appears in the preds CSV ('data/images/...')."""
    return "data/" + split_row[side]


def analyse_error_site(err: dict, preds: dict, events: dict, split_row: dict) -> dict:
    """Everything the confidence analysis and the active-learning signals need for one error.

    The reference box of an error is
      * the ground-truth box of the class when the class exists in the ground truth,
      * the predicted box of the class when the class does not exist (a false positive).
    'boxes at site' are all predictions (any class) with IoU >= IOU_MATCH to that reference.
    """
    pair, cls = err["pair_id"], err["class"]
    sides = relevant_sides(err)
    gt = events.get((pair, cls))
    out = {
        "pair_id": pair, "class": cls, "split": err["split"],
        "gt_status": err["gt_status"], "pred_status": err["pred_status"],
        "cause": err["possible_cause"], "type": error_type(err["possible_cause"]),
        "sides": sides,
        "conf_site": None,        # highest confidence of any box at the reference box
        "conf_site_same_class": None,
        "conf_site_any_class": None,
        "n_box_at_site": 0,
        "cross_class_conf": None,
        "signals": {s: False for s in SIGNAL_ORDER},
        "per_side": {},
    }
    site_confs, same_confs, any_confs, loose_confs = [], [], [], []
    cross_confs = []
    lowconf_hit = False
    zero_image_hit = False
    whole_lowconf_hit = False

    for side in sides:
        img = abs_image(split_row, side)
        boxes = preds.get(img, [])
        gtbox = gt["bbox_" + side] if gt else None
        if gtbox is None:
            # No ground-truth box for this side (added / removed / no event at all):
            # fall back to the highest-confidence prediction of the error class.
            cands = [b for b in boxes if b["cls"] == cls]
            ref = max(cands, key=lambda b: b["conf"])["bbox"] if cands else None
        else:
            ref = gtbox
        if ref is None:
            out["per_side"][side] = {"image": img, "n_det": len(boxes), "max_conf": None}
            continue
        at_site = [b for b in boxes if iou_box(b["bbox"], ref) >= IOU_MATCH]
        loose_site = [b for b in boxes if iou_box(b["bbox"], ref) > 0.1]
        same = [b for b in at_site if b["cls"] == cls]
        other = [b for b in at_site if b["cls"] != cls]
        max_conf_img = max((b["conf"] for b in boxes), default=None)
        n_ge_floor = sum(1 for b in boxes if b["conf"] >= CONF_FLOOR)
        n_ge_app = sum(1 for b in boxes if b["conf"] >= APP_CONF)
        out["per_side"][side] = {
            "image": img, "n_det": len(boxes), "max_conf": max_conf_img,
            "n_det_ge_floor": n_ge_floor, "n_det_ge_app": n_ge_app,
            "n_at_site": len(at_site),
            "conf_at_site_max": max((b["conf"] for b in at_site), default=None),
        }
        if at_site:
            site_confs.extend(b["conf"] for b in at_site)
        if loose_site:
            loose_confs.extend(b["conf"] for b in loose_site)
        if same:
            same_confs.extend(b["conf"] for b in same)
        if other:
            any_confs.extend(b["conf"] for b in other)
            cross_confs.extend(b["conf"] for b in other if b["conf"] >= APP_CONF)
        if any(CONF_FLOOR <= b["conf"] < APP_CONF for b in at_site):
            lowconf_hit = True
        if n_ge_floor == 0:
            zero_image_hit = True
        if n_ge_app == 0:
            whole_lowconf_hit = True

    if site_confs:
        out["conf_site"] = max(site_confs)
        out["n_box_at_site"] = len(site_confs)
    if loose_confs:
        out["conf_site_loose"] = max(loose_confs)
    else:
        out["conf_site_loose"] = None
    if same_confs:
        out["conf_site_same_class"] = max(same_confs)
    if any_confs:
        out["conf_site_any_class"] = max(any_confs)
    if cross_confs:
        out["cross_class_conf"] = max(cross_confs)

    # mutually exclusive view of what the detector did at the error site
    n_same = len(same_confs)
    n_other = len(any_confs)
    out["n_site_same"] = n_same
    out["n_site_other"] = n_other
    gt_has = gt is not None and gt["status"] in ("新增", "移除", "移动", "不变")
    if not gt_has:
        # the class is not in the ground truth: the model produced the box itself
        if n_same == 0:
            out["bucket"] = "no_box"
        elif max(same_confs) >= APP_CONF:
            out["bucket"] = "confident_model_box"
        else:
            out["bucket"] = "lowconf_same_class"
    elif n_same == 0 and n_other == 0:
        out["bucket"] = "no_box"
    elif n_same > 0 and max(same_confs) < APP_CONF:
        out["bucket"] = "lowconf_same_class"
    elif n_other > 0 and max(any_confs) >= APP_CONF:
        out["bucket"] = "highconf_other_class"
    else:
        out["bucket"] = "other"

    # signal: detection of the error class in one image only
    nb = sum(1 for b in preds.get(abs_image(split_row, "before"), []) if b["cls"] == cls and b["conf"] >= CONF_FLOOR)
    na = sum(1 for b in preds.get(abs_image(split_row, "after"), []) if b["cls"] == cls and b["conf"] >= CONF_FLOOR)
    out["n_det_cls_before"], out["n_det_cls_after"] = nb, na

    out["signals"]["lowconf_box"] = lowconf_hit
    out["signals"]["zero_det_image"] = zero_image_hit
    out["signals"]["one_sided"] = (nb > 0) != (na > 0)
    out["signals"]["cross_class"] = bool(cross_confs)
    out["signals"]["whole_image_lowconf"] = whole_lowconf_hit
    return out


def analyse_run(run_dir: str, events: dict, split_map: dict) -> list[dict]:
    """Site analysis for every error row of one run."""
    preds = {}
    for split in ("val", "test"):
        preds.update(load_preds(run_dir, split))
    out = []
    for err in load_errors(run_dir):
        srow = split_map.get(err["pair_id"])
        if srow is None:
            continue
        site = analyse_error_site(err, preds, events, srow)
        site["run"] = os.path.basename(run_dir.rstrip("/"))
        site["scheme"] = scheme_of(run_dir)
        site["seed"] = seed_of(run_dir)
        site["cause"] = err["possible_cause"]
        out.append(site)
    return out


def run_dir_for_arm(arm_dir: str) -> str | None:
    """Map an analysis/results/<arm> directory onto its run directory under analysis/runs.

    The results directory holds the re-evaluated metrics, the run directory holds the
    raw detections; the two are matched by scheme and seed.
    """
    key = os.path.basename(arm_dir.rstrip("/")).replace("_retr0", "")
    root = repo("analysis", "runs", "retr0")
    for name in sorted(os.listdir(root)):
        if name.startswith(key + "__"):
            return os.path.join(root, name)
    return None


def pooled_sites(dirs: list[str] | None = None) -> list[dict]:
    """Site analysis pooled over the runs that have both detections and an error table.

    With dirs=None every run under analysis/runs/retr0 is used; pass an explicit list
    to pool only a subset (for example the 24 canonical cmp arms).
    """
    events = load_events()
    split_map = load_split()
    rows = []
    for d in (dirs if dirs is not None else run_dirs_with_preds()):
        if not os.path.isfile(os.path.join(d, "state_errors_valtest.csv")):
            continue
        if not os.path.isfile(os.path.join(d, "preds_val.csv")):
            continue
        rows.extend(analyse_run(d, events, split_map))
    return rows


# --------------------------------------------------------------------------- statistics
def mean_std(vals: list[float]) -> tuple[float, float]:
    v = [x for x in vals if x is not None]
    if not v:
        return float("nan"), float("nan")
    m = sum(v) / len(v)
    if len(v) < 2:
        return m, 0.0
    var = sum((x - m) ** 2 for x in v) / (len(v) - 1)
    return m, math.sqrt(var)


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the incomplete beta function (Numerical Recipes)."""
    tiny, eps, itmax = 1e-30, 3e-16, 300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, itmax + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        de = d * c
        h *= de
        if abs(de - 1.0) < eps:
            break
    return h


def betai(a: float, b: float, x: float) -> float:
    """Regularised incomplete beta function I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = (math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
             + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(lbeta) * _betacf(a, b, x) / a
    return 1.0 - math.exp(lbeta) * _betacf(b, a, 1.0 - x) / b


def beta_inv(p: float, a: float, b: float) -> float:
    """Inverse of the regularised incomplete beta function (bisection, monotone)."""
    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if betai(a, b, mid) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact (Clopper-Pearson) binomial confidence interval."""
    if n == 0:
        return float("nan"), float("nan")
    lo = 0.0 if k == 0 else beta_inv(alpha / 2.0, k, n - k + 1)
    hi = 1.0 if k == n else beta_inv(1.0 - alpha / 2.0, k + 1, n - k)
    return lo, hi


def smallest_detectable_rate(n: int, alpha: float = 0.05) -> float:
    """The smallest true rate that still has a >= (1-alpha) chance of producing >= 1 event."""
    if n <= 0:
        return float("nan")
    return 1.0 - alpha ** (1.0 / n)


def two_proportion_n(p1: float, p2: float, alpha: float = 0.05,
                     power: float = 0.8) -> float:
    """Sample size per group for a two-proportion z test (normal approximation)."""
    z_a = 1.959963985 if alpha == 0.05 else 1.644853627
    z_b = 0.8416212336 if power == 0.8 else 1.281551566
    delta = abs(p1 - p2)
    if delta == 0:
        return float("inf")
    num = (z_a + z_b) ** 2 * (p1 * (1 - p1) + p2 * (1 - p2))
    return num / delta ** 2


def bootstrap_ci(vals: list[float], n_boot: int = 20000, seed: int = 12345,
                 alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap CI for the mean of a small sample."""
    v = [x for x in vals if x is not None]
    if len(v) < 2:
        return (float("nan"), float("nan"))
    rng = __import__("random").Random(seed)
    n = len(v)
    means = []
    for _ in range(n_boot):
        s = sum(v[rng.randrange(n)] for _ in range(n))
        means.append(s / n)
    means.sort()
    lo = means[int((alpha / 2.0) * n_boot)]
    hi = means[min(n_boot - 1, int((1 - alpha / 2.0) * n_boot))]
    return lo, hi


def t_quantile_95_n3() -> float:
    """Two-sided 95% Student t quantile for 2 degrees of freedom."""
    return 4.302652729911275


# --------------------------------------------------------------------------- scheme table
def scheme_table() -> list[dict]:
    """One row per canonical arm (8 schemes x 3 seeds) with every headline metric."""
    rows = []
    for d in arm_dirs():
        st = load_states(d)
        meta = st["_meta"]
        ev_val = load_eval(d, "val")
        ev_test = load_eval(d, "test")
        row = {
            "arm": os.path.basename(d),
            "scheme": scheme_of(d),
            "seed": seed_of(d),
            "val_ap50": ev_val.get("ALL", {}).get("ap50"),
            "val_ap50_95": ev_val.get("ALL", {}).get("ap50_95"),
            "test_ap50": ev_test.get("ALL", {}).get("ap50"),
            "test_ap50_95": ev_test.get("ALL", {}).get("ap50_95"),
            "test_recall_app": ev_test.get("ALL", {}).get("recall_at_app_conf"),
            "state_macro_f1": meta["macro_f1"],
            "state_accuracy": meta["accuracy"],
            "fa_rate": meta["false_alarm_rate"],
            "fa_pairs": meta["false_alarm_pairs"],
            "nochange_pairs": meta["nochange_pairs"],
            "n_spurious": meta["n_spurious_events"],
            "static_center_p95": meta["static_center_p95"],
            "static_over_tau_pct": meta["static_over_tau_pct"],
            "n_pairs": meta["n_pairs"],
            "n_records": meta["n_records"],
        }
        for c in CLASSES:
            row[f"ap50_95_{c}"] = ev_test.get(c, {}).get("ap50_95")
            row[f"ap50_{c}"] = ev_test.get(c, {}).get("ap50")
        rows.append(row)
    rows.sort(key=lambda r: (r["scheme"], r["seed"]))
    return rows
