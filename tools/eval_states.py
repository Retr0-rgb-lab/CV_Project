#!/usr/bin/env python3
"""DeskCheck 状态级评测脚本 —— 系统层指标(规范要求的 Task 4 口径)。

为什么要有这个脚本
------------------
`tools/eval_detector.py` 评的是**检测层**(mAP / recall / 框中心误差),
但规范要求的系统层指标是:
  - 各状态(新增/移除/移动/不变)的 Precision / Recall / F1
  - 状态 macro-F1
  - 「不变」照片对的误报率(按照片对计)
  - 诊断: 静止物品的预测框中心偏差
检测层再好, 状态判错, 系统就是错的。这两个层次必须分开报。

关键原则: 与规范**同一套定义**
------------------------------
本脚本直接把检测器的输出喂进规范里冻结的那套规则(同一置信度过滤、
同一配对规则、同一 d 定义、同一 τ), 再与由标注框派生的 GT 事件表比对。
不做任何"为让指标好看"的特判。

规范要点(见 docs/plans/final-project-scope-2026-11-19.md)
----------------------------------------------------------
  1. 每类最多一个实例 -> 同类别一对一配对
  2. before 有 after 无 -> 移除; after 有 before 无 -> 新增; 都有 -> d>τ 移动, 否则不变
  3. d = 框中心像素距离 / sqrt(W²+H²), 中心必须映射回原图像素坐标
  4. τ = 0.03 (冻结)
  5. 某类在两张图中都不出现 -> 不产生任何输出记录
  6. 规范 §5: 因检测失败(漏检)导致的伪新增/伪移除, 必须在误差分析里
     与"规则应用错误"区分开 -> 错误明细表带"可能原因"列

输入 / 输出
-----------
输入 :
  --pred-csv  已有的预测明细 CSV(image,class,conf,x1,y1,x2,y2), 可多次给
  --model      权重路径(直接推理, 与 --pred-csv 二选一)
  --split      val / test / train, 可多选
  --app-conf   应用置信度阈值(默认 0.25, 规范要求在 val 上选定后冻结)
  --self-check 用 GT 标注框冒充预测 -> 期望状态评测 100% 一致(脚本自校验)
输出 :
  --out        指标 CSV(逐状态 P/R/F1 + 汇总)
  --errors-out 错误明细 CSV(逐 (pair, class) 的 GT vs 预测, 供人工复核)
  --json       明细 JSON

示例
----
    # 用已归档的预测离线复算(不需要 GPU)
    python3 tools/eval_states.py --split val test \
        --pred-csv analysis/runs/retr0/baseline__*/preds_val.csv \
        --pred-csv analysis/runs/retr0/baseline__*/preds_test.csv \
        --out analysis/results/states_baseline_val.csv \
        --errors-out analysis/results/state_errors_baseline_val.csv
    # 在 val 上扫阈值, 选应用阈值
    python3 tools/eval_states.py --split val --sweep-conf --out analysis/results/conf_sweep_val.csv
    # 自校验: GT 当预测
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


# ----------------------------------------------------------------- 数据装载

def load_pairs(splits: list[str]) -> list[dict]:
    """读 splits/split.csv, 取指定 split 的 pair(含图像绝对路径)。"""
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
    """读 annotations/events.csv(由标注框派生的 GT 事件表)。

    key = (pair_id, class); value = 该事件的状态与 d。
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
    """读预测明细 -> {图片绝对路径: [{"cls","conf","bbox"}]}"""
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
    """直接跑模型拿预测(与 eval_detector.py 同一套推理参数)。"""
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
    """自校验用: 把 GT 标注框当成"完美预测"。"""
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


# ----------------------------------------------------------------- 状态推导

def image_size(path: str) -> tuple[int, int]:
    from PIL import Image
    with Image.open(path) as im:
        return im.size


def displacement(bbox_b, bbox_a, size_b, size_a) -> tuple[float, float]:
    """按规范算移动度 d。

    归一化坐标下计算, 因此对分辨率变化免疫:
        dx = cx_a - cx_b (各自按自己的 W 归一化)
        dy = cy_a - cy_b (各自按自己的 H 归一化)
        d  = hypot(dx, dy*aspect) / sqrt(1 + aspect^2), aspect = H_b/W_b
    本数据集 125 个 pair 的 before/after 分辨率完全一致, 该式等价于
    "像素中心距 / sqrt(W²+H²)"。
    返回 (d, 像素位移[按 before 图尺寸])。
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
    """每类至多一个实例(规范基本范围): 取置信度最高的那个。"""
    same = [d for d in items if d["cls"] == cls]
    if not same:
        return None
    return max(same, key=lambda d: d["conf"])


def predict_events(pairs: list[dict], preds: dict, app_conf: float,
                   tau: float) -> dict:
    """把预测框按规范规则推导成事件表: key=(pair_id, class) -> 事件。"""
    events = {}
    for p in pairs:
        pb = preds.get(p["abs_before"], [])
        pa = preds.get(p["abs_after"], [])
        sb = image_size(p["abs_before"])
        sa = image_size(p["abs_after"])
        for cls in CLASSES:
            db = pick_best(pb, cls)
            da = pick_best(pa, cls)
            # 置信度过滤先于配对(规范 §1.2)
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
            # 两边都没有 -> 不产生任何输出记录(规范 §5)
    return events


# ----------------------------------------------------------------- 评测

def pct(vals: list[float], q: float) -> float:
    if not vals:
        return float("nan")
    s = sorted(vals)
    k = (len(s) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] if lo == hi else s[lo] + (s[hi] - s[lo]) * (k - lo)


def evaluate(pairs: list[dict], gt: dict, pred: dict, tau: float) -> tuple[dict, list[dict]]:
    """逐 (pair, class) 比对 GT 与预测, 产出系统层指标与错误明细。"""
    confusion = {g: {p: 0 for p in STATUSES} for g in STATUSES}
    tp = {s: 0 for s in STATUSES}
    fp = {s: 0 for s in STATUSES}
    fn = {s: 0 for s in STATUSES}
    support = {s: 0 for s in STATUSES}
    n_records = n_correct = 0
    n_spurious = 0          # GT 中该类不存在, 但预测给出了状态(凭空事件)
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

            # 诊断: 静止物品的预测框中心偏差(判据的直接对应量)
            if gt_status == "不变" and pr and pr.get("d") is not None:
                static_d.append(pr["d"])
            if gt_status == "移动" and pr and pr.get("d") is not None:
                moving_d.append(pr["d"])

            if gt_status != pr_status:
                reason = classify_error(gt_status, pr_status, g, pr)
                # 凭空事件再查一层: 是不是"类间混淆"(把别的类别的物体判成了这一类)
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

    # 每状态 P/R/F1
    per_status = {}
    for s in STATUSES:
        p_ = tp[s] / (tp[s] + fp[s]) if (tp[s] + fp[s]) else 0.0
        r_ = tp[s] / (tp[s] + fn[s]) if (tp[s] + fn[s]) else 0.0
        f_ = 2 * p_ * r_ / (p_ + r_) if (p_ + r_) else 0.0
        per_status[s] = {"precision": p_, "recall": r_, "f1": f_,
                         "support": support[s], "tp": tp[s], "fp": fp[s], "fn": fn[s]}

    # 「不变」照片对误报率(按照片对计)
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
    """凭空事件是不是其实是"把别的类别的物体判成了这一类"。

    实测用例: HK_P51 / HK_P52 的模型把**物理键盘**判成计算器
    (与 GT 键盘框 IoU 0.97), 于是同一处同时产生两个错误:
    键盘被判漏检 + 计算器凭空事件。根因是类间混淆, 不是幻觉, 也不是漏标。
    这类样本是"模型辅助质检"最有价值的复核对象。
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
                return f"类间混淆: 该框与 GT 的 {c2} 框重叠 IoU={v:.2f}({side} 图)"
    return None


def classify_error(gt_status: str, pr_status: str, g, pr) -> str:
    """规范 §5: 把"检测失败导致的伪新增/伪移除"与"规则应用错误"区分开。

    判据:
      - GT 说该物体存在(状态是 不变/移动/移除) 但预测说 after 才出现 -> before 漏检
      - GT 说该物体存在(状态是 不变/移动/新增) 但预测说 before 才出现 -> after 漏检
      - GT 说该类根本不存在(无事件) 但预测给出了状态 -> 误检(两图都检出 或 只检出一张)
      - 两边都说存在, 只是"移动/不变"判错 -> 定位问题(位移是否超阈)
    """
    gt_has = gt_status in ("不变", "移动", "移除", "新增")
    if pr_status == "新增":
        if gt_status == "移除":
            return "疑似 before 漏检(GT 有该物体, after 检出而 before 没有)"
        if gt_status in ("不变", "移动"):
            return "疑似 before 漏检(GT 有该物体且 before 有框, 但 before 未检出)"
        if gt_status == NO_EVENT:
            return "误检(GT 中该类不存在, 仅 after 检出)"
    if pr_status == "移除":
        if gt_status == "新增":
            return "疑似 after 漏检(GT 有该物体, before 检出而 after 没有)"
        if gt_status in ("不变", "移动"):
            return "疑似 after 漏检(GT 有该物体且 after 有框, 但 after 未检出)"
        if gt_status == NO_EVENT:
            return "误检(GT 中该类不存在, 仅 before 检出)"
    if pr_status == "移动" and gt_status == "不变":
        d = (pr or {}).get("d")
        return f"框中心位移超阈(d={d:.4f} > τ)" if d is not None else "判为移动"
    if pr_status == "不变" and gt_status == "移动":
        d = (pr or {}).get("d")
        return f"位移未超阈(d={d:.4f} ≤ τ)" if d is not None else "判为不变"
    if pr_status == "不变" and gt_status == NO_EVENT:
        return "误检(GT 中该类不存在, 两图都检出了)"
    if pr_status == NO_EVENT and gt_has:
        return "漏检(该类两图都没检出)"
    return "类别错判或状态错判"


# ----------------------------------------------------------------- 阈值扫描

def sweep_conf(pairs, gt, preds, taus=None, confs=None) -> list[dict]:
    """在给定 split 上扫置信度阈值 -> 状态 macro-F1, 供"在 val 上选定后冻结"。"""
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
    ap = argparse.ArgumentParser(description="DeskCheck 状态级评测")
    ap.add_argument("--model", help="权重路径(与 --pred-csv 二选一)")
    ap.add_argument("--pred-csv", action="append", default=[],
                    help="预测明细 CSV, 可多次给(val/test 各一份)")
    ap.add_argument("--split", nargs="+", default=["val"], choices=["train", "val", "test"])
    ap.add_argument("--app-conf", type=float, default=0.25, help="应用置信度阈值")
    ap.add_argument("--tau", type=float, default=TAU, help="移动阈值(冻结值 0.03)")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.001, help="出框阈值(推理用)")
    ap.add_argument("--iou", type=float, default=0.7)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", help="指标 CSV")
    ap.add_argument("--errors-out", help="错误明细 CSV")
    ap.add_argument("--json", help="明细 JSON")
    ap.add_argument("--sweep-conf", action="store_true", help="扫置信度阈值, 输出选阈值表")
    ap.add_argument("--self-check", action="store_true",
                    help="用 GT 标注框冒充预测, 期望状态评测 100%% 一致")
    args = ap.parse_args()

    if not args.model and not args.pred_csv and not args.self_check:
        ap.error("必须给 --model / --pred-csv / --self-check 之一")

    pairs = load_pairs(args.split)
    gt = load_gt_events(args.split)
    if args.self_check:
        preds = preds_from_gt(gt, pairs)
        print(f"[self-check] 用 GT 标注框冒充预测, split={args.split}, "
              f"{len(pairs)} 对 / {len(gt)} 个 GT 事件")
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
            print(f"阈值扫描表已写入: {os.path.relpath(args.out, REPO)}")
        best = max(rows, key=lambda r: (r["macro_f1"], -r["app_conf"]))
        print("\nconf   macro_f1  准确率   不变对误报率")
        for r in rows:
            mark = " <-best" if r is best else ""
            print(f"{r['app_conf']:<6}{r['macro_f1']:<10.4f}{r['accuracy']:<9.4f}"
                  f"{str(r['false_alarm_rate']):<12}{mark}")
        print(f"\n建议应用阈值: conf={best['app_conf']} (macro_f1={best['macro_f1']})")
        return

    pred_events = predict_events(pairs, preds, args.app_conf, args.tau)
    metrics, errors = evaluate(pairs, gt, pred_events, args.tau)

    # --- 输出 ---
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
        print(f"指标表已写入: {os.path.relpath(args.out, REPO)}")

    if args.errors_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.errors_out)), exist_ok=True)
        cols_e = ["pair_id", "group", "split", "class", "gt_status", "pred_status",
                  "gt_d", "pred_d", "pred_conf_before", "pred_conf_after",
                  "n_det_before", "n_det_after", "possible_cause"]
        with open(args.errors_out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols_e)
            w.writeheader()
            w.writerows(errors)
        print(f"错误明细已写入: {os.path.relpath(args.errors_out, REPO)} ({len(errors)} 条)")

    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump({"split": args.split, "app_conf": args.app_conf, "tau": args.tau,
                       "metrics": metrics, "n_errors": len(errors)},
                      f, ensure_ascii=False, indent=1, default=str)
        print(f"明细已写入: {os.path.relpath(args.json, REPO)}")

    # --- 控制台摘要 ---
    print(f"\n== 状态级评测 | split={','.join(args.split)} | app_conf={args.app_conf} | "
          f"τ={args.tau} | {metrics['n_pairs']} 对 / {metrics['n_records']} 个 (pair,类) 判定")
    print(f"{'状态':<8}{'P':>8}{'R':>8}{'F1':>8}{'support':>9}{'TP':>6}{'FP':>6}{'FN':>6}")
    for s in STATUSES:
        ps = metrics["per_status"][s]
        print(f"{s:<8}{ps['precision']:>8.4f}{ps['recall']:>8.4f}{ps['f1']:>8.4f}"
              f"{ps['support']:>9}{ps['tp']:>6}{ps['fp']:>6}{ps['fn']:>6}")
    print(f"\n状态 macro-F1 : {metrics['macro_f1']:.4f}")
    print(f"整体准确率    : {metrics['accuracy']:.4f}")
    print(f"凭空事件(GT 无该类却判出状态): {metrics['n_spurious_events']}")
    print(f"「不变」照片对误报率(按对计): {metrics['false_alarm_pairs']}/{metrics['nochange_pairs']}"
          f" = {metrics['false_alarm_rate']:.4f}")
    print(f"静止物品预测框中心偏差: p50={metrics['static_center_p50']:.5f} "
          f"p95={metrics['static_center_p95']:.5f} max={metrics['static_center_max']:.5f} "
          f"超 τ 占比={metrics['static_over_tau_pct']:.1f}% (n={metrics['n_static_samples']})")
    print(f"移动物品预测 d : p50={metrics['moving_center_p50']:.4f} "
          f"p95={metrics['moving_center_p95']:.4f} (n={metrics['n_moving_samples']})")
    print("\n混淆矩阵 (行=GT, 列=预测):")
    hdr = "".join(f"{s:>8}" for s in STATUSES)
    print(f"{'':<8}{hdr}")
    for g in STATUSES:
        row = metrics["confusion"][g]
        cells = "".join(f"{(row.get(p, 0) if p in STATUSES else 0):>8}" for p in STATUSES)
        print(f"{g:<8}{cells}")
    if errors:
        print(f"\n错误 {len(errors)} 条, 前 10:")
        for e in errors[:10]:
            print(f"  {e['pair_id']:<10}{e['class']:<11}GT={e['gt_status']:<8}"
                  f"预测={e['pred_status']:<8}{e['possible_cause']}")

    if args.self_check:
        ok = (metrics["accuracy"] == 1.0 and len(errors) == 0)
        print("\n[self-check] " + ("✅ 状态评测与 GT 完全一致, 脚本逻辑正确"
                                    if ok else "❌ 自校验失败: 与 GT 不一致"))
        if not ok:
            sys.exit(1)


if __name__ == "__main__":
    main()
