#!/usr/bin/env python3
"""DeskCheck 数据集格式定义（单一真源）。

设计原则
--------
1. **框是唯一需要人工/模型产出的东西**。其余（状态、d、配对、切分、渲染）全部由脚本派生。
2. **标注与预测用同一套 schema**。人工画的框和检测器出的框写入同一个 boxes.json，
   下游流程完全一致 —— 这正是规范要求的
   "Apply the same definitions to annotations, predictions, evaluation and application output"。

文件
----
annotations/boxes.json      框的唯一真源（每图一个 key）
annotations/pairs.csv       一行一个 pair（50 行，无空单元格）
annotations/events.csv      一行一个物体事件
labels/<组>/<图>.txt       YOLO 格式, 每图一个, 训练直接用
splits/{train,val,test}.txt YOLO 惯例的图像相对路径清单
annotated/<组>/<图>.jpg     带类别框的渲染图
"""
from __future__ import annotations

import csv
import json
import math
import os

# ----------------------------------------------------------------- 常量

# 类别 id 固定为本项目的规范顺序(与 Roboflow 导出的 data.yaml 一致)。
# 注意: 标注工具里水杯这一类叫 "bottle"(马克杯), 报告里写"水杯"。
CLASSES = ["bottle", "calculator", "keyboard", "laptop", "mouse", "pen"]
CLASS_CN = {
    "bottle": "水杯", "calculator": "计算器", "keyboard": "键盘",
    "laptop": "电脑", "mouse": "鼠标", "pen": "笔",
}
CLASS_ID = {c: i for i, c in enumerate(CLASSES)}

# 标注工具里改名时的兼容映射(按"名字"匹配, 不受 id 顺序变动影响)
CLASS_ALIASES = {
    "cup": "bottle", "mug": "bottle", "water cup": "bottle", "bottle ": "bottle",
    "computer": "laptop",
    "calcualtor": "calculator",   # Roboflow 项目里该类名拼写错误
    "calcultor": "calculator", "calculater": "calculator",
}


def canonical_class(name: str) -> str | None:
    """把标注工具里的类别名映射到规范类名; 不认识的返回 None。"""
    n = name.strip().lower()
    n = CLASS_ALIASES.get(n, n)
    return n if n in CLASS_ID else None

TAU = 0.03                      # 移动阈值（已冻结，见 docs/plans/final-project-scope-2026-11-19.md）
IMG_W, IMG_H = 4032, 3024          # 默认值; 实际以每张图自身尺寸为准
DIAG = math.sqrt(IMG_W ** 2 + IMG_H ** 2)      # 5040.0 (4032x3024)


def image_size(data_root: str, group: str, fname: str) -> tuple[int, int]:
    """读图像真实尺寸(数据集里存在多种分辨率, 不能写死)。"""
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
SPLIT_MAP: dict[str, str] = {}      # 由 load_split_map() 填充


# ----------------------------------------------------------------- 几何

def center(bbox) -> tuple[float, float]:
    """bbox = [x1, y1, x2, y2] (像素) -> 中心点"""
    x1, y1, x2, y2 = bbox
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def displacement(before_bbox, after_bbox) -> tuple[float, float]:
    """框中心位移的像素长度与归一化 d。"""
    cx_b, cy_b = center(before_bbox)
    cx_a, cy_a = center(after_bbox)
    px = math.hypot(cx_a - cx_b, cy_a - cy_b)
    return px, px / DIAG


# ----------------------------------------------------------------- 状态规则

def classify(change: str, d: float | None) -> str:
    """按冻结规则从物理变化 + d 得到状态。规则与规范文档完全一致。

    change: "added" | "removed" | "moved"
    返回: 新增 / 移除 / 移动 / 不变
    """
    if change == "added":
        return "新增"
    if change == "removed":
        return "移除"
    # moved
    return "移动" if (d is not None and d > TAU) else "不变"


def is_change(status: str) -> bool:
    return status in ("新增", "移除", "移动")


# ----------------------------------------------------------------- YOLO 标签读取

def read_yolo(path: str) -> dict:
    """读单个 YOLO 标签文件 -> {类别: [{cx,cy,w,h}(归一化), ...]}"""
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
    """读取 data_root/labels/<组>/<图>.txt。

    返回 {图名: {"items": [{class, bbox(像素)}], "size": (W,H)}}
    YOLO 行格式: <class_id> <cx> <cy> <w> <h>, 全部归一化到 0-1, 因此与分辨率无关;
    换算成像素时必须用该图**自身**的尺寸。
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
                        # 归一化中心与尺寸 —— 与分辨率无关, 计算 d 必须用它
                        "cx": cx, "cy": cy, "w": w, "h": h,
                        # 像素坐标 —— 仅用于可视化与标注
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
    """裁到图像范围内。"""
    x1, y1, x2, y2 = [float(v) for v in bbox]
    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))
    x1 = max(0.0, min(x1, w)); x2 = max(0.0, min(x2, w))
    y1 = max(0.0, min(y1, h)); y2 = max(0.0, min(y2, h))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    return [x1, y1, x2, y2]


# ----------------------------------------------------------------- 事件推导

def load_split_map(path: str = "splits/split.csv") -> dict[str, str]:
    """pair_id -> split。切分由 tools/make_splits.py 生成, 这里只读。"""
    out: dict[str, str] = {}
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out[r["pair_id"]] = r["split"]
    return out


def match_and_classify(pairs, boxes: dict[str, dict]) -> list[dict]:
    """由框推导 pair 级事件表。

    配对规则（基本范围: 每类最多一个实例）:
      - 同类别在 before/after 都有框 -> 配成一对, 算 d, 判定状态
      - 只有 before 有 -> 移除
      - 只有 after 有 -> 新增
    输出事件按 (pair_id, class) 排序。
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
        aspect = H / W                      # 高宽比
        same_aspect = abs((Ha / Wa) - aspect) < 1e-3
        for cls in CLASSES:
            if cls in bb and cls in ab:
                bbox_b, bbox_a = bb[cls]["bbox"], ab[cls]["bbox"]
                cx_b, cy_b = center(bbox_b); cx_a, cy_a = center(bbox_a)
                # d 必须由归一化坐标算: before/after 分辨率可能不同(同机位不同画质),
                # 若各自换算成像素再相减, 会把"坐标系不同"误当成"物体移动"
                dx_f = ab[cls]["cx"] - bb[cls]["cx"]
                dy_f = ab[cls]["cy"] - bb[cls]["cy"]
                px_w = math.hypot(dx_f, dy_f * aspect) * W      # 以图像宽度为单位的位移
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


# ----------------------------------------------------------------- 写表

EVENT_COLUMNS = [
    "pair_id", "group", "split", "before", "after",
    "class", "class_cn", "change", "status", "is_change",
    "bbox_before", "bbox_after", "center_before", "center_after",
    "displacement_px", "d", "above_tau", "matched", "deliberate",
]


def load_collection_log(path: str) -> dict[str, set[str]]:
    """采集日志 -> {pair_id: 有意发生变化的类别集合}。

    这是"物理上做了什么"的记录, 与按规则生成的 status 分开存放。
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
    """一行一个 pair —— 不再有空单元格。"""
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


# ----------------------------------------------------------------- YOLO 标签

def write_yolo_labels(out_root: str, pairs, boxes: dict[str, list[dict]]) -> int:
    """每张图一个 YOLO 格式 .txt: `<class_id> <cx> <cy> <w> <h>` (归一化到 0-1)。

    同一张图可能同时出现在多个 pair 里(作为 before 或 after), 标签按图去重写出。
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
    """YOLO 惯例: 每行一个图像相对路径(相对 data 根目录)。

    路径写成 images/<组>/<图>.jpg, ultralytics 会按 'images'->'labels'
    自动映射到 labels/<组>/<图>.txt。
    """
    os.makedirs(out_dir, exist_ok=True)
    by_split: dict[str, set] = {"train": set(), "val": set(), "test": set()}
    for p in pairs:
        sp = (split_map or SPLIT_MAP).get(p["pair_id"]) or SPLIT_BY_GROUP.get(p["group"], "train")
        for fn in (p["before"], p["after"]):
            # ultralytics 按 CWD 解析清单里的路径, 因此必须写完整的绝对路径;
            # 写相对路径(images/...)会被解析成 <CWD>/images/... 而全部读不到。
            by_split[sp].add(p["before_path"] if fn == p["before"] else p["after_path"])
    for sp, items in by_split.items():
        with open(os.path.join(out_dir, f"{sp}.txt"), "w", encoding="utf-8") as f:
            for it in sorted(items):
                f.write(it + "\n")
