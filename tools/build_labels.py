#!/usr/bin/env python3
"""由框的真源生成完整训练标签包。

输入: annotations/boxes.json   （人工校正后的框）
输出:
  labels/<组>/<图>.txt          YOLO 格式, 训练直接用
  annotations/pairs.csv         一行一个 pair, 无空单元格
  annotations/events.csv        一行一个物体事件
  annotations/events.json       同上(Task 3 要求的机器可读结果)
  splits/{train,val,test}.txt   YOLO 惯例的图像清单
  splits/split.csv
  data.yaml                     YOLO 数据集配置

用法: python3 tools/build_labels.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_changes import build_pairs
from dataset_format import (CLASSES, CLASS_CN, CLASS_ID, SPLIT_BY_GROUP, TAU,
                            load_collection_log, load_split_map, load_yolo_labels,
                            match_and_classify,
                            write_events_csv, write_events_json, write_pairs_csv,
                            write_splits)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default=".")
    args = ap.parse_args()
    os.chdir(ROOT)

    pairs = build_pairs(args.data)
    boxes = load_yolo_labels(args.data)
    if not boxes:
        raise SystemExit(f"{args.data}/labels 下没有标签 —— 先合并 Roboflow 标注")
    labeled = {f for f in boxes}
    pairs = [p for p in pairs
             if p["before"] in labeled and p["after"] in labeled]
    print(f"已标注的 pair {len(pairs)} 个 (共 {len(load_yolo_labels(args.data))} 张图有标签)")

    import dataset_format
    dataset_format.SPLIT_MAP = load_split_map("splits/split.csv")
    events = match_and_classify(pairs, boxes)

    # ---- 采集日志: 标出哪些事件是"有意为之" ----
    log = load_collection_log(os.path.join(args.out, "annotations", "collection_log.csv"))
    for e in events:
        intended = log.get(e["pair_id"], set())
        e["deliberate"] = e["class_cn"] in intended

    # ---- 表 ----
    write_pairs_csv(os.path.join(args.out, "annotations", "pairs.csv"), pairs, events)
    write_events_csv(os.path.join(args.out, "annotations", "events.csv"), events, log)
    write_events_json(os.path.join(args.out, "annotations", "events.json"), events)
    # 切分由 tools/make_splits.py 统一生成, 这里不再写(避免互相覆盖)

    # ---- YOLO 数据集配置 ----
    with open(os.path.join(args.out, "data.yaml"), "w", encoding="utf-8") as f:
        f.write("# DeskCheck 检测器训练配置\n")
        f.write(f"path: {ROOT}/data\n")
        f.write("train: ../splits/train.txt\nval: ../splits/val.txt\ntest: ../splits/test.txt\n\n")
        f.write("names:\n")
        for c in CLASSES:
            f.write(f"  {CLASS_ID[c]}: {c}   # {CLASS_CN[c]}\n")

    # ---- 统计 ----
    print(f"pair 表 {len(pairs)} 行 | 事件表 {len(events)} 行")
    c = Counter(e["status"] for e in events)
    print("事件状态: " + " | ".join(f"{k} {c.get(k,0)}" for k in ("不变", "移动", "新增", "移除")))
    absorbed = [f'{e["pair_id"]}/{e["class_cn"]}(d={e["d"]})' for e in events
                if e.get("deliberate") and e["status"] == "不变"]
    print(f"有意发生但被阈值吸收的: {absorbed if absorbed else '无'}")
    for sp in ("train", "val", "test"):
        es = [e for e in events if e["split"] == sp]
        cc = Counter(e["status"] for e in es)
        ps = [p for p in pairs if dataset_format.SPLIT_MAP.get(p["pair_id"]) == sp]
        print(f"  {sp:5s}: {len(ps):2d} 对 / {len(ps)*2:3d} 张 / 事件 {len(es):2d}  "
              + " ".join(f"{k}{cc.get(k,0)}" for k in ("不变", "移动", "新增", "移除")))
    print("\n每类实例数 (before+after 合计):")
    per = Counter(e["class"] for e in events)
    for cls in CLASSES:
        print(f"  {CLASS_CN[cls]:4s} {cls:11s} {per.get(cls,0):3d}")


if __name__ == "__main__":
    main()
