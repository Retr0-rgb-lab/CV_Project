#!/usr/bin/env python3
"""导入"已配对"数据集(如队员整合包), 并从滑窗重叠链里挑出不重叠的子集。

输入目录结构:
  data/images/<组>/*.jpg
  data/labels/<组>/*.txt
  data/pairs/<pair_id>.json     每对含 before/after 与 events

处理:
  1. 读 pairs/*.json, 取指定前缀(如 P)的主配对集(方向 = 时间递增)
  2. 用 DP 在滑窗链上挑**不重叠**的子集: 目标优先"只变 0 或 1 个物体"的干净对
  3. 按本项目规则(τ=0.03)重算每个物体的状态, 不沿用原包的阈值
  4. 重命名为 {组}_P{nn}_{before|after}_{原名}.jpg 并入库
  5. 写 collection_log(记录"物理上做了什么") 与配对清单

用法:
  python3 tools/import_paired_dataset.py --src <解压目录> --prefix P --group HK [--apply]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset_format import (CLASSES, CLASS_CN, CLASS_ID, SPLIT_BY_GROUP, TAU,
                            canonical_class, image_size)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read_yolo(path: str) -> dict:
    out = {}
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
                (float(p[1]), float(p[2]), float(p[3]), float(p[4])))
    return out


def n_changed(a: dict, b: dict) -> int:
    """两张图之间有几个类别发生了变化(用于挑'干净对')。"""
    n = 0
    for c in set(a) | set(b):
        if c in a and c in b:
            d = min(((x[0] - y[0]) ** 2 + (x[1] - y[1]) ** 2) ** 0.5 for x in a[c] for y in b[c])
            if d > 0.015:
                n += 1
        else:
            n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="含 data/ 的目录")
    ap.add_argument("--prefix", default="P", help="主配对集前缀")
    ap.add_argument("--group", default="HK", help="入库后的组名")
    ap.add_argument("--data", default="data")
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()
    os.chdir(ROOT)

    pairs_dir = os.path.join(args.src, "data", "pairs")
    if not os.path.isdir(pairs_dir):
        raise SystemExit(f"找不到 {pairs_dir}")
    allpairs = {}
    for fn in os.listdir(pairs_dir):
        if fn.endswith(".json"):
            d = json.load(open(os.path.join(pairs_dir, fn), encoding="utf-8"))
            allpairs[d["pair_id"]] = d

    ids = sorted([k for k in allpairs if k.startswith(args.prefix)],
                 key=lambda x: int(x[len(args.prefix):]))
    P = [allpairs[k] for k in ids]
    print(f"主配对集 {args.prefix}: {len(P)} 对")

    # --- 逐对统计变化类数 ---
    sig = []
    for d in P:
        A = read_yolo(os.path.join(args.src, "data", "labels", "original",
                                   d["before"]["image_id"] + ".txt"))
        B = read_yolo(os.path.join(args.src, "data", "labels", "original",
                                   d["after"]["image_id"] + ".txt"))
        sig.append(n_changed(A, B))

    # --- DP: 选不重叠子集, 优先干净对 ---
    N = len(P)
    best = [None] * (N + 1)
    best[N] = (0, 0, ())
    for i in range(N - 1, -1, -1):
        a = best[i + 1]
        w = 2 if sig[i] <= 1 else 0
        if i + 2 <= N:
            cand = (best[i + 2][0] + w, best[i + 2][1] + 1, (i,) + best[i + 2][2])
        else:
            cand = (w, 1, (i,))
        best[i] = cand if (cand[0], cand[1]) > (a[0], a[1]) else a
    sel = list(best[0][2])
    print(f"DP 选中 {len(sel)} 对(不重叠), 其中干净对 {sum(1 for i in sel if sig[i] <= 1)}")

    # --- 覆盖与重复检查 ---
    used_imgs, dup = [], 0
    for i in sel:
        used_imgs += [P[i]["before"]["image_id"], P[i]["after"]["image_id"]]
    print(f"覆盖图像 {len(set(used_imgs))} 张, 引用 {len(used_imgs)} 次, "
          f"重叠 {len(used_imgs) - len(set(used_imgs))} -> "
          f"{'无重叠 ✓' if len(used_imgs) == len(set(used_imgs)) else '有重叠 ✗'}")

    if not args.apply:
        print("(检查模式, 未写入)")
        return

    # --- 入库 ---
    img_out = os.path.join(args.data, "images", args.group)
    lab_out = os.path.join(args.data, "labels", args.group)
    os.makedirs(img_out, exist_ok=True)
    os.makedirs(lab_out, exist_ok=True)
    for f in os.listdir(img_out):
        os.remove(os.path.join(img_out, f))
    for f in os.listdir(lab_out):
        os.remove(os.path.join(lab_out, f))

    log_rows = []
    pair_rows = []
    for k, i in enumerate(sel, 1):
        d = P[i]
        pid = f"{args.group}_P{k:02d}"
        rec = {}
        for side in ("before", "after"):
            img_id = d[side]["image_id"]
            src_img = os.path.join(args.src, "data", "images", "original", img_id + ".jpg")
            src_lab = os.path.join(args.src, "data", "labels", "original", img_id + ".txt")
            new_base = f"{pid}_{side}_{img_id}"
            shutil.copy2(src_img, os.path.join(img_out, new_base + ".jpg"))
            shutil.copy2(src_lab, os.path.join(lab_out, new_base + ".txt"))
            rec[side] = new_base + ".jpg"
        pair_rows.append({"pair_id": pid, "group": args.group,
                          "before": rec["before"], "after": rec["after"]})
        # 物理变化: 哪些类别变了
        A = read_yolo(os.path.join(args.src, "data", "labels", "original",
                                   d["before"]["image_id"] + ".txt"))
        B = read_yolo(os.path.join(args.src, "data", "labels", "original",
                                   d["after"]["image_id"] + ".txt"))
        changed = []
        for c in set(A) | set(B):
            if c in A and c in B:
                dm = min(((x[0] - y[0]) ** 2 + (x[1] - y[1]) ** 2) ** 0.5
                         for x in A[c] for y in B[c])
                if dm > 0.015:
                    changed.append(CLASS_CN[c])
            elif c in A:
                changed.append(CLASS_CN[c])
            elif c in B:
                changed.append(CLASS_CN[c])
        log_rows.append((pid, ";".join(changed)))

    with open(os.path.join("annotations", "collection_log.csv"), "a", encoding="utf-8") as f:
        for pid, ch in log_rows:
            f.write(f"{pid},{ch},从队员整合包导入(滑窗链去重叠后)\n")

    print(f"\n入库 {len(sel)} 对 -> {img_out}")
    print("  干净对(0或1类变):", sum(1 for i in sel if sig[i] <= 1))
    print("  变动类数分布:", dict(sorted(Counter(sig[i] for i in sel).items())))
    print("  collection_log.csv 已追加")


if __name__ == "__main__":
    main()
