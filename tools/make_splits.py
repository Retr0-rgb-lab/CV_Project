#!/usr/bin/env python3
"""按 capture group 切分 train/val/test, 并做完整性与覆盖校验。

原则(对应规范要求):
  - 切分单位是 capture group, 同一组的 pair 不拆开
  - 同一张图不得跨 split
  - 每个 split 必须覆盖全部 6 类与全部 4 种状态
  - 比例目标 60/20/20, 组完整性优先于精确比例

HK 组来自连拍链, 会按"重置"(>=4 类同时变)切成多个 capture group。

用法: python3 tools/make_splits.py [--apply]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import math
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_changes import build_pairs
from dataset_format import CLASSES, CLASS_CN, read_yolo

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TARGET = {"train": 0.60, "val": 0.20, "test": 0.20}
RESET_THRESH = 4          # >=4 类同时变 -> 认为是重置, 切开 capture group


def group_of(pairs, events_by_pair, boxes_by_img):
    """把 pair 划分成 capture group。"""
    groups = defaultdict(list)
    for p in pairs:
        groups[p["group"]].append(p)

    out = []
    for g, ps in groups.items():
        ps.sort(key=lambda p: p["pair_id"])
        if g != "HK":
            out.append((f"{g}", ps))          # G1..G5 各自就是一个 capture group
            continue
        # HK: 按重置切段
        seg = [ps[0]]
        segs = []
        for i in range(len(ps) - 1):
            a_img = ps[i]["after"]
            b_img = ps[i + 1]["before"]
            A = boxes_by_img.get(a_img, {})
            B = boxes_by_img.get(b_img, {})
            n = 0
            for c in set(A) | set(B):
                if c in A and c in B:
                    d = min(((x["cx"] - y["cx"]) ** 2 + (x["cy"] - y["cy"]) ** 2) ** 0.5
                            for x in A[c] for y in B[c])
                    if d > 0.015:
                        n += 1
                else:
                    n += 1
            if n >= RESET_THRESH:      # 发生重置 -> 收尾当前段, 下一对另起一段
                segs.append(seg)
                seg = []
            seg.append(ps[i + 1])
        segs.append(seg)
        for k, s in enumerate(segs, 1):
            out.append((f"{g}_c{k}", s))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--drop-mixed", default="analysis/excluded_pairs.csv",
                    help="被排除的 pair 清单(写入此文件)")
    args = ap.parse_args()
    os.chdir(ROOT)

    pairs = build_pairs(args.data)
    events = list(csv.DictReader(open("annotations/events.csv", encoding="utf-8")))
    ev_by_pair = defaultdict(list)
    for e in events:
        ev_by_pair[e["pair_id"]].append(e)

    # 载入标签(用于切段判断)
    boxes = {}
    for g in os.listdir(os.path.join(args.data, "labels")):
        gd = os.path.join(args.data, "labels", g)
        if not os.path.isdir(gd):
            continue
        for fn in sorted(os.listdir(gd)):
            if not fn.endswith(".txt"):
                continue
            boxes[fn[:-4] + ".jpg"] = read_yolo(os.path.join(gd, fn))

    # QC: 排除 before/after 分辨率不同的 pair
    # 规范要求 "unchanged camera position, orientation, framing, and image dimensions",
    # 换设备拍的 pair 同时变了机位与分辨率: 静态物体残差中位 27px(同分辨率仅 8px), 不合规
    from PIL import Image
    excluded = []
    keep = []
    for p in pairs:
        try:
            sb = Image.open(p["before_path"]).size
            sa = Image.open(p["after_path"]).size
        except Exception:
            keep.append(p)
            continue
        if sb != sa:
            excluded.append((p, sb, sa))
        else:
            keep.append(p)
    if excluded:
        print(f"QC 排除 {len(excluded)} 个 pair(before/after 分辨率不同 -> 机位也变了):")
        for p, sb, sa in excluded[:6]:
            print(f"    {p['pair_id']}: {sb} vs {sa}")
        if len(excluded) > 6:
            print(f"    ... 其余 {len(excluded)-6} 个")
    pairs = keep

    # 排除"人手入镜"的 pair (规范: avoid identifiable people)
    hand_pairs = set()
    hp = "analysis/hand_pairs.txt"
    if os.path.exists(hp):
        hand_pairs = {l.strip() for l in open(hp, encoding="utf-8") if l.strip()}
    if hand_pairs:
        n0 = len(pairs)
        pairs = [p for p in pairs if p["pair_id"] not in hand_pairs]
        print(f"QC 排除 {n0 - len(pairs)} 个 pair(检测到人手入镜): {sorted(hand_pairs)}")

    groups = group_of(pairs, ev_by_pair, boxes)

    # 标注抖动: 每个 pair 里"最没动的那个物体"的 d, 再按组取中位。
    # 同一物体在 before/after 里框位置差得多 -> 人工标注不一致 -> 事件 GT 会被污染
    def jitter_of(p):
        W, H = Image.open(p["before_path"]).size
        aspect = H / W
        A = boxes.get(p["before"], {}); B = boxes.get(p["after"], {})
        ds = []
        for c in set(A) & set(B):
            dx = B[c][0]["cx"] - A[c][0]["cx"]
            dy = B[c][0]["cy"] - A[c][0]["cy"]
            ds.append(math.hypot(dx, dy * aspect) / math.sqrt(1 + aspect ** 2))
        return min(ds) if ds else 0.0

    grp_jit = {}
    for name, ps in groups:
        vals = [jitter_of(p) for p in ps]
        grp_jit[name] = sum(vals) / len(vals) if vals else 0.0
    # 相机移动组: 已由组员确认为"拍摄时相机挪动过"(非画框误差)。
    # 这类 pair 违反规范的"fixed camera"要求, 事件 GT(尤其"不变")不可靠,
    # 只能作为检测器的额外训练数据, 绝不能进 val/test。
    CAMERA_MOVED = {"G6", "G7", "G8", "G9", "G10"}
    JIT_MAX = 0.005      # 约 23px: 超过则该组不允许进 val/test
    print("capture group 标注抖动(越小越一致):")
    for name, _ in groups:
        j = grp_jit[name]
        print(f"  {name:8s} {j:.4f} ({j*4624:5.0f}px)  {'<-- 只能进 train' if j > JIT_MAX else ''}")

    print("capture group 明细:")
    for name, ps in groups:
        ncls = set()
        nst = set()
        for p in ps:
            for e in ev_by_pair[p["pair_id"]]:
                ncls.add(e["class"]); nst.add(e["status"])
        print(f"  {name:8s} {len(ps):3d} 对  类别{len(ncls)}/6  状态{len(nst)}/4")

    total = len(pairs)
    quota = {k: v * total for k, v in TARGET.items()}
    cur = {k: 0 for k in TARGET}
    assign = {}
    # 高抖动组(人工标注不一致)只允许进 train: 它的框噪声在 train 里是数据增强,
    # 但放进 val/test 会直接把事件 GT 污染掉
    train_only = {name for name, _ in groups
                  if grp_jit[name] > JIT_MAX or name.split("_c")[0] in CAMERA_MOVED}
    for name, ps in sorted(groups, key=lambda g: -len(g[1])):
        opts = [k for k in TARGET if not (k != "train" and name in train_only)] or ["train"]
        sp = max(opts, key=lambda k: quota[k] - cur[k])
        assign[name] = sp
        cur[sp] += len(ps)
    print(f"\n标注抖动过大、强制只进 train 的组: {sorted(train_only) or '无'}")
    with open("analysis/group_jitter.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["capture_group", "group", "n_pairs", "jitter", "role"])
        for name, ps in groups:
            base = name.split("_c")[0]
            if base in CAMERA_MOVED:
                role = "detector-only(相机移动)"
            elif name in train_only:
                role = "detector-only(标注抖动大)"
            else:
                role = "full"
            w.writerow([name, base, len(ps), round(grp_jit[name], 5), role])
    print("\n初始贪心分配:", dict(cur), f"(总计 {sum(cur.values())}/{total})")

    # 覆盖校验: 每个 split 必须有全部 6 类与 4 状态
    def coverage():
        bad = []
        for sp in TARGET:
            cls, st = set(), set()
            for name, ps in groups:
                if assign.get(name) != sp:
                    continue
                for p in ps:
                    for e in ev_by_pair[p["pair_id"]]:
                        cls.add(e["class"]); st.add(e["status"])
            miss_c = [CLASS_CN[c] for c in CLASSES if c not in cls]
            miss_s = [s for s in ("不变", "移动", "新增", "移除") if s not in st]
            if miss_c or miss_s:
                bad.append((sp, miss_c, miss_s))
        return bad

    # 局部搜索: 交换组直到覆盖完整
    def score():
        c = Counter()
        for name, ps in groups:
            c[assign[name]] += len(ps)
        dev = sum(abs(c[k] - quota[k]) for k in TARGET)
        pen = sum((6 - len({e["class"] for p in ps for e in ev_by_pair[p["pair_id"]]})) +
                  (4 - len({e["status"] for p in ps for e in ev_by_pair[p["pair_id"]]}))
                  for name, ps in groups)
        # 硬约束: 相机移动 / 高抖动组一旦落进 val 或 test, 直接重罚(远大于其他项)
        viol = sum(len(ps) for name, ps in groups
                   if name in train_only and assign[name] != "train")
        return dev + pen * 1000 + viol * 10000

    cur_score = score()
    for _ in range(400):
        improved = False
        for a, b in [(x, y) for x in assign for y in assign if x != y]:
            if (a in train_only and assign[a] != "train") or (b in train_only and assign[b] != "train"):
                continue
            old_a, old_b = assign[a], assign[b]
            assign[a], assign[b] = old_b, old_a
            s = score()
            if s < cur_score:
                cur_score = s; improved = True
            else:
                assign[a], assign[b] = old_a, old_b
        if not improved:
            break

    bad = coverage()
    counts = Counter()
    for name, ps in groups:
        counts[assign[name]] += len(ps)
    print(f"最终分配: {dict(counts)}  比例 " +
          " ".join(f"{k}={counts[k]/total*100:.0f}%" for k in ("train", "val", "test")))
    if bad:
        print("覆盖不足的 split:")
        for sp, mc, ms in bad:
            print(f"  {sp}: 缺类 {mc} 缺状态 {ms}")
    else:
        print("覆盖校验: 三个 split 均有全部 6 类与 4 状态 ✓")

    # 图像不重叠校验
    img_split = {}
    conflict = 0
    for name, ps in groups:
        for p in ps:
            for f in (p["before"], p["after"]):
                if f in img_split and img_split[f] != assign[name]:
                    conflict += 1
                img_split[f] = assign[name]
    print(f"图像跨 split 冲突: {conflict} {'✓' if conflict == 0 else '✗'}")

    if not args.apply:
        print("\n(检查模式, 未写入)")
        return

    if excluded:
        with open(args.drop_mixed, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["pair_id", "group", "before", "after",
                        "before_size", "after_size", "reason"])
            for p, sb, sa in excluded:
                w.writerow([p["pair_id"], p["group"], p["before"], p["after"],
                            f"{sb[0]}x{sb[1]}", f"{sa[0]}x{sa[1]}",
                            "before/after 分辨率不同, 机位同时改变, 不满足固定相机要求"])
        print(f"\n排除清单 -> {args.drop_mixed}")

    with open("splits/split.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["pair_id", "group", "capture_group", "split", "before", "after"])
        for name, ps in groups:
            for p in ps:
                w.writerow([p["pair_id"], p["group"], name, assign[name],
                            f'images/{p["group"]}/{p["before"]}',
                            f'images/{p["group"]}/{p["after"]}'])
    for sp in TARGET:
        with open(f"splits/{sp}.txt", "w", encoding="utf-8") as f:
            for name, ps in groups:
                if assign[name] != sp:
                    continue
                for p in ps:
                    # 必须写绝对路径: ultralytics 按 CWD 解析清单, 相对路径会导致 0 张图被读到
                    f.write(os.path.abspath(os.path.join("data", "images", p["group"], p["before"])) + "\n")
                    f.write(os.path.abspath(os.path.join("data", "images", p["group"], p["after"])) + "\n")
    print("\n已写入 splits/{train,val,test}.txt 与 splits/split.csv")


if __name__ == "__main__":
    main()
