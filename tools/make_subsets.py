#!/usr/bin/env python3
"""生成 B1 学习曲线的训练子集(按 capture group 整组切)。

用途
----
B1 要回答的是"250 张标注到底够不够"。做法是按**标注量**切训练集,
在完全相同的验证集上训练, 画出 mAP/recall 随标注量的曲线。

为什么必须按 capture group 整组切
--------------------------------
本数据集是"同一张桌子的前后两张照片"构成的 pair。如果按图片随机切,
同一个 pair 的 before/after 可能被拆到训练集和验证集两边 ->
验证集里出现了训练时见过的物体和场景, 指标虚高, 曲线不可信。
所以子集必须以 capture group 为最小单位整组取, 保证 pair 完整。

注意
----
子集只从 **train** 切(G6-G10 这类相机移动组也在 train 里, 它们对检测器
仍有价值)。val/test 完全不参与, 保证学习曲线是横向比较而不是数据泄漏。

输入 / 输出
-----------
输入 : splits/split.csv(取 train 的 pair 与组) + splits/train.txt
输出 : splits/subsets/train_25.txt / train_50.txt / train_100.txt
       (每行一个图像绝对路径, 格式与 ultralytics 的 train.txt 一致)
       splits/subsets/summary.csv(子集构成表)

示例
----
    python3 tools/make_subsets.py
    python3 tools/make_subsets.py --fractions 25 50 100 --dry-run
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPLITS = os.path.join(REPO, "splits")

# 相机移动组(与 tools/make_splits.py 的常量保持一致): 这些组的"不变"事件 GT 不可靠,
# 只用于检测器训练。子集里至少保留一个干净组, 避免学习曲线退化。
CAMERA_MOVED = {"G6", "G7", "G8", "G9", "G10"}


def load_train_pairs() -> list[dict]:
    """读 splits/split.csv 中 split=train 的 pair。"""
    path = os.path.join(SPLITS, "split.csv")
    rows = []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["split"] == "train":
                # split.csv 的 before/after 已经是 data/ 下的相对路径(images/<组>/<图>.jpg)
                r["_abs_before"] = os.path.join(REPO, "data", r["before"])
                r["_abs_after"] = os.path.join(REPO, "data", r["after"])
                rows.append(r)
    return rows


def make_subsets(pairs: list[dict], fractions: list[int]) -> list[dict]:
    """按 capture group 整组取, 造出各百分比的子集。

    规则(确定、可复现):
      1. 最小单位是 **capture group**(如 HK_c2 含 7 对), 不是 group。
         同一 capture group 的 pair 必须整体进出, 否则 before/after 可能被拆散。
      2. 穷举所有 capture group 组合(train 只有 10 个组, 2^10 组合, 代价可忽略),
         取"pair 数最接近目标"的一组。
      3. 子集里至少要有一个**干净组**(非相机移动组), 否则学习曲线会退化成
         "在晃动画面上训练"的学习曲线, 结论不可用。
      4. 并列时取组数少的、组名字典序小的, 保证结果唯一。
    """
    by_cg: dict[str, list[dict]] = {}
    for p in pairs:
        by_cg.setdefault(p["capture_group"], []).append(p)
    cgs = sorted(by_cg)
    sizes = {g: len(by_cg[g]) for g in cgs}
    clean_cgs = [g for g in cgs if g.split("_c")[0] not in CAMERA_MOVED]

    total_pairs = len(pairs)
    out = []
    for frac in fractions:
        target = total_pairs * frac / 100.0
        best = None
        for mask in range(1 << len(cgs)):
            chosen = [cgs[i] for i in range(len(cgs)) if mask >> i & 1]
            if frac < 100 and not any(c in clean_cgs for c in chosen):
                continue
            n = sum(sizes[c] for c in chosen)
            key = (abs(n - target), len(chosen), chosen)
            if best is None or key < best[0]:
                best = (key, chosen, n)
        _, chosen, n = best
        sel = [p for c in chosen for p in by_cg[c]]
        images = []
        for p in sel:
            images.append(p["_abs_before"])
            images.append(p["_abs_after"])
        n_clean = sum(sizes[c] for c in chosen if c in clean_cgs)
        out.append({"fraction": frac, "groups": chosen, "pairs": sel, "images": images,
                    "n_clean_pairs": n_clean, "n_camera_moved_pairs": n - n_clean,
                    "target_pairs": target})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="生成 B1 学习曲线的训练子集")
    ap.add_argument("--fractions", nargs="+", type=int, default=[25, 50, 100])
    ap.add_argument("--out-dir", default=os.path.join(SPLITS, "subsets"))
    ap.add_argument("--dry-run", action="store_true", help="只打印构成, 不写文件")
    args = ap.parse_args()

    pairs = load_train_pairs()
    if not pairs:
        raise SystemExit("splits/split.csv 里没有 train 的 pair")
    subsets = make_subsets(pairs, args.fractions)

    total_pairs = len(pairs)
    for s in subsets:
        groups = ",".join(s["groups"])
        print(f"train_{s['fraction']}%: {len(s['pairs'])}/{total_pairs} 对 "
              f"(目标 {s['target_pairs']:.1f}), {len(s['images'])} 张, "
              f"干净 {s['n_clean_pairs']} 对 / 相机移动 {s['n_camera_moved_pairs']} 对")
        print(f"    组 = {groups}")
        # pair 完整性自检: 同一 pair 的 before/after 必须在同一子集里
        imgs = set(s["images"])
        bad = [p for p in s["pairs"]
               if p["_abs_before"] not in imgs or p["_abs_after"] not in imgs]
        if bad:
            raise SystemExit(f"子集 train_{s['fraction']}% 存在 pair 被拆散: {bad[:3]}")
        # 与 train.txt 的一致性自检: 子集图片必须是原 train 清单的子集
        train_imgs = {l.strip() for l in open(os.path.join(SPLITS, "train.txt"), encoding="utf-8")
                      if l.strip()}
        outside = imgs - train_imgs
        if outside:
            raise SystemExit(f"子集含 train 清单之外的图片: {sorted(outside)[:3]}")

    if args.dry_run:
        print("\n[dry-run] 未写文件")
        return

    os.makedirs(args.out_dir, exist_ok=True)
    summary = []
    for s in subsets:
        path = os.path.join(args.out_dir, f"train_{s['fraction']}.txt")
        with open(path, "w", encoding="utf-8") as f:
            for ip in sorted(set(s["images"])):
                f.write(ip + "\n")
        print(f"已写出: {os.path.relpath(path, REPO)} ({len(set(s['images']))} 行)")
        summary.append({
            "subset": f"train_{s['fraction']}", "fraction_pct": s["fraction"],
            "n_pairs": len(s["pairs"]), "n_images": len(set(s["images"])),
            "n_train_pairs_total": total_pairs,
            "target_pairs": round(s["target_pairs"], 1),
            "n_clean_pairs": s["n_clean_pairs"],
            "n_camera_moved_pairs": s["n_camera_moved_pairs"],
            "capture_groups": ",".join(s["groups"]),
            "path": os.path.relpath(path, REPO),
        })
    with open(os.path.join(args.out_dir, "summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    print(f"已写出: {os.path.relpath(os.path.join(args.out_dir, 'summary.csv'), REPO)}")


if __name__ == "__main__":
    main()
