#!/usr/bin/env python3
"""主动学习选图: 给未标注池打分, 选出本轮最该标的 N 张图。

用途
----
pool-based 主动学习的一轮"查询(query)"环节: 用当前模型给未标注池打分, 把信息量最大的
一批交给人标, 加入训练集重训。本脚本只负责打分 + 选图, 不负责训练与标注。

三个可解释的分数(混合使用, 避免单一准则失效):
  1) 分类不确定性 cls_unc = 1 - max_conf, 完全没有检测框时取 1.0
     —— 与分类任务的做法一致(ultralytics 官方 Active Learning 词条按平均置信度升序取图)。
  2) 定位不确定性 loc_unc: 同一张图在两个输入尺度上各推理一次, 把同类框配对,
     取框中心位移的中位数(按图像对角线归一化)。
     —— 动机是 Kao et al. 2018 的 localization stability: 检测的置信度来自分类分支,
        高置信度不代表框画得准, 所以要用"框本身稳不稳"补一个信号。
     —— 注意: 本实现是多尺度一致性代理, 与论文的加噪一致性不是同一个量, 属工程近似。
  3) 近似重复去重: dHash(9x8 灰度差分哈希) 汉明距离 <= --dup-hamming 视为近似重复,
     分数高的优先保留, 其余记 dup_of。避免一轮预算被连续帧/同机位近似图占满。

输入
----
--pool <目录 | 清单文件>   未标注图(目录递归收集 jpg/jpeg/png; 清单文件每行一个路径)
--model <权重>              当前模型权重(应传入已微调的权重, COCO 权重仅供冒烟测试)
--budget N                  本轮标注预算(张), 默认 40
--exclude <文件...>         排除清单(如 splits/val.txt splits/test.txt —— 验证/测试集不参与选图)
--out <csv>                 输出表, 默认 analysis/al_pool.csv

输出
----
analysis/al_pool.csv  列: rank,path,score,cls_unc,loc_unc,n_boxes,max_conf,mean_conf,
                             n_lowconf,hash,dup_of,selected
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")


# ----------------------------------------------------------------- 图像工具

def dhash(path: str, size: tuple[int, int] = (9, 8)) -> int:
    """9x8 灰度差分哈希 -> 64 bit 整数。用于近似重复判定。"""
    with Image.open(path) as im:
        g = im.convert("L").resize(size, Image.Resampling.LANCZOS)
    a = np.asarray(g, np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()      # 8 行 x 8 列 = 64 bit
    v = 0
    for b in bits:
        v = (v << 1) | int(b)
    return v


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def diag_of(path: str) -> float:
    with Image.open(path) as im:
        w, h = im.size
    return float((w * w + h * h) ** 0.5)


# ----------------------------------------------------------------- 打分

def score_pool(model, paths: list[str], scales: list[int], conf: float,
               w_cls: float, w_loc: float) -> list[dict]:
    """对池中每张图推理并计算分数。返回每图一条记录。"""
    records = []
    # 两尺度各推理一次, 按路径对齐
    per_scale = []
    for s in scales:
        res = model.predict(paths, imgsz=s, conf=conf, iou=0.5, verbose=False)
        per_scale.append({r.path: r for r in res})

    for p in paths:
        rec = {"path": p, "n_boxes": 0, "max_conf": 0.0, "mean_conf": 0.0,
               "n_lowconf": 0, "loc_unc": 0.0}
        base = per_scale[0].get(p)
        if base is not None and base.boxes is not None and len(base.boxes):
            confs = base.boxes.conf.cpu().numpy()
            rec["n_boxes"] = int(len(confs))
            rec["max_conf"] = float(confs.max())
            rec["mean_conf"] = float(confs.mean())
            rec["n_lowconf"] = int((confs < 0.25).sum())
        # 分类不确定性: 无框 = 最不确定
        rec["cls_unc"] = 1.0 - rec["max_conf"] if rec["n_boxes"] else 1.0

        # 定位不确定性: 两尺度同类框配对后的中心位移中位数
        offs = []
        a = per_scale[0].get(p)
        b = per_scale[1].get(p) if len(per_scale) > 1 else None
        if a is not None and b is not None and a.boxes is not None and b.boxes is not None:
            d = diag_of(p)
            for ba in a.boxes:
                ca = int(ba.cls)
                # 在另一尺度里找同类框, 取与 ba IoU 最大的那个
                best, best_iou = None, 0.0
                for bb in b.boxes:
                    if int(bb.cls) != ca:
                        continue
                    iou = _iou(ba.xyxy.cpu().numpy(), bb.xyxy.cpu().numpy())
                    if iou > best_iou:
                        best, best_iou = bb, iou
                if best is not None and best_iou >= 0.5:
                    ca_xy = (ba.xyxy.cpu().numpy()[:2] + ba.xyxy.cpu().numpy()[2:]) / 2
                    cb_xy = (best.xyxy.cpu().numpy()[:2] + best.xyxy.cpu().numpy()[2:]) / 2
                    offs.append(float(np.hypot(*(ca_xy - cb_xy))) / d)
        if offs:
            rec["loc_unc"] = float(np.median(offs))
        rec["score"] = w_cls * rec["cls_unc"] + w_loc * rec["loc_unc"]
        records.append(rec)
    return records


def _iou(b1, b2) -> float:
    x1, y1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    x2, y2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
    u = a1 + a2 - inter
    return inter / u if u > 0 else 0.0


# ----------------------------------------------------------------- 选图

def select(records: list[dict], budget: int, dup_hamming: int) -> list[dict]:
    """按分数降序贪心选取, 跳过与已选图近似重复的样本。"""
    records = sorted(records, key=lambda r: -r["score"])
    picked, hashes = [], []
    for r in records:
        h = dhash(r["path"])
        r["hash"] = f"{h:016x}"
        r["dup_of"] = ""
        r["selected"] = 0
        dup = next((p for p, hp in zip(picked, hashes)
                    if hamming(h, hp) <= dup_hamming), None)
        if dup is not None:
            r["dup_of"] = dup["path"]
            continue
        r["selected"] = 1
        picked.append(r)
        hashes.append(h)
        if len(picked) >= budget:
            break
    # 未被选中的高分图也补上 hash 便于复查
    for r in records:
        if "hash" not in r:
            r["hash"] = f"{dhash(r['path']):016x}"
    return picked


# ----------------------------------------------------------------- 入口

def collect_paths(pool: str) -> list[str]:
    if os.path.isdir(pool):
        out = []
        for root, _, files in os.walk(pool):
            for fn in sorted(files):
                if fn.lower().endswith(IMG_EXT):
                    out.append(os.path.join(root, fn))
        return sorted(out)
    out = []
    with open(pool, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                out.append(line)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="主动学习: 给未标注池打分并选出本轮标注预算")
    ap.add_argument("--pool", required=True, help="未标注图目录或清单文件")
    ap.add_argument("--model", default="models/yolov8n.pt", help="当前模型权重")
    ap.add_argument("--budget", type=int, default=40, help="本轮标注预算(张)")
    ap.add_argument("--exclude", nargs="*", default=[], help="排除清单(如 splits/val.txt)")
    ap.add_argument("--scales", default="640,960", help="打分用的两个输入尺度")
    ap.add_argument("--conf", type=float, default=0.10, help="推理置信度下限")
    ap.add_argument("--dup-hamming", type=int, default=5, help="dHash 汉明距离 <= 此值视为近似重复")
    ap.add_argument("--w-cls", type=float, default=0.6, help="分类不确定性权重")
    ap.add_argument("--w-loc", type=float, default=0.4, help="定位不确定性权重")
    ap.add_argument("--out", default="analysis/al_pool.csv", help="输出 CSV")
    args = ap.parse_args()

    paths = collect_paths(args.pool)
    # 排除验证/测试集
    excluded = set()
    for f in args.exclude:
        if os.path.exists(f):
            with open(f, encoding="utf-8") as fh:
                excluded |= {l.strip() for l in fh if l.strip()}
    paths = [p for p in paths if p not in excluded and os.path.basename(p) not in excluded]
    if not paths:
        print("池为空(全部被排除?)", file=sys.stderr)
        return
    print(f"未标注池 {len(paths)} 张, 预算 {args.budget} 张")

    from ultralytics import YOLO
    model = YOLO(args.model)
    scales = [int(s) for s in args.scales.split(",")]
    records = score_pool(model, paths, scales, args.conf, args.w_cls, args.w_loc)
    picked = select(records, args.budget, args.dup_hamming)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    cols = ["rank", "path", "score", "cls_unc", "loc_unc", "n_boxes", "max_conf",
            "mean_conf", "n_lowconf", "hash", "dup_of", "selected"]
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for i, r in enumerate(picked):
            w.writerow([i + 1, r["path"], round(r["score"], 4), round(r["cls_unc"], 4),
                        round(r["loc_unc"], 4), r["n_boxes"], round(r["max_conf"], 4),
                        round(r["mean_conf"], 4), r["n_lowconf"], r["hash"],
                        r["dup_of"], r["selected"]])
    print(f"已写出 {args.out}; 本轮选中 {sum(r['selected'] for r in picked)} 张")
    for r in picked[:10]:
        print(f"  {r['score']:.3f} {r['path']}  boxes={r['n_boxes']} maxconf={r['max_conf']:.2f}")


if __name__ == "__main__":
    main()
