#!/usr/bin/env python3
"""合并 Roboflow 导出的标注, 并做 before/after 对齐核验。

输入: 一个 Roboflow YOLOv8 导出 zip(或已解开的目录)
      形如 train/images/*.jpg + train/labels/*.txt + data.yaml

处理:
  1. 读 data.yaml 拿到"类别名 -> id", 按**名字**映射到本项目的规范类
     (标注工具改名不会打乱 id)
  2. 文件名去掉 Roboflow 的 hash 后缀, 还原成规范名 {组}_P{nn}_{before|after}_xxx.jpg
  3. 校验图像与 data/images/ 下的原图**字节一致**(确认标注画在同一份像素上)
  4. 重写 YOLO 标签到本项目的规范 class id
  5. 逐对做对齐核验:
       - before/after 两张都在
       - 类别集合能配成对
       - 算出的 d 与阈值判定是否符合预期
  6. 汇总成 pairs.csv / events.csv

用法:
  python3 tools/merge_roboflow.py CV_Project.yolov8.zip
  python3 tools/merge_roboflow.py --dir /tmp/rf
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import math
import os
import re
import shutil
import sys
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset_format import (CLASSES, CLASS_CN, CLASS_ID, TAU, canonical_class,
                            write_events_csv, write_events_json, write_pairs_csv)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG_W, IMG_H = 4032, 3024
DIAG = math.sqrt(IMG_W ** 2 + IMG_H ** 2)
RF_HASH = re.compile(r"_jpg\.rf\.[A-Za-z0-9]+(\.(?:jpg|txt))$", re.I)
PAIR_NAME = re.compile(r"^(G\d+)_P(\d+)_(before|after)_(.+)\.jpg$", re.I)


def read_yolo(path: str) -> dict:
    """读一个 YOLO 标签文件 -> {类别名: 中心点(像素)}。"""
    out = {}
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            cid, cx, cy, w, h = line.split()[:5]
            cid = int(cid)
            if cid >= len(CLASSES):
                continue
            out[CLASSES[cid]] = (float(cx) * IMG_W, float(cy) * IMG_H)
    return out


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def parse_yaml_names(path):
    """从 Roboflow 的 data.yaml 解析 names 列表(按 id 顺序)。"""
    names, in_names = [], False
    with open(path, encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s.startswith("names:"):
                in_names = True
                rest = s[len("names:"):].strip()
                if rest.startswith("["):
                    import ast
                    names = ast.literal_eval(rest)
                    in_names = False
                continue
            if in_names:
                if s.startswith("- "):
                    names.append(s[2:].strip().strip("'\""))
                else:
                    in_names = False
    return names


def find_images(root):
    """找到导出包里所有 images 目录下的图, 返回 {规范名: 实际路径}。"""
    out = {}
    for dirpath, _, files in os.walk(root):
        if os.path.basename(dirpath) != "images":
            continue
        for f in files:
            if not f.lower().endswith(".jpg"):
                continue
            canon = RF_HASH.sub(r"\1", f)
            out[canon] = os.path.join(dirpath, f)
    return out


def find_labels(root):
    out = {}
    for dirpath, _, files in os.walk(root):
        if os.path.basename(dirpath) != "labels":
            continue
        for f in files:
            if not f.lower().endswith(".txt"):
                continue
            canon = RF_HASH.sub(r"\1", f)
            out[canon] = os.path.join(dirpath, f)
    return out


def remap_label(src: str, dst: str, rf_names: list[str]) -> tuple[int, list[str]]:
    """按类别名重映射 id, 写入规范 YOLO 标签。返回 (写入行数, 未知类别)。"""
    unknown = []
    rows = []
    with open(src, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            rid = int(parts[0])
            if rid >= len(rf_names):
                unknown.append(f"id={rid}")
                continue
            cls = canonical_class(rf_names[rid])
            if cls is None:
                unknown.append(rf_names[rid])
                continue
            rows.append(f"{CLASS_ID[cls]} " + " ".join(parts[1:]))
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst, "w", encoding="utf-8") as f:
        f.write("\n".join(rows) + ("\n" if rows else ""))
    return len(rows), unknown


def dedup_by_timestamp(images: dict[str, str]) -> tuple[dict[str, str], dict]:
    """按相机时间戳去重。

    Roboflow 导出会把同一张画面重复导出(带 _01 后缀), 有时同一张还会以不同分辨率各存一份。
    规则: 同一时间戳只保留一份, 优先保留分辨率高(细节多)的; 同分辨率时保留不带 _01 的。
    返回 ({规范名: 源路径}, 去重报告)。
    """
    import re as _re
    from PIL import Image as _Image
    by: dict[str, list[str]] = {}
    for f in images:
        m = _re.search(r"IMG(\d{14})", f)
        if not m:
            by[f] = [f]
            continue
        by.setdefault(m.group(1), []).append(f)

    chosen: dict[str, str] = {}
    report = {"total_files": len(images), "unique_shots": 0, "dropped_dup": 0,
              "mixed_resolution": 0, "no_timestamp": 0}
    for ts, group in by.items():
        report["unique_shots"] += 1
        report["dropped_dup"] += len(group) - 1
        if len(group) > 1:
            sizes = {_Image.open(images[f]).size for f in group}
            if len(sizes) > 1:
                report["mixed_resolution"] += 1
        # 优先: 体积大(分辨率高) -> 不带 _01 -> 名字短
        best = sorted(group, key=lambda f: (
            -os.path.getsize(images[f]),
            "_01_" in f,
            len(f)))[0]
        m = _re.search(r"IMG(\d{14})", best)
        canon = (f"{m.group(1)}.jpg" if m else best)
        chosen[canon] = images[best]
    report["no_timestamp"] = sum(1 for f in images if not _re.search(r"IMG(\d{14})", f))
    return chosen, report


def merge_unpaired(args, root, images, labels, rf_names) -> None:
    """无 before/after 编码的数据: 去重后逐张入库, 暂不配对。"""
    prefix = args.prefix or "HK"
    # 标签也要按同样的时间戳去重
    lab_by_ts: dict[str, str] = {}
    for canon, path in labels.items():
        m = re.search(r"IMG(\d{14})", canon)
        lab_by_ts[m.group(1) if m else canon] = path
    # labels 的 canon 是去 hash 后的名字, 标签内容与图像一一对应, 直接按时间戳索引即可

    dedup, report = dedup_by_timestamp(images)
    print(f"\n去重: {report['total_files']} 个文件 -> {report['unique_shots']} 张唯一画面 "
          f"(丢弃重复副本 {report['dropped_dup']} 个, 其中同时间戳不同分辨率 {report['mixed_resolution']} 组)")

    n = 0
    for canon, src in sorted(dedup.items(), key=lambda kv: kv[0]):
        ts = re.search(r"IMG(\d{14})", canon)
        ts = ts.group(1) if ts else canon.replace(".jpg", "")
        new_base = f"{prefix}_{n:03d}_IMG{ts}" if ts.startswith("IMG") else f"{prefix}_{n:03d}_{ts}"
        new_base = new_base.replace(".jpg", "")
        dst_img = os.path.join(args.data, "images", prefix, new_base + ".jpg")
        src_lab = lab_by_ts.get(ts)
        n_lab = 0
        if src_lab:
            dst_lab = os.path.join(args.data, "labels", prefix, new_base + ".txt")
            if args.apply:
                n_lab, _ = remap_label(src_lab, dst_lab, rf_names)
            else:
                n_lab = sum(1 for l in open(src_lab, encoding="utf-8") if l.strip())
        else:
            print(f"  ! {canon}: 没有对应标签")
        if args.apply:
            os.makedirs(os.path.dirname(dst_img), exist_ok=True)
            shutil.copy2(src, dst_img)
        n += 1
    print(f"{prefix}: {n} 张唯一画面" + ("" if args.apply else "  (检查模式, 未写入)"))
    if args.apply:
        print(f"  写入 {args.data}/images/{prefix}/ 与 {args.data}/labels/{prefix}/")
        print("  注意: 该组尚未建立 before/after 配对, 暂不写入 splits/")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("zipfile", nargs="?", help="Roboflow 导出的 zip")
    ap.add_argument("--dir", help="已解开的导出目录")
    ap.add_argument("--data", default="data", help="项目数据目录")
    ap.add_argument("--apply", action="store_true", help="真正写入(默认只检查)")
    ap.add_argument("--prefix", help="无配对编码时的组前缀, 如 HK")
    ap.add_argument("--unpaired", action="store_true",
                    help="文件名不含 pair 编码时按独立样本处理(去重后逐张入库)")
    args = ap.parse_args()
    os.chdir(ROOT)

    work = "/tmp/rf_merge"
    if args.zipfile:
        if os.path.exists(work):
            shutil.rmtree(work)
        os.makedirs(work)
        with zipfile.ZipFile(args.zipfile) as z:
            z.extractall(work)
        root = work
    elif args.dir:
        root = args.dir
    else:
        raise SystemExit("给出 zipfile 或 --dir")

    yml = os.path.join(root, "data.yaml")
    if not os.path.exists(yml):
        raise SystemExit(f"找不到 {yml}")
    rf_names = parse_yaml_names(yml)
    print(f"Roboflow 类别: {rf_names}")
    unknown_names = [n for n in rf_names if canonical_class(n) is None]
    if unknown_names:
        print(f"  ! 不认识的类别(将被跳过): {unknown_names}")

    images = find_images(root)
    labels = find_labels(root)
    print(f"图像 {len(images)} 张, 标签 {len(labels)} 个")

    if args.unpaired:
        return merge_unpaired(args, root, images, labels, rf_names)

    # ---- 逐个处理 ----
    n_identical = n_diff = n_new = 0
    total_rows = 0
    all_unknown = []
    for canon, src_img in sorted(images.items()):
        m = PAIR_NAME.match(canon)
        if not m:
            print(f"  ! 文件名无法解析 pair: {canon}")
            continue
        group = m.group(1)
        dst_img = os.path.join(args.data, "images", group, canon)
        src_bytes_same = False
        if os.path.exists(dst_img):
            src_bytes_same = (md5(src_img) == md5(dst_img))
            if src_bytes_same:
                n_identical += 1
            else:
                n_diff += 1
        else:
            n_new += 1
            if args.apply:
                os.makedirs(os.path.dirname(dst_img), exist_ok=True)
                shutil.copy2(src_img, dst_img)

        lab_canon = canon[:-4] + ".txt"
        src_lab = labels.get(lab_canon)
        if src_lab and args.apply:
            dst_lab = os.path.join(args.data, "labels", group, lab_canon)
            rows, unk = remap_label(src_lab, dst_lab, rf_names)
            total_rows += rows
            all_unknown += unk
        elif src_lab:
            with open(src_lab, encoding="utf-8") as f:
                total_rows += len([l for l in f if l.strip()])

    print(f"\n图像比对: 与原图字节一致 {n_identical} / 不同 {n_diff} / 新增 {n_new}")
    print(f"标签行合计 {total_rows}")
    if all_unknown:
        print(f"  ! 未知类别: {sorted(set(all_unknown))}")
    if not args.apply:
        print("\n(检查模式, 未写入。加 --apply 执行)")
        return

    # ---- 对齐核验 ----
    print("\n=== before/after 对齐核验 ===")
    groups = {}
    for canon in images:
        m = PAIR_NAME.match(canon)
        if m:
            groups.setdefault(m.group(1), {}).setdefault(m.group(2), {})[m.group(3)] = canon

    problems = []
    for g in sorted(groups):
        for pidx in sorted(groups[g]):
            slot = groups[g][pidx]
            pid = f"{g}_P{int(pidx):02d}"
            if "before" not in slot or "after" not in slot:
                problems.append(f"{pid}: 缺 before 或 after")
                continue
            lb = read_yolo(os.path.join(args.data, "labels", g, slot["before"][:-4] + ".txt"))
            la = read_yolo(os.path.join(args.data, "labels", g, slot["after"][:-4] + ".txt"))
            if not lb or not la:
                problems.append(f"{pid}: 标签缺失或为空")
                continue
            parts = []
            for cls in sorted(set(lb) | set(la)):
                if cls in lb and cls in la:
                    px = math.hypot(la[cls][0] - lb[cls][0], la[cls][1] - lb[cls][1])
                    d = px / DIAG
                    st = "移动" if d > TAU else "不变"
                    parts.append(f"{CLASS_CN[cls]}:{st}({px:.0f}px,d={d:.4f})")
                elif cls in lb:
                    parts.append(f"{CLASS_CN[cls]}:移除")
                else:
                    parts.append(f"{CLASS_CN[cls]}:新增")
            print(f"  {pid}  " + "  ".join(parts))
    if problems:
        print("  ! 问题:")
        for p in problems:
            print("   ", p)
    else:
        print("  全部配对完整, 无缺图/缺标签")


if __name__ == "__main__":
    main()
