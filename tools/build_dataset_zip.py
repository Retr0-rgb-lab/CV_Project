#!/usr/bin/env python3
"""Package the dataset into a structured, submittable zip.

Output structure:
  DeskCheck_dataset_v1/
    README.md              dataset notes (classes / state definitions / naming / split / statistics / privacy)
    images/G1..G5/         original images, standard naming
    annotations/            event-level annotations + rename mapping
    splits/split.csv        pair_id -> split
    docs/                   state rules, review report, threshold calibration figure

Usage: python3 tools/build_dataset_zip.py [--data data] [--out dist]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import zipfile
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_changes import build_pairs

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PREFIX = "DeskCheck_dataset_v1"

README = """# DeskCheck 数据集 v1

**任务**：比较同一张桌子的前后两张照片，报告 6 类目标物体的变化（新增 / 移除 / 移动 / 不变）。
**采集日期**：2026-11-23 ｜ **规模**：100 张图像 = 50 对 = 5 个 capture group
**本版本仅含 1 位成员的数据**（三位成员共 300 张 / 150 对 / 15 组，其余两组待补）。

---

## 1. 图像

| 项目 | 值 |
| --- | --- |
| 分辨率 | 4032 × 3024（全部一致） |
| 格式 | JPEG |
| 对角线 | 5040 px |
| 相机 | 每个 capture group 内固定不动，同机位、同分辨率、同取景 |
| EXIF / GPS | 已确认全部为空（无定位、无设备信息） |

每个 capture group 是一个独立的拍摄设置（不同桌面、不同机位、不同光照），组内 10 对图像共享同一机位。

## 2. 类别（6 类）

`电脑`（笔记本电脑）、`键盘`、`鼠标`、`水杯`（马克杯）、`笔`（签字笔）、`计算器`

基本范围：每个场景每类最多一个实例；同一 pair 内 before/after 指向**同一物理实例**。
某类在两张图中都不出现时不产生任何记录。

## 3. 状态定义（4 种）与移动规则

四种状态：**新增 / 移除 / 移动 / 不变**。
判定为 change 的状态：新增、移除、移动；判定为 no-change 的状态：不变。

移动度：

```
d = sqrt((x_b - x_a)^2 + (y_b - y_a)^2) / sqrt(W^2 + H^2)
```

- `(x_b, y_b)` = before 图中匹配框中心，`(x_a, y_a)` = after 图中匹配框中心
- `W, H` = 图像宽高（4032 × 3024），对角线 5040
- 框中心必须**映射回原图像素坐标**后再计算
- **阈值 τ = 0.03**（对应 151 px 位移）

判定：

| 情况 | 状态 |
| --- | --- |
| before 有、after 有，且 d > 0.03 | 移动 |
| before 有、after 有，且 d ≤ 0.03 | 不变 |
| 只有 before 有 | 移除 |
| 只有 after 有 | 新增 |

边界约定：

- **原地旋转不算移动**（框中心未位移即判"不变"）。
- 同一类别在两图中存在但明显不是同一物体 → 记为「移除 + 新增」。
- 状态由脚本从人工标注框按上述规则生成，**不手工修改标签**。标注只需画框、标类别、指明对应关系。

阈值标定见 `docs/threshold_calibration.png`：在 train+val 上实测的 d 分布呈两簇结构，
静态簇上界 0.0040、最小有意位移 0.0198、谷底中点 0.0119，取 τ = 0.03 相对静态簇有 7.5 倍裕量。
已知代价：4 处"有意的微小位移"（100～150 px）低于阈值，按规则判为"不变"，
物理意图记录在标注表的 `change` / `deliberate` 列中。

## 4. 文件命名

```
{组}_P{两位序号}_{before|after}_{相机原始文件名}
例：G1_P05_before_IMG_1952.jpg / G1_P05_after_IMG_1953.jpg
```

文件名只编码**配对关系与拍摄先后**，不编码类别与变化状态（推理时只能用图像内容，
文件名不得泄漏答案）。原始相机文件名保留在末尾，`annotations/rename_map.csv` 给出完整映射。

## 5. 标注格式

`annotations/pairs_manifest.csv`，每行一个**物体级事件**：

| 列 | 说明 |
| --- | --- |
| pair_id | G1_P05 |
| group | G1 |
| split | train / val / test |
| before / after | 两张图像的文件名 |
| class | 类别 |
| change | 采集时发生的物理变化（移动 / 新增 / 移除） |
| status | **按规则生成的标签**（移动 / 新增 / 移除 / 不变） |
| displacement_px | 框中心位移（像素） |
| d | 归一化移动度 |
| above_tau | d 是否超过阈值 |
| confidence | 该条位移估计的置信度 |
| source | 位移来源（人工确认+NCC实测 / NCC实测 / 轮廓质心 / 人工确认） |
| deliberate | 是否为有意为之的移动（False = 物体没动的附带微动） |

无变化的 pair 在 CSV 中占一行、事件列为空。

## 6. Split

| split | capture group | 对数 | 图像 |
| --- | --- | --- | --- |
| train | G1, G2, G3 | 30 | 60 |
| val | G4 | 10 | 20 |
| test | G5 | 10 | 20 |

> **⚠️ 本切分为初步方案**：三位成员共 15 组数据到齐后需重做切分，届时确保 test 至少包含
> 一张 train 里没出现过的桌面（G4 与 G5 出自同一张桌子，仅机位与摆法不同）。

## 7. 统计

事件级统计（`change` 为物理变化，`status` 为规则标签）：

| split | 不变 | 移动 | 新增 | 移除 |
| --- | --- | --- | --- | --- |
| train | {t_unchanged} | {t_moved} | {t_added} | {t_removed} |
| val | {v_unchanged} | {v_moved} | {v_added} | {v_removed} |
| test | {x_unchanged} | {x_moved} | {x_added} | {x_removed} |
| 合计 | {a_unchanged} | {a_moved} | {a_added} | {a_removed} |

图像与 pair：{n_images} 张 / {n_pairs} 对 / {n_groups} 个 capture group。

其中 {n_incidental} 条为"物体未移动"的附带微动（搬运过程中碰到），已在 `deliberate` 列标出。

## 8. 隐私

- 全部 100 张图像已确认**不含 EXIF、无 GPS 定位信息**。
- 画面内无人物；笔记本贴纸均为通用梗图/品牌贴纸，不含姓名等可识别个人信息。
- 桌面道具为日常办公物品（杯、笔、计算器、耳机盒、手机壳等），无可识别到具体个人的信息。

## 9. 目录结构

```
DeskCheck_dataset_v1/
├── README.md              本文件
├── images/
│   ├── G1/ ... G5/        100 张图像, 标准命名
├── annotations/
│   ├── pairs_manifest.csv 物体级标注(事件表)
│   ├── pairs_manifest.json 同上, 结构化
│   └── rename_map.csv     原始文件名 <-> 新文件名 映射
├── splits/
│   └── split.csv          pair_id -> split
└── docs/
    ├── final-project-scope-2026-11-19.md  状态与规则的完整定义
    ├── dataset-review-2026-11-23.md       数据审核报告
    └── threshold_calibration.png          阈值标定图
```
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="dist")
    ap.add_argument("--with-figs", action="store_true", help="also pack the annotated renders (with boxes) into the package")
    args = ap.parse_args()
    os.chdir(ROOT)

    pairs = build_pairs(args.data)
    SPLIT_MAP.update(load_split_map())
    with open("annotations/events.csv", encoding="utf-8") as f:
        manifest = list(csv.DictReader(f))

    # ---- Statistics ----
    ev = [r for r in manifest if r["class"]]
    stat = {}
    for sp in ("train", "val", "test"):
        c = Counter(r["status"] for r in ev if r["split"] == sp)
        stat[sp] = c
    total = Counter(r["status"] for r in ev)
    n_incidental = sum(1 for r in ev if r.get("deliberate") == "否" and r["change"] == "移动")

    readme = README
    en = {"不变": "unchanged", "移动": "moved", "新增": "added", "移除": "removed"}
    fills = {}
    for sp, tag in (("train", "t"), ("val", "v"), ("test", "x")):
        for st in ("不变", "移动", "新增", "移除"):
            fills["{" + tag + "_" + en[st] + "}"] = str(stat[sp].get(st, 0))
    for st in ("不变", "移动", "新增", "移除"):
        fills["{a_" + en[st] + "}"] = str(total.get(st, 0))
    fills["{n_images}"] = str(len(pairs) * 2)
    fills["{n_pairs}"] = str(len(pairs))
    fills["{n_groups}"] = str(len({p["group"] for p in pairs}))
    fills["{n_incidental}"] = str(n_incidental)
    for k, v in fills.items():
        readme = readme.replace(k, v)

    # ---- Packaging ----
    out_dir = os.path.join(args.out, PREFIX)
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
    os.makedirs(os.path.join(out_dir, "images"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "annotations"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "splits"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "docs"), exist_ok=True)

    with open(os.path.join(out_dir, "README.md"), "w", encoding="utf-8") as f:
        f.write(readme)

    img_root = os.path.join(args.data, "images")
    for p in pairs:
        dst_dir = os.path.join(out_dir, "images", p["group"])
        os.makedirs(dst_dir, exist_ok=True)
        for fn in (p["before"], p["after"]):
            shutil.copy2(os.path.join(img_root, p["group"], fn), os.path.join(dst_dir, fn))

    for fn in ("pairs.csv", "events.csv", "events.json"):
        src = os.path.join("annotations", fn)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(out_dir, "annotations", fn))

    with open(os.path.join(out_dir, "splits", "split.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["pair_id", "group", "split", "before", "after"])
        for p in pairs:
            w.writerow([p["pair_id"], p["group"], SPLIT_MAP.get(p["pair_id"], "train"),
                        f'images/{p["group"]}/{p["before"]}',
                        f'images/{p["group"]}/{p["after"]}'])

    # Label directory
    lab_src = os.path.join(args.data, "labels")
    if os.path.isdir(lab_src):
        for g in sorted(os.listdir(lab_src)):
            src = os.path.join(lab_src, g)
            if not os.path.isdir(src):
                continue
            dst = os.path.join(out_dir, "labels", g)
            os.makedirs(dst, exist_ok=True)
            for fn in sorted(os.listdir(src)):
                if fn.endswith(".txt"):
                    shutil.copy2(os.path.join(src, fn), os.path.join(dst, fn))

    # Collection log
    for fn in ("collection_log.csv",):
        src = os.path.join("annotations", fn)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(out_dir, "annotations", fn))

    # data.yaml
    if os.path.exists("data.yaml"):
        shutil.copy2("data.yaml", os.path.join(out_dir, "data.yaml"))

    plans_dir = "docs/plans" if os.path.isdir("docs/plans") else "plans"
    for fn in ("final-project-scope-2026-11-19.md", "dataset-review-2026-11-23.md",
               "data-format-spec.md", "data-capture-plan-2026-11-23.md"):
        src = os.path.join(plans_dir, fn)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(out_dir, "docs", fn))
    shutil.copy2(os.path.join("analysis", "threshold_calibration.png"),
                 os.path.join(out_dir, "docs", "threshold_calibration.png"))
    # The renders (boxed images / before-after comparisons) are large and can always be
    # regenerated by tools/render_annotations.py, so they stay out of the dataset package
    # by default; use --with-figs to include them.
    if args.with_figs:
        if os.path.isdir("annotated"):
            shutil.copytree("annotated", os.path.join(out_dir, "annotated"), dirs_exist_ok=True)
        if os.path.isdir("figures"):
            shutil.copytree("figures", os.path.join(out_dir, "figures"), dirs_exist_ok=True)

    zip_path = os.path.join(args.out, f"{PREFIX}.zip")
    if os.path.exists(zip_path):
        os.remove(zip_path)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for root, _, files in os.walk(out_dir):
            for fn in files:
                full = os.path.join(root, fn)
                z.write(full, os.path.relpath(full, os.path.dirname(out_dir)))
    shutil.rmtree(out_dir)

    size = os.path.getsize(zip_path) / 1024 ** 2
    print(f"Built {zip_path}  ({size:.1f} MB)")
    print(f"  {len(pairs)} pairs / {len(pairs)*2} images / {len({p['group'] for p in pairs})} groups")
    print(f"  events: {len(ev)} | " + " | ".join(f"{k} {total.get(k,0)}" for k in ("不变","移动","新增","移除")))


SPLIT_MAP = {}


def load_split_map(path="splits/split.csv"):
    out = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                out[r["pair_id"]] = r["split"]
    return out

if __name__ == "__main__":
    main()
