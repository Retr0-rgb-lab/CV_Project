#!/usr/bin/env python3
"""DeskCheck 训练实验臂注册表 —— 训练超参的唯一真源。

用途
----
把"跑哪几组实验、每组超参是什么"写成**代码**而不是散落在文档里。
三位组员导入同一份本文件 -> 共享基线必然逐字一致, 横向对比才有意义。

设计原则
--------
1. **一次只改一个变量**: 消融臂相对基线只覆盖一个字段, 其余字段继承。
2. **两阶段协议**: 阶段1 冻结骨干只训 head+neck, 阶段2 全解冻且 lr 减半。
3. **派生量写明出处**: imgsz=1280 不是拍脑袋, 由 τ=0.03 的像素预算推出(见下方)。
4. **只读**: 本模块不执行任何训练, 只提供 dict; 执行由 tools/run_experiment.py 负责。

输入 / 输出
-----------
输入 : 无(纯常量表)
输出 : ARMS(dict) —— 每个臂含 desc / stage1 / stage2 三部分
       build_stage_args(arm, stage) -> ultralytics 的 train() 参数字典

用法
----
    python3 tools/train_arms.py --list          # 列出所有臂
    python3 tools/train_arms.py --arm baseline  # 打印该臂解析后的参数

依据文档: docs/progress/task2/2026-12-01-训练方案定稿.md
"""
from __future__ import annotations

import argparse
import json

from dataset_format import TAU

# ----------------------------------------------------------------- 派生量

# 数据集图像全为 4:3 -> 对角线/长边 = 1.25
ASPECT_DIAG_RATIO = 1.25
# τ 折算到模型输入像素: τ_px = τ * 1.25 * imgsz
TAU_PX_PER_IMGSZ = TAU * ASPECT_DIAG_RATIO          # 0.0375 -> @1280 = 48px
IMGSZ = 1280                                          # τ 预算 48px vs 笔短边 94px
TAU_PX = TAU_PX_PER_IMGSZ * IMGSZ                    # 48.0

# ----------------------------------------------------------------- 基线参数
# 所有臂继承这一份; 消融只覆盖单个字段。
BASE = {
    "imgsz": IMGSZ,
    "batch": 8,               # 8GB 显存的稳妥档; 1280/batch16 已实测 OOM
    "optimizer": "AdamW",     # 显式指定: optimizer=auto 会丢弃手动 lr0
    "lrf": 0.01,              # 最终 lr = lr0 * lrf
    "momentum": 0.9,
    "weight_decay": 0.0005,
    "nbs": 16,                # 关键: accumulate=2 -> 每 epoch 约 9.5 步
    "patience": 20,           # val 仅 50 图, 指标噪声大
    "cache": "ram",           # 省掉每 epoch 的 JPEG 解码; 148 图仅约 0.5GB
    # workers=0 是**硬性安全约束**, 见 docs/progress/task2/2026-12-01-训练崩溃诊断与Colab方案.md:
    #   WSL2 内存上限只有 ~8GB(hv_balloon: 8078MB), 与 WSLg 的 Xwayland 共享同一块内存;
    #   worker>0 时 cache='ram' 的数组被 fork 后写时复制, 每个 worker 复制一份 ~0.5GB,
    #   实测 workers=6 时 MemAvailable 跌到 0.20GB、swap 归零 -> Xwayland 分配失败 -> 终端整机死机。
    #   workers=0 峰值 5.75GB / MemAvailable 最低 1.90GB, 且 epoch 只慢 1~2 秒(瓶颈在 GPU)。
    #   三人必须统一此值(worker 数会影响增强 RNG 流), 内存充裕的机器想加速用
    #   `python3 tools/run_experiment.py --workers N` 覆盖, 但要在报告里写明。
    "workers": 0,
    "seed": 0,
    "deterministic": True,
    "amp": True,
    "multi_scale": False,
    # 增强: 几何全关(会吃 τ 预算), 只保留光度与轻微 scale
    "mosaic": 0.0,            # 默认 1.0 等效分辨率减半
    "close_mosaic": 0,
    "mixup": 0.0,
    "copy_paste": 0.0,        # 对纯 bbox 标签是空操作
    "fliplr": 0.0,            # 镜像会摧毁空间先验
    "flipud": 0.0,
    "degrees": 0.0,
    "translate": 0.0,         # 平移教模型"位置无关", 定位变粗
    "scale": 0.2,             # 唯一保留的几何增强
    "shear": 0.0,
    "perspective": 0.0,
    "hsv_h": 0.015,           # 光度增强: 对应不同光照的多样性
    "hsv_s": 0.7,
    "hsv_v": 0.4,
}

# 两阶段各自的固定字段(与基线配方一致)
STAGE1 = {
    "epochs": 30,
    "freeze": 10,             # YOLOv8n 共 23 个顶层模块, backbone = model.0-9
    "lr0": 1e-3,
    "warmup_epochs": 3,
    "warmup_bias_lr": 0.1,
    "warmup_momentum": 0.8,
}
STAGE2 = {
    "epochs": 100,
    "freeze": None,           # 全解冻
    "lr0": 5e-4,              # 动骨干必须降 lr
}

BASE_MODEL = "models/yolov8n.pt"     # 普通 YOLOv8, COCO 预训练

# ----------------------------------------------------------------- 实验臂
# stage1/stage2 的键是"相对基线的覆盖"; 值写 {} 表示完全继承。
ARMS: dict[str, dict] = {
    # ---- 共享基线(三人跑同一份, 结果应当逐位接近) ----
    "baseline": {
        "desc": "三方共用基线: YOLOv8n 两阶段(30+100ep, imgsz1280)",
        "kind": "train",
        "stage1": {},
        "stage2": {},
        "tags": ["shared", "baseline"],
    },
    # ---- 最终模型: 同一配置换 seed, 报 mean±std ----
    "final_s1": {
        "desc": "最终模型 seed=1(基线配置)",
        "kind": "train", "stage1": {"seed": 1}, "stage2": {"seed": 1},
        "tags": ["final"],
    },
    "final_s2": {
        "desc": "最终模型 seed=2(基线配置)",
        "kind": "train", "stage1": {"seed": 2}, "stage2": {"seed": 2},
        "tags": ["final"],
    },
    # ---- 消融: 输入分辨率(验证 τ 预算推算) ----
    "abl_imgsz640": {
        "desc": "消融 imgsz=640(τ 预算 24px, 预期小目标掉点)",
        "kind": "train",
        "stage1": {"imgsz": 640}, "stage2": {"imgsz": 640},
        "tags": ["ablation", "imgsz"],
    },
    "abl_imgsz960": {
        "desc": "消融 imgsz=960(τ 预算 36px)",
        "kind": "train",
        "stage1": {"imgsz": 960}, "stage2": {"imgsz": 960},
        "tags": ["ablation", "imgsz"],
    },
    "abl_imgsz1600": {
        "desc": "消融 imgsz=1600(τ 预算 60px, batch 需降到 4)",
        "kind": "train",
        "stage1": {"imgsz": 1600, "batch": 4, "nbs": 8},
        "stage2": {"imgsz": 1600, "batch": 4, "nbs": 8},
        "tags": ["ablation", "imgsz"],
    },
    # ---- 消融: 学习率 ----
    "abl_lr1e-3": {
        "desc": "消融 阶段2 lr0=1e-3(基线为 5e-4)",
        "kind": "train", "stage1": {}, "stage2": {"lr0": 1e-3},
        "tags": ["ablation", "lr"],
    },
    "abl_lr2e-3": {
        "desc": "消融 阶段2 lr0=2e-3",
        "kind": "train", "stage1": {}, "stage2": {"lr0": 2e-3},
        "tags": ["ablation", "lr"],
    },
    # ---- 消融: 梯度累积(nbs) ----
    "abl_nbs64": {
        "desc": "消融 nbs=64(每 epoch 仅 2.4 步, 预期欠拟合)",
        "kind": "train", "stage1": {"nbs": 64}, "stage2": {"nbs": 64},
        "tags": ["ablation", "nbs"],
    },
    # ---- 消融: 增强 ----
    "abl_nogeom": {
        "desc": "消融 关闭 scale(=0), 与基线的 scale=0.2 对比",
        "kind": "train", "stage1": {"scale": 0.0}, "stage2": {"scale": 0.0},
        "tags": ["ablation", "aug"],
    },
    # ---- 消融: 阶段策略(统一学习率全量微调, 作为三方案对比的第一档) ----
    # 单阶段: 不冻结任何层, 统一 lr0, 由 COCO 权重直接开始。
    "abl_onestage": {
        "desc": "① 统一学习率全量微调: 单阶段 / 不冻结 / 统一 lr0=1e-3 / 130ep",
        "kind": "train", "stage1": None,
        "stage2": {"epochs": 130, "freeze": None, "lr0": 1e-3, "warmup_epochs": 3},
        "tags": ["ablation", "strategy", "scheme_1"],
    },
    # ---- 分层学习率 / 分组权重衰减: 与 abl_onestage **完全同协议**, 只差一个变量 ----
    # 这样 ①(统一 lr) 与 ②(分层 lr) 的差异只来自学习率分组本身, 不掺杂协议差异。
    "lw_bb01": {
        "desc": "② 分层学习率: 骨干 0.1× / neck 1.0× / head 1.0×(协议同 abl_onestage)",
        "kind": "train", "stage1": None,
        "stage2": {"epochs": 130, "freeze": None, "lr0": 1e-3, "warmup_epochs": 3},
        "layerwise": {"bb_lr_mult": 0.1, "neck_lr_mult": 1.0, "head_lr_mult": 1.0},
        "layerwise_stage": "stage2",
        "tags": ["ablation", "layerwise", "scheme_2"],
    },
    "lw_bb01_neck05": {
        "desc": "②' 分层学习率变体: 骨干 0.1× / neck 0.5× / head 1.0×",
        "kind": "train", "stage1": None,
        "stage2": {"epochs": 130, "freeze": None, "lr0": 1e-3, "warmup_epochs": 3},
        "layerwise": {"bb_lr_mult": 0.1, "neck_lr_mult": 0.5, "head_lr_mult": 1.0},
        "layerwise_stage": "stage2",
        "tags": ["ablation", "layerwise"],
    },
    "lw_wd0": {
        "desc": "③ 分组权重衰减: backbone 权重衰减置 0(协议同 abl_onestage)",
        "kind": "train", "stage1": None,
        "stage2": {"epochs": 130, "freeze": None, "lr0": 1e-3, "warmup_epochs": 3},
        "layerwise": {"bb_wd_mult": 0.0},
        "layerwise_stage": "stage2",
        "tags": ["ablation", "layerwise"],
    },
    "lw_bb01_wd0": {
        "desc": "分层学习率 + backbone 免衰减(协议同 abl_onestage)",
        "kind": "train", "stage1": None,
        "stage2": {"epochs": 130, "freeze": None, "lr0": 1e-3, "warmup_epochs": 3},
        "layerwise": {"bb_lr_mult": 0.1, "neck_lr_mult": 1.0, "head_lr_mult": 1.0,
                      "bb_wd_mult": 0.0},
        "layerwise_stage": "stage2",
        "tags": ["ablation", "layerwise"],
    },
    # ---- ②③ 的 seed 重复(协议要求最终模型报 mean±std) ----
    # 命名约定 <方案>_s<seed>; 汇总脚本按这个后缀自动分组。
    "lw_bb01_s1": {
        "desc": "② 分层学习率 seed=1(骨干 0.1× / neck 1.0× / head 1.0×)",
        "kind": "train", "stage1": None,
        "stage2": {"epochs": 130, "freeze": None, "lr0": 1e-3, "warmup_epochs": 3,
                   "seed": 1},
        "layerwise": {"bb_lr_mult": 0.1, "neck_lr_mult": 1.0, "head_lr_mult": 1.0},
        "layerwise_stage": "stage2",
        "tags": ["seed_repeat", "layerwise", "scheme_2"],
    },
    "lw_bb01_s2": {
        "desc": "② 分层学习率 seed=2",
        "kind": "train", "stage1": None,
        "stage2": {"epochs": 130, "freeze": None, "lr0": 1e-3, "warmup_epochs": 3,
                   "seed": 2},
        "layerwise": {"bb_lr_mult": 0.1, "neck_lr_mult": 1.0, "head_lr_mult": 1.0},
        "layerwise_stage": "stage2",
        "tags": ["seed_repeat", "layerwise", "scheme_2"],
    },
    "lw_wd0_s1": {
        "desc": "③ 分组权重衰减 seed=1(backbone 权重衰减置 0)",
        "kind": "train", "stage1": None,
        "stage2": {"epochs": 130, "freeze": None, "lr0": 1e-3, "warmup_epochs": 3,
                   "seed": 1},
        "layerwise": {"bb_wd_mult": 0.0},
        "layerwise_stage": "stage2",
        "tags": ["seed_repeat", "layerwise", "scheme_3"],
    },
    "lw_wd0_s2": {
        "desc": "③ 分组权重衰减 seed=2",
        "kind": "train", "stage1": None,
        "stage2": {"epochs": 130, "freeze": None, "lr0": 1e-3, "warmup_epochs": 3,
                   "seed": 2},
        "layerwise": {"bb_wd_mult": 0.0},
        "layerwise_stage": "stage2",
        "tags": ["seed_repeat", "layerwise", "scheme_3"],
    },
    # ---- B1 学习曲线: 训练集标注量 25% / 50% / 100% ----
    # 子集由 tools/make_subsets.py 按 capture group 整组切, 保 pair 完整。
    "b1_25": {
        "desc": "B1 学习曲线 训练集 25%(按 capture group 整组)",
        "kind": "train", "stage1": {}, "stage2": {}, "train_subset": "splits/subsets/train_25.txt",
        "tags": ["learning_curve"],
    },
    "b1_50": {
        "desc": "B1 学习曲线 训练集 50%",
        "kind": "train", "stage1": {}, "stage2": {}, "train_subset": "splits/subsets/train_50.txt",
        "tags": ["learning_curve"],
    },
    "b1_100": {
        "desc": "B1 学习曲线 训练集 100%(= 基线的 train 部分, 但单列以便画曲线)",
        "kind": "train", "stage1": {}, "stage2": {}, "train_subset": "splits/subsets/train_100.txt",
        "tags": ["learning_curve"],
    },
    # ---- B0 零样本: 不训练, 只评测 ----
    "b0_zeroshot": {
        "desc": "B0 零样本: COCO 预训练权重直接推理(val/test)",
        "kind": "eval",
        "model": BASE_MODEL,
        "tags": ["baseline", "zero_shot"],
    },
}


def build_stage_args(arm: str, stage: str, overrides: dict | None = None) -> dict:
    """把某个臂某个阶段的参数解析成 ultralytics train() 可直接吃的 dict。

    合并顺序: BASE -> 阶段固定字段 -> 臂的覆盖 -> 命令行额外覆盖。
    """
    if arm not in ARMS:
        raise KeyError(f"未知实验臂: {arm}")
    a = ARMS[arm]
    if stage not in ("stage1", "stage2"):
        raise ValueError("stage 只能是 stage1 / stage2")
    template = STAGE1 if stage == "stage1" else STAGE2
    args = dict(BASE)
    args.update(template)
    args.update(a.get(stage) or {})
    args.update(overrides or {})
    return args


def arm_stages(arm: str) -> list[str]:
    """返回该臂需要依次执行的阶段列表。"""
    a = ARMS[arm]
    stages = []
    if a.get("stage1") is not None:
        stages.append("stage1")
    stages.append("stage2")
    return stages


def main() -> None:
    ap = argparse.ArgumentParser(description="列出/查看 DeskCheck 训练实验臂")
    ap.add_argument("--list", action="store_true", help="列出全部实验臂")
    ap.add_argument("--arm", help="查看某个臂解析后的参数")
    ap.add_argument("--json", action="store_true", help="以 JSON 输出")
    args = ap.parse_args()

    if args.arm:
        a = ARMS[args.arm]
        out = {"arm": args.arm, "desc": a["desc"], "kind": a["kind"], "stages": {}}
        for st in arm_stages(args.arm):
            out["stages"][st] = build_stage_args(args.arm, st)
        if a.get("train_subset"):
            out["train_subset"] = a["train_subset"]
        if args.json:
            print(json.dumps(out, ensure_ascii=False, indent=1))
        else:
            print(f"== {args.arm}: {a['desc']}")
            for st, kv in out["stages"].items():
                print(f"-- {st}")
                for k, v in kv.items():
                    print(f"   {k}={v}")
        return

    rows = [(k, v["kind"], v["desc"]) for k, v in ARMS.items()]
    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=1))
        return
    print(f"共 {len(rows)} 个实验臂 (imgsz={IMGSZ}, τ 像素预算={TAU_PX:.0f}px):\n")
    width = max(len(r[0]) for r in rows)
    for name, kind, desc in rows:
        print(f"  {name:<{width}}  [{kind:5}]  {desc}")


if __name__ == "__main__":
    main()
