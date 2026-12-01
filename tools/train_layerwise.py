#!/usr/bin/env python3
"""按 YOLOv8 模块结构的分层学习率 / 分组权重衰减微调。

要回答的问题
------------
基线用的是"两阶段冻结"(阶段1 冻结 backbone 只训 head+neck, 阶段2 全解冻统一 lr)。
另一条路是**不冻结、但按模块给不同学习率**。本文件实现后者, 做成可消融的实验臂。

YOLOv8n 的 23 个顶层模块与参数量(本机实测, 见 docs/progress/task2/)
---------------------------------------------------------------------
    model.0 .. model.9    backbone   Conv/Conv/C2f/.../SPPF     1.27 M
    model.10 .. model.21  neck      Upsample/Concat/C2f/...      0.99 M
    model.22             head      Detect                       0.90 M
    合计 3.16 M

为什么这个实现是安全的(踩过的坑)
------------------------------
1. **warmup_bias_lr 陷阱**: ultralytics 的 warmup 按 `param_group == "bias"` 标签
   判断(8.4.224 的 trainer.py:533), **不是按下标**。所以只要每个分组都带上正确的
   `param_group` 标签, backbone 权重组就不会被灌上 warmup_bias_lr=0.1。
   -> 本实现给 bias 组打 "bias", 其余组打 "weight_bb"/"weight_neck"/"weight_head"/"bn"。
2. **lr 倍率会不会被调度器抹平**: LambdaLR 在构造时把每组的 lr 记成 initial_lr,
   之后各组乘同一个 lf 因子 -> **倍率完整保留** ✓。
3. **weight_decay 会被覆盖吗**: trainer 只在"优化器由外部传入"时才会重写 weight_decay,
   我们自己构建优化器 -> 不会被动 ✓。
4. **冻结参数**: 阶段1 的 freeze=10 只是 requires_grad=False, 参数仍在优化器里,
   但没有梯度就不会被 step -> 无副作用 ✓。

输入 / 输出
-----------
输入 : CONFIG 里的六个倍率(由 tools/train_arms.py 的实验臂注入)
输出 : 一个自定义 Trainer(覆盖 build_optimizer), 由 tools/run_experiment.py 使用

示例
----
    python3 tools/train_layerwise.py --describe          # 打印分组构成(证据)
    python3 tools/run_experiment.py --arm lw_bb01 --member li --dry-run
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 分层倍率: lr 相对基线 lr0 的倍数, wd 相对基线 weight_decay 的倍数
CONFIG: dict = {
    "bb_lr_mult": 1.0,      # backbone 权重学习率倍率
    "neck_lr_mult": 1.0,    # neck 权重学习率倍率
    "head_lr_mult": 1.0,    # head(Detect) 权重学习率倍率
    "bb_wd_mult": 1.0,      # backbone 权重衰减倍率
    "neck_wd_mult": 1.0,
    "head_wd_mult": 1.0,
    "bias_wd": 0.0,         # bias 不做权重衰减(与 ultralytics 一致)
    "lr_log": None,         # 各分组 lr 的落盘路径(None = 不记录)
}


def configure(**kwargs) -> None:
    """由 run_experiment.py 在训练前注入倍率。"""
    for k, v in kwargs.items():
        if k not in CONFIG:
            raise KeyError(f"未知的分层参数: {k}(可用: {', '.join(CONFIG)})")
        if k == "lr_log":
            CONFIG[k] = v            # 路径, 保持字符串
            continue
        CONFIG[k] = float(v)


def segment_of(param_name: str) -> str:
    """按参数名判断属于 backbone / neck / head。"""
    parts = param_name.split(".")
    if len(parts) >= 2 and parts[0] == "model" and parts[1].isdigit():
        idx = int(parts[1])
        if idx <= 9:
            return "bb"
        if idx <= 21:
            return "neck"
        return "head"
    return "other"


def build_groups(model) -> dict:
    """把模型参数按 {bias, bn, weight_bb, weight_neck, weight_head} 分桶。

    规则与 ultralytics 原始分组一致:
      - bias            -> 不做权重衰减
      - BatchNorm 权重  -> 不做权重衰减
      - 其余权重         -> 按所属段落再分三桶
    """
    import torch.nn as nn
    from ultralytics.utils.torch_utils import unwrap_model

    bn_types = tuple(v for k, v in nn.__dict__.items() if "Norm" in k)
    buckets = {"bias": [], "bn": [], "weight_bb": [], "weight_neck": [], "weight_head": []}
    for module_name, module in unwrap_model(model).named_modules():
        for param_name, param in module.named_parameters(recurse=False):
            fullname = f"{module_name}.{param_name}" if module_name else param_name
            if "bias" in fullname:
                buckets["bias"].append(param)
            elif isinstance(module, bn_types) or "logit_scale" in fullname:
                buckets["bn"].append(param)
            else:
                seg = segment_of(fullname)
                key = {"bb": "weight_bb", "neck": "weight_neck",
                       "head": "weight_head"}.get(seg, "weight_head")
                buckets[key].append(param)
    return buckets


def make_trainer_class():
    """按需构造 Trainer 类(延迟 import, 便于 --describe 在无 torch 环境跑)。"""
    import torch
    from ultralytics.models.yolo.detect import DetectionTrainer
    from ultralytics.utils.torch_utils import unwrap_model

    class LayerwiseDetectionTrainer(DetectionTrainer):
        """按 YOLOv8 模块结构给不同学习率 / 权重衰减。"""

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            # 逐 epoch 落盘各分组的实际 lr —— 用来**实测**"warmup/调度后倍率仍然存在",
            # 而不是只靠读源码推断(这是 docs/plans 里对分层学习率的明确要求)
            if CONFIG.get("lr_log"):
                self.add_callback("on_train_epoch_end", self._log_group_lr)

        def _log_group_lr(self, trainer) -> None:
            import csv as _csv
            path = CONFIG["lr_log"]
            rows = getattr(self, "_lr_rows", None)
            if rows is None:
                rows = self._lr_rows = []
            groups = trainer.optimizer.param_groups
            row = {"epoch": trainer.epoch}
            for i, g in enumerate(groups):
                label = g.get("param_group") or f"pg{i}"
                row[f"lr_{label}"] = round(float(g["lr"]), 10)
                row[f"wd_{label}"] = round(float(g.get("weight_decay", 0.0)), 8)
            rows.append(row)
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            with open(path, "w", newline="", encoding="utf-8") as f:
                w = _csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)

        def build_optimizer(self, model, name="AdamW", lr=0.001, momentum=0.9,
                            decay=1e-5, iterations=1e5):
            if str(name).lower() not in {"adamw", "adam", "nadam", "radam"}:
                # 其余优化器不折腾, 交回 ultralytics 原实现
                return super().build_optimizer(model, name, lr, momentum, decay, iterations)

            buckets = build_groups(model)
            optim_args = {"lr": lr, "betas": (momentum, 0.999), "weight_decay": 0.0}

            # 第 0 组必须是 bias: warmup 按 param_group=="bias" 判定,
            # 且 ultralytics 自身也是把 bias 放在第 0 组
            optimizer = torch.optim.AdamW(buckets["bias"], **optim_args)
            optimizer.param_groups[0]["param_group"] = "bias"
            optimizer.param_groups[0]["weight_decay"] = CONFIG["bias_wd"]

            plan = (
                ("weight_bb", CONFIG["bb_lr_mult"], CONFIG["bb_wd_mult"]),
                ("weight_neck", CONFIG["neck_lr_mult"], CONFIG["neck_wd_mult"]),
                ("weight_head", CONFIG["head_lr_mult"], CONFIG["head_wd_mult"]),
            )
            for key, lr_mult, wd_mult in plan:
                params = buckets[key]
                if not params:
                    continue
                optimizer.add_param_group({
                    "params": params,
                    "lr": lr * lr_mult,
                    "betas": optim_args["betas"],
                    "weight_decay": decay * wd_mult,
                    "param_group": key,
                })
            # BN 权重: 不做权重衰减, 学习率跟基线
            optimizer.add_param_group({
                "params": buckets["bn"],
                "lr": lr,
                "betas": optim_args["betas"],
                "weight_decay": 0.0,
                "param_group": "bn",
            })
            return optimizer

    return LayerwiseDetectionTrainer


def describe(model_path: str = "models/yolov8n.pt") -> list[dict]:
    """打印/返回分组构成, 作为报告里的证据。"""
    from ultralytics import YOLO

    model = YOLO(model_path).model
    buckets = build_groups(model)
    rows = []
    label_cn = {"bias": "bias(全部)", "bn": "BN 权重", "weight_bb": "backbone 权重",
                "weight_neck": "neck 权重", "weight_head": "head 权重"}
    for k in ("bias", "bn", "weight_bb", "weight_neck", "weight_head"):
        ps = buckets[k]
        rows.append({
            "group": k, "label": label_cn[k],
            "n_tensors": len(ps), "n_params": sum(p.numel() for p in ps),
            "lr_mult": 1.0 if k in ("bias", "bn") else
                       {"weight_bb": CONFIG["bb_lr_mult"], "weight_neck": CONFIG["neck_lr_mult"],
                        "weight_head": CONFIG["head_lr_mult"]}[k],
            "wd_mult": 0.0 if k in ("bias", "bn") else
                       {"weight_bb": CONFIG["bb_wd_mult"], "weight_neck": CONFIG["neck_wd_mult"],
                        "weight_head": CONFIG["head_wd_mult"]}[k],
        })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="查看 YOLOv8 分层参数分组")
    ap.add_argument("--model", default=os.path.join(REPO, "models", "yolov8n.pt"))
    ap.add_argument("--bb-lr-mult", type=float, help="覆盖 backbone lr 倍率(仅打印用)")
    args = ap.parse_args()
    if args.bb_lr_mult is not None:
        configure(bb_lr_mult=args.bb_lr_mult)

    rows = describe(args.model)
    total = sum(r["n_params"] for r in rows)
    print(f"{'分组':<14}{'说明':<14}{'张量数':>7}{'参数量':>10}{'占比':>8}"
          f"{'lr倍率':>9}{'wd倍率':>9}")
    for r in rows:
        print(f"{r['group']:<14}{r['label']:<14}{r['n_tensors']:>7}{r['n_params']:>10,}"
              f"{r['n_params']/total*100:>7.1f}%{r['lr_mult']:>9.2f}{r['wd_mult']:>9.2f}")
    print(f"{'合计':<14}{'':<14}{sum(r['n_tensors'] for r in rows):>7}{total:>10,}")


if __name__ == "__main__":
    main()
