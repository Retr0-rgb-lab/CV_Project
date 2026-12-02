#!/usr/bin/env python3
"""Layerwise learning rate / grouped weight decay fine-tuning following the YOLOv8 module structure.

The question to answer
------------
The baseline uses "two-stage freezing" (stage1 freezes the backbone and trains only head+neck, stage2 unfreezes everything with a uniform lr).
The other route is **no freezing, but a different learning rate per module**. This file implements the latter, as an ablatable experiment arm.

The 23 top-level modules of YOLOv8n and their parameter counts (measured on this machine, see docs/progress/task2/)
---------------------------------------------------------------------
    model.0 .. model.9    backbone   Conv/Conv/C2f/.../SPPF     1.27 M
    model.10 .. model.21  neck      Upsample/Concat/C2f/...      0.99 M
    model.22             head      Detect                       0.90 M
    total 3.16 M

Why this implementation is safe (the traps we hit)
------------------------------
1. **warmup_bias_lr trap**: ultralytics' warmup decides by the `param_group == "bias"` label
   (8.4.224 trainer.py:533), **not by index**. So as long as every group carries the correct
   `param_group` label, the backbone weight group is not hit by warmup_bias_lr=0.1.
   -> This implementation labels the bias group "bias" and the other groups
   "weight_bb"/"weight_neck"/"weight_head"/"bn".
2. **Do the lr multipliers get flattened by the scheduler**: LambdaLR records each group's lr as
   initial_lr at construction time; afterwards every group is multiplied by the same lf factor
   -> **the multipliers are fully preserved** ✓.
3. **Is weight_decay overwritten**: the trainer only rewrites weight_decay when "the optimizer is
   passed in from outside"; we build the optimizer ourselves -> it is not overwritten ✓.
4. **Frozen parameters**: the freeze=10 of stage1 only sets requires_grad=False; the parameters are
   still in the optimizer, but without gradients they are not stepped -> no side effects ✓.

Input / Output
-----------
Input : the six multipliers in CONFIG (injected by the experiment arms of tools/train_arms.py)
Output : a custom Trainer (overrides build_optimizer), used by tools/run_experiment.py

Examples
----
    python3 tools/train_layerwise.py --describe          # print the group composition (evidence)
    python3 tools/run_experiment.py --arm lw_bb01 --member li --dry-run
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Layerwise multipliers: lr relative to the baseline lr0, wd relative to the baseline weight_decay
CONFIG: dict = {
    "bb_lr_mult": 1.0,      # backbone weight learning-rate multiplier
    "neck_lr_mult": 1.0,    # neck weight learning-rate multiplier
    "head_lr_mult": 1.0,    # head (Detect) weight learning-rate multiplier
    "bb_wd_mult": 1.0,      # backbone weight-decay multiplier
    "neck_wd_mult": 1.0,
    "head_wd_mult": 1.0,
    "bias_wd": 0.0,         # no weight decay on bias (same as ultralytics)
    "lr_log": None,         # output path of the per-group lr log (None = no logging)
}


def configure(**kwargs) -> None:
    """Injected by run_experiment.py before the training starts."""
    for k, v in kwargs.items():
        if k not in CONFIG:
            raise KeyError(f"Unknown layerwise parameter: {k} (available: {', '.join(CONFIG)})")
        if k == "lr_log":
            CONFIG[k] = v            # a path, keep it as a string
            continue
        CONFIG[k] = float(v)


def segment_of(param_name: str) -> str:
    """Decide from the parameter name whether it belongs to backbone / neck / head."""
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
    """Bucket the model parameters into {bias, bn, weight_bb, weight_neck, weight_head}.

    The rules match the original ultralytics grouping:
      - bias            -> no weight decay
      - BatchNorm weights -> no weight decay
      - remaining weights -> split into three buckets by segment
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
    """Build the Trainer class on demand (lazy import so --describe runs without torch)."""
    import torch
    from ultralytics.models.yolo.detect import DetectionTrainer
    from ultralytics.utils.torch_utils import unwrap_model

    class LayerwiseDetectionTrainer(DetectionTrainer):
        """Give a different learning rate / weight decay per YOLOv8 module segment."""

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            # Log the actual lr of each group per epoch - used to **measure** that
            # "the multipliers survive warmup and scheduling" instead of inferring it
            # from reading the source (an explicit requirement for the layerwise learning
            # rates in docs/plans)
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
                # do not bother with the other optimizers, fall back to the original
                # ultralytics implementation
                return super().build_optimizer(model, name, lr, momentum, decay, iterations)

            buckets = build_groups(model)
            optim_args = {"lr": lr, "betas": (momentum, 0.999), "weight_decay": 0.0}

            # Group 0 must be the bias group: warmup decides by param_group=="bias",
            # and ultralytics itself also puts bias in group 0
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
            # BN weights: no weight decay, the learning rate follows the baseline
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
    """Print/return the group composition, as evidence for the report."""
    from ultralytics import YOLO

    model = YOLO(model_path).model
    buckets = build_groups(model)
    rows = []
    label_cn = {"bias": "bias(all)", "bn": "BN weights", "weight_bb": "backbone weights",
                "weight_neck": "neck weights", "weight_head": "head weights"}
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
    ap = argparse.ArgumentParser(description="Inspect the YOLOv8 layerwise parameter groups")
    ap.add_argument("--model", default=os.path.join(REPO, "models", "yolov8n.pt"))
    ap.add_argument("--bb-lr-mult", type=float, help="Override the backbone lr multiplier (for printing only)")
    args = ap.parse_args()
    if args.bb_lr_mult is not None:
        configure(bb_lr_mult=args.bb_lr_mult)

    rows = describe(args.model)
    total = sum(r["n_params"] for r in rows)
    print(f"{'group':<14}{'label':<14}{'tensors':>7}{'params':>10}{'share':>8}"
          f"{'lr_mult':>9}{'wd_mult':>9}")
    for r in rows:
        print(f"{r['group']:<14}{r['label']:<14}{r['n_tensors']:>7}{r['n_params']:>10,}"
              f"{r['n_params']/total*100:>7.1f}%{r['lr_mult']:>9.2f}{r['wd_mult']:>9.2f}")
    print(f"{'total':<14}{'':<14}{sum(r['n_tensors'] for r in rows):>7}{total:>10,}")


if __name__ == "__main__":
    main()
