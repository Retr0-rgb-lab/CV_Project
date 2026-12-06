#!/usr/bin/env python3
"""DeskCheck training experiment arm registry -- the single source of truth for the training hyperparameters.

Purpose
-------
Write "which experiments to run and what the hyperparameters of each are" as **code** instead of
scattering them over the documents. The three members import the same file -> the shared baseline is
identical word for word, and only then does the horizontal comparison mean something.

Design principles
-----------------
1. **Change one variable at a time**: an ablation arm overrides a single field relative to the baseline, all other fields are inherited.
2. **Two-stage protocol**: stage 1 freezes the backbone and trains only head+neck, stage 2 unfreezes everything and halves the lr.
3. **Derived quantities state their origin**: imgsz=1280 is not a guess, it follows from the pixel budget of tau=0.03 (see below).
4. **Read only**: this module runs no training at all, it only provides dicts; the execution is done by tools/run_experiment.py.

Input / Output
--------------
Input : none (a pure table of constants)
Output : ARMS(dict) -- every arm has desc / stage1 / stage2
       build_stage_args(arm, stage) -> the parameter dict of the ultralytics train() call

Usage
-----
    python3 tools/train_arms.py --list          # list all arms
    python3 tools/train_arms.py --arm baseline  # print the resolved parameters of that arm

Based on: docs/progress/task2/2026-12-01-训练方案定稿.md
"""
from __future__ import annotations

import argparse
import json

from dataset_format import TAU

# ----------------------------------------------------------------- Derived quantities

# All dataset images are 4:3 -> diagonal / long side = 1.25
ASPECT_DIAG_RATIO = 1.25
# tau converted into model input pixels: tau_px = tau * 1.25 * imgsz
TAU_PX_PER_IMGSZ = TAU * ASPECT_DIAG_RATIO          # 0.0375 -> @1280 = 48px
IMGSZ = 1280                                          # tau budget 48px vs the short side of the pen 94px
TAU_PX = TAU_PX_PER_IMGSZ * IMGSZ                    # 48.0

# ----------------------------------------------------------------- Baseline parameters
# Every arm inherits this block; an ablation only overrides a single field.
BASE = {
    "imgsz": IMGSZ,
    "batch": 8,               # a safe setting for 8GB of VRAM; 1280/batch16 was measured to OOM
    "optimizer": "AdamW",     # set explicitly: optimizer=auto drops the manual lr0
    "lrf": 0.01,              # final lr = lr0 * lrf
    "momentum": 0.9,
    "weight_decay": 0.0005,
    "nbs": 16,                # key point: accumulate=2 -> about 9.5 steps per epoch
    "patience": 20,           # val has only 50 images, the metric is noisy
    "cache": "ram",           # saves the JPEG decoding of every epoch; the 148 images take only about 0.5GB
    # workers=0 is a **hard safety constraint**, see docs/progress/task2/2026-12-01-训练崩溃诊断与Colab方案.md:
    #   the WSL2 memory limit is only ~8GB(hv_balloon: 8078MB) and it shares the same memory as the Xwayland of WSLg;
    #   with worker>0 the cache='ram' arrays are copy-on-write after the fork, so every worker copies ~0.5GB,
    #   with workers=6 the measured MemAvailable fell to 0.20GB and the swap went to zero -> the Xwayland allocation failed -> the whole terminal froze.
    #   with workers=0 the peak is 5.75GB / the lowest MemAvailable is 1.90GB, and an epoch is only 1~2 seconds slower (the bottleneck is the GPU).
    #   the three members must use the same value (the number of workers changes the augmentation RNG stream), on a machine with plenty of memory you can
    #   override it with `python3 tools/run_experiment.py --workers N`, but then it has to be stated in the report.
    "workers": 0,
    "seed": 0,
    "deterministic": True,
    "amp": True,
    "multi_scale": False,
    # Augmentation: all geometric ones off (they would eat the tau budget), keep only the photometric ones and a slight scale
    "mosaic": 0.0,            # the default 1.0 halves the effective resolution
    "close_mosaic": 0,
    "mixup": 0.0,
    "copy_paste": 0.0,        # a no-op for pure bbox labels
    "fliplr": 0.0,            # mirroring destroys the spatial prior
    "flipud": 0.0,
    "degrees": 0.0,
    "translate": 0.0,         # translation teaches the model to be position independent and blurs the localization
    "scale": 0.2,             # the only geometric augmentation that is kept
    "shear": 0.0,
    "perspective": 0.0,
    "hsv_h": 0.015,           # photometric augmentation: the diversity of different illuminations
    "hsv_s": 0.7,
    "hsv_v": 0.4,
}

# The fixed fields of each stage (identical to the baseline recipe)
STAGE1 = {
    "epochs": 30,
    "freeze": 10,             # YOLOv8n has 23 top-level modules in total, backbone = model.0-9
    "lr0": 1e-3,
    "warmup_epochs": 3,
    "warmup_bias_lr": 0.1,
    "warmup_momentum": 0.8,
}
STAGE2 = {
    "epochs": 100,
    "freeze": None,           # fully unfrozen
    "lr0": 5e-4,              # moving the backbone requires a lower lr
}

BASE_MODEL = "models/yolov8n.pt"     # plain YOLOv8, COCO pretrained

# ----------------------------------------------------------------- Experiment arms
# the keys of stage1/stage2 are the "overrides relative to the baseline"; a value of {} means fully inherited.
ARMS: dict[str, dict] = {
    # ---- shared baseline (all three members run the same one, the results should be close bit by bit) ----
    "baseline": {
        "desc": "shared baseline of the three members: YOLOv8n two-stage (30+100ep, imgsz1280)",
        "kind": "train",
        "stage1": {},
        "stage2": {},
        "tags": ["shared", "baseline"],
    },
    # ---- final model: the same configuration with another seed, report mean+/-std ----
    "final_s1": {
        "desc": "final model seed=1 (baseline configuration)",
        "kind": "train", "stage1": {"seed": 1}, "stage2": {"seed": 1},
        "tags": ["final"],
    },
    "final_s2": {
        "desc": "final model seed=2 (baseline configuration)",
        "kind": "train", "stage1": {"seed": 2}, "stage2": {"seed": 2},
        "tags": ["final"],
    },
    # ---- ablation: input resolution (verifies the tau budget derivation) ----
    "abl_imgsz640": {
        "desc": "ablation imgsz=640 (tau budget 24px, a drop on the small objects is expected)",
        "kind": "train",
        "stage1": {"imgsz": 640}, "stage2": {"imgsz": 640},
        "tags": ["ablation", "imgsz"],
    },
    "abl_imgsz960": {
        "desc": "ablation imgsz=960 (tau budget 36px)",
        "kind": "train",
        "stage1": {"imgsz": 960}, "stage2": {"imgsz": 960},
        "tags": ["ablation", "imgsz"],
    },
    "abl_imgsz1600": {
        "desc": "ablation imgsz=1600 (tau budget 60px, the batch has to drop to 4)",
        "kind": "train",
        "stage1": {"imgsz": 1600, "batch": 4, "nbs": 8},
        "stage2": {"imgsz": 1600, "batch": 4, "nbs": 8},
        "tags": ["ablation", "imgsz"],
    },
    # ---- ablation: learning rate ----
    "abl_lr1e-3": {
        "desc": "ablation stage2 lr0=1e-3 (the baseline is 5e-4)",
        "kind": "train", "stage1": {}, "stage2": {"lr0": 1e-3},
        "tags": ["ablation", "lr"],
    },
    "abl_lr2e-3": {
        "desc": "ablation stage2 lr0=2e-3",
        "kind": "train", "stage1": {}, "stage2": {"lr0": 2e-3},
        "tags": ["ablation", "lr"],
    },
    # ---- ablation: gradient accumulation (nbs) ----
    "abl_nbs64": {
        "desc": "ablation nbs=64 (only 2.4 steps per epoch, underfitting is expected)",
        "kind": "train", "stage1": {"nbs": 64}, "stage2": {"nbs": 64},
        "tags": ["ablation", "nbs"],
    },
    # ---- ablation: augmentation ----
    "abl_nogeom": {
        "desc": "ablation with scale turned off (=0), compared with the baseline scale=0.2",
        "kind": "train", "stage1": {"scale": 0.0}, "stage2": {"scale": 0.0},
        "tags": ["ablation", "aug"],
    },
    # ---- ablation: stage strategy (uniform learning rate full fine-tuning, the first tier of the three-scheme comparison) ----
    # single stage: no layer is frozen, uniform lr0, starting directly from the COCO weights.
    "abl_onestage": {
        "desc": "① uniform learning rate full fine-tuning: single stage / no freeze / uniform lr0=1e-3 / 130ep",
        "kind": "train", "stage1": None,
        "stage2": {"epochs": 130, "freeze": None, "lr0": 1e-3, "warmup_epochs": 3},
        "tags": ["ablation", "strategy", "scheme_1"],
    },
    # ---- layer-wise learning rate / grouped weight decay: exactly the same protocol as abl_onestage, only one variable differs ----
    # this way the difference between ① (uniform lr) and ② (layer-wise lr) comes only from the learning rate grouping itself, without any protocol difference mixed in.
    "lw_bb01": {
        "desc": "② layer-wise learning rate: backbone 0.1x / neck 1.0x / head 1.0x (same protocol as abl_onestage)",
        "kind": "train", "stage1": None,
        "stage2": {"epochs": 130, "freeze": None, "lr0": 1e-3, "warmup_epochs": 3},
        "layerwise": {"bb_lr_mult": 0.1, "neck_lr_mult": 1.0, "head_lr_mult": 1.0},
        "layerwise_stage": "stage2",
        "tags": ["ablation", "layerwise", "scheme_2"],
    },
    "lw_bb01_neck05": {
        "desc": "②' layer-wise learning rate variant: backbone 0.1x / neck 0.5x / head 1.0x",
        "kind": "train", "stage1": None,
        "stage2": {"epochs": 130, "freeze": None, "lr0": 1e-3, "warmup_epochs": 3},
        "layerwise": {"bb_lr_mult": 0.1, "neck_lr_mult": 0.5, "head_lr_mult": 1.0},
        "layerwise_stage": "stage2",
        "tags": ["ablation", "layerwise"],
    },
    "lw_wd0": {
        "desc": "③ grouped weight decay: the backbone weight decay is set to 0 (same protocol as abl_onestage)",
        "kind": "train", "stage1": None,
        "stage2": {"epochs": 130, "freeze": None, "lr0": 1e-3, "warmup_epochs": 3},
        "layerwise": {"bb_wd_mult": 0.0},
        "layerwise_stage": "stage2",
        "tags": ["ablation", "layerwise"],
    },
    "lw_bb01_wd0": {
        "desc": "layer-wise learning rate + backbone without decay (same protocol as abl_onestage)",
        "kind": "train", "stage1": None,
        "stage2": {"epochs": 130, "freeze": None, "lr0": 1e-3, "warmup_epochs": 3},
        "layerwise": {"bb_lr_mult": 0.1, "neck_lr_mult": 1.0, "head_lr_mult": 1.0,
                      "bb_wd_mult": 0.0},
        "layerwise_stage": "stage2",
        "tags": ["ablation", "layerwise"],
    },
    # ---- seed repetition of ②③ (the protocol requires the final model to report mean+/-std) ----
    # naming convention <scheme>_s<seed>; the summary script groups by this suffix automatically.
    "lw_bb01_s1": {
        "desc": "② layer-wise learning rate seed=1 (backbone 0.1x / neck 1.0x / head 1.0x)",
        "kind": "train", "stage1": None,
        "stage2": {"epochs": 130, "freeze": None, "lr0": 1e-3, "warmup_epochs": 3,
                   "seed": 1},
        "layerwise": {"bb_lr_mult": 0.1, "neck_lr_mult": 1.0, "head_lr_mult": 1.0},
        "layerwise_stage": "stage2",
        "tags": ["seed_repeat", "layerwise", "scheme_2"],
    },
    "lw_bb01_s2": {
        "desc": "② layer-wise learning rate seed=2",
        "kind": "train", "stage1": None,
        "stage2": {"epochs": 130, "freeze": None, "lr0": 1e-3, "warmup_epochs": 3,
                   "seed": 2},
        "layerwise": {"bb_lr_mult": 0.1, "neck_lr_mult": 1.0, "head_lr_mult": 1.0},
        "layerwise_stage": "stage2",
        "tags": ["seed_repeat", "layerwise", "scheme_2"],
    },
    "lw_wd0_s1": {
        "desc": "③ grouped weight decay seed=1 (the backbone weight decay is set to 0)",
        "kind": "train", "stage1": None,
        "stage2": {"epochs": 130, "freeze": None, "lr0": 1e-3, "warmup_epochs": 3,
                   "seed": 1},
        "layerwise": {"bb_wd_mult": 0.0},
        "layerwise_stage": "stage2",
        "tags": ["seed_repeat", "layerwise", "scheme_3"],
    },
    "lw_wd0_s2": {
        "desc": "③ grouped weight decay seed=2",
        "kind": "train", "stage1": None,
        "stage2": {"epochs": 130, "freeze": None, "lr0": 1e-3, "warmup_epochs": 3,
                   "seed": 2},
        "layerwise": {"bb_wd_mult": 0.0},
        "layerwise_stage": "stage2",
        "tags": ["seed_repeat", "layerwise", "scheme_3"],
    },
    # ---- B1 learning curve ----
    # NOTE on patience: the learning curve must compare points that were trained
    # for the SAME number of epochs. With the normal `patience=20` early stopping
    # each point stops at a different epoch (measured: 23 / 99 / 50 epochs for
    # 25% / 50% / 100%), which makes the curve incomparable -- it looked like
    # more data made things worse. All B1 arms therefore disable early stopping
    # (patience=1000) and train stage2 for the full 100 epochs.
    #
    # ---- B1 decoupled: same capture group, different image count ----
    # The main curve (b1_25/50/100) cuts by whole capture groups, so the image
    # count and the number of desks change together. These three points stay
    # inside a single group (G10) and only vary the image count, which isolates
    # "more photos of the same desk" from "a new desk".
    "b1_g10_02": {
        "desc": "B1 decoupled: single group (G10), 2 pairs / 4 images",
        "kind": "train", "stage1": {}, "stage2": {"patience": 1000},
        "train_subset": "splits/subsets/one_group_g10_02.txt",
        "tags": ["learning_curve", "decoupled"],
    },
    "b1_g10_05": {
        "desc": "B1 decoupled: single group (G10), 5 pairs / 10 images",
        "kind": "train", "stage1": {}, "stage2": {"patience": 1000},
        "train_subset": "splits/subsets/one_group_g10_05.txt",
        "tags": ["learning_curve", "decoupled"],
    },
    "b1_g10_10": {
        "desc": "B1 decoupled: single group (G10), 10 pairs / 20 images",
        "kind": "train", "stage1": {}, "stage2": {"patience": 1000},
        "train_subset": "splits/subsets/one_group_g10_10.txt",
        "tags": ["learning_curve", "decoupled"],
    },
    # ---- B1 learning curve: 25% / 50% / 100% of the annotated train set ----
    # the subsets are cut by tools/make_subsets.py in whole capture groups, so the pairs stay complete.
    "b1_25": {
        "desc": "B1 learning curve, 25% of the train set (by whole capture groups)",
        "kind": "train", "stage1": {}, "stage2": {"patience": 1000},
        "train_subset": "splits/subsets/train_25.txt",
        "tags": ["learning_curve"],
    },
    "b1_50": {
        "desc": "B1 learning curve, 50% of the train set",
        "kind": "train", "stage1": {}, "stage2": {"patience": 1000},
        "train_subset": "splits/subsets/train_50.txt",
        "tags": ["learning_curve"],
    },
    "b1_100": {
        "desc": "B1 learning curve, 100% of the train set (= the train part of the baseline, but listed separately to draw the curve)",
        "kind": "train", "stage1": {}, "stage2": {"patience": 1000},
        "train_subset": "splits/subsets/train_100.txt",
        "tags": ["learning_curve"],
    },
    # ---- B0 zero-shot: no training, evaluation only ----
    "b0_zeroshot": {
        "desc": "B0 zero-shot: direct inference with the COCO pretrained weights (val/test)",
        "kind": "eval",
        "model": BASE_MODEL,
        "tags": ["baseline", "zero_shot"],
    },
}


# --------------------------------------------------------------------------
# Fine-tuning method comparison matrix (fixed training length, 3 seeds each)
# --------------------------------------------------------------------------
# WHY fixed length: with the usual `patience=20` early stopping the number of
# epochs differs per seed by 2-3x (measured: 66 / 130 / 88 for the layered-lr
# arm). That makes "when did it stop" an uncontrolled confounder mixed into the
# seed variance, so a method comparison cannot attribute a difference to the
# method. Every arm here therefore runs a fixed number of epochs with early
# stopping disabled (`patience=1000`).
#
# Everything except the method itself is identical across the matrix:
# imgsz / batch / nbs / optimizer / weight_decay / augmentation / workers /
# epochs. The method is expressed by the stage plan plus the optional
# per-group learning-rate and weight-decay multipliers.
#
# Scheme definitions:
#   twostage   freeze the backbone for 30 epochs (head+neck only), then unfreeze
#              everything at a lower lr -- the scheme that won the 3-seed
#              comparison (but with early stopping, so re-run here).
#   onestage   one stage, nothing frozen, uniform lr.
#   lwbb01     one stage, backbone lr x0.1 (the value from the original plan).
#   lwneck05   one stage, backbone lr x0.1 AND neck lr x0.5.
#   lwwd0      one stage, uniform lr, backbone weight decay disabled.
#   lwbb01wd0  one stage, backbone lr x0.1 AND backbone weight decay disabled.
#
# NOTE on the lr difference between twostage and the one-stage schemes: it is
# part of the scheme definition (two-stage means "unfreeze later at a lower
# lr"), not a confounder. The comparison that isolates a single variable is
# onestage vs lwbb01 -- identical except for the backbone lr multiplier.
COMPARISON_EPOCHS = 60        # stage2 length for every arm in the matrix
COMPARISON_SEEDS = [0, 1, 2]

COMPARISON_SCHEMES: dict = {
    "twostage": {
        "desc": "two-stage: freeze backbone 30ep then unfreeze at lr 5e-4",
        "stage1": {"epochs": 30, "freeze": 10, "lr0": 1e-3, "warmup_epochs": 3},
        "stage2": {"epochs": COMPARISON_EPOCHS, "freeze": None, "lr0": 5e-4},
    },
    "onestage": {
        "desc": "one-stage full fine-tune, uniform lr 1e-3",
        "stage1": None,
        "stage2": {"epochs": COMPARISON_EPOCHS, "freeze": None, "lr0": 1e-3,
                   "warmup_epochs": 3},
    },
    "lwbb01": {
        "desc": "one-stage, backbone lr x0.1 (neck/head unchanged)",
        "stage1": None,
        "stage2": {"epochs": COMPARISON_EPOCHS, "freeze": None, "lr0": 1e-3,
                   "warmup_epochs": 3},
        "layerwise": {"bb_lr_mult": 0.1, "neck_lr_mult": 1.0, "head_lr_mult": 1.0},
    },
    "lwneck05": {
        "desc": "one-stage, backbone lr x0.1 and neck lr x0.5",
        "stage1": None,
        "stage2": {"epochs": COMPARISON_EPOCHS, "freeze": None, "lr0": 1e-3,
                   "warmup_epochs": 3},
        "layerwise": {"bb_lr_mult": 0.1, "neck_lr_mult": 0.5, "head_lr_mult": 1.0},
    },
    "lwhead2": {
        "desc": "one-stage, backbone lr x0.1 and head lr x2.0 (head learns faster)",
        "stage1": None,
        "stage2": {"epochs": COMPARISON_EPOCHS, "freeze": None, "lr0": 1e-3,
                   "warmup_epochs": 3},
        "layerwise": {"bb_lr_mult": 0.1, "neck_lr_mult": 1.0, "head_lr_mult": 2.0},
    },
    "lwhead05": {
        "desc": "one-stage, backbone lr x0.1 and head lr x0.5 (head learns slower)",
        "stage1": None,
        "stage2": {"epochs": COMPARISON_EPOCHS, "freeze": None, "lr0": 1e-3,
                   "warmup_epochs": 3},
        "layerwise": {"bb_lr_mult": 0.1, "neck_lr_mult": 1.0, "head_lr_mult": 0.5},
    },
    "lwwd0": {
        "desc": "one-stage, uniform lr, backbone weight decay disabled",
        "stage1": None,
        "stage2": {"epochs": COMPARISON_EPOCHS, "freeze": None, "lr0": 1e-3,
                   "warmup_epochs": 3},
        "layerwise": {"bb_wd_mult": 0.0},
    },
    "lwbb01wd0": {
        "desc": "one-stage, backbone lr x0.1 and backbone weight decay disabled",
        "stage1": None,
        "stage2": {"epochs": COMPARISON_EPOCHS, "freeze": None, "lr0": 1e-3,
                   "warmup_epochs": 3},
        "layerwise": {"bb_lr_mult": 0.1, "neck_lr_mult": 1.0, "head_lr_mult": 1.0,
                      "bb_wd_mult": 0.0},
    },
}


def _expand_comparison_arms() -> None:
    """Generate `cmp_<scheme>_s<seed>` arms from COMPARISON_SCHEMES."""
    for scheme, cfg in COMPARISON_SCHEMES.items():
        for seed in COMPARISON_SEEDS:
            stage1 = dict(cfg["stage1"]) if cfg.get("stage1") else None
            stage2 = dict(cfg["stage2"])
            if stage1 is not None:
                stage1["seed"] = seed
            stage2["seed"] = seed
            stage2["patience"] = 1000          # disable early stopping
            if stage1 is not None:
                stage1["patience"] = 1000
            arm = {
                "desc": f"{cfg['desc']} -- seed {seed}, fixed {COMPARISON_EPOCHS} epochs",
                "kind": "train",
                "stage1": stage1,
                "stage2": stage2,
                "tags": ["comparison", "fixed_length", scheme],
            }
            if cfg.get("layerwise"):
                arm["layerwise"] = dict(cfg["layerwise"])
                arm["layerwise_stage"] = "stage2"
            ARMS[f"cmp_{scheme}_s{seed}"] = arm


_expand_comparison_arms()


# --------------------------------------------------------------------------
# Round-2 ablation matrix: every arm is the FINAL recipe (lwneck05) with exactly
# ONE variable changed.
# --------------------------------------------------------------------------
# WHY relative to lwneck05 and not to the old baseline: the report argues about the
# delivered configuration, so an ablation has to isolate the effect of a variable
# *given* the delivered recipe. Reusing the old abl_* arms would compare against the
# two-stage baseline instead and answer a different question.
#
# Every arm therefore inherits: one stage / nothing frozen / lr0=1e-3 / warmup 3 /
# backbone lr x0.1 + neck lr x0.5 + head lr x1.0 / fixed 60 epochs / patience=1000.
#
# The four groups:
#   imgsz  640 / 960 / 1600   -- verifies the tau pixel-budget derivation
#   aug    scale=0 / hsv=0    -- the only geometric aug, and all photometric aug
#   loss   cls x2 / box x2    -- ultralytics defaults are cls=0.5, box=7.5
#   labels raw (with the 567 duplicate boxes restored)
ABL2_RAW_TRAIN_LIST = "splits/abl2_raw_train.txt"

ABLATION2_VARIANTS: dict = {
    # ---- input resolution ----
    "imgsz640": {"desc": "final recipe, imgsz=640 (tau budget 24 px)",
                 "stage2": {"imgsz": 640}},
    "imgsz960": {"desc": "final recipe, imgsz=960 (tau budget 36 px)",
                 "stage2": {"imgsz": 960}},
    "imgsz1600": {"desc": "final recipe, imgsz=1600 (tau budget 60 px, batch drops to 4)",
                  "stage2": {"imgsz": 1600, "batch": 4, "nbs": 8}},
    # ---- augmentation ----
    "scale0": {"desc": "final recipe, scale=0 (the only geometric augmentation removed)",
               "stage2": {"scale": 0.0}},
    "hsv0": {"desc": "final recipe, photometric augmentation off (hsv_h/s/v = 0)",
             "stage2": {"hsv_h": 0.0, "hsv_s": 0.0, "hsv_v": 0.0}},
    # ---- loss weights ----
    "cls1": {"desc": "final recipe, cls loss weight x2 (0.5 -> 1.0)",
             "stage2": {"cls": 1.0}},
    "box15": {"desc": "final recipe, box loss weight x2 (7.5 -> 15.0)",
              "stage2": {"box": 15.0}},
    # ---- label provenance ----
    "rawlabels": {"desc": "final recipe, labels with the 567 duplicate boxes restored",
                  "train_subset": ABL2_RAW_TRAIN_LIST},
}


def _expand_ablation2_arms() -> None:
    """Generate abl2_<variant>_s<seed> arms: the final recipe with one variable changed."""
    base = COMPARISON_SCHEMES["lwneck05"]
    for name, cfg in ABLATION2_VARIANTS.items():
        for seed in COMPARISON_SEEDS:
            stage2 = dict(base["stage2"])
            stage2["seed"] = seed
            stage2["patience"] = 1000        # early stopping disabled, as in the matrix
            stage2.update(cfg.get("stage2") or {})
            arm = {
                "desc": cfg["desc"] + " -- seed " + str(seed)
                        + ", fixed " + str(COMPARISON_EPOCHS) + " epochs",
                "kind": "train",
                "stage1": None,
                "stage2": stage2,
                "layerwise": dict(base["layerwise"]),
                "layerwise_stage": "stage2",
                "tags": ["ablation2", "fixed_length", name],
            }
            if cfg.get("train_subset"):
                arm["train_subset"] = cfg["train_subset"]
            ARMS["abl2_" + name + "_s" + str(seed)] = arm


_expand_ablation2_arms()


def build_stage_args(arm: str, stage: str, overrides: dict | None = None) -> dict:
    """Resolve the parameters of one stage of one arm into a dict that ultralytics train() takes directly.

    Merge order: BASE -> the fixed fields of the stage -> the overrides of the arm -> the extra overrides from the command line.
    """
    if arm not in ARMS:
        raise KeyError(f"unknown experiment arm: {arm}")
    a = ARMS[arm]
    if stage not in ("stage1", "stage2"):
        raise ValueError("stage must be stage1 / stage2")
    template = STAGE1 if stage == "stage1" else STAGE2
    args = dict(BASE)
    args.update(template)
    args.update(a.get(stage) or {})
    args.update(overrides or {})
    return args


def arm_stages(arm: str) -> list[str]:
    """Return the list of stages that this arm has to run in order."""
    a = ARMS[arm]
    stages = []
    if a.get("stage1") is not None:
        stages.append("stage1")
    stages.append("stage2")
    return stages


def main() -> None:
    ap = argparse.ArgumentParser(description="list / inspect the DeskCheck training experiment arms")
    ap.add_argument("--list", action="store_true", help="list all experiment arms")
    ap.add_argument("--arm", help="show the resolved parameters of one arm")
    ap.add_argument("--json", action="store_true", help="output as JSON")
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
    print(f"{len(rows)} experiment arms in total (imgsz={IMGSZ}, tau pixel budget={TAU_PX:.0f}px):\n")
    width = max(len(r[0]) for r in rows)
    for name, kind, desc in rows:
        print(f"  {name:<{width}}  [{kind:5}]  {desc}")


if __name__ == "__main__":
    main()
