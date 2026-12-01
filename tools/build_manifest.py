#!/usr/bin/env python3
"""从已归档的 run 目录重建 manifest.json —— 训练进程被中断时补档案用。

用途
----
`run_experiment.py` 在训练与评测**全部跑完**后才写 manifest.json。若中途被
看门狗停掉(或会话中断), run 目录里就只有 args.yaml / results.csv, 缺少
"这次跑的是哪组超参、在什么环境跑的"这份固化记录。

本脚本从归档里已有的 args.yaml + results.csv 反推出等价的 manifest,
字段与 run_experiment.py 写出的保持一致, 便于横向对比时统一读取。

输入 / 输出
-----------
输入 : --run  run 目录(含 stage1/ stage2/ 与各自的 args.yaml、results.csv)
输出 : <run>/manifest.json

示例
----
    python3 tools/build_manifest.py --run analysis/runs/retr0/baseline__20261201-162557
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from datetime import datetime

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def git(*args: str) -> str:
    try:
        return subprocess.run(["git", "-C", REPO, *args], capture_output=True,
                              text=True, timeout=20).stdout.strip()
    except Exception:
        return ""


def read_args_yaml(path: str) -> dict:
    """极简 YAML 读取 —— args.yaml 是 ultralytics 写的扁平 key: value。"""
    out = {}
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8") as f:
        for line in f:
            if ":" not in line or line.startswith("#"):
                continue
            k, _, v = line.partition(":")
            k, v = k.strip(), v.strip()
            if v in ("null", "None", ""):
                out[k] = None
                continue
            try:
                out[k] = int(v)
            except ValueError:
                try:
                    out[k] = float(v)
                except ValueError:
                    out[k] = v
    return out


def last_row_time(results_csv: str) -> float:
    """取 results.csv **最后一行**的 time 列 = 该阶段的总训练耗时。

    注意: 不能用最佳行的 time —— 那是"跑到最佳 epoch 时"的时间,
    early stopping 提前结束时两者不等(实测 stage2: 最佳行 205.5s, 总耗时 376.5s)。
    """
    if not os.path.exists(results_csv):
        return 0.0
    with open(results_csv, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return 0.0
    try:
        return float(rows[-1].get("time") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def best_row(results_csv: str) -> dict:
    """取 mAP50-95 最大的一行。"""
    if not os.path.exists(results_csv):
        return {}
    with open(results_csv, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {}

    def score(r):
        for k in ("metrics/mAP50-95(B)", "metrics/mAP50-95", "metrics/mAP50(B)"):
            try:
                return float(r.get(k) or 0)
            except ValueError:
                continue
        return 0.0

    best = max(rows, key=score)
    out = {"epochs_run": len(rows)}
    for k, v in best.items():
        try:
            out[k] = float(v)
        except (TypeError, ValueError):
            out[k] = v
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="从归档重建 manifest.json")
    ap.add_argument("--run", required=True, help="run 目录")
    ap.add_argument("--member", default="", help="成员标识(默认从目录名推断)")
    ap.add_argument("--arm", default="", help="实验臂名(默认从目录名推断)")
    args = ap.parse_args()

    run = os.path.abspath(args.run)
    name = os.path.basename(run)
    arm = args.arm or name.split("__")[0]
    member = args.member or os.path.basename(os.path.dirname(run))

    stages = []
    for stage in ("stage1", "stage2"):
        sd = os.path.join(run, stage)
        if not os.path.isdir(sd):
            continue
        ya = read_args_yaml(os.path.join(sd, "args.yaml"))
        stages.append({
            "stage": stage,
            "model_in": ya.get("model"),
            "args": ya,
            "run_dir": os.path.relpath(sd, REPO),
            "elapsed_sec": round(last_row_time(os.path.join(sd, "results.csv")), 1),
            "best": best_row(os.path.join(sd, "results.csv")),
        })

    manifest = {
        "arm": arm,
        "member": member,
        "reconstructed": True,
        "note": "由 tools/build_manifest.py 从归档重建(原训练进程被看门狗中断, 未能写出 manifest)",
        "rebuilt_at": datetime.now().isoformat(timespec="seconds"),
        "env": {
            "python": sys.version.split()[0],
            "torch": None, "cuda_available": None, "gpu": None, "ultralytics": None,
        },
        "git": {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))},
        "stages": stages,
    }
    try:
        import torch
        manifest["env"]["torch"] = torch.__version__
        manifest["env"]["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            manifest["env"]["gpu"] = torch.cuda.get_device_name(0)
    except Exception:
        pass
    try:
        import ultralytics
        manifest["env"]["ultralytics"] = ultralytics.__version__
    except Exception:
        pass

    out = os.path.join(run, "manifest.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    print(f"manifest 已重建: {os.path.relpath(out, REPO)}")
    print(f"  阶段: {[s['stage'] for s in stages]}")
    for s in stages:
        b = s["best"]
        print(f"  {s['stage']}: epochs={b.get('epochs_run')} "
              f"mAP50={b.get('metrics/mAP50(B)')} mAP50-95={b.get('metrics/mAP50-95(B)')}")


if __name__ == "__main__":
    main()
