#!/usr/bin/env python3
"""DeskCheck 训练执行器 —— 跑一个实验臂并把产物按规范归档。

用途
----
把 docs/progress/task2/ 里的训练方案变成**一条命令**:
    python3 tools/run_experiment.py --arm baseline --member li

产物落盘规范(三人共用, 横向对比的目录结构必须一致)
--------------------------------------------------
    analysis/runs/<成员>/<臂名>__<时间戳>/
        manifest.json      环境 + git commit + 逐阶段完整超参 + 最佳指标
        stage1/            ultralytics 原生输出(args.yaml / results.csv / weights/)
        stage2/
        eval_val.csv       本臂在 val 上的评测表(可选 --eval)
        eval_test.csv      本臂在 test 上的评测表(可选 --eval)
        preds_val.csv      预测明细(可选 --eval), 可交给离线评测脚本复算

为什么不用 ultralytics 自带的多 run 管理
----------------------------------------
ultralytics 每次 train 会自己建 `project/name` 目录, 多人多臂混在一起后
很难回答"这次跑的是哪组超参、在什么环境跑的"。这里统一收口到
`analysis/runs/<成员>/<臂名>__<时间戳>/`, 并写 manifest.json 固化全部条件。

输入 / 输出
-----------
输入 : --arm 指定实验臂(见 tools/train_arms.py)
输出 : analysis/runs/<成员>/<臂名>__<时间戳>/ 目录 + manifest.json

示例
----
    python3 tools/run_experiment.py --list
    python3 tools/run_experiment.py --arm baseline --member li --dry-run
    python3 tools/run_experiment.py --arm baseline --member li --eval
    python3 tools/run_experiment.py --arm baseline --member li --epochs 3   # 冒烟
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from train_arms import ARMS, BASE_MODEL, arm_stages, build_stage_args  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS_ROOT = os.path.join(REPO, "analysis", "runs")

# ----------------------------------------------------------------- 启动方式
# Python 3.14 起, Linux 上 multiprocessing 默认启动方式由 fork 改成 forkserver。
# forkserver 的子进程会**重新导入 __main__**, 于是 torch 的 DataLoader worker
# 在本项目下起不来, 报 `ConnectionResetError: [Errno 104] Connection reset by peer`
# (实测: 训练进程在第一个 epoch 就死掉)。
# 固定回 fork —— 与 Python 3.13 及以前一致, 且 fork 不复制 cache='ram' 的大数组。
try:
    import multiprocessing as mp

    mp.set_start_method("fork", force=True)
except Exception:                                    # pragma: no cover - 极端环境
    pass


# ----------------------------------------------------------------- 环境快照

def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", "-C", REPO, *args], capture_output=True,
                              text=True, timeout=20).stdout.strip()
    except Exception:
        return ""


def env_snapshot() -> dict:
    """记录环境, 三人对比时用于排除版本/硬件差异。"""
    snap = {"python": sys.version.split()[0]}
    try:
        import torch
        snap["torch"] = torch.__version__
        snap["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            snap["gpu"] = torch.cuda.get_device_name(0)
    except Exception as e:                                   # 没装 torch 时也要能跑 dry-run
        snap["torch"] = f"<未安装: {e}>"
    try:
        import ultralytics
        snap["ultralytics"] = ultralytics.__version__
    except Exception as e:
        snap["ultralytics"] = f"<未安装: {e}>"
    return snap


def count_images(list_path: str) -> int:
    if not os.path.exists(list_path):
        return 0
    with open(list_path, encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def mem_available_mb() -> int:
    """读 /proc/meminfo 的 MemAvailable(MB)。拿不到返回 -1。"""
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) // 1024
    except OSError:
        pass
    return -1


# ----------------------------------------------------------------- 训练

def train_stage(stage: str, model_in: str, args: dict, run_dir: str,
                data_yaml: str, trainer=None) -> dict:
    """跑一个训练阶段, 返回该阶段的摘要。

    trainer 非空时使用自定义 Trainer(如按模块分层的 LayerwiseDetectionTrainer)。
    """
    from ultralytics import YOLO

    os.makedirs(os.path.dirname(run_dir), exist_ok=True)
    t0 = time.time()
    model = YOLO(model_in)
    extra = {"trainer": trainer} if trainer is not None else {}
    model.train(data=data_yaml,
                project=os.path.dirname(run_dir),
                name=os.path.basename(run_dir),
                exist_ok=True,
                verbose=False,
                **extra,
                **args)
    elapsed = time.time() - t0
    return {"stage": stage, "model_in": model_in, "args": args,
            "run_dir": os.path.relpath(run_dir, REPO),
            "elapsed_sec": round(elapsed, 1),
            "best": read_best_metrics(os.path.join(run_dir, "results.csv"))}


def read_best_metrics(results_csv: str) -> dict:
    """从 results.csv 里取最佳 mAP 行(按 mAP50-95 最大)。"""
    if not os.path.exists(results_csv):
        return {}
    with open(results_csv, encoding="utf-8") as f:
        lines = [l for l in f if l.strip()]
    if len(lines) < 2:
        return {}
    header = [h.strip() for h in lines[0].split(",")]
    rows = [[v.strip() for v in l.split(",")] for l in lines[1:]]

    def pick(row, key):
        for h, v in zip(header, row):
            if h.strip() == key:
                try:
                    return float(v)
                except ValueError:
                    return None
        return None

    def score(row):
        for k in ("metrics/mAP50-95(B)", "metrics/mAP50-95", "metrics/mAP50(B)"):
            v = pick(row, k)
            if v is not None:
                return v
        return 0.0

    best = max(rows, key=score)
    out = {"epochs_run": len(rows)}
    for h, v in zip(header, best):
        try:
            out[h.strip()] = float(v)
        except ValueError:
            out[h.strip()] = v
    return out


# ----------------------------------------------------------------- 主流程

def main() -> None:
    ap = argparse.ArgumentParser(description="跑一个 DeskCheck 训练实验臂并归档")
    ap.add_argument("--arm", help="实验臂名(见 tools/train_arms.py --list)")
    ap.add_argument("--member", default=os.environ.get("DESKCHECK_MEMBER", "local"),
                    help="成员标识, 归档到 analysis/runs/<member>/")
    ap.add_argument("--dry-run", action="store_true", help="只打印将要执行的内容, 不训练")
    ap.add_argument("--eval", action="store_true", help="训练完自动评测 val 与 test")
    ap.add_argument("--epochs", type=int, help="覆盖 epoch 数(冒烟测试用)")
    ap.add_argument("--device", default=None, help="CUDA 设备, 如 0 或 cpu")
    ap.add_argument("--workers", type=int,
                    help="覆盖 DataLoader 进程数(默认取 train_arms.BASE 的 0)。"
                         "worker>0 会让 cache='ram' 的数组写时复制, 在 8GB 内存的机器上有"
                         "把 WSL 内存吃干、拖垮终端的风险, 见 tools/train_arms.py 注释")
    ap.add_argument("--set", action="append", default=[],
                    help="额外覆盖超参, 形如 --set imgsz=960 (可重复)")
    ap.add_argument("--tag", default="", help="附加到归档目录名的标记")
    args = ap.parse_args()

    if not args.arm:
        ap.error("必须给 --arm (或先用 --list 查看)")
    if args.arm not in ARMS:
        ap.error(f"未知实验臂: {args.arm}; 可用: {', '.join(ARMS)}")

    arm = ARMS[args.arm]
    if arm["kind"] != "train":
        ap.error(f"{args.arm} 是评测型臂, 请用 tools/eval_detector.py")

    # 解析命令行覆盖
    extra = {}
    for kv in args.set:
        if "=" not in kv:
            ap.error(f"--set 需要 key=value 形式: {kv}")
        k, v = kv.split("=", 1)
        try:
            v = int(v)
        except ValueError:
            try:
                v = float(v)
            except ValueError:
                pass
        extra[k] = v
    if args.epochs is not None:
        extra["epochs"] = args.epochs
    if args.device is not None:
        extra["device"] = args.device
    if args.workers is not None:
        extra["workers"] = args.workers

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    tag = f"_{args.tag}" if args.tag else ""
    out_dir = os.path.join(RUNS_ROOT, args.member, f"{args.arm}__{stamp}{tag}")

    stages = arm_stages(args.arm)
    plan = []
    for st in stages:
        plan.append((st, build_stage_args(args.arm, st, extra)))

    print(f"实验臂 : {args.arm}  ({arm['desc']})")
    print(f"归档   : {os.path.relpath(out_dir, REPO)}")
    print(f"阶段   : {' -> '.join(stages)}")
    for st, kv in plan:
        print(f"  {st}: epochs={kv['epochs']} imgsz={kv['imgsz']} batch={kv['batch']} "
              f"lr0={kv['lr0']} freeze={kv['freeze']} nbs={kv['nbs']} scale={kv['scale']}")
    if arm.get("train_subset"):
        print(f"  训练子集: {arm['train_subset']}")
    avail = mem_available_mb()
    if avail >= 0:
        print(f"  内存预检: MemAvailable={avail}MB (workers={plan[0][1]['workers']})")
        if avail < 2048:
            print("  [!] 可用内存不足 2GB, 建议先关掉其他大程序, 否则可能触发 OOM")

    if args.dry_run:
        print("\n[dry-run] 未实际训练。去掉 --dry-run 即可执行。")
        return

    # 训练子集: 生成临时 data.yaml 指向子集
    data_yaml = os.path.join(REPO, "data.yaml")
    tmp_data_yaml = None
    if arm.get("train_subset"):
        sub = os.path.join(REPO, arm["train_subset"])
        if not os.path.exists(sub):
            ap.error(f"训练子集不存在: {sub}; 先跑 python3 tools/make_subsets.py")
        tmp_data_yaml = os.path.join(out_dir, "data_subset.yaml")
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(REPO, "data.yaml"), encoding="utf-8") as f:
            body = f.read()
        body = body.replace("train: ../splits/train.txt", f"train: {sub}")
        with open(tmp_data_yaml, "w", encoding="utf-8") as f:
            f.write(body)

    manifest = {
        "arm": args.arm,
        "desc": arm["desc"],
        "tags": arm.get("tags", []),
        "member": args.member,
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "argv": sys.argv,
        "env": env_snapshot(),
        "git": {"commit": _git("rev-parse", "HEAD"), "dirty": bool(_git("status", "--porcelain"))},
        "data": {
            "data_yaml": os.path.relpath(tmp_data_yaml or data_yaml, REPO),
            "n_train": count_images(os.path.join(REPO, "splits", "train.txt")),
            "n_val": count_images(os.path.join(REPO, "splits", "val.txt")),
            "n_test": count_images(os.path.join(REPO, "splits", "test.txt")),
            "train_subset": arm.get("train_subset"),
        },
        "stages": [],
    }

    model_in = os.path.join(REPO, BASE_MODEL)
    data_yaml_used = tmp_data_yaml or data_yaml
    lw_stage = arm.get("layerwise_stage", "stage2")
    for st, kv in plan:
        run_dir = os.path.join(out_dir, st)
        print(f"\n>>> 阶段 {st} 开始 (model={model_in}, data={os.path.relpath(data_yaml_used, REPO)})")
        # stage1 的模型来自 COCO 权重; stage2 来自 stage1 的 best.pt。
        # 单阶段臂(abl_onestage / lw_*)没有 stage1, 模型保持 COCO 权重。
        if st == "stage2" and os.path.isdir(os.path.join(out_dir, "stage1")):
            best = os.path.join(out_dir, "stage1", "weights", "best.pt")
            if not os.path.exists(best):
                ap.error(f"找不到阶段1权重: {best}")
            model_in = best
        # 分层学习率 / 分组权重衰减: 只在指定阶段启用, 其余阶段与基线完全一致
        trainer = None
        if arm.get("layerwise") and st == lw_stage:
            from train_layerwise import configure, make_trainer_class
            configure(**arm["layerwise"])
            # 逐 epoch 落盘各分组实际 lr —— 实测证明 warmup/调度后倍率仍然存在
            configure(lr_log=os.path.join(out_dir, "lr_by_group.csv"))
            trainer = make_trainer_class()
            print(f"    分层设置: {arm['layerwise']}  (阶段 {st})")
            print(f"    各组 lr 日志: {os.path.relpath(os.path.join(out_dir, 'lr_by_group.csv'), REPO)}")
            manifest["layerwise"] = {"stage": st, "config": arm["layerwise"]}
        summary = train_stage(st, model_in, kv, run_dir, data_yaml_used, trainer=trainer)
        manifest["stages"].append(summary)
        print(f"<<< 阶段 {st} 完成, 用时 {summary['elapsed_sec']}s")
        print(f"    最佳 mAP50-95={summary['best'].get('metrics/mAP50-95(B)')} "
              f"mAP50={summary['best'].get('metrics/mAP50(B)')}")

    # 评测(可选)
    if args.eval:
        best_pt = os.path.join(out_dir, "stage2", "weights", "best.pt")
        if os.path.exists(best_pt):
            # 评测的 imgsz 必须与训练一致, 否则小目标指标不可比
            eval_imgsz = plan[-1][1]["imgsz"]
            for split in ("val", "test"):
                out_csv = os.path.join(out_dir, f"eval_{split}.csv")
                cmd = [sys.executable, os.path.join(REPO, "tools", "eval_detector.py"),
                       "--model", best_pt, "--split", split, "--out", out_csv,
                       "--imgsz", str(eval_imgsz),
                       "--save-preds", os.path.join(out_dir, f"preds_{split}.csv"),
                       "--run-name", f"{args.arm}__{args.member}__{split}"]
                print(f"\n>>> 评测 {split}: {' '.join(cmd)}")
                subprocess.run(cmd, check=True, cwd=REPO)

    manifest["finished_at"] = datetime.now().isoformat(timespec="seconds")
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    print(f"\n归档完成: {os.path.relpath(out_dir, REPO)}")


if __name__ == "__main__":
    main()
