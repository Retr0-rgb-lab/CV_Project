#!/usr/bin/env python3
"""DeskCheck 后台训练启动器 —— 让训练与终端解耦, 并内置内存看门狗。

为什么需要它
------------
1. **终端死机**: WSL2 的内存上限只有 ~8GB(hv_balloon: 8078MB), 且与 WSLg 的
   Xwayland 共享同一块内存。训练把内存吃干时, 内核会先让 Xwayland 分配失败
   (dmesg: "Xwayland: page allocation failure"), 表现为终端整机卡死。
   本脚本盯住 MemAvailable, 一旦低于阈值就优雅地停掉训练, 把终端保住。
2. **前台训练被会话打断**: 用 setsid 让训练进入独立进程组, 关掉终端/断开
   SSH 都不影响训练; 日志落盘, 随时 tail。

输入 / 输出
-----------
输入 : --arm 实验臂(见 tools/train_arms.py --list)
输出 : analysis/runs/<成员>/<臂名>__<时间戳>/train.log 与 train.pid

示例
----
    python3 tools/train_detached.py --arm baseline --member li
    python3 tools/train_detached.py --arm baseline --member li --follow   # 前台跟随日志
"""
from __future__ import annotations

import argparse
import os
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS_ROOT = os.path.join(REPO, "analysis", "runs")


def mem_available_mb() -> int:
    """读 /proc/meminfo 的 MemAvailable(MB); 拿不到返回 -1。"""
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) // 1024
    except OSError:
        pass
    return -1


def main() -> None:
    ap = argparse.ArgumentParser(description="后台跑一个 DeskCheck 实验臂(带内存看门狗)")
    ap.add_argument("--arm", required=True, help="实验臂名(见 tools/train_arms.py --list)")
    ap.add_argument("--member", default=os.environ.get("DESKCHECK_MEMBER", "local"),
                    help="成员标识, 归档到 analysis/runs/<member>/")
    ap.add_argument("--epochs", type=int, help="覆盖 epoch 数(冒烟测试用)")
    ap.add_argument("--workers", type=int, help="覆盖 DataLoader 进程数")
    ap.add_argument("--threshold-mb", type=int, default=1200,
                    help="MemAvailable 低于该值即停掉训练(默认 1200)。"
                         "取值参考: 复现崩溃时 MemAvailable 跌到 0.20GB 时 Xwayland 才开始"
                         "分配失败, 1200MB 留了足够缓冲; 调太高会误杀正常的评测阶段")
    ap.add_argument("--poll", type=int, default=5, help="看门狗轮询间隔秒")
    ap.add_argument("--consecutive", type=int, default=3,
                    help="连续几次低于阈值才动手(默认 3, 避免瞬时抖动误杀)")
    ap.add_argument("--eval", action="store_true",
                    help="训练完自动评测 val 与 test(与 run_experiment.py --eval 同义)")
    ap.add_argument("--follow", action="store_true", help="训练结束后把日志尾部打印出来")
    args = ap.parse_args()

    python = sys.executable
    cmd = [python, os.path.join(REPO, "tools", "run_experiment.py"),
           "--arm", args.arm, "--member", args.member]
    if args.epochs is not None:
        cmd += ["--epochs", str(args.epochs)]
    if args.workers is not None:
        cmd += ["--workers", str(args.workers)]
    if args.eval:
        cmd += ["--eval"]

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = os.path.join(RUNS_ROOT, args.member, f"{args.arm}__host_{stamp}")
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, "train.log")
    pid_path = os.path.join(out_dir, "train.pid")

    print(f"实验臂 : {args.arm}")
    print(f"日志   : {os.path.relpath(log_path, REPO)}")
    print(f"PID 文件: {os.path.relpath(pid_path, REPO)}")
    print(f"看门狗 : MemAvailable < {args.threshold_mb}MB 连续 {args.consecutive} 次则停训")
    print("停止训练: kill $(cat " + os.path.relpath(pid_path, REPO) + ")\n")

    with open(log_path, "w", encoding="utf-8") as log:
        # start_new_session=True -> 独立进程组, 终端关掉也不影响训练
        proc = subprocess.Popen(cmd, cwd=REPO, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)
    with open(pid_path, "w", encoding="utf-8") as f:
        f.write(str(proc.pid))

    t0 = time.time()
    low = 0
    while True:
        rc = proc.poll()
        if rc is not None:
            break
        avail = mem_available_mb()
        if avail >= 0 and avail < args.threshold_mb:
            low += 1
            print(f"[{int(time.time()-t0):>5}s] MemAvailable={avail}MB 偏低 ({low}/{args.consecutive})",
                  flush=True)
            if low >= args.consecutive:
                print(f"[{int(time.time()-t0):>5}s] 触发看门狗: 停掉训练进程组 {proc.pid}", flush=True)
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                    time.sleep(5)
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
                rc = proc.returncode if proc.returncode is not None else -9
                break
        else:
            if low:
                print(f"[{int(time.time()-t0):>5}s] 内存恢复正常, 解除告警", flush=True)
            low = 0
        time.sleep(args.poll)

    print(f"\n训练结束, 退出码={rc}, 用时 {int(time.time()-t0)}s")

    # 把宿主日志复制进本次 run 的归档目录, 便于事后回溯(归档目录名带时间戳, 这里取最新的一个)
    run_dirs = sorted(
        (os.path.join(RUNS_ROOT, args.member, d)
         for d in os.listdir(os.path.join(RUNS_ROOT, args.member))
         if d.startswith(args.arm + "__")),
        key=os.path.getmtime)
    if run_dirs:
        dst = os.path.join(run_dirs[-1], "train_host.log")
        shutil.copy2(log_path, dst)
        print(f"宿主日志已复制到: {os.path.relpath(dst, REPO)}")

    if args.follow:
        with open(log_path, encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
        print("--- 日志尾部 ---")
        for line in lines[-40:]:
            print(line, end="")


if __name__ == "__main__":
    main()
