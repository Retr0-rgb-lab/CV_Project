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


def read_imgsz(run_dir: str, default: int = 1280) -> int:
    """从归档的 args.yaml 里读训练用的 imgsz(评测必须与训练一致)。"""
    p = os.path.join(run_dir, "stage2", "args.yaml")
    if os.path.exists(p):
        try:
            import yaml
            with open(p, encoding="utf-8") as f:
                v = yaml.safe_load(f)
            if isinstance(v, dict) and v.get("imgsz"):
                return int(v["imgsz"])
        except Exception:
            pass
    return default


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
                    help="训练结束后评测 val 与 test(检测层 + 状态层)。"
                         "评测在训练进程退出后单独启动, 避免看门狗在评测阶段误杀")
    ap.add_argument("--app-conf", type=float, default=0.25,
                    help="状态级评测的应用置信度阈值(默认 0.25)")
    ap.add_argument("--follow", action="store_true", help="训练结束后把日志尾部打印出来")
    args = ap.parse_args()

    python = sys.executable
    cmd = [python, os.path.join(REPO, "tools", "run_experiment.py"),
           "--arm", args.arm, "--member", args.member]
    if args.epochs is not None:
        cmd += ["--epochs", str(args.epochs)]
    if args.workers is not None:
        cmd += ["--workers", str(args.workers)]
    # 注意: **不**把 --eval 传给 run_experiment.py。
    # 评测在训练进程尾声进行时, 内存会正常地掉到 ~984MB, 低于看门狗阈值 ->
    # 训练会被误杀(2026-12-01 已发生过一次)。改成: 训练进程退出、看门狗随之结束后,
    # 再由本脚本单独启动评测进程 —— 那时已经没有看门狗在盯着了。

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

    # 把宿主日志复制进本次 run 的归档目录, 便于事后回溯。
    # 注意排除 "__host_" 开头的目录 —— 那是本脚本自己建的日志目录, 里面没有 stage*/weights。
    run_dirs = sorted(
        (os.path.join(RUNS_ROOT, args.member, d)
         for d in os.listdir(os.path.join(RUNS_ROOT, args.member))
         if d.startswith(args.arm + "__") and "__host_" not in d),
        key=os.path.getmtime)
    if not run_dirs:
        print("找不到本次 run 的归档目录, 评测跳过")
        return
    run_dir = run_dirs[-1]
    shutil.copy2(log_path, os.path.join(run_dir, "train_host.log"))
    print(f"宿主日志已复制到: {os.path.relpath(os.path.join(run_dir, 'train_host.log'), REPO)}")

    # ---- 训练结束后再评测(此时看门狗已退出, 不会再误杀) ----
    if args.eval:
        best_pt = os.path.join(run_dir, "stage2", "weights", "best.pt")
        if not os.path.exists(best_pt):
            print(f"找不到权重 {best_pt}, 评测跳过")
            return
        imgsz = read_imgsz(run_dir)
        print(f"\n>>> 评测开始 (imgsz={imgsz})")
        for split in ("val", "test"):
            cmd = [python, os.path.join(REPO, "tools", "eval_detector.py"),
                   "--model", best_pt, "--split", split,
                   "--out", os.path.join(run_dir, f"eval_{split}.csv"),
                   "--imgsz", str(imgsz),
                   "--save-preds", os.path.join(run_dir, f"preds_{split}.csv"),
                   "--run-name", f"{args.arm}__{args.member}__{split}"]
            print(f">>> 检测层 {split}")
            subprocess.run(cmd, cwd=REPO, check=False)
        # 状态层: 检测层与状态层用同一份预测明细, 保证口径一致
        cmd = [python, os.path.join(REPO, "tools", "eval_states.py"),
               "--split", "val", "test",
               "--pred-csv", os.path.join(run_dir, "preds_val.csv"),
               "--pred-csv", os.path.join(run_dir, "preds_test.csv"),
               "--app-conf", str(args.app_conf),
               "--out", os.path.join(run_dir, "states_valtest.csv"),
               "--errors-out", os.path.join(run_dir, "state_errors_valtest.csv"),
               "--json", os.path.join(run_dir, "states_valtest.json")]
        print(">>> 状态层 val+test")
        subprocess.run(cmd, cwd=REPO, check=False)
        print(">>> 评测完成")

    if args.follow:
        with open(log_path, encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
        print("--- 日志尾部 ---")
        for line in lines[-40:]:
            print(line, end="")


if __name__ == "__main__":
    main()
