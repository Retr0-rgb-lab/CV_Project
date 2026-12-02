#!/usr/bin/env python3
"""DeskCheck background training launcher - decouples training from the terminal and ships with a memory watchdog.

Why it is needed
------------
1. **Terminal freeze**: the WSL2 memory cap is only ~8GB (hv_balloon: 8078MB) and it is shared
   with the Xwayland of WSLg. When training exhausts the memory, the kernel first makes an
   Xwayland allocation fail (dmesg: "Xwayland: page allocation failure"), which shows up as
   the whole terminal freezing.
   This script watches MemAvailable and gracefully stops the training once it drops below the
   threshold, keeping the terminal alive.
2. **Foreground training interrupted by the session**: setsid puts the training into its own
   process group, so closing the terminal / dropping SSH does not stop the training; the log is
   written to disk and can be tailed at any time.

Input / Output
-----------
Input : --arm experiment arm (see tools/train_arms.py --list)
Output : analysis/runs/<member>/<arm>__<timestamp>/train.log and train.pid

Examples
----
    python3 tools/train_detached.py --arm baseline --member li
    python3 tools/train_detached.py --arm baseline --member li --follow   # follow the log in the foreground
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
    """Read MemAvailable (MB) from /proc/meminfo; returns -1 when it cannot be read."""
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) // 1024
    except OSError:
        pass
    return -1


def read_imgsz(run_dir: str, default: int = 1280) -> int:
    """Read the imgsz used for training from the archived args.yaml (the evaluation must match the training)."""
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
    ap = argparse.ArgumentParser(description="Run one DeskCheck arm in the background (with a memory watchdog)")
    ap.add_argument("--arm", required=True, help="Experiment arm name (see tools/train_arms.py --list)")
    ap.add_argument("--member", default=os.environ.get("DESKCHECK_MEMBER", "local"),
                    help="Member identifier; archived under analysis/runs/<member>/")
    ap.add_argument("--epochs", type=int, help="Override the number of epochs (for smoke tests)")
    ap.add_argument("--workers", type=int, help="Override the DataLoader worker count")
    ap.add_argument("--threshold-mb", type=int, default=1200,
                    help="Stop the training once MemAvailable drops below this value (default 1200). "
                         "Reference: when the crash was reproduced, MemAvailable had to fall to "
                         "0.20GB before Xwayland started failing to allocate; 1200MB leaves enough "
                         "buffer. Setting it too high kills a healthy evaluation phase")
    ap.add_argument("--poll", type=int, default=5, help="Watchdog polling interval in seconds")
    ap.add_argument("--consecutive", type=int, default=3,
                    help="How many consecutive low readings are needed before acting (default 3, "
                         "to avoid killing on a transient dip)")
    ap.add_argument("--eval", action="store_true",
                    help="Evaluate val and test after the training finishes (detection layer + state layer). "
                         "The evaluation is started separately once the training process exits, so the "
                         "watchdog cannot kill it during the evaluation phase")
    ap.add_argument("--app-conf", type=float, default=0.25,
                    help="Application confidence threshold of the state-level evaluation (default 0.25)")
    ap.add_argument("--follow", action="store_true", help="Print the tail of the log after the training finishes")
    args = ap.parse_args()

    python = sys.executable
    cmd = [python, os.path.join(REPO, "tools", "run_experiment.py"),
           "--arm", args.arm, "--member", args.member]
    if args.epochs is not None:
        cmd += ["--epochs", str(args.epochs)]
    if args.workers is not None:
        cmd += ["--workers", str(args.workers)]
    # Note: **do not** pass --eval to run_experiment.py.
    # When the evaluation runs at the tail of the training process, the memory normally
    # falls to ~984MB, below the watchdog threshold -> the training would be killed by
    # mistake (this already happened once on 2026-12-01). Changed to: after the training
    # process exits and the watchdog stops with it, this script starts the evaluation
    # process separately - no watchdog is watching any more.

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = os.path.join(RUNS_ROOT, args.member, f"{args.arm}__host_{stamp}")
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, "train.log")
    pid_path = os.path.join(out_dir, "train.pid")

    print(f"arm      : {args.arm}")
    print(f"log      : {os.path.relpath(log_path, REPO)}")
    print(f"PID file : {os.path.relpath(pid_path, REPO)}")
    print(f"watchdog : MemAvailable < {args.threshold_mb}MB stops the training after {args.consecutive} consecutive readings")
    print("Stop the training: kill $(cat " + os.path.relpath(pid_path, REPO) + ")\n")

    with open(log_path, "w", encoding="utf-8") as log:
        # start_new_session=True -> its own process group, the training survives a closed terminal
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
            print(f"[{int(time.time()-t0):>5}s] MemAvailable={avail}MB is low ({low}/{args.consecutive})",
                  flush=True)
            if low >= args.consecutive:
                print(f"[{int(time.time()-t0):>5}s] watchdog triggered: stopping the training process group {proc.pid}", flush=True)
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
                print(f"[{int(time.time()-t0):>5}s] memory recovered, clearing the alert", flush=True)
            low = 0
        time.sleep(args.poll)

    print(f"\nTraining finished, exit code={rc}, elapsed {int(time.time()-t0)}s")

    # Copy the host log into the archive directory of this run, for later tracing.
    # Note: exclude the directories starting with "__host_" - that is the log directory
    # this script creates itself and it holds no stage*/weights.
    run_dirs = sorted(
        (os.path.join(RUNS_ROOT, args.member, d)
         for d in os.listdir(os.path.join(RUNS_ROOT, args.member))
         if d.startswith(args.arm + "__") and "__host_" not in d),
        key=os.path.getmtime)
    if not run_dirs:
        print("Archive directory of this run not found, skipping the evaluation")
        return
    run_dir = run_dirs[-1]
    shutil.copy2(log_path, os.path.join(run_dir, "train_host.log"))
    print(f"Host log copied to: {os.path.relpath(os.path.join(run_dir, 'train_host.log'), REPO)}")

    # ---- Evaluate only after the training finished (the watchdog has exited by then, it cannot kill anything) ----
    if args.eval:
        best_pt = os.path.join(run_dir, "stage2", "weights", "best.pt")
        if not os.path.exists(best_pt):
            print(f"Weights {best_pt} not found, skipping the evaluation")
            return
        imgsz = read_imgsz(run_dir)
        print(f"\n>>> evaluation start (imgsz={imgsz})")
        for split in ("val", "test"):
            cmd = [python, os.path.join(REPO, "tools", "eval_detector.py"),
                   "--model", best_pt, "--split", split,
                   "--out", os.path.join(run_dir, f"eval_{split}.csv"),
                   "--imgsz", str(imgsz),
                   "--save-preds", os.path.join(run_dir, f"preds_{split}.csv"),
                   "--run-name", f"{args.arm}__{args.member}__{split}"]
            print(f">>> detection layer {split}")
            subprocess.run(cmd, cwd=REPO, check=False)
        # State layer: the detection layer and the state layer use the same prediction
        # details, so the criteria stay consistent
        cmd = [python, os.path.join(REPO, "tools", "eval_states.py"),
               "--split", "val", "test",
               "--pred-csv", os.path.join(run_dir, "preds_val.csv"),
               "--pred-csv", os.path.join(run_dir, "preds_test.csv"),
               "--app-conf", str(args.app_conf),
               "--out", os.path.join(run_dir, "states_valtest.csv"),
               "--errors-out", os.path.join(run_dir, "state_errors_valtest.csv"),
               "--json", os.path.join(run_dir, "states_valtest.json")]
        print(">>> state layer val+test")
        subprocess.run(cmd, cwd=REPO, check=False)
        print(">>> evaluation done")

    if args.follow:
        with open(log_path, encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
        print("--- log tail ---")
        for line in lines[-40:]:
            print(line, end="")


if __name__ == "__main__":
    main()
