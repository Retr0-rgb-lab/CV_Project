#!/usr/bin/env python3
"""DeskCheck training runner - run one experiment arm and archive the artifacts per spec.

Purpose
------
Turn the training plan in docs/progress/task2/ into **one command**:
    python3 tools/run_experiment.py --arm baseline --member li

Artifact layout spec (shared by the three members; the directory structure must be identical for cross-comparison)
--------------------------------------------------
    analysis/runs/<member>/<arm>__<timestamp>/
        manifest.json      environment + git commit + full per-stage hyperparameters + best metrics
        stage1/            native ultralytics output (args.yaml / results.csv / weights/)
        stage2/
        eval_val.csv       evaluation table of this arm on val (optional --eval)
        eval_test.csv      evaluation table of this arm on test (optional --eval)
        preds_val.csv      prediction details (optional --eval), can be handed to the offline evaluation script to recompute

Why not use ultralytics' own multi-run management
----------------------------------------
ultralytics creates its own `project/name` directory on every train call; with several
members and arms mixed together it is hard to answer "which hyperparameter set was this
run using, and in which environment". Here everything is funneled into
`analysis/runs/<member>/<arm>__<timestamp>/`, and manifest.json freezes all conditions.

Input / Output
-----------
Input : --arm experiment arm name (see tools/train_arms.py)
Output : analysis/runs/<member>/<arm>__<timestamp>/ directory + manifest.json

Examples
----
    python3 tools/run_experiment.py --list
    python3 tools/run_experiment.py --arm baseline --member li --dry-run
    python3 tools/run_experiment.py --arm baseline --member li --eval
    python3 tools/run_experiment.py --arm baseline --member li --epochs 3   # smoke test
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

# ----------------------------------------------------------------- start method
# Since Python 3.14 the default multiprocessing start method on Linux changed from
# fork to forkserver. A forkserver child process **re-imports __main__**, so the
# torch DataLoader workers fail to start in this project and raise
# `ConnectionResetError: [Errno 104] Connection reset by peer`
# (measured: the training process dies in the very first epoch).
# Force fork again - same as Python 3.13 and earlier, and fork does not copy the
# large cache='ram' arrays.
try:
    import multiprocessing as mp

    mp.set_start_method("fork", force=True)
except Exception:                                    # pragma: no cover - extreme environment
    pass


# ----------------------------------------------------------------- environment snapshot

def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", "-C", REPO, *args], capture_output=True,
                              text=True, timeout=20).stdout.strip()
    except Exception:
        return ""


def env_snapshot() -> dict:
    """Record the environment; used to rule out version/hardware differences in the three-way comparison."""
    snap = {"python": sys.version.split()[0]}
    try:
        import torch
        snap["torch"] = torch.__version__
        snap["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            snap["gpu"] = torch.cuda.get_device_name(0)
    except Exception as e:                                   # dry-run must still work when torch is not installed
        snap["torch"] = f"<not installed: {e}>"
    try:
        import ultralytics
        snap["ultralytics"] = ultralytics.__version__
    except Exception as e:
        snap["ultralytics"] = f"<not installed: {e}>"
    return snap


def count_images(list_path: str) -> int:
    if not os.path.exists(list_path):
        return 0
    with open(list_path, encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def mem_available_mb() -> int:
    """Read MemAvailable (MB) from /proc/meminfo. Returns -1 when it cannot be read."""
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) // 1024
    except OSError:
        pass
    return -1


# ----------------------------------------------------------------- training

def train_stage(stage: str, model_in: str, args: dict, run_dir: str,
                data_yaml: str, trainer=None) -> dict:
    """Run one training stage and return a summary of that stage.

    When trainer is not None a custom Trainer is used (e.g. the layerwise
    LayerwiseDetectionTrainer).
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
    """Pick the best mAP row from results.csv (largest mAP50-95)."""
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


# ----------------------------------------------------------------- main flow

def main() -> None:
    ap = argparse.ArgumentParser(description="Run one DeskCheck training arm and archive the results")
    ap.add_argument("--arm", help="Experiment arm name (see tools/train_arms.py --list)")
    ap.add_argument("--member", default=os.environ.get("DESKCHECK_MEMBER", "local"),
                    help="Member identifier; archived under analysis/runs/<member>/")
    ap.add_argument("--dry-run", action="store_true", help="Only print what would be executed; no training")
    ap.add_argument("--eval", action="store_true", help="Evaluate val and test automatically after training")
    ap.add_argument("--epochs", type=int, help="Override the number of epochs (for smoke tests)")
    ap.add_argument("--device", default=None, help="CUDA device, e.g. 0 or cpu")
    ap.add_argument("--workers", type=int,
                    help="Override the DataLoader worker count (default: 0 from train_arms.BASE). "
                         "worker>0 makes the cache='ram' arrays copy-on-write, which can exhaust "
                         "the WSL memory on an 8GB machine and hang the terminal; "
                         "see the comment in tools/train_arms.py")
    ap.add_argument("--set", action="append", default=[],
                    help="Extra hyperparameter overrides, e.g. --set imgsz=960 (repeatable)")
    ap.add_argument("--tag", default="", help="Optional tag appended to the archive directory name")
    args = ap.parse_args()

    if not args.arm:
        ap.error("--arm is required (use --list to see the available arms)")
    if args.arm not in ARMS:
        ap.error(f"Unknown arm: {args.arm}; available: {', '.join(ARMS)}")

    arm = ARMS[args.arm]
    if arm["kind"] != "train":
        ap.error(f"{args.arm} is an evaluation-only arm; use tools/eval_detector.py")

    # Parse the command-line overrides
    extra = {}
    for kv in args.set:
        if "=" not in kv:
            ap.error(f"--set requires key=value form: {kv}")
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

    print(f"arm      : {args.arm}  ({arm['desc']})")
    print(f"archive  : {os.path.relpath(out_dir, REPO)}")
    print(f"stages   : {' -> '.join(stages)}")
    for st, kv in plan:
        print(f"  {st}: epochs={kv['epochs']} imgsz={kv['imgsz']} batch={kv['batch']} "
              f"lr0={kv['lr0']} freeze={kv['freeze']} nbs={kv['nbs']} scale={kv['scale']}")
    if arm.get("train_subset"):
        print(f"  train subset: {arm['train_subset']}")
    avail = mem_available_mb()
    if avail >= 0:
        print(f"  memory precheck: MemAvailable={avail}MB (workers={plan[0][1]['workers']})")
        if avail < 2048:
            print("  [!] Less than 2GB of memory available; close other heavy programs first, otherwise OOM may be triggered")

    if args.dry_run:
        print("\n[dry-run] No training performed. Drop --dry-run to execute.")
        return

    # Training subset: generate a temporary data.yaml pointing at the subset
    data_yaml = os.path.join(REPO, "data.yaml")
    tmp_data_yaml = None
    if arm.get("train_subset"):
        sub = os.path.join(REPO, arm["train_subset"])
        if not os.path.exists(sub):
            ap.error(f"Training subset does not exist: {sub}; run python3 tools/make_subsets.py first")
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
        print(f"\n>>> stage {st} start (model={model_in}, data={os.path.relpath(data_yaml_used, REPO)})")
        # The stage1 model comes from the COCO weights; stage2 starts from stage1's best.pt.
        # Single-stage arms (abl_onestage / lw_*) have no stage1, so the model stays at the COCO weights.
        if st == "stage2" and os.path.isdir(os.path.join(out_dir, "stage1")):
            best = os.path.join(out_dir, "stage1", "weights", "best.pt")
            if not os.path.exists(best):
                ap.error(f"stage-1 weights not found: {best}")
            model_in = best
        # Layerwise learning rate / grouped weight decay: enabled only in the designated stage,
        # every other stage matches the baseline exactly
        trainer = None
        if arm.get("layerwise") and st == lw_stage:
            from train_layerwise import configure, make_trainer_class
            configure(**arm["layerwise"])
            # Log the actual lr of each group per epoch - measured to prove the multipliers
            # survive warmup and scheduling
            configure(lr_log=os.path.join(out_dir, "lr_by_group.csv"))
            trainer = make_trainer_class()
            print(f"    layerwise config: {arm['layerwise']}  (stage {st})")
            print(f"    per-group lr log: {os.path.relpath(os.path.join(out_dir, 'lr_by_group.csv'), REPO)}")
            manifest["layerwise"] = {"stage": st, "config": arm["layerwise"]}
        summary = train_stage(st, model_in, kv, run_dir, data_yaml_used, trainer=trainer)
        manifest["stages"].append(summary)
        print(f"<<< stage {st} done, elapsed {summary['elapsed_sec']}s")
        print(f"    best mAP50-95={summary['best'].get('metrics/mAP50-95(B)')} "
              f"mAP50={summary['best'].get('metrics/mAP50(B)')}")

    # Evaluation (optional)
    if args.eval:
        best_pt = os.path.join(out_dir, "stage2", "weights", "best.pt")
        if os.path.exists(best_pt):
            # The eval imgsz must match training, otherwise small-object metrics are not comparable
            eval_imgsz = plan[-1][1]["imgsz"]
            for split in ("val", "test"):
                out_csv = os.path.join(out_dir, f"eval_{split}.csv")
                cmd = [sys.executable, os.path.join(REPO, "tools", "eval_detector.py"),
                       "--model", best_pt, "--split", split, "--out", out_csv,
                       "--imgsz", str(eval_imgsz),
                       "--save-preds", os.path.join(out_dir, f"preds_{split}.csv"),
                       "--run-name", f"{args.arm}__{args.member}__{split}"]
                print(f"\n>>> eval {split}: {' '.join(cmd)}")
                subprocess.run(cmd, check=True, cwd=REPO)

    manifest["finished_at"] = datetime.now().isoformat(timespec="seconds")
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    print(f"\nArchive complete: {os.path.relpath(out_dir, REPO)}")


if __name__ == "__main__":
    main()
