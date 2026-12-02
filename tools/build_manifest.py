#!/usr/bin/env python3
"""Rebuild manifest.json from an archived run directory - used to backfill the record when the training was interrupted.

Purpose
----
`run_experiment.py` writes manifest.json only after training **and** evaluation have
fully finished. If it is interrupted in between (stopped by the watchdog, or the session
drops), the run directory only holds args.yaml / results.csv and lacks the frozen record
of "which hyperparameter set was this run using, and in which environment".

This script reconstructs an equivalent manifest from the args.yaml + results.csv already
present in the archive; the fields stay consistent with what run_experiment.py writes, so
a cross-comparison can read them uniformly.

Input / Output
-----------
Input : --run  run directory (holding stage1/ stage2/ with their args.yaml and results.csv)
Output : <run>/manifest.json

Examples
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
    """Minimal YAML reader - args.yaml is a flat key: value file written by ultralytics."""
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
    """Take the time column of the **last row** of results.csv = the total training time of that stage.

    Note: do not use the time of the best row - that is the time "when the best epoch was
    reached"; the two differ when early stopping ends the training early
    (measured stage2: best row 205.5s, total 376.5s).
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
    """Take the row with the largest mAP50-95."""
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
    ap = argparse.ArgumentParser(description="Rebuild manifest.json from an archive")
    ap.add_argument("--run", required=True, help="run directory")
    ap.add_argument("--member", default="", help="Member identifier (inferred from the directory name by default)")
    ap.add_argument("--arm", default="", help="Experiment arm name (inferred from the directory name by default)")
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
        "note": "rebuilt by tools/build_manifest.py from the archive (the original training process was interrupted by the watchdog and could not write the manifest)",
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
    print(f"manifest rebuilt: {os.path.relpath(out, REPO)}")
    print(f"  stages: {[s['stage'] for s in stages]}")
    for s in stages:
        b = s["best"]
        print(f"  {s['stage']}: epochs={b.get('epochs_run')} "
              f"mAP50={b.get('metrics/mAP50(B)')} mAP50-95={b.get('metrics/mAP50-95(B)')}")


if __name__ == "__main__":
    main()
