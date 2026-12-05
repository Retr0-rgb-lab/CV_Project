#!/usr/bin/env python3
"""Summarize the results of several experiment arms and generate a horizontal comparison table.

Purpose
-------
The horizontal comparison of the three members needs **one table** that makes it clear: how every
scheme performs on the detection layer and on the state layer. This script reads the tables in the
archive directory of every arm and glues them into one, so that no number is copied by hand.

Input
-----
One directory per arm (usually analysis/results/<member>/<arm name>/ or analysis/runs/<member>/<arm name>__<timestamp>/):
    manifest.json      env + git + hyperparameters + the best metrics
    eval_val.csv       detection layer (val)  -- produced by tools/eval_detector.py
    eval_test.csv      detection layer (test)
    states_valtest.csv state layer            -- produced by tools/eval_states.py
    lr_by_group.csv    only for the layer-wise arms: the actual lr of each group per epoch

Output
------
--out    comparison table CSV
--md     Markdown table (can be pasted into the report directly)

Example
-------
    python3 tools/compare_runs.py \
        --run baseline=analysis/results/baseline_retr0 \
        --run onestage=analysis/runs/retr0/abl_onestage__20261201-211653 \
        --out analysis/results/scheme_comparison.csv --md analysis/results/scheme_comparison.md
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read_csv_rows(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def pick(rows: list[dict], scope: str, key: str, cast=float):
    """Take one field of one row from the table. scope is 'ALL(macro)' / '总体' / a state name."""
    for r in rows:
        if r.get("class") == scope or r.get("status") == scope:
            v = r.get(key, "")
            if v in ("", None):
                return None
            try:
                return cast(v)
            except (TypeError, ValueError):
                return None
    return None


def arm_summary(name: str, run_dir: str) -> dict:
    """Compress the archive directory of one arm into a one-line summary."""
    mpath = os.path.join(run_dir, "manifest.json")
    manifest = {}
    if os.path.exists(mpath):
        with open(mpath, encoding="utf-8") as f:
            manifest = json.load(f)

    ev_val = read_csv_rows(os.path.join(run_dir, "eval_val.csv"))
    ev_test = read_csv_rows(os.path.join(run_dir, "eval_test.csv"))
    st = read_csv_rows(os.path.join(run_dir, "states_valtest.csv"))

    row = {
        "arm": name,
        "run_dir": os.path.relpath(run_dir, REPO),
        "epochs": None,
        "best_map50": None,
        "best_map50_95": None,
        "elapsed_sec": None,
        "val_ap50": pick(ev_val, "ALL(macro)", "ap50"),
        "val_ap50_95": pick(ev_val, "ALL(macro)", "ap50_95"),
        "val_recall_app": pick(ev_val, "ALL(macro)", "recall_at_app_conf"),
        "val_center_p95": pick(ev_val, "ALL(macro)", "center_err_p95"),
        "val_over_tau_pct": pick(ev_val, "ALL(macro)", "center_err_over_tau_pct"),
        "test_ap50": pick(ev_test, "ALL(macro)", "ap50"),
        "test_ap50_95": pick(ev_test, "ALL(macro)", "ap50_95"),
        "test_recall_app": pick(ev_test, "ALL(macro)", "recall_at_app_conf"),
        "test_center_p95": pick(ev_test, "ALL(macro)", "center_err_p95"),
        "state_macro_f1": pick(st, "新增", "macro_f1"),
        "state_accuracy": pick(st, "新增", "accuracy"),
        "fa_rate": pick(st, "新增", "false_alarm_rate"),
        "fa_pairs": pick(st, "新增", "false_alarm_pairs"),
        "nochange_pairs": pick(st, "新增", "nochange_pairs"),
        "static_center_p95": pick(st, "新增", "static_center_p95"),
        "static_over_tau_pct": pick(st, "新增", "static_over_tau_pct"),
        "p_new": pick(st, "新增", "precision"), "r_new": pick(st, "新增", "recall"),
        "p_removed": pick(st, "移除", "precision"), "r_removed": pick(st, "移除", "recall"),
        "p_moved": pick(st, "移动", "precision"), "r_moved": pick(st, "移动", "recall"),
        "p_same": pick(st, "不变", "precision"), "r_same": pick(st, "不变", "recall"),
    }
    # Take the training summary from the manifest
    for s in manifest.get("stages", []):
        best = s.get("best", {}) or {}
        row["epochs"] = best.get("epochs_run")
        row["best_map50"] = best.get("metrics/mAP50(B)")
        row["best_map50_95"] = best.get("metrics/mAP50-95(B)")
        row["elapsed_sec"] = s.get("elapsed_sec")
        row["lr0"] = (s.get("args") or {}).get("lr0")
        row["imgsz"] = (s.get("args") or {}).get("imgsz")
        row["freeze"] = (s.get("args") or {}).get("freeze")
    row["layerwise"] = (manifest.get("layerwise") or {}).get("config")
    return row


def lr_ratio_report(run_dir: str) -> dict:
    """Read lr_by_group.csv and check whether the actual lr ratio of every group stays constant after the warmup.

    This is the **measured evidence** for the layer-wise learning rate: it cannot be inferred from the source code alone.
    """
    path = os.path.join(run_dir, "lr_by_group.csv")
    rows = read_csv_rows(path)
    if not rows:
        return {}
    cols = list(rows[0].keys())
    bb = next((c for c in cols if c == "lr_weight_bb"), None)
    head = next((c for c in cols if c == "lr_weight_head"), None)
    if not bb or not head:
        return {"n_epochs": len(rows), "note": "no backbone/head lr column found"}
    ratios = []
    for r in rows:
        try:
            b, h = float(r[bb]), float(r[head])
        except (TypeError, ValueError):
            continue
        if h > 0:
            ratios.append((int(float(r.get("epoch", 0))), b / h))
    if not ratios:
        return {"n_epochs": len(rows)}
    # The ratio after the warmup has ended (the first 3 epochs are the warmup)
    post = [x for x in ratios if x[0] >= 3]
    return {
        "n_epochs": len(rows),
        "ratio_first": ratios[0][1],
        "ratio_last": ratios[-1][1],
        "ratio_post_warmup_min": min(v for _, v in post) if post else None,
        "ratio_post_warmup_max": max(v for _, v in post) if post else None,
        "cols": cols,
    }


MD_COLS = [
    ("Arm", "arm"),
    ("val AP50", "val_ap50"),
    ("val AP50-95", "val_ap50_95"),
    ("val recall@0.25", "val_recall_app"),
    ("test AP50", "test_ap50"),
    ("test AP50-95", "test_ap50_95"),
    ("test recall@0.25", "test_recall_app"),
    ("state macro-F1", "state_macro_f1"),
    ("FA rate", "fa_rate"),
    ("static p95", "static_center_p95"),
    ("train epochs", "epochs"),
    ("elapsed s", "elapsed_sec"),
]

# The metrics that take part in the mean+/-std summary
STAT_COLS = [
    ("val AP50", "val_ap50"),
    ("val AP50-95", "val_ap50_95"),
    ("test AP50", "test_ap50"),
    ("test AP50-95", "test_ap50_95"),
    ("test recall@0.25", "test_recall_app"),
    ("state macro-F1", "state_macro_f1"),
    ("FA rate", "fa_rate"),
    ("static p95", "static_center_p95"),
]


def _split_arm_name(arm_name: str) -> tuple[str, int | None, str | None]:
    """Split `<scheme>_s<seed>[_<member>]` into (scheme, seed, member).

    The optional member suffix matters: result directories are named `<arm>_<member>`
    (e.g. `cmp_lwneck05_s0_retr0`), so a pattern that requires `_s<seed>` at the very end
    never matches and every arm ends up in its own group with seed=None, which silently
    breaks the mean+/-std aggregation across seeds.

    A name without `_s<seed>` forms its own group (scheme = the whole name, seed = None).
    """
    import re
    m = re.match(r"^(.*?)_s(\d+)(?:_([A-Za-z0-9]+))?$", arm_name)
    if not m:
        return arm_name, None, None
    return m.group(1), int(m.group(2)), m.group(3)


def scheme_of(arm_name: str) -> str:
    """Group by the naming convention <scheme>_s<seed>[_<member>]; a name without suffix forms its own group."""
    return _split_arm_name(arm_name)[0]


def seed_of(arm_name: str) -> int | None:
    return _split_arm_name(arm_name)[1]


def member_of(arm_name: str) -> str | None:
    """The member suffix, e.g. `retr0` for `cmp_lwneck05_s0_retr0`; None when absent."""
    return _split_arm_name(arm_name)[2]


def mean_std(vals: list[float]) -> tuple[float | None, float | None, int]:
    """Return (mean, sample standard deviation, n). With n<2 the standard deviation is None (no zero padding pretending to be one)."""
    vals = [v for v in vals if v is not None and not (isinstance(v, float) and math.isnan(v))]
    n = len(vals)
    if n == 0:
        return None, None, 0
    m = sum(vals) / n
    if n < 2:
        return m, None, n
    var = sum((v - m) ** 2 for v in vals) / (n - 1)   # sample standard deviation ddof=1
    return m, math.sqrt(var), n


def fmt(v, n=4):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-"
    return f"{v:.{n}f}" if isinstance(v, float) else str(v)


def main() -> None:
    ap = argparse.ArgumentParser(description="summary comparison table of several experiment arms")
    ap.add_argument("--run", action="append", required=True,
                    help="arm name=directory, may be given several times")
    ap.add_argument("--out", help="comparison table CSV")
    ap.add_argument("--md", help="Markdown table")
    ap.add_argument("--lr-report", action="store_true",
                    help="additionally print the lr ratio check of lr_by_group.csv for every arm")
    ap.add_argument("--stats-out", help="output path of the CSV with the mean+/-std per scheme")
    args = ap.parse_args()

    rows, lr_reports = [], {}
    for spec in args.run:
        if "=" not in spec:
            ap.error(f"--run needs the form arm name=directory: {spec}")
        name, path = spec.split("=", 1)
        if not os.path.isabs(path):
            path = os.path.join(REPO, path)
        row = arm_summary(name, path)
        row["scheme"] = scheme_of(name)
        row["seed"] = seed_of(name)
        rows.append(row)
        lr_reports[name] = lr_ratio_report(path)

    # ---- Group by scheme and compute mean+/-std ----
    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault(r["scheme"], []).append(r)
    stat_rows = []
    for scheme in sorted(groups):
        members = sorted(groups[scheme], key=lambda r: (r["seed"] is None, r["seed"] or 0))
        row = {"scheme": scheme, "n_seeds": len(members),
               "seeds": ",".join(str(m["seed"]) for m in members if m["seed"] is not None) or "-",
               "runs": ",".join(m["arm"] for m in members)}
        for label, key in STAT_COLS:
            m, s, n = mean_std([mm.get(key) for mm in members])
            row[f"{key}_mean"] = m
            row[f"{key}_std"] = s
            row[f"{key}_n"] = n
        stat_rows.append(row)

    if args.stats_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.stats_out)), exist_ok=True)
        cols_s = list(stat_rows[0].keys())
        with open(args.stats_out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols_s)
            w.writeheader()
            w.writerows(stat_rows)
        print(f"mean+/-std summary written: {os.path.relpath(args.stats_out, REPO)}")

    print("\n=== mean+/-std grouped by scheme ===")
    hdr = f"{'Scheme':<16}{'n':>3}" + "".join(f"{c[0]:>26}" for c in STAT_COLS)
    print(hdr)
    for row in stat_rows:
        line = f"{row['scheme']:<16}{row['n_seeds']:>3}"
        for label, key in STAT_COLS:
            m, s, n = row[f"{key}_mean"], row[f"{key}_std"], row[f"{key}_n"]
            if m is None:
                line += f"{'-':>26}"
            elif s is None:
                line += f"{f'{m:.4f} (single seed)':>26}"
            else:
                line += f"{f'{m:.4f}±{s:.4f}':>26}"
        print(line)

    cols = list(rows[0].keys())
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        print(f"comparison table written: {os.path.relpath(args.out, REPO)}")

    if args.md:
        os.makedirs(os.path.dirname(os.path.abspath(args.md)), exist_ok=True)
        with open(args.md, "w", encoding="utf-8") as f:
            f.write("| " + " | ".join(c[0] for c in MD_COLS) + " |\n")
            f.write("| " + " | ".join("---" for _ in MD_COLS) + " |\n")
            for r in rows:
                f.write("| " + " | ".join(fmt(r.get(c[1])) for c in MD_COLS) + " |\n")
        print(f"Markdown table written: {os.path.relpath(args.md, REPO)}")

    print()
    hdr = f"{'Arm':<16}" + "".join(f"{c[0]:>16}" for c in MD_COLS[1:])
    print(hdr)
    for r in rows:
        print(f"{r['arm']:<16}" + "".join(f"{fmt(r.get(c[1])):>16}" for c in MD_COLS[1:]))

    if args.lr_report:
        print("\nCheck of the actual lr ratio per group (backbone / head):")
        for name, rep in lr_reports.items():
            if not rep:
                print(f"  {name}: no lr_by_group.csv")
                continue
            if "ratio_post_warmup_min" not in rep:
                print(f"  {name}: {rep}")
                continue
            print(f"  {name}: epoch1={rep['ratio_first']:.4f} "
                  f"post-warmup min={rep['ratio_post_warmup_min']:.4f} "
                  f"max={rep['ratio_post_warmup_max']:.4f} "
                  f"last={rep['ratio_last']:.4f}  ({rep['n_epochs']} epochs in total)")


if __name__ == "__main__":
    main()
