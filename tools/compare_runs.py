#!/usr/bin/env python3
"""汇总多个实验臂的结果, 生成横向对比表。

用途
----
三方横向对比需要**一张表**说清楚: 每个方案在检测层与状态层各是什么表现。
本脚本把各臂归档目录里的表读出来拼成一张, 避免手抄数字抄错。

输入
----
每个臂一个目录(通常在 analysis/results/<成员>/<臂名>/ 或 analysis/runs/<成员>/<臂名>__<时间戳>/):
    manifest.json      env + git + 超参 + 最佳指标
    eval_val.csv       检测层(val)  —— 由 tools/eval_detector.py 产出
    eval_test.csv      检测层(test)
    states_valtest.csv 状态层       —— 由 tools/eval_states.py 产出
    lr_by_group.csv    分层臂专用: 逐 epoch 各分组实际 lr

输出
----
--out    对比表 CSV
--md     Markdown 表格(直接贴进报告)

示例
----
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
    """从表里取一行的一个字段。scope 为 'ALL(macro)' / '总体' / 状态名。"""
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
    """把一个臂的归档目录压成一行摘要。"""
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
    # 从 manifest 取训练摘要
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
    """读 lr_by_group.csv, 核对各分组的实际 lr 倍率在 warmup 之后是否保持。

    这是分层学习率的**实测证据**: 不能只靠读源码推断。
    """
    path = os.path.join(run_dir, "lr_by_group.csv")
    rows = read_csv_rows(path)
    if not rows:
        return {}
    cols = list(rows[0].keys())
    bb = next((c for c in cols if c == "lr_weight_bb"), None)
    head = next((c for c in cols if c == "lr_weight_head"), None)
    if not bb or not head:
        return {"n_epochs": len(rows), "note": "未找到 backbone/head 的 lr 列"}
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
    # warmup 结束后的倍率(前 3 个 epoch 是 warmup)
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
    ("臂", "arm"),
    ("val AP50", "val_ap50"),
    ("val AP50-95", "val_ap50_95"),
    ("val recall@0.25", "val_recall_app"),
    ("test AP50", "test_ap50"),
    ("test AP50-95", "test_ap50_95"),
    ("test recall@0.25", "test_recall_app"),
    ("状态 macro-F1", "state_macro_f1"),
    ("「不变」对误报率", "fa_rate"),
    ("静止中心 p95", "static_center_p95"),
    ("训练 epoch", "epochs"),
    ("用时 s", "elapsed_sec"),
]

# 参与 mean±std 汇总的指标
STAT_COLS = [
    ("val AP50", "val_ap50"),
    ("val AP50-95", "val_ap50_95"),
    ("test AP50", "test_ap50"),
    ("test AP50-95", "test_ap50_95"),
    ("test recall@0.25", "test_recall_app"),
    ("状态 macro-F1", "state_macro_f1"),
    ("「不变」对误报率", "fa_rate"),
    ("静止中心 p95", "static_center_p95"),
]


def scheme_of(arm_name: str) -> str:
    """按命名约定 <方案>_s<seed> 归组; 无后缀则自成一组。"""
    import re
    m = re.match(r"^(.*?)_s(\d+)$", arm_name)
    return m.group(1) if m else arm_name


def seed_of(arm_name: str) -> int | None:
    import re
    m = re.match(r"^.*?_s(\d+)$", arm_name)
    return int(m.group(1)) if m else None


def mean_std(vals: list[float]) -> tuple[float | None, float | None, int]:
    """返回 (mean, 样本标准差, n)。n<2 时标准差为 None(不做 0 填充冒充)。"""
    vals = [v for v in vals if v is not None and not (isinstance(v, float) and math.isnan(v))]
    n = len(vals)
    if n == 0:
        return None, None, 0
    m = sum(vals) / n
    if n < 2:
        return m, None, n
    var = sum((v - m) ** 2 for v in vals) / (n - 1)   # 样本标准差 ddof=1
    return m, math.sqrt(var), n


def fmt(v, n=4):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-"
    return f"{v:.{n}f}" if isinstance(v, float) else str(v)


def main() -> None:
    ap = argparse.ArgumentParser(description="汇总多个实验臂的横向对比表")
    ap.add_argument("--run", action="append", required=True,
                    help="臂名=目录, 可多次给")
    ap.add_argument("--out", help="对比表 CSV")
    ap.add_argument("--md", help="Markdown 表格")
    ap.add_argument("--lr-report", action="store_true",
                    help="额外打印各臂 lr_by_group.csv 的倍率核对")
    ap.add_argument("--stats-out", help="按方案分组(mean±std)的 CSV 输出路径")
    args = ap.parse_args()

    rows, lr_reports = [], {}
    for spec in args.run:
        if "=" not in spec:
            ap.error(f"--run 需要 臂名=目录 形式: {spec}")
        name, path = spec.split("=", 1)
        if not os.path.isabs(path):
            path = os.path.join(REPO, path)
        row = arm_summary(name, path)
        row["scheme"] = scheme_of(name)
        row["seed"] = seed_of(name)
        rows.append(row)
        lr_reports[name] = lr_ratio_report(path)

    # ---- 按方案分组, 算 mean±std ----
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
        print(f"mean±std 汇总已写入: {os.path.relpath(args.stats_out, REPO)}")

    print("\n=== 按方案分组 mean±std ===")
    hdr = f"{'方案':<16}{'n':>3}" + "".join(f"{c[0]:>26}" for c in STAT_COLS)
    print(hdr)
    for row in stat_rows:
        line = f"{row['scheme']:<16}{row['n_seeds']:>3}"
        for label, key in STAT_COLS:
            m, s, n = row[f"{key}_mean"], row[f"{key}_std"], row[f"{key}_n"]
            if m is None:
                line += f"{'-':>26}"
            elif s is None:
                line += f"{f'{m:.4f} (单seed)':>26}"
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
        print(f"对比表已写入: {os.path.relpath(args.out, REPO)}")

    if args.md:
        os.makedirs(os.path.dirname(os.path.abspath(args.md)), exist_ok=True)
        with open(args.md, "w", encoding="utf-8") as f:
            f.write("| " + " | ".join(c[0] for c in MD_COLS) + " |\n")
            f.write("| " + " | ".join("---" for _ in MD_COLS) + " |\n")
            for r in rows:
                f.write("| " + " | ".join(fmt(r.get(c[1])) for c in MD_COLS) + " |\n")
        print(f"Markdown 表格已写入: {os.path.relpath(args.md, REPO)}")

    print()
    hdr = f"{'臂':<16}" + "".join(f"{c[0]:>16}" for c in MD_COLS[1:])
    print(hdr)
    for r in rows:
        print(f"{r['arm']:<16}" + "".join(f"{fmt(r.get(c[1])):>16}" for c in MD_COLS[1:]))

    if args.lr_report:
        print("\n各分组实际 lr 倍率核对 (backbone / head):")
        for name, rep in lr_reports.items():
            if not rep:
                print(f"  {name}: 无 lr_by_group.csv")
                continue
            if "ratio_post_warmup_min" not in rep:
                print(f"  {name}: {rep}")
                continue
            print(f"  {name}: epoch1={rep['ratio_first']:.4f} "
                  f"warmup后 min={rep['ratio_post_warmup_min']:.4f} "
                  f"max={rep['ratio_post_warmup_max']:.4f} "
                  f"最后={rep['ratio_last']:.4f}  (共 {rep['n_epochs']} epoch)")


if __name__ == "__main__":
    main()
