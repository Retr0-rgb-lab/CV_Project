#!/usr/bin/env python3
"""Recompute every training-side number used by the Task-2 figures and write them to disk.

Purpose
-------
The report quotes numbers that must be reproducible and must not be typed by hand.
This script derives them from the archived evaluation tables and writes machine
readable CSV files under analysis/training_side/.

Input
-----
analysis/results/cmp_<scheme>_s<seed>_retr0/{eval_val.csv,eval_test.csv,states_valtest.csv,manifest.json}
analysis/results/cmp_full_24arms_stats.csv      (official table, used only for cross-checking)
analysis/results/{baseline,lw_bb01,lw_wd0}*_retr0/...   (first round, early stopping)
analysis/results/b1_learning_curve.csv
analysis/results/b1_decoupled_curve.csv
splits/split.csv

Output
-----
analysis/training_side/arms_24.csv                 one row per arm of the 24-arm matrix
analysis/training_side/schemes_24_stats.csv        mean/std per scheme
analysis/training_side/stats_crosscheck.csv        recomputed vs official, per metric
analysis/training_side/marginal_effects.csv        the single-variable effect chain
analysis/training_side/learning_curve_fit.csv      power-law fit of the B1 curve
analysis/training_side/first_round_epochs.csv      epoch at which each first-round run stopped
analysis/training_side/dataset_inventory.csv        capture group -> desk inventory

Usage
-----
    python3 tools/figs/make_tables.py
"""
from __future__ import annotations

import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import figlib as F  # noqa: E402

# ----------------------------------------------------------------- definitions

METRICS = [
    ("val_ap50", "val AP50"),
    ("val_ap50_95", "val AP50-95"),
    ("test_ap50", "test AP50"),
    ("test_ap50_95", "test AP50-95"),
    ("test_recall_app", "test recall@0.25"),
    ("state_macro_f1", "state macro-F1"),
    ("fa_rate", "false-alarm rate"),
    ("static_center_p95", "static center p95"),
]

# The single-variable effect chain of the 24-arm matrix. Every step changes
# exactly one multiplier relative to its parent, except the last one, which is
# flagged as a paradigm comparison (two-stage vs one-stage) and must not be
# read as a learning-rate effect.
CHAIN = [
    ("cmp_onestage", "cmp_lwbb01", "backbone lr -> 0.1x", "single-variable"),
    ("cmp_lwbb01", "cmp_lwneck05", "neck lr -> 0.5x", "single-variable"),
    ("cmp_lwbb01", "cmp_lwhead05", "head lr -> 0.5x", "single-variable"),
    ("cmp_lwbb01", "cmp_lwhead2", "head lr -> 2.0x", "single-variable"),
    ("cmp_onestage", "cmp_lwwd0", "backbone weight decay -> 0", "single-variable"),
    ("cmp_lwbb01", "cmp_lwbb01wd0", "backbone weight decay -> 0", "single-variable"),
    ("cmp_onestage", "cmp_twostage", "two-stage instead of one-stage", "paradigm"),
]

# Capture-group inventory: which desk each group was shot on.
# Source: PROVENANCE.md ("各组来源") and the scope plan (G4/G5 share one desk).
DESK_OF_GROUP = {}
for _g in ("G1", "G2", "G3", "G4", "G5"):
    DESK_OF_GROUP[_g] = ("desk A (retr0 own desk)", "retr0")
for _g in ("G6", "G7", "G8", "G9", "G10"):
    DESK_OF_GROUP[_g] = ("desk B (ck desk)", "ck")
for _i in range(1, 14):
    DESK_OF_GROUP[f"HK_c{_i}"] = ("desk C (member huakun, two devices)", "huakun")


def official_stats() -> dict:
    """Read the official per-scheme statistics table."""
    rows = F.read_csv(os.path.join(F.RESULTS, "cmp_full_24arms_stats.csv"))
    return {r["scheme"]: r for r in rows}


def crosscheck(mine: list[dict], official: dict) -> list[dict]:
    """Compare the recomputed per-scheme numbers with the official table."""
    out = []
    by_scheme = {r["scheme"]: r for r in mine}
    for scheme, row in by_scheme.items():
        off = official.get(scheme)
        if off is None:
            continue
        for key, _label in METRICS:
            for stat in ("mean", "std"):
                k = f"{key}_{stat}"
                a = row.get(k)
                b = off.get(k)
                if a is None or b in (None, ""):
                    continue
                b = float(b)
                out.append({
                    "scheme": scheme,
                    "metric": k,
                    "recomputed": a,
                    "official": b,
                    "abs_diff": abs(a - b),
                })
    return out


def main() -> None:
    os.makedirs(F.TABLES, exist_ok=True)
    arms = F.load_cmp_arms()
    schemes = F.scheme_table(arms)

    # ---- per-arm detail ----
    arm_rows = []
    for scheme in F.SCHEME_ORDER:
        for seed in (0, 1, 2):
            r = arms.get(f"{scheme}_s{seed}")
            if r:
                arm_rows.append(r)
    F.write_csv(os.path.join(F.TABLES, "arms_24.csv"), arm_rows)

    # ---- per-scheme statistics ----
    F.write_csv(os.path.join(F.TABLES, "schemes_24_stats.csv"), schemes)

    # ---- cross-check against the official table ----
    checks = crosscheck(schemes, official_stats())
    F.write_csv(os.path.join(F.TABLES, "stats_crosscheck.csv"), checks)
    worst = max(checks, key=lambda r: r["abs_diff"]) if checks else None
    print(f"cross-check against cmp_full_24arms_stats.csv: {len(checks)} values, "
          f"max |diff| = {worst['abs_diff']:.2e}" if worst else "no overlap")

    # ---- marginal effect chain ----
    by_scheme = {r["scheme"]: r for r in schemes}
    chain_rows = []
    for parent, child, effect, kind in CHAIN:
        p, c = by_scheme[parent], by_scheme[child]
        for key, label in METRICS:
            pm, ps = p.get(f"{key}_mean"), p.get(f"{key}_std")
            cm, cs = c.get(f"{key}_mean"), c.get(f"{key}_std")
            if pm is None or cm is None:
                continue
            delta = cm - pm
            spread = max([s for s in (ps, cs) if s is not None], default=None)
            within = (abs(delta) < spread) if spread else None
            chain_rows.append({
                "effect": effect,
                "kind": kind,
                "parent": parent,
                "child": child,
                "metric": key,
                "metric_label": label,
                "parent_mean": pm,
                "parent_std": ps,
                "child_mean": cm,
                "child_std": cs,
                "delta": delta,
                "max_std": spread,
                "within_1std": within,
            })
    F.write_csv(os.path.join(F.TABLES, "marginal_effects.csv"), chain_rows)

    # ---- learning curve power law ----
    main_curve, dec_curve = F.learning_curves()
    fit_rows = []
    for label, curve in (("main (more capture groups)", main_curve),
                         ("same desk only (G10)", dec_curve)):
        for target in ("test_ap50", "state_macro_f1", "val_ap50"):
            xs = [float(r["n_images"]) for r in curve]
            ys = [float(r[target]) for r in curve]
            f = F.fit_power_law(xs, ys)
            fit_rows.append({
                "series": label,
                "metric": target,
                "n_points": len(xs),
                "a": f["a"],
                "b": f["b"],
                "r2_loglog": f["r2"],
                "x": ";".join(str(x) for x in xs),
                "y": ";".join(f"{y:.5f}" for y in ys),
            })
    F.write_csv(os.path.join(F.TABLES, "learning_curve_fit.csv"), fit_rows)

    # ---- first round: epoch at which each run stopped ----
    first = F.load_first_round()
    first_rows = []
    for arm, r in sorted(first.items()):
        first_rows.append({
            "arm": arm,
            "scheme": r["scheme"],
            "seed": r["seed"],
            "epochs_run": r["epochs_run"],
            "best_epoch": r["best_epoch"],
            "test_ap50": r["test_ap50"],
            "test_ap50_95": r["test_ap50_95"],
            "state_macro_f1": r["state_macro_f1"],
            "fa_rate": r["fa_rate"],
        })
    F.write_csv(os.path.join(F.TABLES, "first_round_epochs.csv"), first_rows)

    # ---- how much did the early stopping confound the first round? ----
    corr_rows = []
    for key in ("test_ap50", "test_ap50_95", "state_macro_f1"):
        xs = [float(r["epochs_run"]) for r in first_rows if r[key] not in ("", None)]
        ys = [float(r[key]) for r in first_rows if r[key] not in ("", None)]
        n = len(xs)
        mx, my = sum(xs) / n, sum(ys) / n
        cov = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
        sx = sum((a - mx) ** 2 for a in xs) ** 0.5
        sy = sum((b - my) ** 2 for b in ys) ** 0.5
        r_ = cov / (sx * sy) if sx and sy else None
        corr_rows.append({
            "metric": key,
            "n": n,
            "pearson_r": r_,
            "r_squared": r_ ** 2 if r_ is not None else None,
            "epochs_min": min(xs),
            "epochs_max": max(xs),
        })
    F.write_csv(os.path.join(F.TABLES, "first_round_correlation.csv"), corr_rows)

    # ---- training dynamics summary (per arm and per scheme) ----
    dyn_arm_rows = []
    for scheme in F.SCHEME_ORDER:
        for seed in (0, 1, 2):
            arm = f"{scheme}_s{seed}"
            rows = F.stage2_rows(arm)
            if not rows:
                continue
            ep = [int(float(r["epoch"])) for r in rows]
            tb = [float(r["train/box_loss"]) for r in rows]
            vb = [float(r["val/box_loss"]) for r in rows]
            vm = [float(r["metrics/mAP50(B)"]) for r in rows]
            reach = next((e for e, v in zip(ep, vm) if v >= 0.99), None)
            dyn_arm_rows.append({
                "arm": arm,
                "scheme": scheme,
                "seed": seed,
                "n_epochs": len(rows),
                "train_box_loss_first": tb[0],
                "train_box_loss_last": tb[-1],
                "val_box_loss_first": vb[0],
                "val_box_loss_last": vb[-1],
                "val_box_loss_min": min(vb),
                "train_val_gap_last": tb[-1] - vb[-1],
                "train_val_map50_last": vm[-1],
                "train_val_map50_max": max(vm),
                "epoch_reaching_val_map50_099": reach,
            })
    F.write_csv(os.path.join(F.TABLES, "train_dynamics_summary.csv"), dyn_arm_rows)

    # ---- dataset inventory: capture group -> desk ----
    split_rows = F.read_csv(os.path.join(F.REPO, "splits", "split.csv"))
    inv = {}
    for r in split_rows:
        g = r["capture_group"]
        inv.setdefault(g, {"capture_group": g, "split": r["split"], "n_pairs": 0})
        inv[g]["n_pairs"] += 1
    inv_rows = []
    for g in sorted(inv, key=lambda x: (x.split("_")[0], x)):
        desk, member = DESK_OF_GROUP.get(g, ("unknown", "unknown"))
        inv_rows.append({
            "capture_group": g,
            "split": inv[g]["split"],
            "n_pairs": inv[g]["n_pairs"],
            "desk": desk,
            "member": member,
        })
    F.write_csv(os.path.join(F.TABLES, "dataset_inventory.csv"), inv_rows)

    n_groups = len(inv_rows)
    n_desks = len({r["desk"] for r in inv_rows})
    print(f"24-arm matrix: {len(arm_rows)} arms, {len(schemes)} schemes")
    print(f"marginal-effect rows: {len(chain_rows)}")
    print(f"learning-curve fits: {len(fit_rows)}")
    print(f"first-round runs: {len(first_rows)}")
    print(f"training-dynamics rows: {len(dyn_arm_rows)}")
    print(f"dataset: {n_groups} capture groups -> {n_desks} physical desks")
    print(f"tables written to {os.path.relpath(F.TABLES, F.REPO)}/")


if __name__ == "__main__":
    main()
