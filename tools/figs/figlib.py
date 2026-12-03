#!/usr/bin/env python3
"""Shared helpers for the DeskCheck Task-2 training-side figures.

Purpose
-------
One place for (a) the shared visual style (single palette, grid, spines, fonts)
and (b) the data access layer that reads the archived per-arm evaluation tables
under `analysis/results/` and turns them into per-arm / per-scheme numbers.

Every number that reaches a figure goes through this module, so a figure can
never silently disagree with the archived evaluation tables.

Input
-----
analysis/results/<arm>_retr0/eval_val.csv
analysis/results/<arm>_retr0/eval_test.csv
analysis/results/<arm>_retr0/states_valtest.csv
analysis/results/<arm>_retr0/manifest.json
analysis/results/<arm>_retr0/results_stage2.csv
analysis/results/b1_learning_curve.csv
analysis/results/b1_decoupled_curve.csv

Output
------
Library only. The derived tables are written by tools/figs/make_tables.py,
the figures by the fig_*.py scripts next to this file.

Usage
-----
    from figlib import load_cmp_arms, scheme_table, apply_style, save

Note on metric definitions (identical to tools/compare_runs.py):
    val_ap50 / test_ap50 / test_ap50_95 / test_recall_app
        -> the "ALL(macro)" row of the detection table
    state_macro_f1 / fa_rate / static_center_p95
        -> the row with status "新增" of the state table
    std is the sample standard deviation (ddof=1), n = number of seeds
"""
from __future__ import annotations

import csv
import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RESULTS = os.path.join(REPO, "analysis", "results")
FIGDIR = os.path.join(REPO, "analysis", "figures")
TABLES = os.path.join(REPO, "analysis", "training_side")

# ----------------------------------------------------------------- shared palette

PALETTE = {
    "blue": "#2f6fbf",
    "red": "#d1495b",
    "orange": "#edae49",
    "green": "#3b8c6e",
    "purple": "#8e6cbb",
    "grey": "#6b6b6b",
}
C_BLUE, C_RED, C_ORANGE = PALETTE["blue"], PALETTE["red"], PALETTE["orange"]
C_GREEN, C_PURPLE, C_GREY = PALETTE["green"], PALETTE["purple"], PALETTE["grey"]

# ----------------------------------------------------------------- scheme registry

# Display order of the 8 schemes of the 24-arm matrix (single-stage family first,
# the two-stage paradigm last because it is not a single-variable comparison).
SCHEME_ORDER = [
    "cmp_onestage",
    "cmp_lwbb01",
    "cmp_lwneck05",
    "cmp_lwhead2",
    "cmp_lwhead05",
    "cmp_lwwd0",
    "cmp_lwbb01wd0",
    "cmp_twostage",
]

# Short single-line labels for the x axis (rotated in the figures).
SCHEME_LABEL = {
    "cmp_onestage": "onestage (uniform lr)",
    "cmp_lwbb01": "bb 0.1x",
    "cmp_lwneck05": "bb 0.1x + neck 0.5x",
    "cmp_lwhead2": "bb 0.1x + head 2x",
    "cmp_lwhead05": "bb 0.1x + head 0.5x",
    "cmp_lwwd0": "bb wd 0",
    "cmp_lwbb01wd0": "bb 0.1x + wd 0",
    "cmp_twostage": "two-stage",
}

# Compact labels for dense axes (single line, short).
SCHEME_SHORT = {
    "cmp_onestage": "onestage",
    "cmp_lwbb01": "bb 0.1x",
    "cmp_lwneck05": "bb0.1+neck0.5",
    "cmp_lwhead2": "bb0.1+head2",
    "cmp_lwhead05": "bb0.1+head0.5",
    "cmp_lwwd0": "bb wd0",
    "cmp_lwbb01wd0": "bb0.1+wd0",
    "cmp_twostage": "two-stage",
}

# A distinct colour per scheme, drawn from the shared palette.
SCHEME_COLOR = {
    "cmp_onestage": C_GREY,
    "cmp_lwbb01": C_BLUE,
    "cmp_lwneck05": C_GREEN,
    "cmp_lwhead2": C_RED,
    "cmp_lwhead05": C_ORANGE,
    "cmp_lwwd0": C_PURPLE,
    "cmp_lwbb01wd0": "#1b4f72",
    "cmp_twostage": "#b5651d",
}

# The learning-rate / weight-decay multipliers of every scheme, as defined in
# tools/train_arms.py COMPARISON_SCHEMES (verified against the archived manifests).
SCHEME_MULT = {
    "cmp_onestage": {"bb": 1.0, "neck": 1.0, "head": 1.0, "bb_wd": 1.0},
    "cmp_lwbb01": {"bb": 0.1, "neck": 1.0, "head": 1.0, "bb_wd": 1.0},
    "cmp_lwneck05": {"bb": 0.1, "neck": 0.5, "head": 1.0, "bb_wd": 1.0},
    "cmp_lwhead2": {"bb": 0.1, "neck": 1.0, "head": 2.0, "bb_wd": 1.0},
    "cmp_lwhead05": {"bb": 0.1, "neck": 1.0, "head": 0.5, "bb_wd": 1.0},
    "cmp_lwwd0": {"bb": 1.0, "neck": 1.0, "head": 1.0, "bb_wd": 0.0},
    "cmp_lwbb01wd0": {"bb": 0.1, "neck": 1.0, "head": 1.0, "bb_wd": 0.0},
    "cmp_twostage": {"bb": 1.0, "neck": 1.0, "head": 1.0, "bb_wd": 1.0},
}

# The arms of the FIRST (early-stopping) round, kept only for the epoch-vs-score
# figure: those runs stopped at different epochs, which is the confounder the
# fixed-length matrix removed.
FIRST_ROUND_SCHEMES = {
    "baseline": ["baseline_retr0", "final_s1_retr0", "final_s2_retr0"],
    "lw_bb01": ["lw_bb01_retr0", "lw_bb01_s1_retr0", "lw_bb01_s2_retr0"],
    "lw_wd0": ["lw_wd0_retr0", "lw_wd0_s1_retr0", "lw_wd0_s2_retr0"],
}

METRIC_LABELS = {
    "val_ap50": "val AP50",
    "val_ap50_95": "val AP50-95",
    "test_ap50": "test AP50",
    "test_ap50_95": "test AP50-95",
    "test_recall_app": "test recall@0.25",
    "state_macro_f1": "state macro-F1",
    "fa_rate": "false-alarm rate",
    "static_center_p95": "static center p95",
}


# ----------------------------------------------------------------- style


def apply_style() -> None:
    """Apply the shared visual style to every figure of this set."""
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 150,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.labelcolor": "#222222",
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.8,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "legend.frameon": False,
        "grid.color": "#888888",
        "grid.alpha": 0.3,
        "grid.linewidth": 0.6,
        "lines.linewidth": 1.8,
        "errorbar.capsize": 3,
        "figure.constrained_layout.use": False,
    })


def style_axes(ax, xgrid: bool = False) -> None:
    """Remove the top/right spines and put a light grid behind the data."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)
    if xgrid:
        ax.grid(True, axis="x", alpha=0.3)
        ax.grid(False, axis="y")
    else:
        ax.grid(True, axis="y", alpha=0.3)
        ax.grid(False, axis="x")


def save(fig, name: str, dpi: int = 150) -> str:
    """Save a figure as PNG into analysis/figures/ and return its absolute path."""
    os.makedirs(FIGDIR, exist_ok=True)
    path = os.path.join(FIGDIR, name)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


# ----------------------------------------------------------------- data access


def read_csv(path: str) -> list[dict]:
    """Read a CSV file into a list of dicts (empty list when the file is absent)."""
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: str, rows: list[dict], fieldnames: list[str] | None = None) -> str:
    """Write a list of dicts as CSV, creating the parent directory if needed."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if not rows:
        with open(path, "w", encoding="utf-8") as f:
            f.write("")
        return path
    fieldnames = fieldnames or list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    return path


def pick(rows: list[dict], scope: str, key: str, cast=float):
    """Take one field of one row, selected by the "class" or "status" column."""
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


def mean_std(vals: list) -> tuple:
    """Return (mean, sample std ddof=1, n). None entries are dropped."""
    clean = [v for v in vals if v is not None and not (isinstance(v, float) and math.isnan(v))]
    n = len(clean)
    if n == 0:
        return None, None, 0
    m = sum(clean) / n
    if n < 2:
        return m, None, n
    var = sum((v - m) ** 2 for v in clean) / (n - 1)
    return m, math.sqrt(var), n


def scheme_of(arm: str) -> str:
    """Group arms by the naming convention <scheme>_s<seed>."""
    import re

    m = re.match(r"^(.*?)_s(\d+)$", arm)
    return m.group(1) if m else arm


def seed_of(arm: str):
    """Extract the seed suffix of an arm name (None when absent)."""
    import re

    m = re.match(r"^.*?_s(\d+)$", arm)
    return int(m.group(1)) if m else None


def arm_summary(arm: str, run_dir: str) -> dict:
    """Compress one archived arm directory into a flat dict of metrics.

    The field semantics are identical to tools/compare_runs.py, so the numbers
    here can be checked against analysis/results/cmp_full_24arms_stats.csv.
    """
    manifest = {}
    mpath = os.path.join(run_dir, "manifest.json")
    if os.path.exists(mpath):
        with open(mpath, encoding="utf-8") as f:
            manifest = json.load(f)

    ev_val = read_csv(os.path.join(run_dir, "eval_val.csv"))
    ev_test = read_csv(os.path.join(run_dir, "eval_test.csv"))
    st = read_csv(os.path.join(run_dir, "states_valtest.csv"))

    row = {
        "arm": arm,
        "run_dir": os.path.relpath(run_dir, REPO),
        "val_ap50": pick(ev_val, "ALL(macro)", "ap50"),
        "val_ap50_95": pick(ev_val, "ALL(macro)", "ap50_95"),
        "val_recall_app": pick(ev_val, "ALL(macro)", "recall_at_app_conf"),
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
    }
    epochs_run, best_epoch = None, None
    for s in manifest.get("stages", []):
        best = s.get("best", {}) or {}
        if best.get("epochs_run") is not None:
            epochs_run = best.get("epochs_run")
            best_epoch = best.get("epoch")
    row["epochs_run"] = epochs_run
    row["best_epoch"] = best_epoch
    lw = (manifest.get("layerwise") or {}).get("config")
    row["layerwise"] = json.dumps(lw, sort_keys=True) if lw else ""
    row["scheme"] = scheme_of(arm)
    row["seed"] = seed_of(arm)
    return row


def load_cmp_arms(member: str = "retr0") -> dict:
    """Load all 24 arms of the fixed-length comparison matrix, keyed by arm name."""
    arms = {}
    for scheme in SCHEME_ORDER:
        for seed in (0, 1, 2):
            arm = f"{scheme}_s{seed}"
            run_dir = os.path.join(RESULTS, f"{arm}_{member}")
            if os.path.exists(os.path.join(run_dir, "eval_test.csv")):
                arms[arm] = arm_summary(arm, run_dir)
    return arms


def load_first_round(member: str = "retr0") -> dict:
    """Load the 9 arms of the first (early-stopping) round, keyed by arm name.

    The scheme and seed are set from the round registry, not from the directory
    name, because the first round mixes two different recipes (two-stage
    baseline and the two one-stage ablations) under their own names.
    """
    arms = {}
    for scheme, dirs in FIRST_ROUND_SCHEMES.items():
        for seed, d in enumerate(dirs):
            run_dir = os.path.join(RESULTS, d)
            if os.path.exists(os.path.join(run_dir, "eval_test.csv")):
                row = arm_summary(d, run_dir)
                row["scheme"] = scheme
                row["seed"] = seed
                arms[d] = row
    return arms


def scheme_table(arms: dict, order: list[str] | None = None) -> list[dict]:
    """Aggregate per-arm rows into per-scheme mean/std rows."""
    order = order or SCHEME_ORDER
    groups: dict[str, list[dict]] = {}
    for r in arms.values():
        groups.setdefault(r["scheme"], []).append(r)
    out = []
    for scheme in order:
        members = sorted(groups.get(scheme, []), key=lambda r: (r["seed"] is None, r["seed"] or 0))
        if not members:
            continue
        row = {
            "scheme": scheme,
            "n_seeds": len(members),
            "seeds": ",".join(str(m["seed"]) for m in members if m["seed"] is not None),
            "runs": ",".join(m["arm"] for m in members),
            "epochs_run": members[0].get("epochs_run"),
        }
        for key in ("val_ap50", "val_ap50_95", "test_ap50", "test_ap50_95",
                    "test_recall_app", "state_macro_f1", "fa_rate", "static_center_p95"):
            m, s, n = mean_std([mm.get(key) for mm in members])
            row[f"{key}_mean"] = m
            row[f"{key}_std"] = s
        # hard constraint of the protocol: the false-alarm rate on the
        # "no change" pairs must be exactly 0 for every seed
        fa_all = [mm.get("fa_rate") for mm in members]
        row["fa_rate_all_seeds_zero"] = all(
            v is not None and v == 0 for v in fa_all) and len(fa_all) == len(members)
        out.append(row)
    return out


def stage2_rows(arm: str, member: str = "retr0") -> list[dict]:
    """Load the per-epoch training log (stage2) of one arm."""
    return read_csv(os.path.join(RESULTS, f"{arm}_{member}", "results_stage2.csv"))


def fit_power_law(x, y) -> dict:
    """Least-squares fit of y = a * x**b in log-log space.

    Returns a, b, r2 and the fitted values. With three points the fit has a
    single degree of freedom, so r2 is only a rough goodness-of-fit indicator.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    lx, ly = np.log(x), np.log(y)
    b, log_a = np.polyfit(lx, ly, 1)
    a = float(np.exp(log_a))
    pred = a * x ** b
    ss_res = float(((y - pred) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return {"a": a, "b": float(b), "r2": r2, "x": x, "y": y, "pred": pred}


def learning_curves() -> tuple[list[dict], list[dict]]:
    """Load the B1 learning curve (main) and the same-desk decoupled curve."""
    main = read_csv(os.path.join(RESULTS, "b1_learning_curve.csv"))
    dec = read_csv(os.path.join(RESULTS, "b1_decoupled_curve.csv"))
    return main, dec
