#!/usr/bin/env python3
"""Summarise the B1 learning curve and extrapolate the annotation budget.

Question
--------
"We have N labelled images -- is that enough?" The learning curve answers it
empirically: train the same protocol on 25% / 50% / 100% of the labelled set
and plot the metric against the number of images. A power-law fit
(`metric = a * N^b`) then extrapolates how many more images would be needed
to reach a target metric.

Inputs
------
    analysis/results/<arm>/eval_val.csv, eval_test.csv, states_valtest.csv
    (one directory per point of the curve; the arm name carries the image count)

Outputs
-------
    --out     CSV with one row per curve point
    --plot    PNG with the curves
    --targets "0.95,0.98"  metrics to extrapolate towards

Usage
-----
    python3 tools/plot_learning_curve.py \
        --point 38=analysis/results/b1_25_retr0 \
        --point 74=analysis/results/b1_50_retr0 \
        --point 148=analysis/results/b1_100_retr0 \
        --out analysis/results/b1_learning_curve.csv \
        --plot analysis/results/b1_learning_curve.png
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CURVES = [
    ("val_ap50", "eval_val.csv", "class", "ALL(macro)", "ap50"),
    ("val_ap50_95", "eval_val.csv", "class", "ALL(macro)", "ap50_95"),
    ("val_recall", "eval_val.csv", "class", "ALL(macro)", "recall_at_app_conf"),
    ("test_ap50", "eval_test.csv", "class", "ALL(macro)", "ap50"),
    ("test_ap50_95", "eval_test.csv", "class", "ALL(macro)", "ap50_95"),
    ("test_recall", "eval_test.csv", "class", "ALL(macro)", "recall_at_app_conf"),
    ("state_macro_f1", "states_valtest.csv", "status", "新增", "macro_f1"),
    ("state_accuracy", "states_valtest.csv", "status", "新增", "accuracy"),
]


def read_point(point_dir: str) -> dict:
    """Read every metric of one curve point."""
    out = {}
    for name, fname, scope_col, scope, field in CURVES:
        path = os.path.join(point_dir, fname)
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r.get(scope_col) == scope:
                    try:
                        out[name] = float(r[field])
                    except (TypeError, ValueError):
                        pass
                    break
    return out


def power_fit(xs: list[float], ys: list[float]) -> tuple[float, float] | None:
    """Fit log(y) = log(a) + b*log(x). Returns (a, b)."""
    pts = [(x, y) for x, y in zip(xs, ys) if x > 0 and y and y > 0]
    if len(pts) < 2:
        return None
    lx = [math.log(x) for x, _ in pts]
    ly = [math.log(y) for _, y in pts]
    n = len(pts)
    mx, my = sum(lx) / n, sum(ly) / n
    den = sum((v - mx) ** 2 for v in lx)
    if den == 0:
        return None
    b = sum((lx[i] - mx) * (ly[i] - my) for i in range(n)) / den
    a = math.exp(my - b * mx)
    return a, b


def extrapolate(a: float, b: float, target: float) -> float | None:
    """Images needed to reach `target` given metric = a * N^b."""
    if b <= 0 or target <= 0:
        return None
    return (target / a) ** (1.0 / b)


def main() -> None:
    ap = argparse.ArgumentParser(description="Summarise the B1 learning curve")
    ap.add_argument("--point", action="append", required=True,
                    help="n_images=directory, e.g. 38=analysis/results/b1_25_retr0")
    ap.add_argument("--out", help="CSV output")
    ap.add_argument("--plot", help="PNG output")
    ap.add_argument("--targets", default="0.95,0.98,0.99",
                    help="comma separated target metrics to extrapolate towards")
    args = ap.parse_args()

    points = []
    for spec in args.point:
        if "=" not in spec:
            raise SystemExit(f"--point needs n_images=directory: {spec}")
        n, d = spec.split("=", 1)
        d = d if os.path.isabs(d) else os.path.join(REPO, d)
        if not os.path.isdir(d):
            raise SystemExit(f"no such directory: {d}")
        row = {"n_images": int(n), "dir": os.path.relpath(d, REPO)}
        row.update(read_point(d))
        points.append(row)
    points.sort(key=lambda r: r["n_images"])

    names = [c[0] for c in CURVES]
    cols = ["n_images", "dir"] + names
    for r in points:
        for c in names:
            r.setdefault(c, None)

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for r in points:
                w.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})
        print(f"curve CSV written: {os.path.relpath(args.out, REPO)}")

    # --- console table + extrapolation ---
    xs = [r["n_images"] for r in points]
    print(f"\n{'metric':<16}" + "".join(f"{x:>12}" for x in xs))
    fits = {}
    for name in names:
        ys = [r.get(name) for r in points]
        if all(y is None for y in ys):
            continue
        print(f"{name:<16}" + "".join(
            ("     n/a" if y is None else f"{y:>12.4f}") for y in ys))
        fit = power_fit(xs, [y for y in ys if y is not None])
        if fit:
            fits[name] = fit

    if fits:
        targets = [float(t) for t in args.targets.split(",")]
        print("\nPower-law extrapolation  metric = a * N^b")
        for name, (a, b) in fits.items():
            need = []
            for t in targets:
                n = extrapolate(a, b, t)
                need.append(f"{t}: " + (f"{n:.0f}" if n else "n/a"))
            print(f"  {name:<16} a={a:.4f} b={b:.4f}   " + "  ".join(need))

    if args.plot:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except Exception as e:
            print(f"matplotlib unavailable ({e}); skipping the plot")
            return
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
        panels = [
            ("val_ap50", "val AP50", "detection layer (val)"),
            ("test_ap50", "test AP50", "detection layer (test)"),
            ("state_macro_f1", "state macro-F1", "system layer (val+test)"),
        ]
        for ax, (key, title, sub) in zip(axes, panels):
            ys = [r.get(key) for r in points]
            if all(y is None for y in ys):
                ax.set_title(f"{title} (no data)")
                continue
            ax.plot(xs, ys, "o-", color="#2f6fbf", lw=2)
            fit = power_fit(xs, [y for y in ys if y is not None])
            if fit:
                a, b = fit
                grid = [min(xs) / 2 + i * (max(xs) - min(xs) / 2) / 60 for i in range(61)]
                ax.plot(grid, [a * g ** b for g in grid], "--", color="#999", lw=1,
                        label=f"fit: {a:.3f}*N^{b:.3f}")
                ax.legend(fontsize=8)
            ax.set_xlabel("labelled training images")
            ax.set_ylabel(title)
            ax.set_title(f"{title}\n{sub}")
            ax.grid(alpha=0.3)
            ax.set_ylim(0, 1.02)
        fig.tight_layout()
        os.makedirs(os.path.dirname(os.path.abspath(args.plot)), exist_ok=True)
        fig.savefig(args.plot, dpi=150)
        print(f"\ncurve plot written: {os.path.relpath(args.plot, REPO)}")


if __name__ == "__main__":
    main()
