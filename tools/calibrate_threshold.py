#!/usr/bin/env python3
"""Valley calibration of the movement threshold on train+val (G1-G4), plus the distribution figure used in the report.

Specification requirement: the threshold must be selected on train/val data, before any test annotation or evaluation.
This script therefore deliberately excludes G5 (the test group) and uses G1-G4 only.
"""
from __future__ import annotations

import csv
import json
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
    "/mnt/c/Windows/Fonts/msyh.ttc",
    "/mnt/c/Windows/Fonts/SimHei.ttf",
]


def _font(size: int):
    for f in FONT_CANDIDATES:
        if os.path.exists(f):
            try:
                return ImageFont.truetype(f, size)
            except Exception:
                pass
    return ImageFont.load_default()


F_TITLE = _font(19)
F_LABEL = _font(15)
F_TICK = _font(13)

TAU_OLD = 0.05
TAU_NEW = 0.03


def load_rows(path="annotations/events.csv"):
    rows = []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if not r["class"] or not r["d"]:
                continue
            r["d"] = float(r["d"])
            r["deliberate"] = r.get("deliberate") == "是"
            rows.append(r)
    return rows


def main() -> None:
    rows = load_rows()
    # Groups with heavy annotation jitter are used for detector training only; their event GT is unreliable, so they do not take part in the threshold calibration
    noisy = set()
    gj = "analysis/group_jitter.csv"
    if os.path.exists(gj):
        with open(gj, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r.get("role", "").startswith("detector-only"):
                    noisy.add(r["group"])
    if noisy:
        print(f"Excluding groups with heavy annotation jitter (used for detector training only): {sorted(noisy)}")
    calib = [r for r in rows if r["split"] != "test" and r["group"] not in noisy]
    test = [r for r in rows if r["split"] == "test"]

    def dist(rs, label):
        ds = sorted(r["d"] for r in rs)
        print(f"\n{label}  (n={len(ds)})")
        for r in sorted(rs, key=lambda x: x["d"]):
            tag = "deliberate" if r["deliberate"] else "static"
            print(f"   d={r['d']:.4f}  {r['pair_id']:<8} {r['class_cn']:<5} "
                  f"({r['displacement_px']:>7}px)  [{tag}]")
        return ds

    d_calib = dist(calib, "train+val (G1-G4) -- used for calibration")
    d_test = dist(test, "test (G5) -- final evaluation only, not used to set the threshold")

    # The valley separates the "did not move" cluster from the "has displacement" cluster
    # Static cluster = objects without a deliberate move (incidental micro-moves); displacement cluster = deliberately created moves
    def _is_delib(r):
        return r.get("deliberate")
    static_vals = [r["d"] for r in calib if r["change"] == "移动" and not _is_delib(r)]
    delib_vals = [r["d"] for r in calib if r["change"] == "移动" and _is_delib(r)]
    STATIC_MAX = max(static_vals) if static_vals else 0.0
    arr = np.array(d_calib)
    # "Discernible" deliberate moves = those above the static cluster upper bound; deliberate micro-moves falling inside the static band are listed separately
    above = [d for d in delib_vals if d > STATIC_MAX]
    below = [d for d in delib_vals if d <= STATIC_MAX]
    band_lo = float(STATIC_MAX)
    band_hi = float(min(above)) if above else float(min(delib_vals))
    valley = (band_lo + band_hi) / 2
    print(f"\nStatic cluster upper bound = {band_lo:.4f} ({band_lo*5040:.0f}px)")
    print(f"Smallest discernible deliberate move = {band_hi:.4f} ({band_hi*5040:.0f}px)")
    if below:
        print(f"Deliberate micro-moves inside the static band: {[round(x,4) for x in sorted(below)]} "
              f"-> indistinguishable from annotation jitter at that magnitude, absorbed by the threshold")
    print(f"Empty interval = [{band_lo:.4f}, {band_hi:.4f}], midpoint {valley:.4f}")
    print(f"Taking tau = {TAU_NEW}: inside the empty interval = {band_lo < TAU_NEW < band_hi}, "
          f"margin over the static cluster upper bound = {TAU_NEW/STATIC_MAX:.2f}x")

    # Binned histogram
    bins = np.arange(0, 0.32, 0.01)
    fig_w, fig_h = 1120, 470
    img = Image.new("RGB", (fig_w, fig_h), (252, 251, 249))
    d = ImageDraw.Draw(img)
    L, R, T, B = 70, 30, 46, 60
    plot_w, plot_h = fig_w - L - R, fig_h - T - B
    d.rectangle([L, T, L + plot_w, T + plot_h], outline=(190, 186, 180))
    for r, name, col in ((calib, "train+val (G1-G4)", (60, 110, 180)),
                         (test, "test (G5, not used for calibration)", (215, 140, 40))):
        hist, _ = np.histogram([float(x["d"]) for x in r], bins=bins)
        for i, h in enumerate(hist):
            if not h:
                continue
            x0 = L + (bins[i] - bins[0]) / (bins[-1] - bins[0]) * plot_w
            x1 = L + (bins[i + 1] - bins[0]) / (bins[-1] - bins[0]) * plot_w
            y1 = T + plot_h - (h / max(hist.max(), 1)) * plot_h
            d.rectangle([x0, y1, x1 - 2, T + plot_h], fill=col)
    # Threshold lines
    for tv, lab, col, dy in ((TAU_NEW, f"tau = {TAU_NEW}", (200, 40, 40), 4),
                             (TAU_OLD, f"old tau = {TAU_OLD}", (150, 150, 150), 24)):
        x = L + (tv - bins[0]) / (bins[-1] - bins[0]) * plot_w
        for k in range(0, plot_h, 12):
            d.line([(x, T + k), (x, T + k + 6)], fill=col, width=2)
        d.text((x + 5, T + dy), lab, fill=col, font=F_LABEL)
    for tv, lab, col in ((STATIC_MAX, "static cluster upper bound", (60, 140, 90)),
                         (band_hi, "smallest deliberate move", (40, 90, 160))):
        x = L + (tv - bins[0]) / (bins[-1] - bins[0]) * plot_w
        for k in range(0, plot_h, 16):
            d.line([(x, T + k), (x, T + k + 7)], fill=col, width=2)

    # Axes
    for i in range(0, 13):
        v = i * 0.025
        x = L + (v - bins[0]) / (bins[-1] - bins[0]) * plot_w
        d.line([(x, T + plot_h), (x, T + plot_h + 5)], fill=(120, 120, 120))
        d.text((x - 13, T + plot_h + 8), f"{v:.3f}", fill=(70, 70, 70), font=F_TICK)
    d.text((L, 12), "Displacement d distribution (threshold calibration uses train+val only, G5 fully excluded)", fill=(30, 30, 30), font=F_TITLE)
    d.text((L + 520, 16), "blue = train+val    orange = test (not used for calibration)", fill=(120, 120, 120), font=F_LABEL)
    d.text((L, T + plot_h + 30),
           f'd = box-center displacement / sqrt(W^2+H^2)    static cluster upper bound {STATIC_MAX:.4f}'
           f'    smallest deliberate move {band_hi:.4f}'
           f'    tau margin over the static cluster {TAU_NEW/STATIC_MAX:.1f}x',
           fill=(70, 70, 70), font=F_LABEL)
    os.makedirs("analysis", exist_ok=True)
    img.save("analysis/threshold_calibration.png")

    summary = {
        "calibration_source": "G1-G4 (train+val)",
        "excluded_from_calibration": "G5 (test)",
        "tau_old": TAU_OLD, "tau_new": TAU_NEW,
        "valley_from_train_val": round(valley, 4),
        "static_cluster_max": STATIC_MAX,
        "smallest_discernible_move": round(band_hi, 4),
        "deliberate_micro_moves_inside_static_band": [round(x, 4) for x in sorted(below)],
        "tau_inside_valley": bool(band_lo < TAU_NEW < band_hi),
        "margin_over_static": round(TAU_NEW / STATIC_MAX, 2),
        "n_calib_events": len(d_calib), "n_test_events": len(d_test),
        "calib_sorted_d": [round(x, 4) for x in d_calib],
        "test_sorted_d": [round(x, 4) for x in d_test],
        "flip_to_moved_at_new_tau": [
            f'{r["pair_id"]}/{r["class_cn"]}' for r in rows
            if r["split"] != "test" and TAU_OLD >= r["d"] > TAU_NEW
        ],
        "still_unchanged_at_new_tau": [
            f'{r["pair_id"]}/{r["class_cn"]}({r["d"]})' for r in rows
            if r["split"] != "test" and r["change"] == "移动"
            and r["deliberate"] and r["d"] <= TAU_NEW
        ],
        "incidental_micro_moves": [
            f'{r["pair_id"]}/{r["class_cn"]}({r["d"]})' for r in rows
            if r["split"] != "test" and r["change"] == "移动" and not r["deliberate"]
        ],
        "test_pairs_above_new_tau": [
            f'{r["pair_id"]}/{r["class_cn"]}({r["d"]})' for r in rows
            if r["split"] == "test" and r["d"] > TAU_NEW
        ],
    }
    with open("analysis/threshold_calibration.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\n" + json.dumps({k: summary[k] for k in
                            ("valley_from_train_val", "static_cluster_max", "smallest_discernible_move",
                             "margin_over_static", "flip_to_moved_at_new_tau",
                             "still_unchanged_at_new_tau", "incidental_micro_moves",
                             "test_pairs_above_new_tau")},
                           ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
