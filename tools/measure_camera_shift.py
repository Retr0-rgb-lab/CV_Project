#!/usr/bin/env python3
"""Direct measurement of the camera shift: image registration on the background texture (desk cover pattern / stickers / wood grain).

For each pair:
  1. Take several "background" patches from the before image (image corners, away from the objects)
  2. Find the best matching offset of each patch in the after image with FFT normalized cross-correlation
  3. The median of the per-patch offsets = the camera shift

An offset near 0 -> the camera was fixed (compliant); a significant offset -> the camera moved (violates the Fixed camera requirement).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_changes import build_pairs
from measure_moves import ncc_map

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Background patches picked per group (corners, away from the objects), format: (x, y, w, h)
PATCHES = {
    "G": [(40, 40, 420, 420), (40, 2450, 420, 420)],
    "HK": [(40, 40, 420, 420), (40, 2350, 420, 420)],
    "G6": [(40, 40, 420, 420), (3000, 40, 420, 420)],
    "G7": [(40, 40, 420, 420), (3000, 40, 420, 420)],
    "G8": [(40, 40, 420, 420), (3000, 40, 420, 420)],
    "G9": [(40, 40, 420, 420), (3000, 40, 420, 420)],
    "G10": [(40, 40, 420, 420), (3000, 40, 420, 420)],
}


def shift_of(before_path, after_path, patches, max_shift=260):
    b = np.asarray(Image.open(before_path).convert("L"), np.float32)
    a = np.asarray(Image.open(after_path).convert("L"), np.float32)
    shifts = []
    for (px, py, pw, ph) in patches:
        if py + ph > b.shape[0] or px + pw > b.shape[1]:
            continue
        T = b[py:py + ph, px:px + pw]
        if T.std() < 3:          # no texture, unreliable
            continue
        ncc = ncc_map(a, T)
        ys, xs = np.mgrid[0:ncc.shape[0], 0:ncc.shape[1]]
        mask = ((xs >= px - max_shift) & (xs <= px + max_shift)
                & (ys >= py - max_shift) & (ys <= py + max_shift))
        ncc = np.where(mask, ncc, -1e9)
        iy, ix = np.unravel_index(np.argmax(ncc), ncc.shape)
        shifts.append((int(ix - px), int(iy - py), float(ncc[iy, ix])))
    if not shifts:
        return None
    dx = float(np.median([s[0] for s in shifts]))
    dy = float(np.median([s[1] for s in shifts]))
    return {"dx": dx, "dy": dy, "shift_px": float(np.hypot(dx, dy)),
            "ncc": float(np.median([s[2] for s in shifts])), "n_blocks": len(shifts)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--groups", default="G1,G2,G3,G4,G5,HK,G6,G7,G8,G9,G10")
    ap.add_argument("--out", default="analysis/camera_shift.json")
    args = ap.parse_args()
    os.chdir(ROOT)

    gs = args.groups.split(",")
    pairs = [p for p in build_pairs(args.data) if p["group"] in gs]
    out = []
    for i, p in enumerate(pairs, 1):
        key = p["group"] if p["group"] in PATCHES else (
            "G" if p["group"].startswith("G") and p["group"][1].isdigit() and p["group"] in
            ("G1", "G2", "G3", "G4", "G5") else p["group"])
        pat = PATCHES.get(key) or PATCHES.get(p["group"][:2], PATCHES["G"])
        r = shift_of(p["before_path"], p["after_path"], pat)
        if r:
            r.update({"pair_id": p["pair_id"], "group": p["group"]})
            out.append(r)
        if i % 20 == 0:
            print(f"  [{i}/{len(pairs)}]", flush=True)

    print("\n=== Camera shift (background texture registration) ===")
    import collections
    for g in gs:
        v = [r for r in out if r["group"] == g]
        if not v:
            continue
        sh = sorted(r["shift_px"] for r in v)
        print(f"  {g:4s} {len(v):2d} pairs  median shift {sh[len(sh)//2]:6.1f}px  max {max(sh):6.1f}px  "
              f"{sum(1 for x in sh if x > 20)} pairs above 20px")
    bad = [r for r in out if r["shift_px"] > 20]
    print(f"\n=== Pairs judged as camera movement (>20px): {len(bad)} ===")
    for r in sorted(bad, key=lambda r: -r["shift_px"]):
        print(f"  {r['pair_id']:10s} shift {r['shift_px']:6.1f}px  (dx={r['dx']:+.0f}, dy={r['dy']:+.0f}, ncc={r['ncc']:.3f})")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()
