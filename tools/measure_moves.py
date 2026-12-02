#!/usr/bin/env python3
"""Precisely measure the displacement of the moved object in each pair.

  1. Difference -> change regions
  2. Inside each region, split the old outline (gB>gA) from the new outline (gA>gB)
  3. Use the bounding box of the old outline as a template and locate it in the after image with
     FFT normalized cross-correlation -> translation vector
  4. Local fine search (full resolution) -> d = displacement / sqrt(W^2+H^2)

Output: analysis/moves.json
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
from PIL import Image, ImageFilter

from analyze_changes import (SCALE, DIFF_THRESH, MIN_AREA_FULL, build_pairs,
                             connected_components, grad_mag)

COARSE = 4


def integral(img: np.ndarray) -> np.ndarray:
    """Prefix sum, shape (H+1, W+1)."""
    P = np.zeros((img.shape[0] + 1, img.shape[1] + 1))
    P[1:, 1:] = img.cumsum(axis=0).cumsum(axis=1)
    return P


def window_sum(ii: np.ndarray, th: int, tw: int) -> np.ndarray:
    """Sum over all th x tw windows, result shape (H-th+1, W-tw+1)."""
    return ii[th:, tw:] - ii[:-th, tw:] - ii[th:, :-tw] + ii[:-th, :-tw]


def ncc_map(img: np.ndarray, tmpl: np.ndarray) -> np.ndarray:
    """Normalized cross-correlation map: ncc_map[y, x] = similarity between img[y:y+th, x:x+tw] and tmpl."""
    H, W = img.shape
    th, tw = tmpl.shape
    F = np.fft.rfft2(img, s=(H, W))
    T = np.fft.rfft2(tmpl[::-1, ::-1], s=(H, W))
    # The peak of the raw correlation map corresponds to the "bottom-right corner of the template" position, so shift the whole map by (th-1, tw-1) to align it with the "top-left corner"
    corr = np.fft.irfft2(F * T, s=(H, W))[th - 1: H, tw - 1: W]
    i1 = integral(img)
    i2 = integral(img.astype(np.float64) ** 2)
    S1 = window_sum(i1, th, tw)
    S2 = window_sum(i2, th, tw)
    n = th * tw
    num = corr - S1 * tmpl.sum() / n
    t_energy = max(float((tmpl ** 2).sum() - tmpl.sum() ** 2 / n), 1e-6)
    den = np.sqrt(np.maximum(S2 - S1 * S1 / n, 1e-6) * t_energy)
    return num / den


def ncc_score(img, tmpl, y, x):
    h, w = tmpl.shape
    patch = img[y:y + h, x:x + w]
    if patch.shape != tmpl.shape:
        return -1e9
    t = tmpl - tmpl.mean(); p = patch - patch.mean()
    den = np.sqrt((t * t).sum() * (p * p).sum())
    return -1e9 if den < 1e-6 else float((t * p).sum() / den)


def analyze_pair(pair):
    b_img = Image.open(pair["before_path"]).convert("RGB")
    a_img = Image.open(pair["after_path"]).convert("RGB")
    b = np.asarray(b_img, np.float32); a = np.asarray(a_img, np.float32)
    H, W = b.shape[:2]
    diag = float((W * W + H * H) ** 0.5)
    gb = grad_mag(b.mean(axis=2)); ga = grad_mag(a.mean(axis=2))
    bg = b.mean(axis=2); ag = a.mean(axis=2)

    diff = np.abs(b - a).max(axis=2)
    mask_full = diff > DIFF_THRESH
    small = Image.fromarray((mask_full * 255).astype(np.uint8)).resize(
        (W // SCALE, H // SCALE), Image.BILINEAR)
    sm = (np.asarray(small) > 100).astype(np.uint8) * 255
    sm = np.asarray(Image.fromarray(sm).filter(ImageFilter.MinFilter(3))
                    .filter(ImageFilter.MaxFilter(5))) > 127
    dw = W // SCALE

    results = []
    for comp in connected_components(sm):
        area_full = len(comp) * SCALE * SCALE
        if area_full < MIN_AREA_FULL:
            continue
        ys2 = (comp // dw) * SCALE
        xs2 = (comp % dw) * SCALE
        region = np.zeros((H, W), bool)
        region[ys2, xs2] = True
        old_part = region & (gb > ga)
        new_part = region & (ga > gb)
        n_old, n_new = int(old_part.sum()), int(new_part.sum())

        if n_old >= 400 and n_new >= 400:
            oy, ox = np.nonzero(old_part)
            ny, nx = np.nonzero(new_part)
            y1, y2 = int(oy.min()), int(oy.max()) + 1
            x1, x2 = int(ox.min()), int(ox.max()) + 1
            pad = 15
            ty1, tx1 = max(0, y1 - pad), max(0, x1 - pad)
            ty2, tx2 = min(H, y2 + pad), min(W, x2 + pad)
            th, tw = ty2 - ty1, tx2 - tx1
            if th < 16 or tw < 16:
                continue
            tmpl_full = bg[ty1:ty2, tx1:tx2].copy()

            # Search range: the union of the old and new outlines, expanded by 250px
            sy1 = max(0, min(y1, int(ny.min())) - 250); sy2 = min(H, max(y2, int(ny.max())) + 250)
            sx1 = max(0, min(x1, int(nx.min())) - 250); sx2 = min(W, max(x2, int(nx.max())) + 250)

            cth, ctw = max(4, th // COARSE), max(4, tw // COARSE)
            small_a = np.asarray(Image.fromarray(ag.astype(np.uint8)).resize(
                (W // COARSE, H // COARSE), Image.LANCZOS)).astype(np.float32)
            small_t = np.asarray(Image.fromarray(tmpl_full.astype(np.uint8)).resize(
                (ctw, cth), Image.LANCZOS)).astype(np.float32)
            ncc = ncc_map(small_a, small_t)
            cy1, cy2 = sy1 // COARSE, sy2 // COARSE
            cx1, cx2 = sx1 // COARSE, sx2 // COARSE
            cy2 = min(cy2, ncc.shape[0]); cx2 = min(cx2, ncc.shape[1])
            if cy2 <= cy1 or cx2 <= cx1:
                continue
            sub = ncc[cy1:cy2, cx1:cx2]
            iy, ix = np.unravel_index(np.argmax(sub), sub.shape)
            gy = (cy1 + iy) * COARSE
            gx = (cx1 + ix) * COARSE

            best = (-1e9, 0, 0)
            for dy in range(-12, 13):
                for dx in range(-12, 13):
                    s = ncc_score(ag, tmpl_full, gy + dy, gx + dx)
                    if s > best[0]:
                        best = (s, dx, dy)
            s, ddx, ddy = best
            dx = (gx - tx1) + ddx
            dy = (gy - ty1) + ddy
            disp = float(np.hypot(dx, dy))
            results.append({
                "kind": "moved",
                "bbox_before": [tx1, ty1, tx2, ty2],
                "center_before": [round((tx1 + tx2) / 2, 1), round((ty1 + ty2) / 2, 1)],
                "center_after": [round((tx1 + tx2) / 2 + dx, 1), round((ty1 + ty2) / 2 + dy, 1)],
                "dx": round(float(dx), 1), "dy": round(float(dy), 1),
                "displacement_px": round(disp, 1),
                "d": round(disp / diag, 4),
                "ncc": round(float(s), 4),
                "area_px": int(area_full),
            })
        elif n_new >= 400:
            ny, nx = np.nonzero(new_part)
            results.append({"kind": "added",
                            "bbox_after": [int(nx.min()), int(ny.min()), int(nx.max()) + 1, int(ny.max()) + 1],
                            "center": [round(float(nx.mean()), 1), round(float(ny.mean()), 1)],
                            "area_px": int(area_full)})
        elif n_old >= 400:
            oy, ox = np.nonzero(old_part)
            results.append({"kind": "removed",
                            "bbox_before": [int(ox.min()), int(oy.min()), int(ox.max()) + 1, int(oy.max()) + 1],
                            "center": [round(float(ox.mean()), 1), round(float(oy.mean()), 1)],
                            "area_px": int(area_full)})
    results.sort(key=lambda r: -r["area_px"])
    return {"pair_id": pair["pair_id"], "group": pair["group"], "before": pair["before"],
            "after": pair["after"], "width": W, "height": H, "diagonal_px": round(diag, 1),
            "changes": results[:5]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="analysis")
    args = ap.parse_args()
    pairs = build_pairs(args.data)
    out = []
    for i, p in enumerate(pairs, 1):
        res = analyze_pair(p)
        out.append(res)
        desc = ", ".join(
            (f'{c["kind"]} d={c["d"]:.4f} ({c["displacement_px"]:.0f}px ncc={c["ncc"]:.2f})'
             if c["kind"] == "moved" else c["kind"]) for c in res["changes"]) or "none"
        print(f'[{i:2d}/{len(pairs)}] {p["pair_id"]}: {desc}', flush=True)
    with open(os.path.join(args.out, "moves.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("done")


if __name__ == "__main__":
    main()
