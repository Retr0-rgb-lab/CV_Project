#!/usr/bin/env python3
"""Final displacement estimate: merge the old and new outlines of the same object across regions, then compute the centroid difference.

Steps:
  1. Difference -> change regions
  2. Inside each region, split by gradient difference: old_part(gB-gA>m) / new_part(gA-gB>m)
  3. Classify the regions:
       moved  = contains plenty of both old and new (the before and after footprints of the same object are here)
       left   = only old (the object left / the old side of a move)
       appeared = only new (the object appeared / the new side of a move)
  4. Merge the old_part of all moved+left with the new_part of all moved+appeared;
     the difference of the two centroids = the displacement
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
from PIL import Image, ImageFilter

from analyze_changes import (SCALE, DIFF_THRESH, MIN_AREA_FULL, build_pairs,
                             connected_components, grad_mag)

MARGIN = 22


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="analysis")
    ap.add_argument("--margin", type=int, default=MARGIN)
    args = ap.parse_args()

    out = []
    for p in build_pairs(args.data):
        b = np.asarray(Image.open(p["before_path"]).convert("RGB"), np.float32)
        a = np.asarray(Image.open(p["after_path"]).convert("RGB"), np.float32)
        H, W = b.shape[:2]
        diag = float((W * W + H * H) ** 0.5)
        gb = grad_mag(b.mean(axis=2)); ga = grad_mag(a.mean(axis=2))
        diff = np.abs(b - a).max(axis=2)
        small = Image.fromarray(((diff > DIFF_THRESH) * 255).astype(np.uint8)).resize(
            (W // SCALE, H // SCALE), Image.BILINEAR)
        sm = (np.asarray(small) > 100).astype(np.uint8) * 255
        sm = np.asarray(Image.fromarray(sm).filter(ImageFilter.MinFilter(3))
                        .filter(ImageFilter.MaxFilter(5))) > 127
        dw = W // SCALE

        old_pts, new_pts, regions = [], [], []
        for comp in connected_components(sm):
            if len(comp) * SCALE * SCALE < MIN_AREA_FULL:
                continue
            ys2 = (comp // dw) * SCALE
            xs2 = (comp % dw) * SCALE
            reg = np.zeros((H, W), bool)
            reg[ys2, xs2] = True
            op = reg & ((gb - ga) > args.margin)
            np_ = reg & ((ga - gb) > args.margin)
            n_o, n_n = int(op.sum()), int(np_.sum())
            kind = "both" if (n_o >= 400 and n_n >= 400) else ("old" if n_o >= 400 else
                                                              ("new" if n_n >= 400 else "weak"))
            regions.append({"area_px": int(len(comp) * SCALE * SCALE), "kind": kind,
                            "n_old": n_o, "n_new": n_n})
            if kind in ("both", "old"):
                oy, ox = np.nonzero(op)
                if len(ox):
                    old_pts.append(np.stack([ox, oy], 1))
            if kind in ("both", "new"):
                ny, nx = np.nonzero(np_)
                if len(nx):
                    new_pts.append(np.stack([nx, ny], 1))

        res = {"pair_id": p["pair_id"], "group": p["group"], "before": p["before"],
               "after": p["after"], "diagonal_px": round(diag, 1), "regions": regions[:6]}
        if old_pts and new_pts:
            O = np.concatenate(old_pts); N = np.concatenate(new_pts)
            oc, nc = O.mean(axis=0), N.mean(axis=0)
            dpx = float(np.hypot(nc[0] - oc[0], nc[1] - oc[1]))
            res["estimate"] = {
                "old_centroid": [round(float(oc[0]), 1), round(float(oc[1]), 1)],
                "new_centroid": [round(float(nc[0]), 1), round(float(nc[1]), 1)],
                "n_old_px": int(len(O)), "n_new_px": int(len(N)),
                "displacement_px": round(dpx, 1), "d": round(dpx / diag, 4),
                "above_tau": bool(dpx / diag > 0.05),
            }
        regions.sort(key=lambda r: -r["area_px"])
        res["regions"] = regions[:6]
        out.append(res)
        e = res.get("estimate")
        print(f'{p["pair_id"]}: ' + (f'd={e["d"]:.4f} ({e["displacement_px"]:.0f}px) '
                                    f'{"ABOVE" if e["above_tau"] else "below"} tau' if e else 'no estimate')
              + f' | {len(regions)} regions', flush=True)

    with open(os.path.join(args.out, "displacement.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("done")


if __name__ == "__main__":
    main()
