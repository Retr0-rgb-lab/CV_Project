#!/usr/bin/env python3
"""最终位移估计: 跨区域合并同一物体的新旧轮廓后, 计算质心差。

步骤:
  1. 差分 -> 变化区域
  2. 每个区域内用梯度差分离: old_part(gB-gA>m) / new_part(gA-gB>m)
  3. 归类区域:
       moved  = 同时含大量 old 与 new (同一物体的前后足迹都在此)
       left   = 只有 old (物体离开 / 移动的旧侧)
       appeared = 只有 new (物体出现 / 移动的新侧)
  4. 合并所有 moved+left 的 old_part 与 所有 moved+appeared 的 new_part,
     两者质心差 = 位移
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
