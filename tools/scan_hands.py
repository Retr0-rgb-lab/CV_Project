#!/usr/bin/env python3
"""Screen frame by frame for images with a hand in frame (skin-tone segmentation + the YOLO person class, the union of both paths).

Skin-tone threshold calibration (this group's desk is light wood, which is warm in itself):
  desk S ~ 76,  skin S ~ 124  -> taking S >= 100 separates them effectively

Outputs:
  analysis/handscan.json   per-image decision details
  analysis/hand_flagged.txt file names judged to contain a hand
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageFilter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SKIN_MIN_S = 100


def skin_ratio(im: Image.Image):
    hsv = np.asarray(im.convert("HSV"), np.int16)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    m = (((h >= 0) & (h <= 30)) | ((h >= 165) & (h <= 179))) \
        & (s >= SKIN_MIN_S) & (v >= 60) & (v <= 245)
    if not m.any():
        return 0.0, (0, 0, 0, 0)
    mm = Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(9))
    a = np.asarray(mm) > 127
    h_, w_ = a.shape
    visited = np.zeros_like(a, bool)
    best = 0
    bbox = (0, 0, 0, 0)
    ys, xs = np.nonzero(a)
    for sy, sx in zip(ys, xs):
        if visited[sy, sx]:
            continue
        stack = [(sy, sx)]
        visited[sy, sx] = True
        miny = maxy = sy
        minx = maxx = sx
        cnt = 0
        while stack:
            y, x = stack.pop()
            cnt += 1
            miny = min(miny, y); maxy = max(maxy, y)
            minx = min(minx, x); maxx = max(maxx, x)
            for ny, nx in ((y-1, x), (y+1, x), (y, x-1), (y, x+1)):
                if 0 <= ny < h_ and 0 <= nx < w_ and a[ny, nx] and not visited[ny, nx]:
                    visited[ny, nx] = True
                    stack.append((ny, nx))
        if cnt > best:
            best = cnt
            bbox = (minx, miny, maxx, maxy)
    return best / m.size, bbox


def yolo_person(im_path: str, model="models/yolov8n.pt", imgsz=1600, conf=0.25):
    """Detect the person class with ultralytics. Returns [(conf, bbox), ...]"""
    try:
        code = (
            "import sys,json;from ultralytics import YOLO;"
            f"r=YOLO({model!r}).predict({im_path!r},imgsz={imgsz},conf={conf},"
            "classes=[0],verbose=False,device='cpu')[0];"
            "b=[(round(float(x.conf),3),[round(float(v),1) for v in x.xyxy[0].tolist()]) for x in r.boxes];"
            "print(json.dumps(b))"
        )
        out = subprocess.run([sys.executable, "-c", code],
                             capture_output=True, text=True, timeout=600)
        if out.returncode != 0:
            return []
        return json.loads(out.stdout.strip().splitlines()[-1]) if out.stdout.strip() else []
    except Exception as e:
        print("  YOLO failed:", e)
        return []


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="HK")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="analysis")
    ap.add_argument("--no-yolo", action="store_true")
    ap.add_argument("--skin-threshold", type=int, default=6000)
    args = ap.parse_args()
    os.chdir(ROOT)

    gdir = os.path.join(args.data, "images", args.group)
    files = sorted(os.listdir(gdir))
    print(f"Scanning {args.group}: {len(files)} images")

    results = []
    for i, fn in enumerate(files, 1):
        full = os.path.join(gdir, fn)
        im = Image.open(full).convert("RGB")
        W, H = im.size
        small = im.resize((W // 4, H // 4), Image.LANCZOS)
        ratio, bbox = skin_ratio(small)
        area_px = ratio * W * H
        sw, sh = small.size
        touch_border = bool(bbox[0] <= 3 or bbox[1] <= 3 or bbox[2] >= sw - 3 or bbox[3] >= sh - 3)
        persons = [] if args.no_yolo else yolo_person(full)
        results.append({
            "file": fn, "size": [W, H],
            "skin_ratio": round(ratio, 5), "skin_area_px": int(area_px),
            "skin_bbox_small": [int(v) for v in bbox],
            "touch_border": touch_border,
            "person": persons,
            "flagged": bool(persons) or (area_px > args.skin_threshold and touch_border),
        })
        if i % 20 == 0:
            print(f"  [{i}/{len(files)}]", flush=True)

    results.sort(key=lambda r: -r["skin_ratio"])
    print("\nTop 15 by skin area:")
    for r in results[:15]:
        print(f"  {r['skin_ratio']*100:6.3f}%  {r['skin_area_px']:>9d}px  "
              f"person={len(r['person'])}  {'FLAG' if r['flagged'] else '    '}  {r['file']}")

    flagged = [r for r in results if r["flagged"]]
    print(f"\nImages judged to contain a hand or a person: {len(flagged)}")
    for r in flagged:
        print(f"   {r['file']}  skin={r['skin_ratio']*100:.3f}% person={r['person']}")

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "handscan.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    with open(os.path.join(args.out, "hand_flagged.txt"), "w", encoding="utf-8") as f:
        for r in flagged:
            f.write(r["file"] + "\n")
    print(f"\n-> {args.out}/handscan.json, {args.out}/hand_flagged.txt")


if __name__ == "__main__":
    main()
