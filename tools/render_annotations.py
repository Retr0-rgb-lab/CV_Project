#!/usr/bin/env python3
"""Render the annotation visualizations.

Products:
  annotated/<group>/<image>.jpg  one per source image, with class boxes and class names
  figures/pairs/<pair>.jpg       one per pair: before|after side by side + correspondence
                                 lines + state annotation

Depends on annotations/boxes.json (the source of truth for the boxes) and
tools/dataset_format.py
"""
from __future__ import annotations

import argparse
import os
import sys

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_changes import build_pairs
from dataset_format import (CLASS_CN, CLASSES, CLASS_ID, SPLIT_BY_GROUP, TAU,
                            load_yolo_labels, match_and_classify)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

COLORS = {
    "laptop": (255, 96, 96), "keyboard": (255, 176, 64), "mouse": (120, 220, 120),
    "bottle": (96, 180, 255), "pen": (220, 120, 255), "calculator": (255, 220, 80),
}
STATUS_COLOR = {"移动": (255, 80, 80), "新增": (80, 220, 120), "移除": (255, 170, 40),
                "不变": (150, 150, 150)}

FONT_PATHS = [
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
    "/mnt/c/Windows/Fonts/msyh.ttc",
]


def font(size: int):
    for p in FONT_PATHS:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


F_BOX = font(34)
F_TITLE = font(40)
F_SMALL = font(26)


def draw_image(path, boxes, out_path, scale=0.5):
    im = Image.open(path).convert("RGB")
    W, H = im.size
    im = im.resize((int(W * scale), int(H * scale)), Image.LANCZOS)
    d = ImageDraw.Draw(im)
    for b in boxes:
        cls = b["class"]
        if cls not in CLASS_ID:
            continue
        x1, y1, x2, y2 = [v * scale for v in b["bbox"]]
        c = COLORS[cls]
        d.rectangle([x1, y1, x2, y2], outline=c, width=6)
        label = CLASS_CN[cls]
        if b.get("score") is not None:
            label += f' {float(b["score"]):.2f}'
        tw = d.textlength(label, font=F_BOX)
        d.rectangle([x1, max(0, y1 - 46), x1 + tw + 16, y1], fill=c)
        d.text((x1 + 8, max(0, y1 - 44)), label, fill=(15, 15, 15), font=F_BOX)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    im.save(out_path, quality=90)


def draw_pair(pair, events, boxes, out_path, scale=0.34):
    b_img = Image.open(pair["before_path"]).convert("RGB")
    a_img = Image.open(pair["after_path"]).convert("RGB")
    W, H = b_img.size
    w, h = int(W * scale), int(H * scale)
    b_img = b_img.resize((w, h), Image.LANCZOS)
    a_img = a_img.resize((w, h), Image.LANCZOS)

    TITLE_Y, IMG_Y = 6, 62
    LEG_Y = IMG_Y + h + 12
    canvas = Image.new("RGB", (w * 2 + 30, LEG_Y + 40 + 34 * 6), (18, 18, 18))
    d = ImageDraw.Draw(canvas)

    for im, boxes, side in ((b_img, (boxes.get(pair["before"]) or {}).get("items", []), "BEFORE"),
                            (a_img, (boxes.get(pair["after"]) or {}).get("items", []), "AFTER")):
        ox = 0 if side == "BEFORE" else w + 30
        canvas.paste(im, (ox, IMG_Y))
        for b in boxes:
            cls = b["class"]
            if cls not in CLASS_ID:
                continue
            x1, y1, x2, y2 = [v * scale for v in b["bbox"]]
            c = COLORS[cls]
            d.rectangle([ox + x1, IMG_Y + y1, ox + x2, IMG_Y + y2], outline=c, width=5)
            d.text((ox + x1 + 6, IMG_Y + y1 + 6), CLASS_CN[cls], fill=c, font=F_SMALL)
        tw = d.textlength(side, font=F_TITLE)
        d.rectangle([ox + 6, IMG_Y + 6, ox + 16 + tw, IMG_Y + 56], fill=(0, 0, 0))
        d.text((ox + 12, IMG_Y + 10), side, fill=(200, 220, 255), font=F_TITLE)

    # correspondence lines
    for e in events:
        cls = e["class"]
        c = COLORS.get(cls, (200, 200, 200))
        if e["matched"]:
            cb, ca = e["center_before"], e["center_after"]
            d.line([(cb[0] * scale, IMG_Y + cb[1] * scale),
                    (w + 30 + ca[0] * scale, IMG_Y + ca[1] * scale)], fill=c, width=5)
            for px, py in ((cb[0] * scale, IMG_Y + cb[1] * scale),
                           (w + 30 + ca[0] * scale, IMG_Y + ca[1] * scale)):
                d.ellipse([px - 11, py - 11, px + 11, py + 11], outline=c, width=5)

    d.text((14, TITLE_Y), f'{pair["pair_id"]}   split={SPLIT_BY_GROUP.get(pair["group"],"")}   tau={TAU}',
           fill=(255, 225, 90), font=F_TITLE)

    # legend: colour block = class, text = class + state + d
    y = LEG_Y
    for e in events:
        cls = e["class"]
        c = COLORS.get(cls, (200, 200, 200))
        txt = f'{CLASS_CN[cls]}: {e["status"]}'
        if e["d"] != "":
            txt += f'   d={e["d"]:.4f}  ({e["displacement_px"]:.0f}px)'
        d.rectangle([14, y + 6, 36, y + 28], fill=c)
        d.text((48, y), txt, fill=(235, 235, 235), font=F_SMALL)
        y += 34
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    canvas.save(out_path, quality=88)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default=".")
    args = ap.parse_args()
    os.chdir(ROOT)

    pairs = build_pairs(args.data)
    boxes = load_yolo_labels(args.data)
    if not boxes:
        raise SystemExit(f"{args.data}/labels has no labels")
    labeled = set(boxes)
    pairs = [p for p in pairs if p["before"] in labeled and p["after"] in labeled]
    events = match_and_classify(pairs, boxes)
    by_pair: dict[str, list] = {}
    for e in events:
        by_pair.setdefault(e["pair_id"], []).append(e)

    n_img = 0
    for p in pairs:
        for fn in (p["before"], p["after"]):
            out = os.path.join(args.out, "annotated", p["group"], fn)
            src = p["before_path"] if fn == p["before"] else p["after_path"]
            draw_image(src, (boxes.get(fn) or {}).get("items", []), out)
            n_img += 1
    n_pair = 0
    for p in pairs:
        out = os.path.join(args.out, "figures", "pairs", f'{p["pair_id"]}.jpg')
        draw_pair(p, by_pair.get(p["pair_id"], []), boxes, out)
        n_pair += 1
    print(f"rendered {n_img} single-image annotations and {n_pair} pair comparison figures")
    print(f"  single images: {args.out}/annotated/<group>/<image>.jpg")
    print(f"  comparison: {args.out}/figures/pairs/<pair>.jpg")


if __name__ == "__main__":
    main()
