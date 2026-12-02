#!/usr/bin/env python3
"""DeskCheck change localization: automatically detect moved / added / removed objects from the before/after difference.

Method:
  1. Pixel-wise difference -> 1/4 downsample -> binarize -> erode (dilate) to drop thin-edge noise
  2. Connected components -> one candidate change region each
  3. Pair the regions two by two: appearance matching decides which is the before footprint and which is the after footprint
     -> a pair = moved (with a real displacement);  a leftover = added or removed (decided by the desk background colour)

Outputs:
  analysis/changes.json    structured change results per pair
  analysis/strip_G*.jpg    before|after comparison strip of the change regions per group
"""
from __future__ import annotations

import argparse
import json
import os
import re
from collections import deque

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

SCALE = 4
DIFF_THRESH = 26
MIN_AREA_FULL = 2500     # minimum changed area at full resolution (px^2)

# Standard naming: {group}_P{two-digit index}_{before|after}_{original file name}
# The group name allows letters plus optional digits (e.g. G1 / HK)
PAIR_NAME_RE = re.compile(r"^([A-Za-z]{1,4}[0-9]*)_P(\d+)_(before|after)_(.+)$")


def sort_key(name: str):
    """Support standard naming (pair index first, then before/after order); legacy names fall back to the old logic."""
    m = PAIR_NAME_RE.match(name)
    if m:
        return (0, int(m.group(2)), 0 if m.group(3) == "before" else 1, m.group(4))
    m2 = re.match(r"^(\d+)_", name)
    if m2:
        return (1, int(m2.group(1)), 0, name)
    d = re.findall(r"\d+", name)
    return (1, int(d[-1]) if d else 0, 0, name)


def build_pairs(data_dir: str) -> list[dict]:
    """List every pair.

    data_dir can be:
      - the project data root data/      -> data/images/<group>/* is used automatically
      - the image root directly, data/images/
    Pairing: explicit pairing by the {group}_P{nn}_{before|after}_ part of the file name first;
    without standard naming, fall back to pairing consecutive files by position.
    """
    img_root = data_dir
    if os.path.isdir(os.path.join(data_dir, "images")):
        img_root = os.path.join(data_dir, "images")

    pairs = []
    for group in sorted(os.listdir(img_root)):
        gdir = os.path.join(img_root, group)
        if not os.path.isdir(gdir):
            continue
        files = sorted(os.listdir(gdir), key=sort_key)

        named: dict[int, dict[str, str]] = {}
        for f in files:
            m = PAIR_NAME_RE.match(f)
            if m and m.group(1) == group:
                named.setdefault(int(m.group(2)), {})[m.group(3)] = f

        if named:      # standard naming: pair explicitly by pair_id
            for idx in sorted(named):
                slot = named[idx]
                if "before" not in slot or "after" not in slot:
                    raise SystemExit(f"{group}_P{idx:02d}: missing before or after")
                pairs.append({
                    "pair_id": f"{group}_P{idx:02d}", "group": group,
                    "before": slot["before"], "after": slot["after"],
                    "before_path": os.path.join(gdir, slot["before"]),
                    "after_path": os.path.join(gdir, slot["after"]),
                    "image_root": img_root,
                })
            continue

        # Positional fallback pairing is only allowed for legacy names (IMG_xxx / N_IMG_xxx);
        # anything else (e.g. raw captures whose pairing is still undecided) is skipped,
        # so it cannot be mistaken for a pair
        legacy = all(re.match(r"^(IMG_|\d+_)", f) for f in files)
        if not legacy or len(files) % 2:
            continue
        for i in range(0, len(files), 2):    # legacy naming: pair consecutive files by position
            pairs.append({
                "pair_id": f"{group}_P{i // 2 + 1:02d}", "group": group,
                "before": files[i], "after": files[i + 1],
                "before_path": os.path.join(gdir, files[i]),
                "after_path": os.path.join(gdir, files[i + 1]),
                "image_root": img_root,
            })
    return pairs


def connected_components(mask: np.ndarray) -> list[np.ndarray]:
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return []
    remaining = set((ys * w + xs).tolist())
    comps = []
    while remaining:
        seed = remaining.pop()
        q = deque([seed]); comp = [seed]
        while q:
            p = q.popleft()
            y, x = divmod(p, w)
            for ny, nx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if 0 <= ny < h and 0 <= nx < w:
                    t = ny * w + nx
                    if t in remaining:
                        remaining.remove(t); q.append(t); comp.append(t)
        comps.append(np.array(comp))
    return comps


def desk_color(img: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray:
    """Median colour of the ring around the bbox, used as the desk background colour estimate."""
    x1, y1, x2, y2 = bbox
    H, W = img.shape[:2]
    pad = int(0.6 * max(x2 - x1, y2 - y1))
    ox1, oy1 = max(0, x1 - pad), max(0, y1 - pad)
    ox2, oy2 = min(W, x2 + pad), min(H, y2 + pad)
    ring = np.ones((oy2 - oy1, ox2 - ox1), bool)
    ix1, iy1 = x1 - ox1, y1 - oy1
    ix2, iy2 = x2 - ox1, y2 - oy1
    ring[max(0, iy1):iy2, max(0, ix1):ix2] = False
    if ring.sum() < 50:
        return np.array([200, 200, 200], np.float32)
    return np.median(img[oy1:oy2, ox1:ox2][ring].reshape(-1, 3), axis=0)


def region_signature(img: np.ndarray, mask_full: np.ndarray) -> np.ndarray:
    px = img[mask_full]
    if len(px) == 0:
        return np.zeros(3, np.float32)
    return px.mean(axis=0)


def grad_mag(gray: np.ndarray) -> np.ndarray:
    """Sobel-like approximation of the gradient magnitude."""
    gx = np.zeros_like(gray); gy = np.zeros_like(gray)
    gx[:, 1:-1] = gray[:, 2:] - gray[:, :-2]
    gy[1:-1, :] = gray[2:, :] - gray[:-2, :]
    return np.abs(gx) + np.abs(gy)


def analyze(pair: dict) -> dict:
    b_img = Image.open(pair["before_path"]).convert("RGB")
    a_img = Image.open(pair["after_path"]).convert("RGB")
    W, H = b_img.size
    b = np.asarray(b_img, np.int16)
    a = np.asarray(a_img, np.int16)

    diff = np.abs(b - a).max(axis=2).astype(np.uint8)
    mask_full = diff > DIFF_THRESH

    small = Image.fromarray((mask_full * 255).astype(np.uint8)).resize(
        (W // SCALE, H // SCALE), Image.BILINEAR)
    sm = (np.asarray(small) > 100).astype(np.uint8) * 255
    sm_img = Image.fromarray(sm).filter(ImageFilter.MinFilter(3))   # erosion: drop thin edges
    sm_img = sm_img.filter(ImageFilter.MaxFilter(5))                # dilation: merge nearby neighbours
    sm = np.asarray(sm_img) > 127

    comps = connected_components(sm)
    diag = float((W * W + H * H) ** 0.5)
    gb = grad_mag(b.astype(np.float32).mean(axis=2))
    ga = grad_mag(a.astype(np.float32).mean(axis=2))

    cand = []
    for comp in comps:
        cy, cx = np.divmod(comp, sm.shape[1])
        area_full = len(comp) * SCALE * SCALE
        if area_full < MIN_AREA_FULL:
            continue
        ys2 = (comp // sm.shape[1]) * SCALE
        xs2 = (comp % sm.shape[1]) * SCALE
        m = np.zeros((H, W), bool)
        m[ys2, xs2] = True
        # drop the border pixels so that desk texture does not leak in
        inner = m.copy()
        for _ in range(2):
            e = inner.copy()
            e[1:, :] &= inner[:-1, :]; e[:-1, :] &= inner[1:, :]
            e[:, 1:] &= inner[:, :-1]; e[:, :-1] &= inner[:, 1:]
            inner = e
        use = inner if inner.sum() > 50 else m
        bbox = (int(xs2.min()), int(ys2.min()), int(xs2.max()) + SCALE, int(ys2.max()) + SCALE)
        cand.append({
            "area_px": int(area_full), "bbox": list(bbox),
            "centroid": [float(xs2.mean()), float(ys2.mean())],
            "grad_before": float(gb[use].mean()), "grad_after": float(ga[use].mean()),
            "sig_before": b[use].mean(axis=0).astype(np.float32),
            "sig_after": a[use].mean(axis=0).astype(np.float32),
        })

    # Decide from the edge strength inside the region: edges in before = the object is on the before side
    for c in cand:
        gb_, ga_ = c["grad_before"], c["grad_after"]
        if ga_ > gb_ * 1.25:
            c["side"] = "after"      # the object only appears in after
        elif gb_ > ga_ * 1.25:
            c["side"] = "before"     # present in before, gone in after
        else:
            c["side"] = "both"       # changed in place

    # Pairing: are the after-side and the before-side region the same object (similar area and appearance)?
    after_side = [i for i, c in enumerate(cand) if c["side"] == "after"]
    before_side = [i for i, c in enumerate(cand) if c["side"] == "before"]
    used = set()
    changes = []
    for i in after_side:
        best, best_cost = None, 1e9
        for j in before_side:
            if j in used:
                continue
            ar = cand[i]["area_px"] / max(cand[j]["area_px"], 1)
            if not (0.55 <= ar <= 1.8):
                continue
            cd = float(np.linalg.norm(cand[i]["sig_after"] - cand[j]["sig_before"]))
            if cd > 55:
                continue
            cost = abs(np.log(ar)) * 40 + cd
            if cost < best_cost:
                best, best_cost = j, cost
        if best is None:
            continue
        used.add(i); used.add(best)
        c_b, c_a = cand[best], cand[i]
        disp = float(np.linalg.norm(np.array(c_a["centroid"]) - np.array(c_b["centroid"])))
        changes.append({
            "kind": "moved",
            "bbox_before": c_b["bbox"], "bbox_after": c_a["bbox"],
            "center_before": [round(v, 1) for v in c_b["centroid"]],
            "center_after": [round(v, 1) for v in c_a["centroid"]],
            "displacement_px": round(disp, 1),
            "d": round(disp / diag, 4),
            "area_px": int((c_b["area_px"] + c_a["area_px"]) // 2),
            "match_cost": round(best_cost, 1),
        })

    for i, c in enumerate(cand):
        if i in used:
            continue
        if c["side"] == "after":
            changes.append({"kind": "added", "bbox_before": None, "bbox_after": c["bbox"],
                            "center": [round(v, 1) for v in c["centroid"]], "area_px": c["area_px"]})
        elif c["side"] == "before":
            changes.append({"kind": "removed", "bbox_before": c["bbox"], "bbox_after": None,
                            "center": [round(v, 1) for v in c["centroid"]], "area_px": c["area_px"]})
        else:
            changes.append({"kind": "modified", "bbox_before": c["bbox"], "bbox_after": c["bbox"],
                            "center": [round(v, 1) for v in c["centroid"]], "area_px": c["area_px"]})

    changes.sort(key=lambda c: -c["area_px"])
    return {
        "pair_id": pair["pair_id"], "group": pair["group"],
        "before": pair["before"], "after": pair["after"],
        "width": W, "height": H, "diagonal_px": round(diag, 1),
        "n_changes": len(changes), "changes": changes[:5],
    }


def make_strip(pairs: list[dict], results: dict, out_path: str, cell_w: int = 460) -> None:
    rows = []
    for p in pairs:
        res = results[p["pair_id"]]
        ch = res["changes"][:3]
        if not ch:
            sub = Image.new("RGB", (cell_w * 2, 150), (30, 30, 30))
            d = ImageDraw.Draw(sub)
            d.text((8, 8), f'{p["pair_id"]}  (no significant change)', fill=(120, 255, 120))
            rows.append(sub); continue
        tiles = []
        for c in ch:
            bb = c.get("bbox_before") or c.get("bbox_after")
            x1, y1, x2, y2 = bb
            m = 0.5 * max(x2 - x1, y2 - y1)
            x1, y1 = max(0, x1 - m), max(0, y1 - m)
            x2, y2 = min(res["width"], x2 + m), min(res["height"], y2 + m)
            if x2 - x1 < 20 or y2 - y1 < 20:
                continue
            cb = Image.open(p["before_path"]).convert("RGB").crop((x1, y1, x2, y2))
            ca = Image.open(p["after_path"]).convert("RGB").crop((x1, y1, x2, y2))
            h = 150; w = max(40, int((x2 - x1) * h / (y2 - y1)))
            cb = cb.resize((w, h), Image.LANCZOS); ca = ca.resize((w, h), Image.LANCZOS)
            tiles.append((cb, ca, c))
        if not tiles:
            continue
        tw = sum(t[0].width for t in tiles)
        strip = Image.new("RGB", (tw * 2 + 10, 170), (30, 30, 30))
        d = ImageDraw.Draw(strip)
        off = 0
        for cb, ca, c in tiles:
            strip.paste(cb, (off, 20)); strip.paste(ca, (off + tw, 20))
            if c["kind"] == "moved":
                lab = f'MOVE d={c["d"]:.3f} ({c["displacement_px"]:.0f}px)'
            else:
                lab = c["kind"].upper()
            d.text((off + 4, 5), f'{p["pair_id"]} {lab}', fill=(255, 220, 80))
            off += cb.width
        rows.append(strip)

    W = max(r.width for r in rows); H = sum(r.height for r in rows)
    canvas = Image.new("RGB", (W, H), (25, 25, 25))
    y = 0
    for r in rows:
        canvas.paste(r, (0, y)); y += r.height
    canvas.save(out_path, quality=90)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="analysis")
    args = ap.parse_args()
    pairs = build_pairs(args.data)
    results = {}
    for i, p in enumerate(pairs, 1):
        res = analyze(p)
        results[p["pair_id"]] = res
        kinds = ", ".join(f'{c["kind"]}' + (f' d={c["d"]:.3f}' if c["kind"] == "moved" else "")
                          for c in res["changes"]) or "none"
        print(f'[{i:2d}/{len(pairs)}] {p["pair_id"]}: {kinds}', flush=True)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "changes.json"), "w", encoding="utf-8") as f:
        json.dump(list(results.values()), f, ensure_ascii=False, indent=2)
    for g in sorted({p["group"] for p in pairs}):
        make_strip([p for p in pairs if p["group"] == g], results,
                   os.path.join(args.out, f"strip_{g}.jpg"))
    print("done")


if __name__ == "__main__":
    main()
