#!/usr/bin/env python3
"""Shadow evaluation: what would the metrics be if the missing calculator labels
were added to the ground truth?

Purpose
-------
Two pairs in the test split (HK_P51 / HK_P52) contain a calculator lying face
down that was never annotated. The models detect it confidently, so the
evaluation currently books those correct detections as "false positives".
This script answers two questions WITHOUT touching any ground-truth file:

  1. how much do the reported metrics move, and in which direction;
  2. does the ranking of the compared arms change (which is what the final
     scheme decision depends on).

The boxes used for the simulated annotation come from the model's own
highest-confidence prediction, so they approximate what a human would draw
(a human must still draw the real ones).

Usage
-----
    python3 tools/eval_shadow_missing.py --runs analysis/runs/retr0/*/ \
        --out analysis/results/shadow_missing_fix.csv
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import eval_detector as ED  # noqa: E402
import eval_states as ES  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# The pairs whose missing calculator labels are simulated here.
TARGET_PAIRS = ("HK_P51", "HK_P52")


def pair_of(image_path: str) -> str:
    base = os.path.basename(image_path)
    for tag in ("_before_", "_after_"):
        if tag in base:
            return base.split(tag)[0]
    return base.rsplit(".", 1)[0]


def side_of(image_path: str) -> str:
    return "before" if "_before" in image_path else "after"


def collect_fix_boxes(pred_files: list[str]) -> dict:
    """{(pair, side): (box, conf)} -- the highest-confidence calculator box."""
    best: dict = {}
    for pf in pred_files:
        if not os.path.exists(pf):
            continue
        with open(pf, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["class"] != "calculator":
                    continue
                pid = pair_of(r["image"])
                if pid not in TARGET_PAIRS:
                    continue
                key = (pid, side_of(r["image"]))
                conf = float(r["conf"])
                if key not in best or conf > best[key][1]:
                    best[key] = ([float(r[k]) for k in ("x1", "y1", "x2", "y2")], conf)
    return best


def main() -> None:
    ap = argparse.ArgumentParser(description="Shadow evaluation of the missing-label fix")
    ap.add_argument("--runs", nargs="+", default=sorted(glob.glob(
        os.path.join(REPO, "analysis", "runs", "*", "*"))),
        help="run directories to compare")
    ap.add_argument("--out", help="CSV output")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    args = ap.parse_args()

    pairs = ES.load_pairs([args.split])
    gt0_states = ES.load_gt_events([args.split])
    img_paths = ED.read_split_images(args.split)
    gt0_det = ED.load_gt(img_paths, os.path.join(REPO, "data"))

    rows = []
    for run in args.runs:
        pv, pt = os.path.join(run, "preds_val.csv"), os.path.join(run, "preds_test.csv")
        if not (os.path.exists(pv) and os.path.exists(pt)):
            continue
        arm = os.path.basename(run)
        preds = ED.predict_from_csv(pv), ED.predict_from_csv(pt)
        preds_all = {**preds[0], **preds[1]}

        fix = collect_fix_boxes([pv, pt])
        if not fix:
            continue

        # --- state layer ---
        pe = ES.predict_events(pairs, preds_all, 0.25, 0.03)
        gt1 = dict(gt0_states)
        for (pid, side), (box, _c) in fix.items():
            gt1[(pid, "calculator")] = {
                "status": "不变", "change": "移动", "d": None, "deliberate": "",
                "bbox_before": ";".join(str(x) for x in box) if side == "before" else "",
                "bbox_after": ";".join(str(x) for x in box) if side == "after" else "",
            }
        m0, _ = ES.evaluate(pairs, gt0_states, pe, 0.03)
        m1, _ = ES.evaluate(pairs, gt1, pe, 0.03)

        # --- detection layer ---
        # NOTE: the detector must only see predictions for images that are in
        # the ground truth, otherwise the images of the other split are
        # counted as pure false positives and the AP collapses.
        gt1_det = {k: {"size": v["size"], "items": list(v["items"])} for k, v in gt0_det.items()}
        for (pid, side), (box, _c) in fix.items():
            key = next((p for p in gt0_det if os.path.basename(p).startswith(pid)
                        and side_of(p) == side), None)
            if key:
                gt1_det[key]["items"].append({
                    "cls": "calculator", "cx": 0, "cy": 0, "w": 0, "h": 0, "bbox": box})
        det_preds = {k: v for k, v in preds_all.items() if k in gt0_det}
        d0 = ED.evaluate(det_preds, gt0_det, 1280)
        d1 = ED.evaluate(det_preds, gt1_det, 1280)
        s0, _ = ED.summarize(d0, det_preds, gt0_det, 1280, 0.25)
        s1, _ = ED.summarize(d1, det_preds, gt1_det, 1280, 0.25)
        ap0 = [r for r in s0 if r["class"] == "ALL(macro)"][0]
        ap1 = [r for r in s1 if r["class"] == "ALL(macro)"][0]

        rows.append({
            "arm": arm,
            "state_macro_f1_before": round(m0["macro_f1"], 4),
            "state_macro_f1_after": round(m1["macro_f1"], 4),
            "state_macro_f1_delta": round(m1["macro_f1"] - m0["macro_f1"], 4),
            "state_acc_before": round(m0["accuracy"], 4),
            "state_acc_after": round(m1["accuracy"], 4),
            "spurious_before": m0["n_spurious_events"],
            "spurious_after": m1["n_spurious_events"],
            "fa_rate_before": round(m0["false_alarm_rate"], 4),
            "fa_rate_after": round(m1["false_alarm_rate"], 4),
            "det_ap50_before": round(float(ap0["ap50"]), 4),
            "det_ap50_after": round(float(ap1["ap50"]), 4),
            "det_ap50_95_before": round(float(ap0["ap50_95"]), 4),
            "det_ap50_95_after": round(float(ap1["ap50_95"]), 4),
        })

    if not rows:
        print("no comparable runs found")
        return

    rows.sort(key=lambda r: -r["state_macro_f1_before"])
    print(f"{'arm':<26}{'macroF1前':>11}{'macroF1后':>11}{'Δ':>9}{'误报前':>9}{'误报后':>9}"
          f"{'AP50前':>9}{'AP50后':>9}")
    for r in rows:
        print(f"{r['arm']:<26}{r['state_macro_f1_before']:>11.4f}{r['state_macro_f1_after']:>11.4f}"
              f"{r['state_macro_f1_delta']:>9.4f}{r['fa_rate_before']:>9.4f}{r['fa_rate_after']:>9.4f}"
              f"{r['det_ap50_before']:>9.4f}{r['det_ap50_after']:>9.4f}")

    before = [r["arm"] for r in rows]
    after = [r["arm"] for r in sorted(rows, key=lambda r: -r["state_macro_f1_after"])]
    print(f"\nranking before the fix: {', '.join(before)}")
    print(f"ranking after  the fix: {', '.join(after)}")
    print("ranking unchanged" if before == after else "RANKING CHANGED -> re-check the decision")

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"\nWritten: {os.path.relpath(args.out, REPO)}")


if __name__ == "__main__":
    main()
