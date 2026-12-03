#!/usr/bin/env python3
"""Model-assisted label audit: find ground-truth labels the model sees but we did not mark.

Why this exists
---------------
The jitter metric cannot see a *missing* label: if an object was never
annotated, there is nothing to jitter. The only way to notice is to let a
detector look at the image and ask "is there a confident detection whose class
the ground truth does not contain at all?".

That question found a real defect: on HK_P51 / HK_P52 a calculator lies
**face down** on the desk, so it was never annotated. Every model kept
detecting it (conf 0.5-0.98, in almost every arm), and the evaluation counted
those correct detections as "false positives" -- inflating the apparent error
rate and mis-crediting the model.

So this script produces a **candidate list for human review**, never an
automatic edit. A candidate is only a hint that the desk may hold an object
we did not label.

Inputs
------
    analysis/runs/<member>/<arm>__*/preds_*.csv   one or more prediction files
        (columns: image,class,conf,x1,y1,x2,y2)
    annotations/events.csv                          ground-truth event table

Outputs
-------
    stdout                  review list
    --out                   CSV of the candidates
    --min-conf              confidence threshold (default 0.5)
    --min-arms              how many different runs must agree (default 3)

Usage
-----
    python3 tools/audit_missing_labels.py
    python3 tools/audit_missing_labels.py --min-arms 5 --out analysis/label_audit/missing.csv
"""
from __future__ import annotations

import argparse
import collections
import csv
import glob
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_gt(events_csv: str) -> tuple[dict, dict]:
    """Return ({(pair_id, class): present}, {pair_id: split})."""
    present: dict = collections.defaultdict(set)
    split: dict = {}
    with open(events_csv, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            present[r["pair_id"]].add(r["class"])
            split[r["pair_id"]] = r["split"]
    return present, split


def pair_of(image_path: str) -> str:
    base = os.path.basename(image_path)
    for tag in ("_before_", "_after_"):
        if tag in base:
            return base.split(tag)[0]
    return base.rsplit(".", 1)[0]


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Find classes the model detects confidently but the ground truth lacks")
    ap.add_argument("--preds", nargs="+",
                    default=sorted(glob.glob(os.path.join(REPO, "analysis", "runs", "*", "*", "preds_*.csv"))),
                    help="prediction CSV files (default: all under analysis/runs)")
    ap.add_argument("--events", default=os.path.join(REPO, "annotations", "events.csv"))
    ap.add_argument("--min-conf", type=float, default=0.5)
    ap.add_argument("--min-arms", type=int, default=3,
                    help="how many distinct runs must agree before reporting")
    ap.add_argument("--out", help="write the candidates to this CSV")
    args = ap.parse_args()

    if not os.path.exists(args.events):
        raise SystemExit(f"not found: {args.events}")
    present, split = load_gt(args.events)

    # {(pair, image, class): {arm: max_conf}}
    hits: dict = collections.defaultdict(dict)
    for pf in args.preds:
        arm = os.path.basename(os.path.dirname(pf))
        with open(pf, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                conf = float(r["conf"])
                if conf < args.min_conf:
                    continue
                pid = pair_of(r["image"])
                if r["class"] in present.get(pid, set()):
                    continue                      # ground truth has it -> fine
                key = (pid, os.path.basename(r["image"]), r["class"])
                hits[key][arm] = max(hits[key].get(arm, 0.0), conf)

    cands = {k: v for k, v in hits.items() if len(v) >= args.min_arms}
    if not cands:
        print(f"No candidate found (conf >= {args.min_conf}, agreed by >= {args.min_arms} runs)")
        return

    by_pair = collections.defaultdict(list)
    for (pid, img, cls), arms in cands.items():
        by_pair[(pid, cls)].append((img, arms))

    print(f"Candidates: {len(cands)} image-level hits, "
          f"{len({p for p, _ in by_pair})} (pair, class) combinations")
    print("(a candidate only means: the model is confident and the ground truth "
          "does not contain this class at all -- a human must look at the image)\n")

    rows = []
    for (pid, cls), lst in sorted(
            by_pair.items(),
            key=lambda x: -max(max(arms.values()) for _, arms in x[1])):
        confs = []
        for img, arms in lst:
            best = max(arms.values())
            confs.append(best)
            rows.append({
                "pair_id": pid, "split": split.get(pid, ""), "class": cls,
                "image": img, "max_conf": round(best, 4),
                "n_runs": len(arms),
                "runs": ";".join(sorted(arms)),
            })
        print(f"  {pid:<9} split={split.get(pid,'?'):<6} {cls:<11} "
              f"images={len(lst):<2} conf {min(confs):.2f}~{max(confs):.2f}")

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        cols = ["pair_id", "split", "class", "image", "max_conf", "n_runs", "runs"]
        with open(args.out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(sorted(rows, key=lambda r: -r["max_conf"]))
        print(f"\nWritten: {os.path.relpath(args.out, REPO)}")


if __name__ == "__main__":
    main()
