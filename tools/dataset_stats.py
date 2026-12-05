#!/usr/bin/env python3
"""Dataset statistics per split (Task 1 requirement: the machine-readable statistics table).

Purpose
-------
The Task 1 checklist asks for a dataset statistics table covering pairs, images, instances
per class and events per status, broken down by split. Those numbers existed scattered
across several documents but there was no single machine-readable file, and the per-split
breakdown had to be recomputed by hand every time.

This script derives the table from the two files that are already the source of truth:
`splits/split.csv` (which pair belongs to which split) and `annotations/events.csv`
(the event table derived from the annotation boxes). It does not read images.

Inputs
------
--split-csv <file>   default: splits/split.csv
--events-csv <file>  default: annotations/events.csv
--out <csv>          default: analysis/dataset_stats.csv

Outputs
-------
<out>  one row per (scope, split, metric, value) plus a "all" scope covering the whole
       dataset, so a report can quote both the per-split and the total numbers.

Usage: python3 tools/dataset_stats.py
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset_format import CLASSES, STATUSES

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPLITS = ["train", "val", "test"]


def load_pairs(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_events(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def stats_for(pairs: list[dict], events: list[dict]) -> dict:
    """All statistics for one set of pairs and their events."""
    out: dict[str, object] = {}
    out["n_pairs"] = len(pairs)
    out["n_images"] = len(pairs) * 2
    out["n_groups"] = len({p["group"] for p in pairs})
    out["n_capture_groups"] = len({p["capture_group"] for p in pairs})

    # instances: a box on the before side counts once, a box on the after side counts once
    inst = Counter()
    for e in events:
        if e["bbox_before"]:
            inst[e["class"]] += 1
        if e["bbox_after"]:
            inst[e["class"]] += 1
    for c in CLASSES:
        out[f"instances_{c}"] = inst.get(c, 0)
    out["instances_total"] = sum(inst.values())

    out["n_events"] = len(events)
    for s in STATUSES:
        out[f"events_{s}"] = sum(1 for e in events if e["status"] == s)

    # a pair counts as "unchanged" when every one of its events is 不变
    by_pair = defaultdict(list)
    for e in events:
        by_pair[e["pair_id"]].append(e)
    out["n_nochange_pairs"] = sum(
        1 for es in by_pair.values() if es and all(x["status"] == "不变" for x in es)
    )
    # coverage: which classes and statuses actually occur
    out["classes_present"] = len({e["class"] for e in events})
    out["statuses_present"] = len({e["status"] for e in events})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-csv", default=os.path.join(REPO, "splits", "split.csv"))
    ap.add_argument("--events-csv", default=os.path.join(REPO, "annotations", "events.csv"))
    ap.add_argument("--out", default=os.path.join(REPO, "analysis", "dataset_stats.csv"))
    args = ap.parse_args()
    os.chdir(REPO)

    pairs = load_pairs(args.split_csv)
    events = load_events(args.events_csv)

    rows = []
    for split in SPLITS:
        sp = [p for p in pairs if p["split"] == split]
        ev = [e for e in events if e["split"] == split]
        for k, v in stats_for(sp, ev).items():
            rows.append([split, split, k, v])
    for k, v in stats_for(pairs, events).items():
        rows.append(["all", "all", k, v])

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["scope", "split", "metric", "value"])
        w.writerows(rows)

    # console summary
    print(f"wrote {args.out}")
    print()
    header = f"{'metric':26s}" + "".join(f"{s:>10s}" for s in SPLITS + ["all"])
    print(header)
    print("-" * len(header))
    by = defaultdict(dict)
    for scope, _split, metric, value in rows:
        by[metric][scope] = value
    for metric in ["n_pairs", "n_images", "n_capture_groups", "instances_total",
                   "n_events", "events_新增", "events_移除", "events_移动", "events_不变",
                   "n_nochange_pairs", "classes_present", "statuses_present"]:
        line = f"{metric:26s}"
        for s in SPLITS + ["all"]:
            line += f"{by[metric].get(s, ''):>10}"
        print(line)
    print()
    print("instances per class:")
    for c in CLASSES:
        line = f"  {c:24s}"
        for s in SPLITS + ["all"]:
            line += f"{by['instances_' + c].get(s, ''):>10}"
        print(line)


if __name__ == "__main__":
    main()
