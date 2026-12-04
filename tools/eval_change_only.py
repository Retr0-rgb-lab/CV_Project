#!/usr/bin/env python3
"""Task 4 supplementary metrics: change-only scores and the no-change false-alarm breakdown.

Purpose
-------
`tools/eval_states.py` reports the four-state metrics and the false-alarm rate over all
"unchanged" photo pairs, but two things the course asks for are not covered:

1. **change-only results** -- the precision / recall / F1 restricted to the three change
   states (新增 / 移除 / 移动), which is what a user of the system actually acts on.
2. **no-change false alarm on independently collected pairs** -- the frozen evaluation uses
   every val/test pair that happens to have no change in it. Part of that denominator was
   not collected as a dedicated no-change pair (see `annotations/collection_log.csv`), so
   the denominator has to be reported split by provenance.

Both are derived here from the tables `eval_states.py` already wrote, so no model is run
and no prediction is recomputed.

Inputs
------
--results <dir>...   one or more `analysis/results/<arm>_<member>/` directories, each
                     containing `states_valtest.csv` and `state_errors_valtest.csv`
--out <csv>          output table (default: analysis/results/change_only_and_nochange.csv)

Outputs
-------
<out>  one row per (arm, metric) with the value and the raw counts behind it

Usage: python3 tools/eval_change_only.py --results analysis/results/cmp_lwneck05_s0_retr0
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset_format import load_collection_log

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHANGE_STATES = ["新增", "移除", "移动"]


def load_states(path: str) -> dict:
    """states_valtest.csv -> {status: row}."""
    with open(path, encoding="utf-8") as f:
        return {r["status"]: r for r in csv.DictReader(f)}


def change_only(states: dict) -> dict:
    """Precision / recall / F1 over the three change states only.

    Two aggregations are reported because they answer different questions:
      micro  -- every change event counts equally
      macro  -- each of the three states counts equally (a rare state cannot be hidden)
    """
    tp = fp = fn = 0
    f1s = []
    for s in CHANGE_STATES:
        r = states[s]
        tp += int(r["tp"]); fp += int(r["fp"]); fn += int(r["fn"])
        f1s.append(float(r["f1"]))
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {
        "micro_precision": p, "micro_recall": r, "micro_f1": f1,
        "macro_f1_3states": sum(f1s) / len(f1s),
        "tp": tp, "fp": fp, "fn": fn,
        "support": tp + fn,
    }


def nochange_breakdown(results_dir: str, states: dict) -> dict:
    """Split the no-change denominator by how the pair was collected.

    A pair counts as "unchanged" when every GT event of that pair has status 不变.
    The provenance comes from annotations/collection_log.csv:
      dedicated  -- the note says the pair was shot as a no-change pair
      micro-move -- the note records a small physical move that the threshold absorbed
      imported   -- the pair came from a teammate's package and simply has no change
    """
    log = load_collection_log(os.path.join(REPO, "annotations", "collection_log.csv"))
    events_path = os.path.join(REPO, "annotations", "events.csv")
    by_pair: dict[str, list[dict]] = {}
    with open(events_path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["split"] in ("val", "test"):
                by_pair.setdefault(r["pair_id"], []).append(r)
    nochange_pairs = [pid for pid, es in by_pair.items()
                      if es and all(e["status"] == "不变" for e in es)]

    # Which pairs the model raised a false alarm on. The frozen definition (eval_states.py
    # lines 353-365) is: a no-change pair counts as a false alarm when the model predicted a
    # status other than 不变 for at least one class. A missed detection produces no prediction
    # record at all, so it is NOT a false alarm -- reading state_errors_valtest.csv would
    # wrongly count it. Use the prediction-side event table instead.
    alarm_pairs = set()
    pred_events_path = os.path.join(results_dir, "pred_events_valtest.csv")
    if os.path.exists(pred_events_path):
        with open(pred_events_path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["pair_id"] in nochange_pairs and r["status"] != "不变":
                    alarm_pairs.add(r["pair_id"])
    else:
        # fall back to the metric table written by eval_states.py
        alarm_pairs = set()
        n_fa = int(states["不变"]["false_alarm_pairs"])
        if n_fa:
            raise SystemExit(
                f"{results_dir}: pred_events_valtest.csv is missing and the metric table "
                f"reports {n_fa} false-alarm pairs, so the per-pair breakdown cannot be "
                f"reconstructed. Run tools/write_pred_events.py for this arm first.")

    buckets = {"dedicated": [], "micro-move": [], "imported": []}
    for pid in sorted(nochange_pairs):
        note = (log.get(pid) or "")
        # load_collection_log returns the changed classes; re-read the raw note for provenance
        raw_note = _raw_note(pid)
        if "整合包导入" in raw_note:
            buckets["imported"].append(pid)
        elif "微移" in raw_note or "移" in raw_note:
            buckets["micro-move"].append(pid)
        else:
            buckets["dedicated"].append(pid)

    out = {}
    for name, pids in buckets.items():
        alarms = [p for p in pids if p in alarm_pairs]
        out[name] = {
            "n_pairs": len(pids),
            "n_alarm": len(alarms),
            "rate": (len(alarms) / len(pids)) if pids else float("nan"),
            "pairs": pids,
        }
    out["all"] = {
        "n_pairs": len(nochange_pairs),
        "n_alarm": len([p for p in nochange_pairs if p in alarm_pairs]),
        "rate": (len([p for p in nochange_pairs if p in alarm_pairs]) / len(nochange_pairs))
                if nochange_pairs else float("nan"),
        "pairs": sorted(nochange_pairs),
    }
    return out


_NOTE_CACHE: dict[str, str] = {}


def _raw_note(pair_id: str) -> str:
    """The free-text note column of collection_log.csv for one pair."""
    if not _NOTE_CACHE:
        path = os.path.join(REPO, "annotations", "collection_log.csv")
        with open(path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                _NOTE_CACHE[r["pair_id"]] = r.get("note", "") or ""
    return _NOTE_CACHE.get(pair_id, "")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--out",
                    default=os.path.join(REPO, "analysis", "results",
                                         "change_only_and_nochange.csv"))
    args = ap.parse_args()
    os.chdir(REPO)

    rows = []
    for d in args.results:
        arm = os.path.basename(os.path.normpath(d))
        states = load_states(os.path.join(d, "states_valtest.csv"))
        co = change_only(states)
        nc = nochange_breakdown(d, states)

        for k, v in co.items():
            rows.append([arm, "change_only", k, v, ""])
        for bucket, v in nc.items():
            rows.append([arm, "nochange", f"{bucket}_n_pairs", v["n_pairs"],
                         ";".join(v["pairs"])])
            rows.append([arm, "nochange", f"{bucket}_n_alarm", v["n_alarm"], ""])
            rows.append([arm, "nochange", f"{bucket}_rate", v["rate"], ""])

        print(f"=== {arm} ===")
        print(f"  change-only micro  P={co['micro_precision']:.4f} "
              f"R={co['micro_recall']:.4f} F1={co['micro_f1']:.4f}")
        print(f"  change-only macro-F1(3 states) = {co['macro_f1_3states']:.4f}")
        print(f"  support={co['support']} tp={co['tp']} fp={co['fp']} fn={co['fn']}")
        for bucket in ("dedicated", "micro-move", "imported", "all"):
            v = nc[bucket]
            if v["n_pairs"]:
                print(f"  no-change [{bucket:9s}] {v['n_alarm']}/{v['n_pairs']} "
                      f"= {v['rate']:.4f}")
        print()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["arm", "group", "metric", "value", "pairs"])
        for r in rows:
            w.writerow(r)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
