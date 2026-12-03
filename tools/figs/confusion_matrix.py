"""Class-confusion structure of the DeskCheck detector.

Two independent estimates are produced and cross-checked:

  1. "from predictions" - every ground-truth box is matched to the best predicted box
     (highest IoU). A match whose predicted class differs from the ground-truth class
     and whose IoU >= 0.5 is counted as a (ground-truth class -> predicted class) confusion.
     This counts every physical object in every run, not only the runs in which the
     state decision went wrong.

  2. "from error tables" - the errors whose possible_cause names the overlapping
     ground-truth class ("class confusion: this box overlaps the GT keyboard box ...").
     Here the ground-truth class is the class named in the message and the predicted
     class is the class of the error record.

Inputs : analysis/runs/retr0/<arm>__<ts>/preds_{val,test}.csv, annotations/events.csv
Outputs: analysis/figures/stats/confusion_matrix.csv

Run from the repository root:
    python3 tools/figs/confusion_matrix.py
"""

from __future__ import annotations

import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from deskcheck_stats import (  # noqa: E402
    CLASSES, IOU_MATCH, REPO, arm_dirs, cause_gt_class, error_type, iou_box,
    load_errors, load_events, load_preds, load_split, repo, run_dir_for_arm,
    run_dirs_with_preds, scheme_of, seed_of, write_csv,
)


def confusion_from_predictions(dirs: list[str]) -> tuple[Counter, Counter]:
    """(pooled counter, per-run counter) of ground-truth class -> predicted class."""
    events = load_events()
    split_map = load_split()
    pooled = Counter()
    per_run = Counter()
    for d in dirs:
        preds = {}
        for split in ("val", "test"):
            preds.update(load_preds(d, split))
        local = Counter()
        for (pid, cls), ev in events.items():
            srow = split_map.get(pid)
            if srow is None or ev["split"] not in ("val", "test"):
                continue
            for side in ("before", "after"):
                gbox = ev["bbox_" + side]
                if gbox is None:
                    continue
                boxes = preds.get("data/" + srow[side], [])
                if not boxes:
                    continue
                best = max(boxes, key=lambda b: iou_box(b["bbox"], gbox))
                v = iou_box(best["bbox"], gbox)
                if v >= IOU_MATCH and best["cls"] != cls:
                    local[(cls, best["cls"])] += 1
        per_run[os.path.basename(d)] = sum(local.values())
        pooled.update(local)
    return pooled, per_run


def confusion_from_errors(dirs: list[str]) -> tuple[Counter, Counter]:
    """(pooled counter, per-run counter) derived from the possible_cause column."""
    pooled = Counter()
    per_run = Counter()
    for d in dirs:
        if not os.path.isfile(os.path.join(d, "state_errors_valtest.csv")):
            continue
        local = Counter()
        for err in load_errors(d):
            if error_type(err["possible_cause"]) != "confusion":
                continue
            gt_cls = cause_gt_class(err["possible_cause"])
            if gt_cls is None:
                continue
            local[(gt_cls, err["class"])] += 1
        per_run[os.path.basename(d)] = sum(local.values())
        pooled.update(local)
    return pooled, per_run


def to_rows(counter: Counter, source: str, scope: str, n_runs: int) -> list[dict]:
    rows = []
    for gt_cls in CLASSES:
        for pr_cls in CLASSES:
            if gt_cls == pr_cls:
                continue
            n = counter.get((gt_cls, pr_cls), 0)
            if n:
                rows.append({"scope": scope, "source": source, "gt_class": gt_cls,
                             "pred_class": pr_cls, "count": n,
                             "mean_per_run": round(n / n_runs, 3) if n_runs else 0.0})
    return rows


def main() -> None:
    all_dirs = [d for d in run_dirs_with_preds()
                if os.path.isfile(os.path.join(d, "state_errors_valtest.csv"))]
    cmp_dirs = [d for d in (run_dir_for_arm(a) for a in arm_dirs()) if d]
    rows = []
    for scope, dirs in (("all_runs", all_dirs), ("cmp_arms", cmp_dirs)):
        from_pred, per_run = confusion_from_predictions(dirs)
        from_err, per_run_err = confusion_from_errors(dirs)
        rows += to_rows(from_pred, "predictions", scope, len(dirs))
        rows += to_rows(from_err, "error_tables", scope, len(dirs))
        print(scope + ": prediction-level confusions " + str(sum(from_pred.values()))
              + " over " + str(len(dirs)) + " runs; state-level confusion errors "
              + str(sum(from_err.values())))
        for (g, p), n in from_pred.most_common(8):
            print("  " + g.ljust(11) + " -> " + p.ljust(11) + " " + str(n))
    out = repo("analysis", "figures", "stats", "confusion_matrix.csv")
    write_csv(out, rows)
    print("written: " + out)


if __name__ == "__main__":
    main()
