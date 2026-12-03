"""Compute every statistic quoted in the Task 2 statistical-analysis document.

Outputs (all machine readable, all under analysis/figures/stats/):
  error_decomposition_scheme.csv   per-scheme error composition (24 canonical arms)
  error_decomposition_pooled.csv   pooled error composition over every run
  error_decomposition_pooled_cmp.csv  the same, restricted to the 24 canonical arms
  error_causes_pooled.csv          the raw possible_cause strings with counts
  threshold_errors.csv             errors caused by the centre-displacement decision
  power_event_support.csv          per-state support and binomial confidence intervals
  power_false_alarm.csv            false-alarm denominator analysis
  scheme_metrics.csv               per-arm headline metrics
  scheme_comparison.csv            per-scheme mean / std / bootstrap CI
  scheme_pairwise.csv              every pairwise scheme comparison with a verdict
  site_confidence.csv              error-site confidence bands per error type
  signal_coverage.csv              active-learning signal coverage matrix
  shadow_missing_fix.csv           before/after deltas of the missing calculator labels
  missing_labels_summary.csv       the audit of unlabelled model detections
  analysis_summary.json            the headline numbers in one file

Run from the repository root:
    python3 tools/figs/run_analysis.py
"""

from __future__ import annotations

import csv
import math
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from deskcheck_stats import (  # noqa: E402
    APP_CONF, CLASSES, CONF_FLOOR, ERR_TYPES, IOU_MATCH, NO_EVENT, SIGNAL_LABELS,
    SIGNAL_ORDER, STATUSES, TAU,
    arm_dirs, bootstrap_ci, cause_gt_class, clopper_pearson, error_type,
    is_threshold_error, load_errors, load_events, load_split, load_states,
    mean_std, pooled_sites, read_csv, repo, run_dirs_with_preds, scheme_of,
    scheme_table, seed_of, smallest_detectable_rate, t_quantile_95_n3,
    two_proportion_n, write_csv, write_json, run_dir_for_arm,
)

OUT = repo("analysis", "figures", "stats")


# --------------------------------------------------------------------- decomposition
def decompose(rows: list[dict]) -> Counter:
    c = Counter()
    for r in rows:
        c[error_type(r["possible_cause"])] += 1
    return c


def decomposition_by_scheme() -> tuple[list[dict], dict]:
    out = []
    per_arm = {}
    for d in arm_dirs():
        errs = load_errors(d)
        per_arm[os.path.basename(d)] = decompose(errs)
    by_scheme = defaultdict(Counter)
    for arm, c in per_arm.items():
        s = scheme_of(arm)
        by_scheme[s]["n_arms"] += 1
        for k, v in c.items():
            by_scheme[s][k] += v
    for scheme in sorted(by_scheme):
        c = by_scheme[scheme]
        total = sum(c[t] for t in ERR_TYPES)
        row = {"scheme": scheme, "n_arms": c["n_arms"], "n_errors": total}
        for t in ERR_TYPES:
            row[t] = c[t]
            row[t + "_pct"] = round(100.0 * c[t] / total, 2) if total else 0.0
        out.append(row)
    return out, per_arm


def load_error_rows(dirs: list[str]) -> list[dict]:
    rows = []
    for d in dirs:
        if not os.path.isfile(os.path.join(d, "state_errors_valtest.csv")):
            continue
        rows.extend(load_errors(d))
    return rows


def decomposition_pooled(dirs: list[str], label: str) -> tuple[Counter, list[dict], int]:
    rows = load_error_rows(dirs)
    c = decompose(rows)
    causes = Counter(r["possible_cause"] for r in rows)
    thr = sum(1 for r in rows if is_threshold_error(r["possible_cause"]))
    out = [{"scope": label, "error_type": t, "count": c.get(t, 0),
            "pct": round(100.0 * c.get(t, 0) / len(rows), 2) if rows else 0.0}
           for t in ERR_TYPES]
    out.append({"scope": label, "error_type": "threshold_decision(total)",
                "count": thr, "pct": round(100.0 * thr / len(rows), 2) if rows else 0.0})
    return c, [{"possible_cause": k, "count": v} for k, v in causes.most_common()], len(rows)


def threshold_errors(dirs: list[str]) -> list[dict]:
    """Every error whose cause is the centre-displacement decision, with its d value."""
    out = []
    for d in dirs:
        for e in load_errors(d):
            if is_threshold_error(e["possible_cause"]):
                out.append({
                    "run": os.path.basename(d), "scheme": scheme_of(d),
                    "seed": seed_of(d), "pair_id": e["pair_id"], "split": e["split"],
                    "class": e["class"], "gt_status": e["gt_status"],
                    "pred_status": e["pred_status"],
                    "gt_d": e["gt_d"], "pred_d": e["pred_d"],
                    "possible_cause": e["possible_cause"],
                })
    return out


# --------------------------------------------------------------------- power
def power_event_support() -> list[dict]:
    """Support of every state in the val+test evaluation and its exact interval."""
    events = load_events()
    split_map = load_split()
    counts = Counter()
    for (pid, cls), ev in events.items():
        srow = split_map.get(pid)
        if srow is None:
            continue
        counts[(srow["split"], ev["status"])] += 1
    out = []
    for status in STATUSES:
        val, test = counts[("val", status)], counts[("test", status)]
        tot = val + test
        lo, hi = clopper_pearson(tot, tot)
        lo5, hi5 = clopper_pearson(tot // 2, tot)
        out.append({
            "status": status,
            "status_en": {"新增": "added", "移除": "removed",
                          "移动": "moved", "不变": "unchanged"}[status],
            "val": val, "test": test, "val_test": tot,
            "cp95_lo_recall_1.0": round(lo, 4), "cp95_hi_recall_1.0": round(hi, 4),
            "cp95_lo_recall_0.5": round(lo5, 4), "cp95_hi_recall_0.5": round(hi5, 4),
        })
    return out


def power_false_alarm() -> tuple[list[dict], int]:
    """How much can be concluded from a false-alarm denominator of 18 no-change pairs."""
    st = load_states(os.path.join(repo("analysis", "results"), "cmp_lwneck05_s0_retr0"))
    n = st["_meta"]["nochange_pairs"]
    out = []
    for k in range(0, 5):
        lo, hi = clopper_pearson(k, n)
        out.append({
            "false_alarms": k, "nochange_pairs": n,
            "observed_rate": round(k / n, 4),
            "cp95_lo": round(lo, 4), "cp95_hi": round(hi, 4),
        })
    return out, n


# --------------------------------------------------------------------- scheme comparison
SCHEME_METRICS = ["test_ap50", "test_ap50_95", "test_recall_app", "state_macro_f1", "fa_rate"]


def scheme_comparison(table: list[dict]) -> tuple[list[dict], dict]:
    by_scheme = defaultdict(dict)
    for r in table:
        by_scheme[r["scheme"]][r["seed"]] = r
    out = []
    for scheme in sorted(by_scheme):
        seeds = by_scheme[scheme]
        row = {"scheme": scheme, "n_seeds": len(seeds)}
        for m in SCHEME_METRICS:
            vals = [seeds[s][m] for s in sorted(seeds)]
            m_, sd = mean_std(vals)
            lo, hi = bootstrap_ci(vals)
            row[m + "_mean"] = round(m_, 6)
            row[m + "_std"] = round(sd, 6)
            row[m + "_boot_lo"] = round(lo, 6) if lo == lo else ""
            row[m + "_boot_hi"] = round(hi, 6) if hi == hi else ""
            half = t_quantile_95_n3() * sd / len(vals) ** 0.5
            row[m + "_ci95_t_lo"] = round(m_ - half, 6)
            row[m + "_ci95_t_hi"] = round(m_ + half, 6)
            for s in sorted(seeds):
                row[m + "_s" + str(s)] = seeds[s][m]
        out.append(row)
    return out, by_scheme


def pairwise(by_scheme: dict) -> list[dict]:
    """Every pairwise scheme comparison: bootstrap CI overlap and paired-seed difference."""
    out = []
    schemes = sorted(by_scheme)
    for m in SCHEME_METRICS:
        for i in range(len(schemes)):
            for j in range(i + 1, len(schemes)):
                a, b = schemes[i], schemes[j]
                va = [by_scheme[a][s][m] for s in sorted(by_scheme[a])]
                vb = [by_scheme[b][s][m] for s in sorted(by_scheme[b])]
                ma, mb = sum(va) / len(va), sum(vb) / len(vb)
                la, ha = bootstrap_ci(va)
                lb, hb = bootstrap_ci(vb)
                common = sorted(set(by_scheme[a]) & set(by_scheme[b]))
                pd = [by_scheme[a][s][m] - by_scheme[b][s][m] for s in common]
                pm, psd = mean_std(pd)
                tcrit = t_quantile_95_n3()
                plo = pm - tcrit * psd / len(pd) ** 0.5
                phi = pm + tcrit * psd / len(pd) ** 0.5
                overlap = not (ha < lb or hb < la)
                separated = (plo > 0) or (phi < 0)
                out.append({
                    "metric": m, "scheme_a": a, "scheme_b": b,
                    "mean_a": round(ma, 6), "mean_b": round(mb, 6),
                    "diff": round(ma - mb, 6),
                    "boot_a": "[" + format(la, ".4f") + "," + format(ha, ".4f") + "]",
                    "boot_b": "[" + format(lb, ".4f") + "," + format(hb, ".4f") + "]",
                    "boot_overlap": overlap,
                    "paired_diff_mean": round(pm, 6), "paired_diff_std": round(psd, 6),
                    "paired_ci95": "[" + format(plo, ".4f") + "," + format(phi, ".4f") + "]",
                    "separated_paired": separated,
                    "verdict": "separated" if (not overlap and separated)
                               else ("overlap" if overlap else "touches"),
                })
    return out


# --------------------------------------------------------------------- site confidence
def site_confidence(sites: list[dict], scope: str) -> list[dict]:
    out = []
    for t in ERR_TYPES:
        sub = [s for s in sites if s["type"] == t]
        confs = [s["conf_site"] for s in sub if s["conf_site"] is not None]
        no_box = sum(1 for s in sub if s["conf_site"] is None)
        n = len(sub)
        bands = {
            "no_box": no_box,
            "lt_0.25": sum(1 for c in confs if c < APP_CONF),
            "0.25_0.50": sum(1 for c in confs if APP_CONF <= c < 0.5),
            "ge_0.50": sum(1 for c in confs if c >= 0.5),
        }
        row = {"scope": scope, "error_type": t, "n_errors": n, "n_with_box": len(confs),
               "median_conf": round(sorted(confs)[len(confs) // 2], 4) if confs else "",
               "p90_conf": round(sorted(confs)[int(0.9 * (len(confs) - 1))], 4) if confs else ""}
        for k, v in bands.items():
            row["n_" + k] = v
            row["pct_" + k] = round(100.0 * v / n, 2) if n else 0.0
        row["n_visible_lowconf"] = bands["lt_0.25"]
        row["pct_visible_lowconf"] = round(100.0 * bands["lt_0.25"] / n, 2) if n else 0.0
        row["pct_invisible"] = round(100.0 * (n - bands["lt_0.25"]) / n, 2) if n else 0.0
        # sensitivity: the same bands with a loose site match (IoU > 0.1)
        loose = [s["conf_site_loose"] for s in sub if s.get("conf_site_loose") is not None]
        row["loose_n_no_box"] = n - len(loose)
        row["loose_pct_no_box"] = round(100.0 * (n - len(loose)) / n, 2) if n else 0.0
        row["loose_pct_lt_0.25"] = round(
            100.0 * sum(1 for c in loose if c < APP_CONF) / n, 2) if n else 0.0
        row["loose_pct_ge_0.50"] = round(
            100.0 * sum(1 for c in loose if c >= 0.5) / n, 2) if n else 0.0
        row["loose_pct_visible_lowconf"] = round(
            100.0 * sum(1 for c in loose if c < APP_CONF) / n, 2) if n else 0.0
        out.append(row)
    return out


BUCKETS = ["no_box", "lowconf_same_class", "highconf_other_class",
           "confident_model_box", "other"]
BUCKET_LABELS = {
    "no_box": "No box at the site",
    "lowconf_same_class": "Same class, conf < 0.25 (visible)",
    "highconf_other_class": "Other class, conf >= 0.25 (confidently wrong)",
    "confident_model_box": "Model box of that class, conf >= 0.25 (hallucination)",
    "other": "Other",
}


def bucket_counts(sites: list[dict], scope: str) -> list[dict]:
    """The mutually exclusive bucket composition of the error sites, per error type."""
    out = []
    for t in ERR_TYPES:
        sub = [s for s in sites if s["type"] == t]
        row = {"scope": scope, "error_type": t, "n_errors": len(sub)}
        for b in BUCKETS:
            k = sum(1 for s in sub if s.get("bucket") == b)
            row["n_" + b] = k
            row["pct_" + b] = round(100.0 * k / len(sub), 2) if sub else 0.0
        row["n_lowconf_same_class"] = row["n_lowconf_same_class"]
        row["pct_visible"] = row["pct_lowconf_same_class"]
        row["pct_invisible"] = round(100.0 - row["pct_lowconf_same_class"], 2)
        out.append(row)
    return out


def signal_coverage(sites: list[dict], scope: str) -> list[dict]:
    out = []
    for sig in SIGNAL_ORDER:
        row = {"scope": scope, "signal": sig, "label": SIGNAL_LABELS[sig]}
        for t in ERR_TYPES:
            sub = [s for s in sites if s["type"] == t]
            k = sum(1 for s in sub if s["signals"][sig])
            row["n_" + t] = k
            row["pct_" + t] = round(100.0 * k / len(sub), 2) if sub else 0.0
        k = sum(1 for s in sites if s["signals"][sig])
        row["n_all"] = k
        row["pct_all"] = round(100.0 * k / len(sites), 2) if sites else 0.0
        out.append(row)
    # union of all signals: how many errors at least one signal can reach
    row = {"scope": scope, "signal": "ANY_SIGNAL", "label": "Any of the signals above"}
    for t in ERR_TYPES:
        sub = [s for s in sites if s["type"] == t]
        k = sum(1 for s in sub if any(s["signals"].values()))
        row["n_" + t] = k
        row["pct_" + t] = round(100.0 * k / len(sub), 2) if sub else 0.0
    k = sum(1 for s in sites if any(s["signals"].values()))
    row["n_all"] = k
    row["pct_all"] = round(100.0 * k / len(sites), 2) if sites else 0.0
    out.append(row)
    return out


# --------------------------------------------------------------------- shadow / missing
def shadow_deltas() -> list[dict]:
    rows = []
    for r in read_csv(repo("analysis", "results", "shadow_missing_fix.csv")):
        rows.append({
            "arm": r["arm"],
            "macro_f1_before": float(r["state_macro_f1_before"]),
            "macro_f1_after": float(r["state_macro_f1_after"]),
            "macro_f1_delta": float(r["state_macro_f1_delta"]),
            "acc_before": float(r["state_acc_before"]),
            "acc_after": float(r["state_acc_after"]),
            "spurious_before": int(r["spurious_before"]),
            "spurious_after": int(r["spurious_after"]),
            "fa_before": float(r["fa_rate_before"]),
            "fa_after": float(r["fa_rate_after"]),
            "ap50_before": float(r["det_ap50_before"]),
            "ap50_after": float(r["det_ap50_after"]),
            "ap50_95_before": float(r["det_ap50_95_before"]),
            "ap50_95_after": float(r["det_ap50_95_after"]),
        })
    return rows


def missing_labels_summary() -> list[dict]:
    rows = []
    for r in read_csv(repo("analysis", "label_audit", "missing_labels.csv")):
        rows.append({
            "pair_id": r["pair_id"], "split": r["split"], "class": r["class"],
            "image": r["image"], "max_conf": float(r["max_conf"]),
            "n_runs": int(r["n_runs"]),
        })
    return rows


def weakest_classes(table: list[dict]) -> list[dict]:
    """The classes with the lowest mean test AP50-95 and their per-seed spread."""
    out = []
    for c in CLASSES:
        vals = [r["ap50_95_" + c] for r in table]
        m, sd = mean_std(vals)
        out.append({"class": c, "mean_test_ap50_95": round(m, 6),
                    "std_test_ap50_95": round(sd, 6),
                    "min": round(min(vals), 6), "max": round(max(vals), 6),
                    "worst_scheme_seed": min(table, key=lambda r: r["ap50_95_" + c])["arm"]})
    out.sort(key=lambda r: r["mean_test_ap50_95"])
    return out


# --------------------------------------------------------------------- main
def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    cmp_dirs = arm_dirs()
    all_dirs = [d for d in run_dirs_with_preds()
                if os.path.isfile(os.path.join(d, "state_errors_valtest.csv"))]
    # the results directories hold no raw detections; map them onto their run directories
    cmp_run_dirs = [d for d in (run_dir_for_arm(a) for a in cmp_dirs) if d]

    # 1. error decomposition ------------------------------------------------
    decomp, per_arm = decomposition_by_scheme()
    write_csv(os.path.join(OUT, "error_decomposition_scheme.csv"), decomp)
    pooled_all, causes, n_all = decomposition_pooled(all_dirs, "all_runs")
    pooled_cmp, causes_cmp, n_cmp = decomposition_pooled(cmp_dirs, "cmp_arms")
    write_csv(os.path.join(OUT, "error_decomposition_pooled.csv"),
              [{"scope": "all_runs", "error_type": t, "count": pooled_all.get(t, 0),
                "pct": round(100.0 * pooled_all.get(t, 0) / n_all, 2)}
               for t in ERR_TYPES]
              + [{"scope": "cmp_arms", "error_type": t, "count": pooled_cmp.get(t, 0),
                  "pct": round(100.0 * pooled_cmp.get(t, 0) / n_cmp, 2)}
                 for t in ERR_TYPES])
    write_csv(os.path.join(OUT, "error_causes_pooled.csv"), causes)
    write_csv(os.path.join(OUT, "threshold_errors.csv"), threshold_errors(all_dirs))

    # 2. power ---------------------------------------------------------------
    support = power_event_support()
    write_csv(os.path.join(OUT, "power_event_support.csv"), support)
    fa_rows, fa_n = power_false_alarm()
    write_csv(os.path.join(OUT, "power_false_alarm.csv"), fa_rows)

    # 3. scheme comparison ---------------------------------------------------
    table = scheme_table()
    write_csv(os.path.join(OUT, "scheme_metrics.csv"), table)
    comp, by_scheme = scheme_comparison(table)
    write_csv(os.path.join(OUT, "scheme_comparison.csv"), comp)
    write_csv(os.path.join(OUT, "scheme_pairwise.csv"), pairwise(by_scheme))
    write_csv(os.path.join(OUT, "weakest_classes.csv"), weakest_classes(table))

    # 4. site confidence + signals ------------------------------------------
    sites_all = pooled_sites(all_dirs)
    sites_cmp = pooled_sites(cmp_run_dirs)
    write_csv(os.path.join(OUT, "site_confidence.csv"),
              site_confidence(sites_all, "all_runs") + site_confidence(sites_cmp, "cmp_arms"))
    write_csv(os.path.join(OUT, "site_buckets.csv"),
              bucket_counts(sites_all, "all_runs") + bucket_counts(sites_cmp, "cmp_arms"))
    write_csv(os.path.join(OUT, "signal_coverage.csv"),
              signal_coverage(sites_all, "all_runs") + signal_coverage(sites_cmp, "cmp_arms"))
    with open(os.path.join(OUT, "site_rows.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["scope", "run", "scheme", "seed", "pair_id", "split", "class",
                    "type", "gt_status", "pred_status", "bucket", "conf_site",
                    "conf_site_same_class", "conf_site_any_class",
                    "n_det_cls_before", "n_det_cls_after"]
                   + list(SIGNAL_ORDER))
        cmp_run_names = {os.path.basename(d) for d in cmp_run_dirs}
        for s in sites_all:
            scope = "cmp_arms" if s["run"] in cmp_run_names else "all_runs_only"
            w.writerow([scope, s["run"], s["scheme"], s["seed"], s["pair_id"], s["split"],
                        s["class"], s["type"], s["gt_status"], s["pred_status"],
                        s.get("bucket", ""), s["conf_site"], s["conf_site_same_class"],
                        s["conf_site_any_class"],
                        s["n_det_cls_before"], s["n_det_cls_after"]]
                       + [int(s["signals"][k]) for k in SIGNAL_ORDER])

    # 5. shadow / missing ----------------------------------------------------
    write_csv(os.path.join(OUT, "shadow_missing_fix.csv"), shadow_deltas())
    missing = missing_labels_summary()
    write_csv(os.path.join(OUT, "missing_labels_summary.csv"), missing)

    # 6. summary -------------------------------------------------------------
    summary = {
        "n_runs_all": len(all_dirs), "n_runs_cmp": len(cmp_dirs),
        "n_pooled_error_rows_all_runs": n_all,
        "n_pooled_error_rows_cmp_arms": n_cmp,
        "pooled_error_decomposition_all_runs": {t: pooled_all.get(t, 0) for t in ERR_TYPES},
        "pooled_error_decomposition_all_runs_pct": {
            t: round(100.0 * pooled_all.get(t, 0) / n_all, 2) for t in ERR_TYPES},
        "pooled_error_decomposition_cmp_arms": {t: pooled_cmp.get(t, 0) for t in ERR_TYPES},
        "pooled_error_decomposition_cmp_arms_pct": {
            t: round(100.0 * pooled_cmp.get(t, 0) / n_cmp, 2) for t in ERR_TYPES},
        "per_scheme_errors": {r["scheme"]: r["n_errors"] for r in decomp},
        "event_support_val_test": {r["status"]: r["val_test"] for r in support},
        "false_alarm_denominator": fa_n,
        "smallest_detectable_fa_rate": round(smallest_detectable_rate(fa_n), 4),
        "fa_pairs_needed_for_5_vs_10pct": int(math.ceil(two_proportion_n(0.05, 0.10))),
        "n_missing_label_candidates": len(missing),
        "threshold_error_rows_all_runs": sum(
            1 for r in load_error_rows(all_dirs) if is_threshold_error(r["possible_cause"])),
        "threshold_error_rows_cmp_arms": sum(
            1 for r in load_error_rows(cmp_dirs) if is_threshold_error(r["possible_cause"])),
    }
    write_json(os.path.join(OUT, "analysis_summary.json"), summary)

    print("=== pooled error decomposition (all " + str(len(all_dirs)) + " runs) ===")
    for t in ERR_TYPES:
        print("  " + t.ljust(16) + str(pooled_all.get(t, 0)).rjust(5) + "  "
              + format(100.0 * pooled_all.get(t, 0) / n_all, ".2f") + "%")
    print("  total pooled error rows: " + str(n_all))
    print("=== pooled error decomposition (24 cmp arms) ===")
    for t in ERR_TYPES:
        print("  " + t.ljust(16) + str(pooled_cmp.get(t, 0)).rjust(5) + "  "
              + format(100.0 * pooled_cmp.get(t, 0) / n_cmp, ".2f") + "%")
    print("  total pooled error rows: " + str(n_cmp))
    print("=== per scheme ===")
    for r in decomp:
        print("  " + r["scheme"].ljust(18) + "n=" + str(r["n_errors"]).rjust(4) + "  "
              + "  ".join(t + "=" + str(r[t]) + "(" + str(r[t + "_pct"]) + "%)" for t in ERR_TYPES))
    print("=== event support (val+test) ===")
    for r in support:
        print("  " + r["status"] + "  n=" + str(r["val_test"]).rjust(4)
              + "  CP95(recall=1.0)=[" + str(r["cp95_lo_recall_1.0"]) + ","
              + str(r["cp95_hi_recall_1.0"]) + "]")
    print("=== false alarm: denominator " + str(fa_n) + ", smallest detectable rate "
          + format(smallest_detectable_rate(fa_n), ".4f") + " ===")
    for r in fa_rows:
        print("  " + str(r["false_alarms"]) + "/" + str(fa_n) + " = "
              + format(r["observed_rate"], ".4f") + "  CP95=[" + str(r["cp95_lo"])
              + "," + str(r["cp95_hi"]) + "]")
    print("written to " + OUT)


if __name__ == "__main__":
    main()
