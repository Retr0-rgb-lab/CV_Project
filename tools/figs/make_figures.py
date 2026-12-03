"""Publication figures for the DeskCheck statistical analysis.

Every figure is built from the machine-readable results in analysis/figures/stats/,
which are produced by run_analysis.py and confusion_matrix.py.

Outputs (PNG, dpi 150) in analysis/figures/:
  fig_error_breakdown.png           error composition of the 8 schemes
  fig_confidence_distribution.png   error-site confidence and sampler visibility
  fig_per_class_ap.png              per-class test AP50-95 of the 8 schemes
  fig_fa_rate.png                   false-alarm rate per scheme
  fig_signal_coverage.png           active-learning signal coverage heatmaps
  fig_detect_confusion.png          class-confusion structure heatmaps

Run from the repository root:
    python3 tools/figs/make_figures.py
"""

from __future__ import annotations

import os
import sys
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from deskcheck_stats import (  # noqa: E402
    APP_CONF, CLASSES, ERR_TYPES, ERR_TYPE_LABELS, SIGNAL_LABELS, SIGNAL_ORDER,
    read_csv, repo,
)

FIGS = repo("analysis", "figures")
STATS = repo("analysis", "figures", "stats")

BLUE = "#2f6fbf"
RED = "#d1495b"
ORANGE = "#edae49"
GREEN = "#3b8c6e"
PURPLE = "#8e6cbb"
GREY = "#6b6b6b"

ERR_COLORS = {"missed": BLUE, "confusion": RED, "false_positive": ORANGE, "other": GREY}
ERR_ORDER = ["missed", "confusion", "false_positive", "other"]
ERR_SHORT = {"missed": "Missed\ndetection", "confusion": "Class\nconfusion",
             "false_positive": "False\npositive", "other": "Other"}
BUCKETS = ["no_box", "lowconf_same_class", "highconf_other_class",
           "confident_model_box", "other"]
BUCKET_COLORS = {"no_box": GREY, "lowconf_same_class": BLUE,
                 "highconf_other_class": RED, "confident_model_box": PURPLE,
                 "other": ORANGE}
BUCKET_LABELS = {
    "no_box": "no box at the site",
    "lowconf_same_class": "same class, conf < 0.25",
    "highconf_other_class": "other class, conf >= 0.25",
    "confident_model_box": "model box of that class, conf >= 0.25",
    "other": "other",
}
BLUES = LinearSegmentedColormap.from_list("dc_blues", ["#f7f9fc", "#9dc2e6", BLUE, "#16385c"])


def style(ax, grid_axis="y"):
    ax.set_axisbelow(True)
    ax.grid(True, axis=grid_axis, alpha=0.3, linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=9)


def save(fig, name):
    os.makedirs(FIGS, exist_ok=True)
    path = os.path.join(FIGS, name)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("written: " + path)


def stats_csv(name):
    return read_csv(os.path.join(STATS, name))


def numeric(rows, *fields):
    """Convert the given CSV columns to a number."""
    for r in rows:
        for f in fields:
            v = r.get(f)
            if v in ("", None):
                r[f] = None
                continue
            fv = float(v)
            r[f] = int(fv) if (fv == int(fv) and abs(fv) < 1e12 and "." not in str(v)) else fv
    return rows


# =============================================================== figure 1
def fig_error_breakdown():
    rows = numeric(stats_csv("error_decomposition_scheme.csv"),
                   "n_errors", *ERR_ORDER, *(t + "_pct" for t in ERR_ORDER))
    rows.sort(key=lambda r: -r["n_errors"])
    schemes = [r["scheme"] for r in rows]
    counts = {r["scheme"]: [r[t] for t in ERR_ORDER] for r in rows}
    totals = {r["scheme"]: r["n_errors"] for r in rows}

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    x = np.arange(len(schemes))
    bottom = np.zeros(len(schemes))
    for t in ERR_ORDER:
        vals = np.array([counts[s][ERR_ORDER.index(t)] for s in schemes], dtype=float)
        axes[0].bar(x, vals, 0.68, bottom=bottom, label=ERR_TYPE_LABELS[t],
                    color=ERR_COLORS[t], edgecolor="white", linewidth=0.6)
        bottom += vals
    for i, s in enumerate(schemes):
        axes[0].text(i, totals[s] + 1.2, str(totals[s]), ha="center", va="bottom",
                     fontsize=9, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(schemes, rotation=28, ha="right")
    axes[0].set_ylabel("Number of state errors (3 seeds pooled)")
    axes[0].set_title("(a) Error count per scheme", fontsize=10.5)
    axes[0].legend(fontsize=8.5, frameon=False, loc="upper right")
    style(axes[0])

    bottom = np.zeros(len(schemes))
    for t in ERR_ORDER:
        vals = np.array([counts[s][ERR_ORDER.index(t)] for s in schemes], dtype=float)
        pct = vals / np.array([totals[s] for s in schemes], dtype=float) * 100.0
        axes[1].bar(x, pct, 0.68, bottom=bottom, label=ERR_TYPE_LABELS[t],
                    color=ERR_COLORS[t], edgecolor="white", linewidth=0.6)
        for i, p in enumerate(pct):
            if p >= 12:
                axes[1].text(i, bottom[i] + p / 2.0, format(p, ".1f") + "%", ha="center",
                             va="center", fontsize=8.5, color="white", fontweight="bold")
        bottom += pct
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(schemes, rotation=28, ha="right")
    axes[1].set_ylabel("Share of the scheme's errors (%)")
    axes[1].set_ylim(0, 100)
    axes[1].set_title("(b) Error composition per scheme", fontsize=10.5)
    style(axes[1])

    fig.suptitle("Composition of the state-decision errors of the 8 training schemes "
                 "(24 arms, 3 seeds each)", fontsize=11.5, y=1.02)
    fig.tight_layout()
    save(fig, "fig_error_breakdown.png")


# =============================================================== figure 2
def fig_confidence_distribution():
    rows = stats_csv("site_rows.csv")
    for r in rows:
        r["is_cmp"] = r["scope"] == "cmp_arms"
        r["conf_site"] = float(r["conf_site"]) if r["conf_site"] not in ("", "None") else None

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))

    ax = axes[0]
    bins = np.linspace(0, 1, 26)
    for t, col in (("missed", BLUE), ("confusion", RED), ("false_positive", ORANGE)):
        sub = [r for r in rows if r["type"] == t]
        vals = [r["conf_site"] for r in sub if r["conf_site"] is not None]
        ax.hist(vals, bins=bins, histtype="stepfilled", alpha=0.45, color=col,
                label=ERR_TYPE_LABELS[t] + "  (n=" + str(len(vals)) + " with a box, "
                + str(len(sub) - len(vals)) + " without)")
        ax.hist(vals, bins=bins, histtype="step", linewidth=1.4, color=col)
    ax.axvline(APP_CONF, color=RED, linestyle="--", linewidth=1.6)
    ymax = ax.get_ylim()[1]
    ax.text(APP_CONF + 0.02, ymax * 0.45, "application\nthreshold 0.25", color=RED,
            fontsize=9, va="center")
    ax.set_xlabel("Highest detector confidence at the error site")
    ax.set_ylabel("Number of errors")
    ax.set_title("(a) Error-site confidence, 42 runs pooled", fontsize=10.5)
    ax.set_xlim(0, 1)
    ax.legend(fontsize=8, frameon=False, loc="upper center")
    style(ax)

    ax = axes[1]
    scopes = [("all", "42 runs, 1095 errors"), ("cmp", "24 cmp arms, 356 errors")]
    labels, heights = [], []
    for scope, _ in scopes:
        for t in ("missed", "confusion", "false_positive"):
            if scope == "all":
                sub = [r for r in rows if r["type"] == t]
            else:
                sub = [r for r in rows if r["type"] == t and r["is_cmp"]]
            c = Counter(r["bucket"] for r in sub)
            labels.append(ERR_TYPE_LABELS[t] + "  (" + scope + ")")
            heights.append([c.get(b, 0) for b in BUCKETS])
    y = np.arange(len(labels))[::-1]
    left = np.zeros(len(labels))
    for bi, b in enumerate(BUCKETS):
        vals = np.array([h[bi] for h in heights], dtype=float)
        ax.barh(y, vals, 0.72, left=left, color=BUCKET_COLORS[b],
                label=BUCKET_LABELS[b], edgecolor="white", linewidth=0.6)
        for i, v in enumerate(vals):
            if v >= 20:
                ax.text(left[i] + v / 2.0, y[i], str(int(v)), ha="center", va="center",
                        fontsize=8, color="white", fontweight="bold")
        left += vals
    for i, lab in enumerate(labels):
        ax.text(left[i] + 8, y[i], str(int(left[i])), va="center", fontsize=8.5,
                fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlim(0, max(left) * 1.14)
    ax.set_xlabel("Number of errors")
    ax.set_title("(b) What the detector did at the error site", fontsize=10.5)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    style(ax, grid_axis="x")

    fig.suptitle("A low-confidence sampler only reaches the errors the detector was "
                 "unsure about", fontsize=11.5, y=1.03)
    fig.tight_layout()
    save(fig, "fig_confidence_distribution.png")


# =============================================================== figure 3
def fig_per_class_ap():
    rows = numeric(stats_csv("scheme_metrics.csv"), *("ap50_95_" + c for c in CLASSES))
    schemes = sorted({r["scheme"] for r in rows})
    per_class = {c: {s: [] for s in schemes} for c in CLASSES}
    for r in rows:
        for c in CLASSES:
            per_class[c][r["scheme"]].append(r["ap50_95_" + c])
    means = {c: {s: float(np.mean(per_class[c][s])) for s in schemes} for c in CLASSES}
    class_mean = {c: float(np.mean([means[c][s] for s in schemes])) for c in CLASSES}
    weakest = min(class_mean, key=class_mean.get)

    fig, ax = plt.subplots(figsize=(11, 5.2))
    x = np.arange(len(CLASSES))
    w = 0.8 / len(schemes)
    palette = [BLUE, RED, ORANGE, GREEN, PURPLE, GREY, "#8c564b", "#17becf"]
    for si, s in enumerate(schemes):
        vals = [means[c][s] for c in CLASSES]
        ax.bar(x + si * w - 0.4 + w / 2.0, vals, w * 0.92, label=s,
               color=palette[si % len(palette)], edgecolor="white", linewidth=0.5)
    wi = CLASSES.index(weakest)
    ax.axvspan(wi - 0.44, wi + 0.44, color=RED, alpha=0.08, zorder=0)
    ax.annotate("weakest class: " + weakest, xy=(wi, 0.99),
                xycoords=("data", "axes fraction"), ha="center", va="top",
                fontsize=9, color=RED, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([c + "\n" + format(class_mean[c], ".3f") for c in CLASSES])
    ax.set_ylabel("Test AP50-95 (mean of 3 seeds)")
    ax.set_xlabel("Class (second line: mean AP50-95 over the 8 schemes)")
    ax.set_ylim(0, 1.05)
    ax.set_title("Per-class test AP50-95 of the 8 schemes - the same class is the "
                 "weakest in every scheme", fontsize=11)
    ax.legend(fontsize=8.5, frameon=False, ncol=4, loc="upper center",
              bbox_to_anchor=(0.5, -0.13))
    style(ax)
    fig.tight_layout()
    save(fig, "fig_per_class_ap.png")


# =============================================================== figure 4
def fig_fa_rate():
    rows = numeric(stats_csv("scheme_metrics.csv"), "fa_rate", "fa_pairs", "nochange_pairs")
    schemes = sorted({r["scheme"] for r in rows})
    per = {s: [] for s in schemes}
    for r in rows:
        per[r["scheme"]].append((r["fa_pairs"], r["fa_rate"]))
    order = sorted(schemes, key=lambda s: float(np.mean([v[1] for v in per[s]])))

    fig, ax = plt.subplots(figsize=(10, 5.2))
    x = np.arange(len(order))
    means = [float(np.mean([v[1] for v in per[s]])) for s in order]
    stds = [float(np.std([v[1] for v in per[s]], ddof=1)) if len(per[s]) > 1 else 0.0
            for s in order]
    colors = [GREEN if m == 0 else (ORANGE if m < 0.1 else RED) for m in means]
    ax.bar(x, means, 0.6, color=colors, edgecolor="white", linewidth=0.8)
    ax.errorbar(x, means, yerr=stds, fmt="none", ecolor="#333333", capsize=4, linewidth=1.2)
    for i, s in enumerate(order):
        for j, (k, rate) in enumerate(per[s]):
            ax.plot(i + (j - 1) * 0.16, rate, "o", color="#333333", markersize=4.5,
                    zorder=5)
        n_alarm = sum(1 for v in per[s] if v[0] > 0)
        top = max(means[i] + stds[i], max(v[1] for v in per[s]))
        if means[i] == 0:
            tag, col = "PASS", GREEN
        else:
            tag, col = str(n_alarm) + "/3 seeds alarm", RED
        ax.text(i, top + 0.006, tag, ha="center", va="bottom", fontsize=8.5,
                color=col, fontweight="bold")
    ax.axhline(0, color="#333333", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(order, rotation=20, ha="right")
    ax.set_ylabel("False-alarm rate on the 18 no-change pairs")
    ax.set_xlabel("Scheme (dot = one seed, bar = mean, whisker = +/- 1 std)")
    ax.set_ylim(-0.012, (max(means) + max(stds)) * 1.45 + 0.03)
    ax.set_title("False-alarm rate per scheme - with 18 no-change pairs a rate below "
                 "15% cannot be separated from zero", fontsize=11)
    style(ax)
    fig.tight_layout()
    save(fig, "fig_fa_rate.png")


# =============================================================== heatmap helper
def draw_heatmap(ax, m, row_labels, col_labels, vmax, counts=None, fmt="{:.0f}%"):
    im = ax.imshow(m, cmap=BLUES, vmin=0, vmax=vmax, aspect="auto")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            v = m[i, j]
            txt = fmt.format(v)
            if counts is not None:
                txt += "\n" + str(counts[i][j])
            ax.text(j, i, txt, ha="center", va="center", fontsize=8.5,
                    color="white" if v > 0.55 * vmax else "#202020")
    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(col_labels, fontsize=9)
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=8.5)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(col_labels), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(row_labels), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.4)
    ax.tick_params(which="minor", length=0)
    return im


# =============================================================== figure 5
def fig_signal_coverage():
    rows = numeric(stats_csv("signal_coverage.csv"),
                   *(["pct_" + t for t in ERR_TYPES]), *(["n_" + t for t in ERR_TYPES]))
    fig = plt.figure(figsize=(11, 4.9))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.035], wspace=0.28)
    for gi, (scope, title) in enumerate((("all_runs", "(a) 42 runs, 1095 errors"),
                                         ("cmp_arms", "(b) 24 canonical arms, 356 errors"))):
        ax = fig.add_subplot(gs[0, gi])
        sub = [r for r in rows if r["scope"] == scope]
        sub = [r for r in sub if r["signal"] != "ANY_SIGNAL"] + \
              [r for r in sub if r["signal"] == "ANY_SIGNAL"]
        row_keys = [r["signal"] for r in sub]
        data = np.array([[float(r["pct_" + t]) for t in ERR_TYPES] for r in sub])
        counts = [[int(r["n_" + t]) for t in ERR_TYPES] for r in sub]
        labels = []
        for r in sub:
            if r["signal"] == "ANY_SIGNAL":
                labels.append("ANY signal (union)")
            else:
                labels.append(SIGNAL_LABELS[r["signal"]])
        im = draw_heatmap(ax, data, labels, [ERR_SHORT[t] for t in ERR_TYPES], 100, counts)
        ax.axhline(len(row_keys) - 1.5, color="#333333", linewidth=1.2)
        ax.set_xlabel("Error type", fontsize=9.5)
        if gi == 0:
            ax.set_ylabel("Candidate-selection signal", fontsize=9.5)
        else:
            ax.tick_params(labelleft=False)
        ax.set_title(title, fontsize=10)
    cax = fig.add_subplot(gs[0, 2])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Coverage of the errors of that type (%)", fontsize=9)
    cb.ax.tick_params(labelsize=9)
    fig.suptitle("Which candidate-selection signal can reach which error - "
                 "a low-confidence sampler alone covers less than half of the missed "
                 "detections", fontsize=11.5)
    fig.set_layout_engine("constrained")
    save(fig, "fig_signal_coverage.png")


# =============================================================== figure 6
def fig_detect_confusion():
    rows = stats_csv("confusion_matrix.csv")
    fig = plt.figure(figsize=(11, 4.9))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.035], wspace=0.28)
    for gi, (source, scope, title) in enumerate((
            ("predictions", "cmp_arms", "(a) Detection level, 24 canonical arms"),
            ("error_tables", "all_runs", "(b) State-error attribution, 42 runs"))):
        ax = fig.add_subplot(gs[0, gi])
        sub = [r for r in rows if r["source"] == source and r["scope"] == scope]
        m = np.zeros((len(CLASSES), len(CLASSES)))
        for r in sub:
            m[CLASSES.index(r["gt_class"]), CLASSES.index(r["pred_class"])] = float(r["count"])
        im = ax.imshow(m, cmap=BLUES, vmin=0, vmax=max(m.max(), 1), aspect="auto")
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                if m[i, j] > 0:
                    ax.text(j, i, str(int(m[i, j])), ha="center", va="center",
                            fontsize=8.5, fontweight="bold",
                            color="white" if m[i, j] > 0.55 * m.max() else "#202020")
        ax.set_xticks(range(len(CLASSES)))
        ax.set_xticklabels(CLASSES, fontsize=9, rotation=20, ha="right")
        ax.set_yticks(range(len(CLASSES)))
        ax.set_yticklabels(CLASSES, fontsize=9)
        ax.set_xlabel("Predicted class", fontsize=9.5)
        if gi == 0:
            ax.set_ylabel("Ground-truth class", fontsize=9.5)
        ax.set_title(title + "  (total " + str(int(m.sum())) + ")", fontsize=10)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xticks(np.arange(-0.5, len(CLASSES), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(CLASSES), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=1.4)
        ax.tick_params(which="minor", length=0)
    cax = fig.add_subplot(gs[0, 2])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Number of confusions", fontsize=9)
    cb.ax.tick_params(labelsize=9)
    fig.suptitle("Class-confusion structure (diagonal omitted: correct detections)",
                 fontsize=11.5)
    fig.set_layout_engine("constrained")
    save(fig, "fig_detect_confusion.png")


def main():
    fig_error_breakdown()
    fig_confidence_distribution()
    fig_per_class_ap()
    fig_fa_rate()
    fig_signal_coverage()
    fig_detect_confusion()


if __name__ == "__main__":
    main()
