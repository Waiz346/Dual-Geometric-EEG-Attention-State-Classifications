"""Build Chapter 4 tables and figures from the completed v4 primary matrix.

Reads only saved outputs (no training):
  results_project1_v4/definitive/primary/{summary.json, */*/seed_*/subject_*/metrics.json}
  project1_objective_results/v4/objective_results.json
  results_project1_v4/amendments_2026-10-10/{baseline_summary.json, seed_decision_consistency.json}
Writes project1_objective_results/v4/results_tables.json and figures/*.png.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2] if (Path(__file__).resolve().parents[2] / "training_results").exists() else Path(__file__).resolve().parent
PRIMARY = ROOT/"training_results"/"primary"
REPORT = ROOT/"evaluation_results"
AMEND = ROOT/"training_results"/"baselines_and_consistency"
FIG = REPORT/"figures"
MODELS = ("amplitude_only", "covariance_only", "fused_euclidean", "fused_poincare")
LABEL = {"amplitude_only": "Amplitude only", "covariance_only": "Covariance only",
         "fused_euclidean": "Fused Euclidean", "fused_poincare": "Fused Poincaré",
         "majority": "Training majority", "logreg": "Logistic regression (A1)"}
CONDS = ("zero_calibration", "calibrated")
REGIMES = ("raw", "causal_smoothed", "retrospective_smoothed")
METRICS = ("accuracy", "macro_precision", "macro_recall", "macro_f1", "kappa")
SUBJECTS = ("1", "2", "3", "4", "5")
BASE = "logistic_regression_fused_features"


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def stats(values):
    v = [x for x in values if x is not None]
    if not v:
        return dict(mean=None, sd=None, n=0, n_pos=0, n_neg=0, min=None, max=None)
    return dict(mean=float(np.mean(v)), sd=float(np.std(v, ddof=1)) if len(v) > 1 else None, n=len(v),
                n_pos=int(sum(x > 0 for x in v)), n_neg=int(sum(x < 0 for x in v)),
                min=float(min(v)), max=float(max(v)))


def f(x, d=3):
    return "undef." if x is None else f"{x:.{d}f}"


def fs(x, d=3):
    return "undef." if x is None else f"{x:+.{d}f}"


def ms(s, d=3, signed=False):
    if s["mean"] is None:
        return "undef."
    m = fs(s["mean"], d) if signed else f(s["mean"], d)
    return f"{m} ({f(s['sd'], d)})" if s["sd"] is not None else m


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    summary = load(PRIMARY/"summary.json")
    if not summary["complete"]:
        raise SystemExit(f"Incomplete matrix: {summary['completed_final_fits']}/{summary['expected_final_fits']}")
    report = load(REPORT/"objective_results.json")
    baseline = load(AMEND/"baseline_summary.json")
    consistency = load(AMEND/"seed_decision_consistency.json")
    ps, pc = summary["participant_summaries"], summary["paired_contrasts"]
    runs = {}
    for path in PRIMARY.glob("*/*/seed_*/subject_*/metrics.json"):
        r = load(path)
        runs[r["condition"], r["model_name"], r["held_out_subject"], r["seed"]] = r
    T = {}

    def pm(cond, model, regime, metric):
        return [ps[f"{cond}/{model}/{regime}"]["participant_seed_means"][s][metric] for s in SUBJECTS]

    def bm(cond, regime, metric):
        return [baseline[f"{cond}/{BASE}/{regime}"]["participant_values"][s][metric] for s in SUBJECTS]

    # ---- Table: primary raw zero-calibration results (mean (SD) over five participant seed means)
    rows = []
    for m in MODELS:
        rows.append([LABEL[m]] + [ms(stats(pm("zero_calibration", m, "raw", k))) for k in METRICS])
    rows.append([LABEL["majority"]] + [ms(stats(pm("zero_calibration", "fused_poincare", "majority_baseline", k))) for k in METRICS])
    rows.append([LABEL["logreg"]] + [ms(stats(bm("zero_calibration", "raw", k))) for k in METRICS])
    T["primary_results"] = rows

    # ---- Table: participant macro-F1 per model
    rows = []
    for m in MODELS:
        v = pm("zero_calibration", m, "raw", "macro_f1")
        s = stats(v)
        rows.append([LABEL[m]] + [f(x) for x in v] + [f(s["mean"]), f(s["sd"])])
    v = pm("zero_calibration", "fused_poincare", "majority_baseline", "macro_f1")
    rows.append([LABEL["majority"]] + [f(x) for x in v] + [f(stats(v)["mean"]), f(stats(v)["sd"])])
    v = bm("zero_calibration", "raw", "macro_f1")
    rows.append([LABEL["logreg"]] + [f(x) for x in v] + [f(stats(v)["mean"]), f(stats(v)["sd"])])
    T["participant_f1"] = rows

    # ---- Objective 1 contrasts
    def contrast_row(label, key):
        d = pc[key]["participant_differences"]
        v = [d.get(s) for s in SUBJECTS]
        s = stats(v)
        return [label] + [fs(x) for x in v] + [fs(s["mean"]), f(s["sd"]), f"{s['n_pos']}/{s['n']}"], s
    rows, o1 = [], {}
    for label, name in [("Covariance − amplitude", "covariance_minus_amplitude"),
                        ("Fusion − selected branch", "fusion_minus_development_selected_branch"),
                        ("Fusion − covariance", "fusion_minus_covariance"),
                        ("Fusion − amplitude", "fusion_minus_amplitude")]:
        row, s = contrast_row(label, f"zero_calibration/{name}/raw/macro_f1")
        rows.append(row); o1[name] = s
    T["objective1"] = rows
    sel = [r for r in summary["branch_selection"]]
    T["branch_selection"] = [[f"P{r['subject']}", r["condition"].replace("_", " "), LABEL[r["selected_branch"]],
                              f(r["covariance_inner_macro_f1"]), f(r["amplitude_inner_macro_f1"])] for r in sel]

    # ---- Objective 2 contrasts
    rows, o2 = [], {}
    for metric, label in [("macro_f1", "Macro-F1"), ("accuracy", "Accuracy"), ("kappa", "Kappa")]:
        row, s = contrast_row(label, f"zero_calibration/poincare_minus_euclidean/raw/{metric}")
        rows.append(row); o2[metric] = s
    T["objective2"] = rows

    # ---- Latent diagnostics (zero calibration), participant seed means then across participants
    lat = report["objective2"]["latent_participant_seed_means"]
    rows = []
    for m in ("fused_euclidean", "fused_poincare"):
        group = [r for r in lat if r["condition"] == "zero_calibration" and r["model"] == m]
        cell = lambda k: ms(stats([r[k] for r in group]))
        rows.append([LABEL[m].replace("Fused ", ""), cell("embedding_norm_mean"), cell("embedding_norm_std"),
                     "Not applicable" if m == "fused_euclidean" else cell("boundary_saturation_rate_ge_0_99"),
                     cell("top_two_logit_margin_mean")])
    T["latent"] = rows

    # ---- Amendment A2: between-seed decision consistency
    rows = []
    for cond in CONDS:
        for m in MODELS:
            g = [r for r in consistency if r["condition"] == cond and r["model"] == m]
            rows.append([LABEL[m], cond.replace("_", " "), ms(stats([r["mean_pairwise_agreement"] for r in g])),
                         ms(stats([r["mean_pairwise_kappa"] for r in g]))])
    T["consistency"] = rows

    # ---- Selected epochs
    rows, epochs_all = [], {}
    for cond in CONDS:
        for m in MODELS:
            e = [runs[cond, m, s, seed]["selected_epoch"] for s in range(1, 6) for seed in (2026, 2027, 2028)]
            st = [runs[cond, m, s, seed]["selection"]["stopping_epoch"] for s in range(1, 6) for seed in (2026, 2027, 2028)]
            epochs_all[f"{cond}/{m}"] = e
            rows.append([LABEL[m], cond.replace("_", " "), f"{np.median(e):.0f}", f"{min(e)}–{max(e)}",
                         f"{sum(x == 1 for x in e)}/15", f"{np.median(st):.0f}"])
    T["epochs"] = rows

    # ---- Objective 3: macro-F1 and kappa means for six cells
    def cell(m, cond, regime):
        return f"{f(stats(pm(cond, m, regime, 'macro_f1'))['mean'])} / {f(stats(pm(cond, m, regime, 'kappa'))['mean'])}"
    T["objective3"] = [[LABEL[m]] + [cell(m, c, r) for c in CONDS for r in REGIMES] for m in MODELS] + \
        [[LABEL["logreg"]] + [f"{f(stats(bm(c, r, 'macro_f1'))['mean'])} / {f(stats(bm(c, r, 'kappa'))['mean'])}" for c in CONDS for r in REGIMES]]

    # ---- Objective 3 paired effects per model (mean difference, n positive)
    def diff(m, a, b, metric):
        va, vb = pm(*a, metric) if False else None, None
        left = pm(a[0], m, a[1], metric); right = pm(b[0], m, b[1], metric)
        return stats([None if x is None or y is None else x - y for x, y in zip(left, right)])
    comps = [("Calibrated − zero (raw)", ("calibrated", "raw"), ("zero_calibration", "raw")),
             ("Calibrated − zero (causal)", ("calibrated", "causal_smoothed"), ("zero_calibration", "causal_smoothed")),
             ("Calibrated − zero (retro.)", ("calibrated", "retrospective_smoothed"), ("zero_calibration", "retrospective_smoothed")),
             ("Causal − raw (zero)", ("zero_calibration", "causal_smoothed"), ("zero_calibration", "raw")),
             ("Retro. − raw (zero)", ("zero_calibration", "retrospective_smoothed"), ("zero_calibration", "raw")),
             ("Retro. − causal (zero)", ("zero_calibration", "retrospective_smoothed"), ("zero_calibration", "causal_smoothed")),
             ("Causal − raw (calib.)", ("calibrated", "causal_smoothed"), ("calibrated", "raw")),
             ("Retro. − raw (calib.)", ("calibrated", "retrospective_smoothed"), ("calibrated", "raw")),
             ("Retro. − causal (calib.)", ("calibrated", "retrospective_smoothed"), ("calibrated", "causal_smoothed"))]
    o3 = {}
    for metric, key in (("macro_f1", "smoothing_f1"), ("kappa", "smoothing_kappa")):
        rows = []
        for label, a, b in comps:
            cells = []
            for m in MODELS:
                s = diff(m, a, b, metric); o3[f"{label}/{m}/{metric}"] = s
                cells.append(f"{fs(s['mean'])} ({s['n_pos']}/{s['n']})")
            rows.append([label] + cells)
        T[key] = rows

    # ---- Per-class recall (equal-participant) for fused Poincaré
    eq = report["objective3"]["confusion_matrices"]["equal_participant"]
    rows = []
    for cond in CONDS:
        for regime in REGIMES:
            for m in ("fused_poincare",):
                r = np.asarray(eq[f"{cond}/{m}/{regime}"]["mean_row_proportions"], dtype=float)
                rows.append([cond.replace("_", " "), regime.replace("_smoothed", "").replace("retrospective", "retro."),
                             f(r[0, 0]), f(r[1, 1]), f(r[2, 2]), f(r[0, 2]), f(r[1, 2])])
    T["class_recall"] = rows

    # ---- Amendment A1: fused Poincaré − logistic regression
    rows, a1 = [], {}
    for cond in CONDS:
        for metric, label in (("macro_f1", "Macro-F1"), ("accuracy", "Accuracy"), ("kappa", "Kappa")):
            d = baseline[f"{cond}/fused_poincare_minus_{BASE}/raw/{metric}"]["participant_differences"]
            v = [d[s] for s in SUBJECTS]; s = stats(v); a1[f"{cond}/{metric}"] = s
            rows.append([f"{label} ({cond.replace('_', ' ')})"] + [fs(x) for x in v] + [fs(s["mean"]), f(s["sd"]), f"{s['n_pos']}/{s['n']}"])
    T["baseline"] = rows

    # ---- Class support for scored rows (participant, from any run)
    sup = []
    for s in range(1, 6):
        c = runs["zero_calibration", "fused_poincare", s, 2026]["metrics"]["raw"]["class_counts"]
        sup.append([f"P{s}", f"{c[0]:,}", f"{c[1]:,}", f"{c[2]:,}", f"{sum(c):,}",
                    str(len(runs["zero_calibration", "fused_poincare", s, 2026]["sessions"]))])
    T["support"] = sup

    # ---------------- Figures ----------------
    colors = {"amplitude_only": "#7f8c8d", "covariance_only": "#2e86c1", "fused_euclidean": "#e67e22",
              "fused_poincare": "#8e44ad", "logreg": "#27ae60", "majority": "#bbbbbb"}
    x = np.arange(5)
    # Figure 4.2 participant macro-F1 per model (paired lines)
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    order = ["amplitude_only", "covariance_only", "fused_poincare", "fused_euclidean"]
    vals = {m: pm("zero_calibration", m, "raw", "macro_f1") for m in order}
    vals["logreg"] = bm("zero_calibration", "raw", "macro_f1")
    vals["majority"] = pm("zero_calibration", "fused_poincare", "majority_baseline", "macro_f1")
    keys = order + ["logreg", "majority"]
    for i, s in enumerate(SUBJECTS):
        ax.plot(range(len(keys)), [vals[k][i] for k in keys], "-o", color=plt.cm.tab10(i), lw=1, ms=5, label=f"P{s}")
    means = [np.mean(vals[k]) for k in keys]
    ax.plot(range(len(keys)), means, "k_", ms=28, mew=2.5, label="Mean")
    ax.set_xticks(range(len(keys)), [LABEL[k].replace(" (A1)", "\n(A1)").replace("Training ", "Training\n") for k in keys], fontsize=8)
    ax.set_ylabel("Raw zero-calibration macro-F1"); ax.set_ylim(0, max(0.8, max(max(v) for v in vals.values()) + .05))
    ax.axhline(1/3, color="gray", ls=":", lw=.8); ax.legend(fontsize=7, ncol=6, loc="upper center")
    ax.set_title("Participant-level held-out macro-F1 (seed-averaged; lines connect the same participant)", fontsize=9)
    fig.tight_layout(); fig.savefig(FIG/"fig4_2_participant_macro_f1.png", dpi=200); plt.close(fig)

    # Figure 4.3 contrasts (objective 1, 2, A1) as participant dot plots
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    items = [("Cov. − amp.", pc["zero_calibration/covariance_minus_amplitude/raw/macro_f1"]["participant_differences"]),
             ("Fusion − selected", pc["zero_calibration/fusion_minus_development_selected_branch/raw/macro_f1"]["participant_differences"]),
             ("Poincaré − Euclid.", pc["zero_calibration/poincare_minus_euclidean/raw/macro_f1"]["participant_differences"]),
             ("Poincaré − logistic (A1)", baseline[f"zero_calibration/fused_poincare_minus_{BASE}/raw/macro_f1"]["participant_differences"])]
    for j, (label, d) in enumerate(items):
        v = [d[s] for s in SUBJECTS]
        for i, val in enumerate(v):
            ax.scatter(j + (i - 2) * .07, val, color=plt.cm.tab10(i), s=28, zorder=3, label=f"P{SUBJECTS[i]}" if j == 0 else None)
        ax.plot([j - .25, j + .25], [np.mean(v)] * 2, "k-", lw=2)
    ax.axhline(0, color="gray", lw=.8)
    ax.set_xticks(range(len(items)), [i[0] for i in items], fontsize=8)
    ax.set_ylabel("Paired macro-F1 difference"); ax.legend(fontsize=7, ncol=5)
    ax.set_title("Prespecified paired contrasts (raw, zero calibration); bar = five-participant mean", fontsize=9)
    fig.tight_layout(); fig.savefig(FIG/"fig4_3_paired_contrasts.png", dpi=200); plt.close(fig)

    # Figure 4.4 latent diagnostics, separate panels per geometry
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.15))
    for ax_idx, (ax, key, title) in enumerate(zip(
        axes,
        ("embedding_norm_mean", "top_two_logit_margin_mean", "boundary_saturation_rate_ge_0_99"),
        ("Embedding norm mean", "Top-two logit margin", "Poincaré rate ‖z‖ ≥ 0.99"),
    )):
        models = ("fused_euclidean", "fused_poincare") if key != "boundary_saturation_rate_ge_0_99" else ("fused_poincare",)
        for j, m in enumerate(models):
            g = sorted([r for r in lat if r["condition"] == "zero_calibration" and r["model"] == m], key=lambda r: r["subject"])
            for i, r in enumerate(g):
                ax.scatter(
                    j + (i - 2) * .05,
                    r[key],
                    color=plt.cm.tab10(r["subject"] - 1),
                    s=24,
                    zorder=3,
                    label=f"P{r['subject']}" if (ax_idx == 0 and j == 0) else None,
                )
        ax.set_xticks(range(len(models)), [LABEL[m].replace("Fused ", "") for m in models], fontsize=8)
        ax.set_title(title, fontsize=8); ax.set_xlim(-.6, len(models) - .4)
    fig.suptitle("Descriptive latent diagnostics (separate scales; not a stability ranking)", fontsize=9, y=.98)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .90), ncol=5, fontsize=7)
    fig.tight_layout(rect=(0, 0, 1, .82)); fig.savefig(FIG/"fig4_4_latent_diagnostics.png", dpi=200); plt.close(fig)

    # Figure 4.5 calibration and smoothing, fused Poincaré macro-F1 and kappa per participant
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.5), sharey=False)
    cells = [(c, r) for c in CONDS for r in REGIMES]
    names = ["Z raw", "Z causal", "Z retro*", "C raw", "C causal", "C retro*"]
    metric_titles = {"macro_f1": "macro-F1", "kappa": "Cohen’s kappa"}
    for ax, metric in zip(axes, ("macro_f1", "kappa")):
        for i, s in enumerate(SUBJECTS):
            ax.plot(range(6), [pm(c, "fused_poincare", r, metric)[i] for c, r in cells], "-o", ms=4, lw=1, color=plt.cm.tab10(i),
                    label=f"P{s}" if metric == "macro_f1" else None)
        ax.plot(range(6), [np.mean(pm(c, "fused_poincare", r, metric)) for c, r in cells], "k_", ms=18, mew=2.5,
                label="Mean" if metric == "macro_f1" else None)
        ax.set_xticks(range(6), names, fontsize=7, rotation=30)
        ax.set_title(f"Fused Poincaré {metric_titles[metric]}", fontsize=9)
        ax.axvline(2.5, color="gray", lw=.6)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .99), ncol=6, fontsize=7)
    fig.text(.5, .01, "Z = zero calibration, C = session-calibrated; * retrospective uses future predictions (offline only)", ha="center", fontsize=7)
    fig.tight_layout(rect=(0, .05, 1, .90)); fig.savefig(FIG/"fig4_5_calibration_smoothing.png", dpi=200); plt.close(fig)

    # Figure 4.6 equal-participant confusion matrices
    fig, axes = plt.subplots(1, 4, figsize=(7.4, 2.3))
    panels = [("zero_calibration", "fused_poincare", "raw", "Fused Poincaré\nzero, raw"),
              ("zero_calibration", "fused_euclidean", "raw", "Fused Euclidean\nzero, raw"),
              ("calibrated", "fused_poincare", "raw", "Fused Poincaré\ncalibrated, raw"),
              ("calibrated", "fused_poincare", "causal_smoothed", "Fused Poincaré\ncalibrated, causal")]
    for ax, (c, m, r, t) in zip(axes, panels):
        M = np.asarray(eq[f"{c}/{m}/{r}"]["mean_row_proportions"], dtype=float)
        ax.imshow(M, vmin=0, vmax=1, cmap="Blues")
        for a in range(3):
            for b in range(3):
                ax.text(b, a, f"{M[a, b]:.2f}", ha="center", va="center", fontsize=7, color="white" if M[a, b] > .55 else "black")
        ax.set_xticks(range(3), ["F", "U", "D"], fontsize=7); ax.set_yticks(range(3), ["F", "U", "D"], fontsize=7)
        ax.set_title(t, fontsize=7); ax.set_xlabel("Predicted", fontsize=7)
    axes[0].set_ylabel("Protocol label", fontsize=7)
    fig.suptitle("Equal-participant class-normalised confusion rates (seed-averaged within participant)", fontsize=8)
    fig.tight_layout(); fig.savefig(FIG/"fig4_6_confusion.png", dpi=200); plt.close(fig)

    numbers = dict(o1=o1, o2=o2, o3=o3, a1=a1, epochs=epochs_all,
                   model_f1={m: stats(pm("zero_calibration", m, "raw", "macro_f1")) for m in MODELS},
                   model_acc={m: stats(pm("zero_calibration", m, "raw", "accuracy")) for m in MODELS},
                   model_kappa={m: stats(pm("zero_calibration", m, "raw", "kappa")) for m in MODELS},
                   majority_f1=stats(pm("zero_calibration", "fused_poincare", "majority_baseline", "macro_f1")),
                   majority_acc=stats(pm("zero_calibration", "fused_poincare", "majority_baseline", "accuracy")),
                   logreg_f1={c: stats(bm(c, "raw", "macro_f1")) for c in CONDS},
                   logreg_acc={c: stats(bm(c, "raw", "accuracy")) for c in CONDS},
                   logreg_kappa={c: stats(bm(c, "raw", "kappa")) for c in CONDS},
                   cal_f1={m: {f"{c}/{r}": stats(pm(c, m, r, "macro_f1")) for c in CONDS for r in REGIMES} for m in MODELS},
                   cal_kappa={m: {f"{c}/{r}": stats(pm(c, m, r, "kappa")) for c in CONDS for r in REGIMES} for m in MODELS},
                   selections=sel, signature=summary["signature"], completed=summary["completed_final_fits"])
    (REPORT/"results_tables.json").write_text(json.dumps(dict(tables=T, numbers=numbers), indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in numbers.items() if k not in ("o3", "epochs", "cal_f1", "cal_kappa")}, indent=1))


if __name__ == "__main__":
    main()
