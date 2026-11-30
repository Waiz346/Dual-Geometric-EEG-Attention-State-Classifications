"""Dated post-council amendments to the frozen Project 1 v4 primary study.

Amendment date: 10 October 2026. Motivation: COUNCIL_PROJECT_EVALUATION.md,
Sections 3, 10 (option 1) and 11 (steps 1-2).

This script does NOT modify, re-run or re-select anything in the frozen v4
primary matrix written by latest4_project1.py. It adds two clearly separated,
descriptive amendments and writes them to their own output folder:

A1  Conventional fold-matched benchmark. One multinomial logistic regression
    per outer participant and calibration condition, trained on the identical
    fold-contained standardized features (112 tangent + 28 log-variance
    coordinates), identical development participants and identical scored
    rows as the neural models. Hyperparameters are fixed in advance
    (L2, C=1.0, balanced class weights, lbfgs) so no inner selection or outer
    score is used to tune it. Raw, causal and retrospective regimes use the
    same smoothing functions as the primary study.

A2  Between-seed decision consistency. For every condition, model and held-out
    participant, the saved raw predictions of the three seeds are compared
    pairwise (agreement rate and Cohen's kappa between seeds). This measures
    decision consistency under training randomness; it is NOT a measure of
    latent representation stability and does not replace the original RQ2
    wording, which the report narrows explicitly.

Usage (after the v4 primary matrix is complete):
    python project1_amendments.py
"""
from __future__ import annotations

import argparse
import datetime as dt
import importlib.metadata
import itertools
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score

import loso_training_pipeline as experiment

AMENDMENT_DATE = "2026-10-10"
BASELINE_NAME = "logistic_regression_fused_features"
BASELINE_SPEC = dict(estimator="sklearn.linear_model.LogisticRegression", penalty="l2", C=1.0,
                     class_weight="balanced", solver="lbfgs", max_iter=5000, tol=1e-6,
                     features="fold-standardized 112 tangent + 28 log-variance coordinates (140)",
                     selection="none; fixed before fitting, no inner or outer tuning")


def fit_baseline(data, scored, outer_subject, cfg):
    train_idx = np.flatnonzero(scored & (data.subjects != outer_subject))
    test_idx = np.flatnonzero(scored & (data.subjects == outer_subject))
    xs, xt, xa, at, _ = experiment.fit_features(data, train_idx, test_idx, cfg)
    train, test = np.hstack([xs, xa]).astype(np.float64), np.hstack([xt, at]).astype(np.float64)
    model = LogisticRegression(C=BASELINE_SPEC["C"], class_weight=BASELINE_SPEC["class_weight"],
                               solver=BASELINE_SPEC["solver"], max_iter=BASELINE_SPEC["max_iter"],
                               tol=BASELINE_SPEC["tol"])
    model.fit(train, data.y[train_idx])
    converged = bool(np.all(model.n_iter_ < BASELINE_SPEC["max_iter"]))
    raw = model.predict(test)
    records, starts = data.records[test_idx], data.starts[test_idx]
    predictions = dict(raw=raw,
                       causal_smoothed=experiment.smooth_predictions(raw, records, starts, cfg),
                       retrospective_smoothed=experiment.smooth_predictions(raw, records, starts, cfg, retrospective=True))
    y = data.y[test_idx]
    rows_hash = experiment.digest(dict(record=records, start=starts, y=y))
    sessions = [dict(record_id=int(r), metrics={k: experiment.score(y[records == r], v[records == r])
                                                 for k, v in predictions.items()}) for r in np.unique(records)]
    return dict(held_out_subject=outer_subject, development_subjects=sorted(set(data.subjects[train_idx].tolist())),
                n_train_windows=len(train_idx), n_test_windows=len(test_idx), converged=converged,
                n_iter=int(np.max(model.n_iter_)), evaluation_rows_sha256=rows_hash,
                metrics={k: experiment.score(y, v) for k, v in predictions.items()}, sessions=sessions), predictions, y


def run_baseline(primary, output, data_dir, cache):
    manifest = json.loads((primary/"manifest.json").read_text(encoding="utf-8"))
    cfg = experiment.Config(**{k: tuple(v) if isinstance(v, list) else v for k, v in manifest["config"].items()})
    rows = experiment.inventory(data_dir, cfg)
    if [r["sha256"] for r in rows] != [r["sha256"] for r in manifest["inventory"]]:
        raise ValueError("Raw data differ from the frozen primary manifest")
    data, _ = experiment.extract_descriptors(rows, cfg, Path(cache)/cfg.protocol)
    aligned, valid, _, _ = experiment.session_calibration(data, cfg)
    _, post_boundary = experiment.window_roles(data.starts, cfg)
    scored = valid & post_boundary
    results = []
    for condition in experiment.CONDITIONS:
        prepared = aligned if condition == "calibrated" else data
        for subject in range(1, 6):
            fit, predictions, y = fit_baseline(prepared, scored, subject, cfg)
            # Pairing check against every saved neural fit for this participant.
            for path in primary.glob(f"{condition}/*/seed_*/subject_{subject}/metrics.json"):
                neural = json.loads(path.read_text(encoding="utf-8"))
                if neural["evaluation_rows_sha256"] != fit["evaluation_rows_sha256"]:
                    raise ValueError(f"Baseline scoring rows differ from {path}")
            fit["condition"] = condition
            results.append(fit)
            target = output/"baseline"/condition/f"subject_{subject}"
            target.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(target/"predictions.npz", y=y, **predictions)
            experiment.write_json(target/"metrics.json", fit)
            print(f"Baseline {condition} participant {subject}: raw macro-F1 "
                  f"{fit['metrics']['raw']['macro_f1']:.4f}", flush=True)
    return results


def seed_consistency(primary):
    rows = []
    for condition in experiment.CONDITIONS:
        for model in experiment.MODELS:
            for subject in range(1, 6):
                preds = {}
                for seed in (2026, 2027, 2028):
                    path = primary/condition/model/f"seed_{seed}"/f"subject_{subject}"/"predictions.npz"
                    if path.exists():
                        with np.load(path) as z:
                            preds[seed] = z["raw"].copy()
                if len(preds) < 3:
                    continue
                agreements, kappas = [], []
                for a, b in itertools.combinations(sorted(preds), 2):
                    agreements.append(float(np.mean(preds[a] == preds[b])))
                    labels_present = np.union1d(preds[a], preds[b])
                    kappas.append(None if len(labels_present) < 2 else float(cohen_kappa_score(preds[a], preds[b], labels=[0, 1, 2])))
                defined = [k for k in kappas if k is not None and np.isfinite(k)]
                rows.append(dict(condition=condition, model=model, subject=subject,
                                 mean_pairwise_agreement=float(np.mean(agreements)),
                                 mean_pairwise_kappa=float(np.mean(defined)) if defined else None,
                                 n_seed_pairs=len(agreements)))
    return rows


def summarise_baseline(results, primary_summary):
    out = {}
    for condition in experiment.CONDITIONS:
        for regime in ("raw", "causal_smoothed", "retrospective_smoothed"):
            per = {str(r["held_out_subject"]): {m: r["metrics"][regime][m] for m in experiment.SCALAR_METRICS}
                   for r in results if r["condition"] == condition}
            out[f"{condition}/{BASELINE_NAME}/{regime}"] = dict(
                participant_values=per,
                across_participant={m: experiment.descriptive_summary([v[m] for v in per.values()])
                                    for m in experiment.SCALAR_METRICS})
            neural = primary_summary["participant_summaries"].get(f"{condition}/fused_poincare/{regime}")
            if neural:
                for metric in ("macro_f1", "accuracy", "kappa"):
                    diffs = {s: (None if neural["participant_seed_means"][s][metric] is None or per[s][metric] is None
                                 else neural["participant_seed_means"][s][metric] - per[s][metric]) for s in per}
                    out[f"{condition}/fused_poincare_minus_{BASELINE_NAME}/{regime}/{metric}"] = dict(
                        participant_differences=diffs,
                        across_participant=experiment.descriptive_summary(list(diffs.values())))
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--primary", type=Path, default=experiment.ROOT/"training_results"/"primary")
    parser.add_argument("--output", type=Path, default=experiment.ROOT/"training_results"/"baselines_and_consistency")
    parser.add_argument("--data-dir", default=str(experiment.ROOT/"EEG Data"))
    parser.add_argument("--cache", default=str(experiment.ROOT/"feature_cache"))
    args = parser.parse_args(argv)
    summary_path = args.primary/"summary.json"
    if not summary_path.exists():
        parser.error("Run and aggregate the frozen v4 primary matrix first")
    primary_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if not primary_summary["complete"]:
        parser.error("The v4 primary matrix is incomplete; amendments are reported only against a complete matrix")
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = dict(amendment_date=AMENDMENT_DATE, created=dt.datetime.now().isoformat(timespec="seconds"),
                    motivation="COUNCIL_PROJECT_EVALUATION.md sections 3, 10 and 11",
                    primary_signature=primary_summary["signature"],
                    primary_code_sha256=json.loads((args.primary/"manifest.json").read_text(encoding="utf-8"))["code_sha256"],
                    amendment_code_sha256=experiment.file_digest(__file__),
                    sklearn=importlib.metadata.version("scikit-learn"), baseline=BASELINE_SPEC,
                    frozen_primary_unchanged=True,
                    interpretation=("A1 contextualises neural complexity; it is not part of the frozen primary contrasts. "
                                    "A2 measures decision consistency across seeds, not representation stability."))
    experiment.write_json(args.output/"amendment_manifest.json", manifest)
    results = run_baseline(args.primary, args.output, args.data_dir, args.cache)
    baseline_summary = summarise_baseline(results, primary_summary)
    consistency = seed_consistency(args.primary)
    experiment.write_json(args.output/"baseline_summary.json", baseline_summary)
    experiment.write_csv(args.output/"seed_decision_consistency.csv", consistency)
    experiment.write_json(args.output/"seed_decision_consistency.json", consistency)
    print(f"Amendments saved to {args.output}")


if __name__ == "__main__":
    main()
