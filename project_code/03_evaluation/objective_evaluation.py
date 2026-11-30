"""Report Project 1's three objectives from saved, paired experiment outputs.

This performs no training and makes no positive-benefit assumption. Run after
latest4_project1.py (the aggregation helpers are unchanged from the frozen v3
engine; importing v4 keeps the v4 version string in regenerated summaries).
Smoke data can test reporting but cannot complete an objective.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import loso_training_pipeline as experiment

SEEDS = (2026, 2027, 2028)
REGIMES = ("raw", "causal_smoothed", "retrospective_smoothed")
LATENT_METRICS = ("embedding_norm_mean", "embedding_norm_std",
                  "boundary_saturation_rate_ge_0_99", "top_two_logit_margin_mean")
OBJECTIVES = {
    "objective_1": dict(title="Feature comparison and development-selected fusion contrast",
                        models=("amplitude_only", "covariance_only", "fused_poincare"),
                        conditions=("zero_calibration",), primary_metric="macro_f1"),
    "objective_2": dict(title="Matched Poincare and Euclidean benchmark",
                        models=("fused_euclidean", "fused_poincare"),
                        conditions=("zero_calibration",), primary_metric="macro_f1 and accuracy"),
    "objective_3": dict(title="Calibration and smoothing effects",
                        models=tuple(experiment.MODELS), conditions=experiment.CONDITIONS,
                        primary_metric="macro_f1, kappa and confusion matrices"),
}


def required_runs(objective):
    spec = OBJECTIVES[objective]
    return {(condition, model, subject, seed) for condition in spec["conditions"]
            for model in spec["models"] for subject in range(1, 6) for seed in SEEDS}


def coverage(manifest, runs):
    eligible = not manifest["config"]["smoke"] and set(manifest["config"]["seeds"]) == set(SEEDS)
    result = {}
    for objective, spec in OBJECTIVES.items():
        required = required_runs(objective)
        present = required & set(runs) if eligible else set()
        result[objective] = dict(title=spec["title"], required_final_fits=len(required),
                                 available_definitive_fits=len(present),
                                 evaluation_complete=eligible and present == required,
                                 status="evaluated" if eligible and present == required else "pending_definitive_runs",
                                 primary_metric=spec["primary_metric"],
                                 missing=[dict(condition=c, model=m, subject=s, seed=seed)
                                          for c,m,s,seed in sorted(required-present)])
    return result


def participant_contrast(summary, condition, model, left, right, metric):
    a = summary["participant_summaries"].get(f"{condition}/{model}/{left}", {}).get("participant_seed_means", {})
    b = summary["participant_summaries"].get(f"{condition}/{model}/{right}", {}).get("participant_seed_means", {})
    differences = {s: None if a[s][metric] is None or b[s][metric] is None else a[s][metric]-b[s][metric]
                   for s in sorted(set(a)&set(b))}
    return dict(participant_differences=differences,
                across_participant=experiment.descriptive_summary(list(differences.values())))


def latent_tables(runs, seeds):
    seed_rows, means = [], []
    for (condition, model, subject, seed), run in sorted(runs.items()):
        if model not in ("fused_euclidean", "fused_poincare"):
            continue
        seed_rows.append(dict(condition=condition, model=model, subject=subject, seed=seed,
                              **{key: run["latent_stability"][key] for key in LATENT_METRICS}))
    for condition in experiment.CONDITIONS:
        for model in ("fused_euclidean", "fused_poincare"):
            for subject in range(1,6):
                rows = [runs.get((condition,model,subject,seed)) for seed in seeds]
                if any(row is None for row in rows):
                    continue
                means.append(dict(condition=condition, model=model, subject=subject, n_seeds=len(seeds),
                    **{key: experiment.seed_mean([row["latent_stability"][key] for row in rows]) for key in LATENT_METRICS}))
    return seed_rows, means


def latent_summaries(participant_means):
    rows=[]
    for condition in experiment.CONDITIONS:
        for model in ('fused_euclidean','fused_poincare'):
            group=[row for row in participant_means if row['condition']==condition and row['model']==model]
            if group:
                for metric in LATENT_METRICS:
                    rows.append(dict(condition=condition,model=model,metric=metric,n_participants=len(group),
                        **experiment.descriptive_summary([row[metric] for row in group])))
    return rows


def confusion_seed_rows(runs):
    rows=[]
    for (condition,model,subject,seed),run in sorted(runs.items()):
        groups=[(None,run['metrics'])]+[(session['record_id'],session['metrics']) for session in run['sessions']]
        for record_id,metrics in groups:
            for regime in REGIMES:
                matrix=np.asarray(metrics[regime]['confusion_matrix'])
                support=matrix.sum(axis=1)
                for actual in range(3):
                    for predicted in range(3):
                        rows.append(dict(condition=condition,model=model,subject=subject,seed=seed,
                            scope='participant' if record_id is None else 'session',record_id=record_id,regime=regime,
                            true_class=experiment.CLASSES[actual],predicted_class=experiment.CLASSES[predicted],
                            count=int(matrix[actual,predicted]),class_support=int(support[actual]),
                            row_proportion=float(matrix[actual,predicted]/support[actual]) if support[actual]>0 else None))
    return rows


def confusion_tables(runs, seeds):
    """Average seeds within participant, then participants equally for class rates.

    Undefined class rows stay undefined. Counts are never pooled across subjects
    to manufacture an extra participant or a window-level confidence interval.
    """
    participants, equal_participant, sessions = {}, {}, {}
    csv_rows = []

    def average_matrices(matrices):
        matrices = np.asarray(matrices, dtype=float)
        if matrices.shape != (len(seeds),3,3) or not np.isfinite(matrices).all() or (matrices<0).any():
            raise ValueError("Expected finite nonnegative three-class confusion matrices")
        support = matrices.sum(axis=2)
        if not np.array_equal(support, np.broadcast_to(support[0], support.shape)):
            raise ValueError("Seeds have different class support within a paired participant/session")
        counts = matrices.mean(axis=0)
        rates = np.divide(counts, support[0,:,None], out=np.full_like(counts,np.nan),
                          where=support[0,:,None]>0)
        return dict(seed_mean_counts=counts, row_proportions=rates, class_counts=support[0])

    def append_cells(item, condition, model, regime, subject, record_id=None):
        for actual in range(3):
            for predicted in range(3):
                rate = item['row_proportions'][actual,predicted]
                csv_rows.append(dict(condition=condition,model=model,regime=regime,subject=subject,
                    scope='participant' if record_id is None else 'session',record_id=record_id,
                    true_class=experiment.CLASSES[actual],predicted_class=experiment.CLASSES[predicted],
                    seed_mean_count=float(item['seed_mean_counts'][actual,predicted]),
                    row_proportion=float(rate) if np.isfinite(rate) else None,
                    class_support=int(item['class_counts'][actual])))

    for condition in experiment.CONDITIONS:
        for model in experiment.MODELS:
            for regime in REGIMES:
                key = f"{condition}/{model}/{regime}"
                local = {}
                for subject in range(1,6):
                    rows = [runs.get((condition, model, subject, seed)) for seed in seeds]
                    if any(row is None for row in rows):
                        continue
                    local[str(subject)] = average_matrices([row["metrics"][regime]["confusion_matrix"] for row in rows])
                    append_cells(local[str(subject)],condition,model,regime,subject)
                    by_record = [{session['record_id']: session for session in row.get('sessions',[])} for row in rows]
                    if any(set(group) != set(by_record[0]) for group in by_record):
                        raise ValueError("Seeds have different recording sets within a participant")
                    for record_id in sorted(by_record[0]):
                        item = average_matrices([group[record_id]['metrics'][regime]['confusion_matrix'] for group in by_record])
                        sessions.setdefault(key,{}).setdefault(str(subject),{})[str(record_id)] = item
                        append_cells(item,condition,model,regime,subject,record_id)
                if local:
                    participants[key] = local
                    arrays = np.stack([row["row_proportions"] for row in local.values()])
                    finite = np.isfinite(arrays)
                    rate = np.divide(np.where(finite,arrays,0).sum(0),finite.sum(0),
                                     out=np.full((3,3),np.nan),where=finite.sum(0)>0)
                    equal_participant[key] = dict(mean_row_proportions=rate, n_defined_participants=finite.sum(0),
                                                   n_participants=len(local))
    return dict(participants=participants, sessions=sessions, equal_participant=equal_participant), csv_rows


def build_report(results_dir):
    root = Path(results_dir)
    manifest = json.loads((root/"manifest.json").read_text(encoding="utf-8"))
    # Rebuild from actual per-fit files, using the experiment's pairing and seed checks.
    summary = experiment.aggregate_protocol(root)
    runs = {}
    for path in root.glob("*/*/seed_*/subject_*/metrics.json"):
        run = json.loads(path.read_text(encoding="utf-8"))
        runs[run["condition"],run["model_name"],run["held_out_subject"],run["seed"]] = run
    assessment = coverage(manifest,runs)
    objective1, objective2, objective3 = {}, {}, {}
    for key,value in summary["paired_contrasts"].items():
        if key.startswith("zero_calibration/") and "/raw/" in key:
            if any(name in key for name in ("covariance_minus_amplitude", "fusion_minus_")):
                objective1[key] = value
            if "poincare_minus_euclidean" in key:
                objective2[key] = value
        if key.startswith("calibrated_minus_zero/") and "majority_baseline" not in key:
            objective3[key] = value
        if "_minus_raw/" in key:
            objective3[key] = value
    for condition in experiment.CONDITIONS:
        for model in experiment.MODELS:
            for metric in ("macro_f1","kappa","accuracy"):
                key=f"{condition}/{model}/retrospective_minus_causal/{metric}"
                objective3[key]=participant_contrast(summary,condition,model,"retrospective_smoothed","causal_smoothed",metric)
    seed_latent, mean_latent = latent_tables(runs,manifest["config"]["seeds"])
    confusions, confusion_rows = confusion_tables(runs,manifest["config"]["seeds"])
    primary_scores = {key:value for key,value in summary['participant_summaries'].items()
                      if key.startswith('zero_calibration/') and key.endswith('/raw')}
    result = dict(version=manifest['version'], protocol=manifest["config"]["protocol"],
                  source_results=str(root.resolve()), source_signature=manifest["signature"],
                  source_experiment_code_sha256=manifest['code_sha256'],
                  report_code_sha256=experiment.file_digest(__file__), smoke=manifest["config"]["smoke"],
                  observed_fit_count=len(runs), objectives=assessment,
                  objective1=dict(contrasts=objective1,development_selected_branches=summary["branch_selection"],
                      model_scores={k:v for k,v in primary_scores.items() if k.split('/')[1] in OBJECTIVES['objective_1']['models']}),
                  objective2=dict(contrasts=objective2,latent_by_seed=seed_latent,latent_participant_seed_means=mean_latent,
                      latent_across_participant=latent_summaries(mean_latent),
                      model_scores={k:v for k,v in primary_scores.items() if k.split('/')[1] in OBJECTIVES['objective_2']['models']},
                      norm_interpretation="Report separately: bounded ball norms and unbounded Euclidean norms do not share a comparable stability scale."),
                  objective3=dict(contrasts=objective3,confusion_matrices=confusions,
                      confusions_by_seed=confusion_seed_rows(runs),
                      model_scores={k:v for k,v in summary['participant_summaries'].items() if k.split('/')[-1] in REGIMES}),
                  claim_rule="Objective evaluation does not require a positive effect. Interpret paired participant differences; no hierarchy, clinical or population-superiority claim.")
    return result, seed_latent, mean_latent, confusion_rows


def fmt(value):
    return "undefined" if value is None else f"{value:.4f}"


def contrast_table(contrasts, keys):
    lines=["| Contrast | Metric | P1 | P2 | P3 | P4 | P5 | Mean difference | Sample SD |",
           "|---|---|---|---|---|---|---|---|---|"]
    for key in keys:
        item=contrasts.get(key)
        if not item:
            continue
        values=item["participant_differences"]
        parts=key.split("/")
        lines.append("| "+" | ".join([" / ".join(parts[:-1]),parts[-1]]+
            [fmt(values.get(str(s))) for s in range(1,6)]+
            [fmt(item["across_participant"]["mean"]),fmt(item["across_participant"]["sample_sd"])])+" |")
    return lines


def model_score_table(scores, metrics, include_condition=False):
    lines=["| Model | Metric | P1 | P2 | P3 | P4 | P5 | Mean | Sample SD |",
           "|---|---|---|---|---|---|---|---|---|"]
    for key,item in sorted(scores.items()):
        for metric in metrics:
            values=item['participant_seed_means']
            summary=item['across_participant'][metric]
            label=key.replace('/', ' / ') if include_condition else key.split('/')[1]
            lines.append('| '+' | '.join([label,metric]+
                [fmt(values.get(str(s),{}).get(metric)) for s in range(1,6)]+
                [fmt(summary['mean']),fmt(summary['sample_sd'])])+' |')
    return lines


def render_markdown(result):
    lines=["# Project 1 objective results", "",f"Protocol: `{result['protocol']}`. Results: `{result['source_results']}`.", ""]
    if result["smoke"]:
        lines += ["**Execution check only. These smoke fits cannot fulfil the empirical objectives or support performance claims.**", ""]
    lines += ["| Objective | Evaluation status | Definitive final fits available / required |",
              "|---|---|---|"]
    for spec in result["objectives"].values():
        lines.append(f"| {spec['title']} | {spec['status']} | {spec['available_definitive_fits']} / {spec['required_final_fits']} |")
    lines += ["", "A completed evaluation may favour either method or show mixed results. Positive improvement is not a prerequisite for answering an objective.", ""]
    for number in (1,2,3):
        lines += [f"## Objective {number}", ""]
        if not result["objectives"][f"objective_{number}"]["evaluation_complete"]:
            lines += ["Definitive evidence is pending. Complete all five participants and three seeds for the required models and conditions. Partial or smoke scores are not interpreted here.", ""]
            continue
        objective=result[f"objective{number}"]
        contrasts=objective["contrasts"]
        if number == 1:
            lines += model_score_table(objective['model_scores'],('macro_f1',))+['']
            lines += ['| Participant | Selected single branch | Covariance inner macro-F1 | Amplitude inner macro-F1 |',
                      '|---|---|---|---|']
            for row in objective['development_selected_branches']:
                if row['condition'] == 'zero_calibration':
                    lines.append(f"| P{row['subject']} | {row['selected_branch']} | {fmt(row['covariance_inner_macro_f1'])} | {fmt(row['amplitude_inner_macro_f1'])} |")
            lines += ['']
            keys=[f"zero_calibration/{name}/raw/macro_f1" for name in ("covariance_minus_amplitude","fusion_minus_development_selected_branch","fusion_minus_covariance","fusion_minus_amplitude")]
            lines += contrast_table(contrasts,keys)+["", "The main fusion comparator was selected from inner development results. Capacity differs across single-branch and fused models, so this assesses the combined design rather than isolated information complementarity.", ""]
        elif number == 2:
            lines += model_score_table(objective['model_scores'],('macro_f1','accuracy'))+['']
            keys=[f"zero_calibration/poincare_minus_euclidean/raw/{metric}" for metric in ("macro_f1","accuracy")]
            lines += contrast_table(contrasts,keys)+["", "Latent diagnostics are in `objective2_latent_by_seed.csv`, `objective2_latent_participant_means.csv` and `objective2_latent_summary.csv`. The last file reports descriptive means and sample SDs across participant seed means, separately for each geometry. Norm statistics have different geometric bounds and cannot establish that one geometry is intrinsically more stable.", ""]
        else:
            lines += model_score_table(objective['model_scores'],('macro_f1','kappa'),include_condition=True)+['']
            keys=sorted(k for k in contrasts if k.endswith(("/macro_f1","/kappa")))
            lines += contrast_table(contrasts,keys)+["", "Seed-averaged confusion counts and class-normalised rates are saved by participant and by recording in `objective3_confusion_matrices.csv` and the JSON report; `objective3_confusions_by_seed.csv` preserves each seed. The CSV scope and record_id columns preserve session nesting. Equal-participant confusion summaries average rates, not all windows pooled together. Retrospective smoothing uses future predictions and remains an offline analysis.", ""]
    lines += ["## Interpretation limits", "", "Generalisation units are five participants; seeds, sessions and overlapping windows are nested. Labels are protocol-derived rather than independently measured cognition. Prior EDA included all five participants. Calibration assumes the instructed focused start. Report individual differences and sample SDs, and keep conclusions within this dataset and protocol.", ""]
    return "\n".join(lines)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=experiment.ROOT/"training_results"/"primary")
    parser.add_argument("--output",type=Path,default=experiment.ROOT/"evaluation_results")
    args=parser.parse_args(argv)
    if not (args.results/"manifest.json").is_file():
        parser.error(f"No experiment manifest at {args.results}. Run the experiment first or point --results to an existing protocol folder.")
    result,seed_latent,mean_latent,confusions=build_report(args.results)
    args.output.mkdir(parents=True,exist_ok=True)
    experiment.write_json(args.output/"objective_results.json",result)
    (args.output/"objective_results.md").write_text(render_markdown(result),encoding="utf-8")
    experiment.write_csv(args.output/"objective2_latent_by_seed.csv",seed_latent)
    experiment.write_csv(args.output/"objective2_latent_participant_means.csv",mean_latent)
    experiment.write_csv(args.output/"objective2_latent_summary.csv",result['objective2']['latent_across_participant'])
    experiment.write_csv(args.output/"objective3_confusion_matrices.csv",confusions)
    experiment.write_csv(args.output/"objective3_confusions_by_seed.csv",result['objective3']['confusions_by_seed'])
    print(f"Objective report saved to {args.output.resolve()}")
    for objective,spec in result["objectives"].items():
        print(f"{objective}: {spec['status']} ({spec['available_definitive_fits']}/{spec['required_final_fits']} definitive fits)")


if __name__ == "__main__":
    main()
