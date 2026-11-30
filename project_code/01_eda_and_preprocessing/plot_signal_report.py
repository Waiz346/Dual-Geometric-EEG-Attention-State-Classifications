"""Plot report summaries from measured signal-analysis CSVs; no synthetic data."""
import csv
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path('eda_outputs/signal')
def read(name):
    with (ROOT / (name + '.csv')).open(newline='') as f:
        return list(csv.DictReader(f))

def main():
    counts, overlap = read('window_counts'), read('overlap')
    subjects = sorted({int(r['subject']) for r in counts})
    record_counts = {p: len({r['record'] for r in counts if r['policy'] == p and float(r['duration_sec']) > 0}) for p in ['primary_30min_minimum', 'include_short_records', 'common_duration']}
    policies = ['primary_30min_minimum', 'include_short_records', 'common_duration']
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    bottom = np.zeros(3)
    for state, color in zip(['focused', 'unfocused', 'drowsy'], ['#2f80c1', '#3d9b62', '#c94f5d']):
        y = [sum(int(r[state]) for r in counts if r['policy'] == p and r['step_sec'] == '2') for p in policies]
        axes[0].bar(np.arange(3), y, bottom=bottom, label=state, color=color)
        bottom += y
    labels = [f'{name}\n{record_counts[p]} records' for name,p in zip(['Primary','Include short','Common duration'], policies)]
    axes[0].set(xticks=np.arange(3), xticklabels=labels, ylabel='Pre-calibration retained windows', title=f'A. Duration policies, {len(subjects)} participants')
    axes[0].legend(fontsize=8)
    correlation = {}
    for step, marker in [(2, 'o'), (15, 's')]:
        vals = []
        for subject in subjects:
            rows = [r for r in overlap if r['filter'] == 'notch_broad' and int(r['subject']) == subject and int(r['step_sec']) == step]
            # Equal session weights after averaging band/channel/state correlations.
            session = [np.nanmean([float(r['lag1_logvariance']) for r in rows if r['record'] == record]) for record in sorted({r['record'] for r in rows})]
            vals.append(float(np.mean(session)))
        correlation[str(step)] = vals
        axes[1].plot(list(subjects), vals, marker=marker, label=f'{step} s step')
    axes[1].set(xticks=list(subjects), xlabel='Participant', ylabel='Mean lag-one log-variance correlation', title='B. Sampling dependence after 120 s', ylim=(-.05, 1.05))
    axes[1].legend(); fig.savefig(ROOT / 'figure_3_9.png', dpi=220); plt.close(fig)

    summaries = read('participant_calibration_summary')
    cal = read('calibration')
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3), constrained_layout=True)
    split = {}
    for subject in subjects:
        rows = sorted([r for r in summaries if int(r['subject']) == subject], key=lambda r: int(r['duration_sec']))
        duration = [int(r['duration_sec']) for r in rows]
        axes[0].plot(duration, [float(r['mean_dense_sparse_reference_distance']) for r in rows], 'o-', label=f'P{subject}')
        axes[1].plot(duration, [100*float(r['mean_dense_sparse_std_relative_l2']) for r in rows], 'o-')
        vals = []
        for dur in duration:
            rows2 = [r for r in cal if int(r['subject']) == subject and r['filter'] == 'notch_broad' and r['step_sec'] == '2' and int(r['duration_sec']) == dur]
            vals.append(float(np.mean([float(r['first_half_second_half_riemann_distance']) for r in rows2])))
        split[str(subject)] = vals
        axes[2].plot(duration, vals, 'o-')
    for ax in axes:
        ax.set(xlabel='Calibration duration (s)', xticks=[60, 120, 180]); ax.grid(alpha=.2)
    axes[0].set(title='A. Dense versus sparse reference', ylabel='Mean Riemannian distance'); axes[0].legend()
    axes[1].set(title='B. Standard-deviation sensitivity', ylabel='Mean relative L2 difference (%)')
    axes[2].set(title='C. Within-baseline reference drift', ylabel='Mean split-half Riemannian distance')
    fig.savefig(ROOT / 'figure_3_10.png', dpi=220); plt.close(fig)
    spectra = read('spectra')
    key = lambda r: (r['record'], r['channel'])
    broad = {key(r): float(r['line_psd']) for r in spectra if r['filter'] == 'broad'}
    attenuation = [10*np.log10(float(r['line_psd'])/broad[key(r)]) for r in spectra if r['filter'] == 'notch_broad']
    summary = dict(correlation=correlation, split_half_distances=split,
        median_notch_minus_broad_db=float(np.median(attenuation)),
        raw_positive_line_prominence=sum(float(r['local_line_prominence_db']) > 0 for r in spectra if r['filter'] == 'raw'),
        raw_session_channel_pairs=sum(r['filter'] == 'raw' for r in spectra),
        calibration_nearzero_coordinates=sum(int(r['nearzero_coordinates']) for r in cal),
        subjects=subjects, record_counts=record_counts,
        scope=f'{record_counts["include_short_records"]} post-habituation records from {len(subjects)} participants, including short record 28; primary counts exclude 28',
        weighting='Equal sessions within each participant; four bands; overlap additionally averages channel/state correlations',
        limitations='Descriptive only; no significance tests, independence claim or classifier performance inference')
    (ROOT / 'report_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=ROOT)
    ROOT = parser.parse_args().input
    main()
