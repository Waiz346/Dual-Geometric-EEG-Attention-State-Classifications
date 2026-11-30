"""Prepare or regenerate corrected Chapter 3 descriptive evidence. Never trains a classifier."""
from __future__ import annotations
import argparse
import ast
import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from eda_config import CHANNELS, CHANNEL_NAMES, CHANNEL_SOURCE, CHANNEL_NOTE, VERSION

ROOT = Path(__file__).resolve().parent
SOURCES = ['eda_pipeline.py', 'eda_config.py', 'preprocessing_eda.py',
           'baseline_eda.py', 'signal_analysis.py', 'plot_signal_report.py']
FIGURES = {
    2: ('baseline/figure_3_2.png', '3.4.1', 'Record 3, 60–75 s: ED_P7 waveform and seven-field mean Blackman spectra; baseline without notch. Storage labels do not identify scalp anatomy.'),
    3: ('baseline/figure_3_3.png', '3.4.2', 'Record 3 band log-variance trajectories and protocol-centre labels; baseline without notch. Shaded intervals are excluded protocol transitions.'),
    4: ('baseline/figure_3_4.png', '3.4.3', 'Sampled identical-window covariance comparison across five participants: source SCM, ML SCM, OAS and OAS plus loading; baseline without notch.'),
    5: ('baseline/figure_3_5.png', '3.4.4', 'All 34 recordings: durations, participant identity, declared exclusions and robust sample-jump flags using the corrected seven storage fields. Flags do not automatically remove data.'),
    6: ('baseline/figure_3_6.png', '3.4.5', 'Primary-inventory pre-calibration class counts and transition exclusions. Overlapping windows are not independent participants.'),
    7: ('baseline/figure_3_7.png', '3.4.6', 'Participant coordinate means before and after pooled descriptive scaling; no-notch baseline. Pooled references are never used by classifier validation.'),
    8: ('signal/spectrum_record_3.png', '3.5.1', 'Record 3 whole-session Welch spectra: raw, broad-band and 50 Hz notch plus broad-band. PSDs are averaged across the seven corrected fields before conversion to dB.'),
    9: ('signal/figure_3_9.png', '3.5.2', 'Duration-policy class counts and participant-level lag-one log-variance dependence. Correlations use notch-plus-broad filtering and post-120 s windows; average within sessions before equal-session participant averaging.'),
    10: ('signal/figure_3_10.png', '3.5.3', 'Calibration duration and sampling sensitivity across all five participants; notch-plus-broad filtering, four-band equal-session summaries. Dense split halves overlap and are descriptive, not independent replications.'),
}


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def assert_experiment_alignment():
    """Read frozen declarations without importing or executing the experiment."""
    exp_path = ROOT / 'loso_training_pipeline.py' if (ROOT / 'loso_training_pipeline.py').exists() else ROOT.parent / '02_models_and_training/loso_training_pipeline.py'
    tree = ast.parse(exp_path.read_text(encoding='utf-8'))
    constants = {n.targets[0].id: ast.literal_eval(n.value) for n in tree.body
                 if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
                 and n.targets[0].id in ['CHANNELS', 'CHANNEL_NAMES', 'BANDS']}
    expected = {'CHANNELS': CHANNELS, 'CHANNEL_NAMES': CHANNEL_NAMES,
                'BANDS': {'Delta': (.5, 4.), 'Theta': (4., 8.), 'Alpha': (8., 13.), 'Beta': (13., 30.)}}
    if constants != expected:
        raise ValueError('Chapter 3 channel/band declarations differ from loso_training_pipeline.py')
    config = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Config')
    defaults = {n.target.id: ast.literal_eval(n.value) for n in config.body if isinstance(n, ast.AnnAssign)}
    required = dict(fs=128, window_sec=15., step_sec=2., calibration_sec=120., notch_hz=50., notch_q=30., duration_policy='minimum_30min')
    if any(defaults[k] != v for k, v in required.items()):
        raise ValueError('Experiment protocol changed; reconcile EDA before regenerating evidence')
    return required


def make_plan(data_dir, output):
    return dict(version=VERSION, action='Plan only; no analysis or training',
                data_dir=str(data_dir), output=str(output),
                python_indices=CHANNELS, matlab_columns=[c + 1 for c in CHANNELS],
                storage_labels=CHANNEL_NAMES, channel_source=CHANNEL_SOURCE, channel_note=CHANNEL_NOTE,
                experiment_settings=assert_experiment_alignment(),
                baseline='Figures 3.2–3.7: 23 primary sessions, all five participants, no notch, pre-calibration descriptive windows',
                signal='Figures 3.8–3.10: all 24 post-habituation sessions including short record 28; primary counts separately exclude short recordings',
                outputs=[f'figures/figure_3_{n}.png' for n in FIGURES],
                additional_outputs=['baseline/*.csv', 'signal/*.csv', 'chapter3_measurements.json', 'CHAPTER3_REPLACEMENT_GUIDE.md', 'manifest.json'],
                documents_modified=False, classifier_training=False)


def fresh_directory(path):
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise FileExistsError(f'Refusing to mix or overwrite existing evidence: {path}. Choose a new --output directory.')
    path.mkdir(parents=True, exist_ok=True)


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')


def read_csv(path):
    with Path(path).open(encoding='utf-8', newline='') as handle:
        return list(csv.DictReader(handle))


def run_stage(script, arguments, output):
    log = output / (Path(script).stem + '.log')
    print(f'Running {script}; log: {log}', flush=True)
    with log.open('w', encoding='utf-8') as stream:
        result = subprocess.run([sys.executable, str(ROOT / script), *map(str, arguments)],
                                cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        tail = '\n'.join(log.read_text(encoding='utf-8', errors='replace').splitlines()[-18:])
        raise RuntimeError(f'{script} failed ({result.returncode}); see {log}\n{tail}')


def collect_measurements(output):
    """Reconcile independent count exports before releasing a completed bundle."""
    baseline = json.loads((output / 'baseline/summary.json').read_text(encoding='utf-8'))
    signal = json.loads((output / 'signal/report_summary.json').read_text(encoding='utf-8'))
    window_rows = read_csv(output / 'signal/window_counts.csv')
    primary = [r for r in window_rows if r['policy'] == 'primary_30min_minimum' and r['step_sec'] == '2']
    totals = {name: sum(int(r[name.lower()]) for r in primary) for name in ['Focused', 'Unfocused', 'Drowsy']}
    if baseline['class_counts'] != totals:
        raise ValueError('Baseline and signal primary class counts disagree')
    if sum(int(r['transition_excluded']) for r in primary) != baseline['transition_excluded']:
        raise ValueError('Baseline and signal transition exclusions disagree')
    if baseline['retained_records'] != signal['record_counts']['primary_30min_minimum']:
        raise ValueError('Primary record inventories disagree')
    if baseline['channels'] != list(CHANNELS) or baseline['channel_names'] != list(CHANNEL_NAMES):
        raise ValueError('Baseline channel provenance mismatch')
    manifest = json.loads((output / 'signal/manifest.json').read_text(encoding='utf-8'))
    if manifest['channels'] != list(CHANNELS) or manifest['channel_names'] != list(CHANNEL_NAMES):
        raise ValueError('Signal channel provenance mismatch')
    return dict(scope='Descriptive EDA only; no classifier results', channel_note=CHANNEL_NOTE,
                baseline=baseline, waveform_statistics=read_csv(output / 'baseline/waveform_statistics.csv'),
                signal_summary=signal, participant_calibration=read_csv(output / 'signal/participant_calibration_summary.csv'),
                primary_post120_evaluable_windows=sum(int(r['post120_evaluable']) for r in primary),
                count_crosscheck='Primary pre-calibration class counts, transition exclusions and record counts agree across both exporters')


def write_replacement_guide(output, measured):
    rows = ['# Corrected Chapter 3 evidence replacement guide', '',
            'Generated from the completed corrected-channel EDA. No document was edited and no classifier was trained.', '',
            f'Storage fields: {", ".join(CHANNEL_NAMES)}. {CHANNEL_NOTE}', '',
            '| Figure | Section | Caption scope |', '|---|---|---|']
    rows += [f'| 3.{n} | {section} | {caption} |' for n, (_, section, caption) in FIGURES.items()]
    rows += ['', 'Figure 3.1 is the methodology diagram and is not regenerated.', '',
             '## Measured values to reconcile with the prose', '',
             f"Primary retained sessions: {measured['baseline']['retained_records']}; pre-calibration class counts: {measured['baseline']['class_counts']}.",
             f"Primary post-120-second eligible windows: {measured['primary_post120_evaluable_windows']}.",
             f"Nonpositive covariance eigenvalue counts: {measured['baseline']['covariance_nonpositive']}.",
             f"Median notch-minus-broad 49–51 Hz power change: {measured['signal_summary']['median_notch_minus_broad_db']:.4f} dB.", '',
             'See chapter3_measurements.json and the CSVs for all channel, participant and session values.', '',
             '## Required prose revisions', '',
             '- Sections 3.3 and 3.4.1: use the corrected storage fields. Figure 3.2 now illustrates ED_P7, not an identified Fz electrode. Replace all old offset/std values using waveform_statistics.csv.',
             '- Sections 3.4.2–3.4.6: replace covariance, jump-flag, band-trajectory and scaling statements with the new CSV-backed values. Counts are pre-calibration; pooled scaling is descriptive only.',
             '- Sections 3.5.1–3.5.3: replace line attenuation/prominence, lag-one correlation ranges and calibration-distance/std-change values from the corrected exports. Signal sensitivities include the short recording; primary counts exclude it.',
             '- Section 3.6: revisit every numerical justification and any claim that filtering, OAS, scaling or calibration improved behaviour. A corrected result may weaken the previous rationale; do not force the old conclusion.',
             '- Sections 3.7.2, 3.8.1 and 3.8.2: update statements referring back to completed filter, covariance and calibration evidence.',
             '- After replacing all affected figures and prose in Project 2, revise its historical-EDA warnings in Chapters 3–6. Do not remove warnings while old figures or numbers remain.',
             '- Keep classifier result placeholders pending. EDA does not answer the performance objectives, establish an optimal setting, prove physiological causation or create an untouched external test set.', '',
             'All prior participant exposure remains disclosed. Do not copy EDA descriptors, tangent references or scalers into the classifier pipeline.']
    (output / 'CHAPTER3_REPLACEMENT_GUIDE.md').write_text('\n'.join(rows) + '\n', encoding='utf-8')


def regenerate(data_dir, output):
    plan = make_plan(data_dir, output)
    import preprocessing_eda as eda
    files = eda.list_records(data_dir)
    inputs = {p.name: file_hash(p) for p in files}
    fresh_directory(output)
    manifest = dict(plan, action='Full descriptive EDA regeneration', status='running',
                    started_utc=datetime.now(timezone.utc).isoformat(),
                    input_sha256=inputs, source_sha256={s: file_hash(ROOT / s) for s in SOURCES},
                    runtime=dict(python=platform.python_version(), executable=sys.executable,
                                 libraries={n: importlib.metadata.version(n) for n in ['numpy', 'scipy', 'scikit-learn', 'matplotlib']}),
                    prior_exposure='All five participants previously inspected; no classifier tuning or evaluation here')
    write_json(output / 'manifest.json', manifest)
    try:
        run_stage('baseline_eda.py', ['--data-dir', data_dir, '--output', output / 'baseline'], output)
        run_stage('signal_analysis.py', ['--data-dir', data_dir, '--output', output / 'signal'], output)
        run_stage('plot_signal_report.py', ['--input', output / 'signal'], output)
        measured = collect_measurements(output)
        figures = output / 'figures'; figures.mkdir()
        for n, (source, _, _) in FIGURES.items():
            shutil.copy2(output / source, figures / f'figure_3_{n}.png')
        write_json(output / 'chapter3_measurements.json', measured)
        write_replacement_guide(output, measured)
        if inputs != {p.name: file_hash(p) for p in files}:
            raise ValueError('Raw data changed during the run')
        if manifest['source_sha256'] != {s: file_hash(ROOT / s) for s in SOURCES}:
            raise ValueError('Source code changed during the run')
        manifest.update(status='complete', completed_utc=datetime.now(timezone.utc).isoformat(),
                        output_sha256={str(p.relative_to(output)): file_hash(p) for p in sorted(output.rglob('*')) if p.is_file() and p != output / 'manifest.json'})
    except Exception as exc:
        manifest.update(status='failed', error=str(exc))
        write_json(output / 'manifest.json', manifest)
        raise
    write_json(output / 'manifest.json', manifest)
    print(f'Completed corrected EDA: {output}', flush=True)


def check(data_dir, output):
    """Bounded real-record check. No full descriptors, pooled fit, or training."""
    assert_experiment_alignment()
    fresh_directory(output)
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import preprocessing_eda as eda
    from signal_analysis import descriptors, riemann_mean
    files = eda.list_records(data_dir)
    path = next(p for p in files if eda._record_number(p) == 3)
    raw = eda.load_raw_matrix(path); eeg = eda.load_record(path)
    np.testing.assert_array_equal(eeg, raw[:, CHANNELS])
    fig = eda.plot_source_spectrum_and_proposed_bands(path, output=output / 'CHECK_ONLY_waveform.png')
    plt.close(fig)
    # A short prefix and three real windows exercise filtering, OAS and the mean.
    band = eda._band_filtered_records(eeg[:90 * eda.FS])['Alpha']
    amps, covs = descriptors(band, np.array([60, 62, 64]) * eda.FS)
    ref = riemann_mean(covs)
    assert np.isfinite(amps).all() and np.linalg.eigvalsh(ref).min() > 0
    write_json(output / 'CHECK_ONLY.json', dict(status='bounded check passed; not regenerated Chapter 3 evidence',
               record=3, channels=CHANNELS, channel_names=CHANNEL_NAMES, samples=len(eeg),
               covariance_windows=3, full_eda_run=False, classifier_training=False,
               raw_sha256=file_hash(path), source_sha256={s: file_hash(ROOT / s) for s in SOURCES}))
    print(f'Bounded real-record check passed: {output}', flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--plan', action='store_true', help='Default: print the plan without importing analysis libraries')
    group.add_argument('--run', action='store_true', help='Regenerate all nine descriptive figures and measured tables; no classifier')
    group.add_argument('--check', action='store_true', help='Bounded real-record load, waveform and three-window numerical check')
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'EEG Data')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    output = (args.output or ROOT / ('eda_outputs_check' if args.check else 'eda_outputs')).resolve()
    data_dir = args.data_dir.resolve()
    for key in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']:
        os.environ[key] = '1'
    os.environ['PYTHONIOENCODING'] = 'utf-8'
    os.environ['MPLBACKEND'] = 'Agg'
    if args.run: regenerate(data_dir, output)
    elif args.check: check(data_dir, output)
    else: print(json.dumps(make_plan(data_dir, output), indent=2))


if __name__ == '__main__':
    main()
