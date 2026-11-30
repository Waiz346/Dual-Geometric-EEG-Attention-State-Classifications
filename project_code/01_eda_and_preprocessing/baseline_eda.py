"""Reproduce Chapter 3 evidence; figures are saved locally, never inserted in Docs."""
import argparse
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import preprocessing_eda as eda
from eda_config import VERSION, CHANNEL_SOURCE, CHANNEL_NOTE
from signal_analysis import riemann_mean


def tangent_coordinates(covs, reference):
    eigenvalues, vectors = np.linalg.eigh(reference)
    inverse = (vectors * (1 / np.sqrt(eigenvalues))) @ vectors.T
    whitened = inverse @ covs @ inverse
    values, bases = np.linalg.eigh(whitened)
    if np.any(values <= 0):
        raise ValueError('Nonpositive covariance eigenvalue')
    logs = (bases * np.log(values)[..., None, :]) @ bases.swapaxes(-1, -2)
    row, col = np.triu_indices(reference.shape[0])
    return logs[:, row, col] * np.where(row == col, 1, np.sqrt(2))


def run(data_dir, output):
    out = Path(output); out.mkdir(parents=True, exist_ok=True)
    eda.TABLE_DIR = out
    files = eda.list_records(data_dir)
    example = next(p for p in files if eda._record_number(p) == 3)
    audit = eda.audit_dataset(data_dir, out / 'record_integrity.csv')
    if any(r['non_finite_selected_eeg'] for r in audit):
        raise ValueError('Nonfinite EEG detected; inspect inventory before continuing')
    eda.plot_record_integrity(audit, out / 'figure_3_5.png')
    eda.plot_source_spectrum_and_proposed_bands(example, output=out / 'figure_3_2.png')
    eda.plot_band_amplitude_by_protocol(example, out / 'figure_3_3.png')
    _, covariance = eda.plot_covariance_conditioning(data_dir=data_dir, output=out / 'figure_3_4.png')
    _, counts, count_rows = eda.plot_class_and_transition_counts(data_dir, out / 'figure_3_6.png')
    eeg = eda.load_record(example)
    filtered = eda.filter_record(eeg)
    segment = slice(60 * eda.FS, 75 * eda.FS)
    eda._save_csv([dict(channel=ch, raw_mean=float(eeg[segment, i].mean()),
        filtered_mean=float(filtered[segment, i].mean()), raw_std=float(eeg[segment, i].std()),
        filtered_std=float(filtered[segment, i].std())) for i, ch in enumerate(eda.CHANNEL_NAMES)], out / 'waveform_statistics.csv')
    bands = eda._band_filtered_records(eeg)
    trajectories = []
    for start in range(0, len(eeg)-eda.WINDOW+1, eda.STEP):
        centre = (start + eda.WINDOW/2)/eda.FS
        for band, signal in bands.items():
            trajectories.append(dict(record=3, centre_sec=centre, label=eda.protocol_label(centre),
                band=band, mean_logvariance=float(np.log10(signal[start:start+eda.WINDOW].var(axis=0)+1e-9).mean())))
    eda._save_csv(trajectories, out / 'band_trajectories.csv')
    # Rebuild to prevent stale descriptors from silently supplying evidence.
    covs, amps, labels, subjects, records, times = eda.extract_eda_descriptors(data_dir, out / 'descriptors.npz', rebuild=True)
    export_scaling(covs, amps, subjects, out)
    summary = dict(version=VERSION, channels=list(eda.CHANNELS), channel_names=list(eda.CHANNEL_NAMES),
        channel_source=CHANNEL_SOURCE, channel_note=CHANNEL_NOTE,
        records=len(audit), retained_records=sum(r['included_in_analysis'] for r in audit),
        class_counts=dict(zip(eda.CLASS_NAMES, counts.tolist())),
        transition_excluded=sum(r['transition_excluded'] for r in count_rows),
        covariance_nonpositive={stage: sum(r['minimum_eigenvalue'] <= 0 for r in covariance if r['stage'] == stage) for stage in sorted({r['stage'] for r in covariance})},
        covariance_sampling='At most 24 equally spaced candidate windows per record; transition exclusions then applied',
        covariance_audit_subjects=[1,2,3,4,5], scaling_fit_subjects=[1,2,3,4,5],
        scaling_scope='Pooled descriptive reference only; never used for classifier evaluation',
        filter='Baseline causal 0.5–50 Hz followed by four bands, no notch; zero state per record',
        scoring_scope='Pre-calibration descriptive windows, not classifier results',
        source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    (out / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    plt.close('all')
    print(json.dumps(summary, indent=2))


def export_scaling(covs, amps, subjects, out):
    """Regenerate scaling evidence from descriptors using the same fitted protocol."""
    train = np.ones(len(subjects), dtype=bool)
    spatial = []
    for band in range(covs.shape[1]):
        spatial.append(tangent_coordinates(covs[:, band], riemann_mean(covs[train, band])))
    branches = {'tangent': np.concatenate(spatial, axis=1), 'amplitude': amps.reshape(len(amps), -1)}
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    scaling_rows = []
    for j, (branch, raw) in enumerate(branches.items()):
        mean, std = raw[train].mean(axis=0), raw[train].std(axis=0)
        scaled = (raw-mean)/np.where(std > 1e-8, std, 1)
        scaled[:, std <= 1e-8] = 0
        for k, (stage, values) in enumerate((('raw', raw), ('scaled', scaled))):
            ax = axes[j, k]
            for participant in np.unique(subjects):
                mask, name = subjects == participant, f'Participant {int(participant)}'
                # Coordinate means retain feature identities rather than pooling unlike coordinates.
                ax.plot(values[mask].mean(axis=0), label=name)
            ax.set(title=f'{branch}: {stage}', xlabel='Feature coordinate', ylabel='Mean coordinate value'); ax.legend()
            for subject in np.unique(subjects):
                selected = values[subjects == subject]
                for coordinate in range(values.shape[1]):
                    scaling_rows.append(dict(subject=int(subject), branch=branch, stage=stage,
                        coordinate=coordinate, mean=float(selected[:, coordinate].mean()),
                        std=float(selected[:, coordinate].std()), windows=len(selected),
                        nearzero_reference_std=bool(std[coordinate] <= 1e-8)))
    fig.savefig(out / 'figure_3_7.png', dpi=220)
    eda._save_csv(scaling_rows, out / 'scaling_by_participant_coordinate.csv')
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', default='EEG Data')
    parser.add_argument('--output', default='eda_outputs/baseline')
    args = parser.parse_args()
    run(args.data_dir, args.output)

