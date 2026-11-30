"""Descriptive signal evidence for supervisor comments 54, 57, 72, 74 and 79.

No classifier is trained and no duration/filter choice is selected automatically.
Run from the repository root; see SIGNAL_ANALYSIS.md for interpretation limits.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import importlib.metadata
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import iirnotch, sosfilt, tf2sos, welch
from scipy.linalg import eigh
from sklearn.covariance import oas
from eda_config import VERSION, CHANNELS, CHANNEL_SOURCE, CHANNEL_NOTE

from preprocessing_eda import (
    FS, WINDOW, BANDS, CHANNEL_NAMES, _record_number, _save_csv,
    list_records, load_record, record_subject_trial, design_band, protocol_label,
)


def starts_for(length, step_sec, begin_sec=0, end_sec=None):
    """Only wholly contained windows; right boundary is exclusive."""
    end = length if end_sec is None else min(length, round(end_sec * FS))
    return np.arange(round(begin_sec * FS), max(round(begin_sec * FS), end - WINDOW + 1),
                     round(step_sec * FS), dtype=int)


def safe_standardize(values, mean, std, epsilon=1e-8):
    if not all(np.isfinite(x).all() for x in (values, mean, std)):
        raise ValueError("Nonfinite calibration input")
    valid = std > epsilon
    result = np.zeros_like(values, dtype=float)
    np.divide(values - mean, std, out=result, where=valid)
    return result, ~valid


def spd_distance(a, b):
    """Affine-invariant distance; a and b must be strictly positive definite."""
    eigenvalues = eigh(a, b, eigvals_only=True)
    if np.any(eigenvalues <= 0):
        raise ValueError("Covariance is not positive definite")
    return float(np.linalg.norm(np.log(eigenvalues)))


def riemann_mean(covs, tolerance=1e-7, max_iterations=300):
    """Karcher mean using damped affine-invariant log/exp updates."""
    reference = np.mean(covs, axis=0)
    step, previous = 0.5, np.inf
    for _ in range(max_iterations):
        d, v = np.linalg.eigh(reference)
        root = (v * np.sqrt(d)) @ v.T
        invroot = (v * (1 / np.sqrt(d))) @ v.T
        whitened = invroot @ covs @ invroot
        e, u = np.linalg.eigh(whitened)
        tangent = np.mean((u * np.log(e)[..., None, :]) @ u.swapaxes(-1, -2), axis=0)
        norm = np.linalg.norm(tangent)
        if norm < tolerance:
            return reference
        if norm > previous:
            step *= 0.5
        previous = norm
        e, u = np.linalg.eigh(tangent)
        reference = root @ ((u * np.exp(step * e)) @ u.T) @ root
        reference = (reference + reference.T) / 2
    raise RuntimeError(f"Riemannian mean did not converge: residual={norm:.3g}, step={step:.3g}")


def descriptors(signal, starts):
    amplitudes, covs = [], []
    for start in starts:
        epoch = signal[start:start + WINDOW]
        epoch = epoch - epoch.mean(axis=0)
        amplitudes.append(np.log10(epoch.var(axis=0) + 1e-9))
        covs.append(oas(epoch, assume_centered=True)[0] + 1e-6 * np.eye(epoch.shape[1]))
    return np.asarray(amplitudes), np.asarray(covs)


def lag_one(values):
    if len(values) < 3 or np.std(values[:-1]) == 0 or np.std(values[1:]) == 0:
        return float("nan")
    return float(np.corrcoef(values[:-1], values[1:])[0, 1])


def spectral_rows(signals, metadata):
    rows, spectra = [], {}
    for name, signal in signals.items():
        f, p = welch(signal, fs=FS, nperseg=4 * FS, noverlap=2 * FS, axis=0)
        spectra[name] = (f, p)
        # Equal-width sidebands; this is a descriptive local prominence ratio.
        line = (f >= 49) & (f <= 51)
        side = ((f >= 46) & (f <= 48)) | ((f >= 52) & (f <= 54))
        for ch, channel in enumerate(CHANNEL_NAMES):
            rows.append(dict(metadata, filter=name, channel=channel,
                             line_psd=float(p[line, ch].mean()),
                             local_line_prominence_db=float(10 * np.log10(
                                 max(p[line, ch].mean(), 1e-30) / max(p[side, ch].mean(), 1e-30)))))
    return rows, spectra


def run(args):
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    files = list_records(args.data_dir)
    inventory, selected = [], []
    for path in files:
        rid = _record_number(path)
        subject, trial = record_subject_trial(rid)
        if subject not in args.subjects or (args.records and rid not in args.records):
            continue
        eeg = load_record(path)
        inventory.append(dict(record=rid, subject=subject, trial=trial, samples=len(eeg),
                              duration_sec=len(eeg)/FS, nonfinite=int((~np.isfinite(eeg)).sum()),
                              habituation=trial <= 2, duration_excluded=len(eeg) < 30*60*FS))
        if trial > 2:
            selected.append((path, len(eeg)))
    if not selected:
        raise ValueError("No post-habituation records selected")
    # Common duration derives from all selected post-habituation records, including 28.
    common_length = min(length for _, length in selected)
    _save_csv(inventory, out / "record_inventory.csv")
    spectra_rows, calibration, overlap, counts, drift, duration_comparison = [], [], [], [], [], []
    notch = tf2sos(*iirnotch(50, 30, fs=FS))
    broad_sos = design_band(0.5, 50)
    for path, length in selected:
        rid = _record_number(path)
        subject, trial = record_subject_trial(rid)
        metadata = dict(record=rid, subject=subject)
        eeg = load_record(path)
        if not np.isfinite(eeg).all():
            raise ValueError(f"Record {rid}: nonfinite EEG; no silent imputation")
        print(f"Analysing record {rid}, participant {subject}", flush=True)
        broad = sosfilt(broad_sos, eeg, axis=0)
        notched = sosfilt(broad_sos, sosfilt(notch, eeg, axis=0), axis=0)
        rows, spectra = spectral_rows(dict(raw=eeg, broad=broad, notch_broad=notched), metadata)
        spectra_rows.extend(rows)
        fig, ax = plt.subplots(figsize=(8, 4))
        for name, (f, p) in spectra.items():
            ax.plot(f, 10*np.log10(np.maximum(p.mean(axis=1), 1e-30)), label=name)
        ax.set(xlabel="Frequency (Hz)", ylabel="Mean channel PSD (dB, input units²/Hz)",
               title=f"Record {rid}: whole-session Welch spectra", xlim=(0, 60))
        ax.legend(); fig.tight_layout(); fig.savefig(out / f"spectrum_record_{rid}.png", dpi=130); plt.close(fig)
        for policy, n in (("primary_30min_minimum", length if length >= 30*60*FS else 0),
                          ("include_short_records", length), ("common_duration", common_length)):
            for step in (2, 15):
                starts = starts_for(n, step)
                labels = [protocol_label((s + WINDOW/2)/FS) for s in starts]
                counts.append(dict(metadata, policy=policy, step_sec=step, duration_sec=n/FS,
                                   focused=labels.count(0), unfocused=labels.count(1), drowsy=labels.count(2),
                                   transition_excluded=labels.count(None),
                                   post120_evaluable=sum(s >= 120*FS and y is not None for s, y in zip(starts, labels))))
        for filter_name, source in (("broad", broad), ("notch_broad", notched)):
            for band, limits in BANDS.items():
                signal = sosfilt(design_band(*limits), source, axis=0)
                baselines = {}
                for duration in (60, 120, 180):
                    for step in (2, 15):
                        starts = starts_for(length, step, end_sec=duration)
                        amps, covs = descriptors(signal, starts)
                        if len(amps) < 2:
                            raise ValueError(f"Insufficient calibration windows: record {rid}")
                        std = amps.std(axis=0)
                        reference = riemann_mean(covs)
                        baselines[duration, step] = (amps.mean(axis=0), std, reference)
                        half = len(covs)//2
                        stability = spd_distance(riemann_mean(covs[:half]), riemann_mean(covs[half:]))
                        calibration.append(dict(metadata, filter=filter_name, band=band,
                            duration_sec=duration, step_sec=step, windows=len(starts),
                            nearzero_coordinates=int((std <= 1e-8).sum()), std_min=float(std.min()),
                            std_median=float(np.median(std)), covariance_condition=float(np.linalg.cond(reference)),
                            first_half_second_half_riemann_distance=stability))
                    dense, sparse = baselines[duration, 2], baselines[duration, 15]
                    drift.append(dict(metadata, filter=filter_name, band=band, duration_sec=duration,
                        dense_sparse_reference_distance=spd_distance(dense[2], sparse[2]),
                        dense_sparse_std_relative_l2=float(np.linalg.norm(dense[1]-sparse[1]) / max(np.linalg.norm(sparse[1]), 1e-8)),
                        dense_sparse_mean_l2=float(np.linalg.norm(dense[0]-sparse[0]))))
                for duration in (60, 180):
                    for step in (2, 15):
                        candidate, primary = baselines[duration, step], baselines[120, step]
                        duration_comparison.append(dict(metadata, filter=filter_name, band=band,
                            duration_sec=duration, reference_duration_sec=120, step_sec=step,
                            reference_distance=spd_distance(candidate[2], primary[2]),
                            std_relative_l2=float(np.linalg.norm(candidate[1]-primary[1]) /
                                                  max(np.linalg.norm(primary[1]), 1e-8))))
                for step in (2, 15):
                    starts = starts_for(length, step, begin_sec=120)
                    # Signal dependence needs amplitude only; avoid unnecessary OAS fits.
                    amp = np.asarray([np.log10(signal[s:s+WINDOW].var(axis=0)+1e-9) for s in starts])
                    labels = np.asarray([protocol_label((s+WINDOW/2)/FS) for s in starts], dtype=object)
                    for state in (0, 1, 2):
                        values = amp[labels == state]
                        for ch, channel in enumerate(CHANNEL_NAMES):
                            overlap.append(dict(metadata, filter=filter_name, band=band, channel=channel,
                                state=state, step_sec=step, windows=len(values),
                                lag1_logvariance=lag_one(values[:, ch]) if len(values) else float("nan")))
    for name, rows in (("spectra", spectra_rows), ("calibration", calibration),
                       ("calibration_dense_sparse", drift), ("calibration_duration_comparison", duration_comparison),
                       ("overlap", overlap), ("window_counts", counts)):
        _save_csv(rows, out / f"{name}.csv")
    # Each session contributes equally, then each participant is retained separately.
    summaries = []
    for subject in args.subjects:
        for duration in (60, 120, 180):
            rows = [r for r in drift if r["subject"] == subject and r["duration_sec"] == duration
                    and r["filter"] == "notch_broad"]
            if rows:
                summaries.append(dict(subject=subject, duration_sec=duration,
                    sessions=len({r["record"] for r in rows}),
                    mean_dense_sparse_reference_distance=float(np.mean([r["dense_sparse_reference_distance"] for r in rows])),
                    mean_dense_sparse_std_relative_l2=float(np.mean([r["dense_sparse_std_relative_l2"] for r in rows]))))
    _save_csv(summaries, out / "participant_calibration_summary.csv")
    manifest = dict(version=VERSION, channels=CHANNELS, channel_names=CHANNEL_NAMES,
        channel_source=CHANNEL_SOURCE, channel_note=CHANNEL_NOTE,
        subjects=args.subjects, records=[_record_number(p) for p, _ in selected],
        common_duration_sec=common_length/FS, fs=FS, window_sec=15, steps_sec=[2,15],
        calibration_durations_sec=[60,120,180], filter="causal SOS, zero initial state, reset per record, no padding",
        notch_hz=50, notch_q=30, analysis="descriptive; no selection or classifier evaluation",
        prior_eda_exposure="All five participants were previously inspected; this run does not undo that exposure.",
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        package_versions={name: importlib.metadata.version(name) for name in
                          ("numpy", "scipy", "scikit-learn", "matplotlib")},
        input_files=[dict(path=str(p.resolve()), size=p.stat().st_size,
                          sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p, _ in selected])
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    report = ["# Descriptive signal analysis", "",
              f"Participants: {args.subjects}; post-habituation sessions: {len(selected)}.",
              f"Common duration: {common_length/FS:.3f} seconds.", "",
              "## Session counts and duration policies", "",
              "| Policy | Step (s) | Focused | Unfocused | Drowsy |",
              "|---|---:|---:|---:|---:|"]
    for policy in ("primary_30min_minimum", "include_short_records", "common_duration"):
        for step in (2, 15):
            group = [r for r in counts if r["policy"] == policy and r["step_sec"] == step]
            totals = [sum(r[state] for r in group) for state in ("focused", "unfocused", "drowsy")]
            report.append(f"| {policy} | {step} | {totals[0]} | {totals[1]} | {totals[2]} |")
    report += ["", "## Line power change", "",
               "Median across session-channel pairs of notch+broad minus broad power at 49–51 Hz:"]
    lookup = {(r["record"], r["channel"], r["filter"]): r["line_psd"] for r in spectra_rows}
    changes = [10*np.log10(max(r["line_psd"], 1e-30) /
                          max(lookup[r["record"], r["channel"], "broad"], 1e-30))
               for r in spectra_rows if r["filter"] == "notch_broad"]
    report += [f"**{np.median(changes):.2f} dB** (descriptive attenuation, not an accuracy improvement).", "",
               "Inspect raw spectra and per-session CSVs before interpreting contamination or stability.",
               "No inferential tests or classifier runs were performed. Previously inspected participants",
               "are not untouched test data. Window counts are not independent sample counts."]
    (out / "SUMMARY.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"Finished: {out.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="EEG Data")
    parser.add_argument("--output", default="eda_outputs/signal")
    parser.add_argument("--subjects", nargs="+", type=int, choices=range(1,6), default=[1,2,3,4,5])
    parser.add_argument("--records", nargs="+", type=int, help="Optional smoke-test subset; not a full evidence run")
    run(parser.parse_args())
