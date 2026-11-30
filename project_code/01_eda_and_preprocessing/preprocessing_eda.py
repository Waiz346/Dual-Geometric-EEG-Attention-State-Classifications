"""Descriptive Chapter 3 EDA; pooled references never enter classifier validation."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.io as sio
from scipy.signal import butter, sosfilt
from sklearn.covariance import oas
from sklearn.preprocessing import StandardScaler
from eda_config import CHANNELS, CHANNEL_NAMES, CHANNEL_SOURCE, CHANNEL_NOTE

FS = 128
EXCLUDED_RECORD_IDS = {28}
EXPECTED_ANALYSIS_RECORD_IDS = {
    3, 4, 5, 6, 7,
    10, 11, 12, 13, 14,
    17, 18, 19, 20, 21,
    24, 25, 26, 27,
    31, 32, 33, 34,
}
WINDOW_SEC, STEP_SEC = 15, 2
WINDOW, STEP = FS * WINDOW_SEC, FS * STEP_SEC
BANDS = {"Delta": (0.5, 4.0), "Theta": (4.0, 8.0), "Alpha": (8.0, 13.0), "Beta": (13.0, 30.0)}
CLASS_NAMES = ["Focused", "Unfocused", "Drowsy"]
TRANSITIONS_MIN = ((9.0, 11.0), (19.0, 21.0))
FIGURE_DIR, TABLE_DIR = Path("figures"), Path("eda_tables")


def _record_number(path: Path) -> int:
    match = re.search(r"\d+", path.stem)
    if match is None:
        raise ValueError(f"Record name contains no numeric identifier: {path.name}")
    return int(match.group())


def record_subject_trial(record_id: int) -> tuple[int, int]:
    """Map records 1-34 to the five participants and within-participant trials."""
    if not 1 <= record_id <= 34:
        raise ValueError(f"Record {record_id} falls outside the documented 1-34 range")
    for upper, subject, offset in ((7, 1, 0), (14, 2, 7), (21, 3, 14), (28, 4, 21), (34, 5, 28)):
        if record_id <= upper:
            return subject, record_id - offset
    raise AssertionError("Unreachable record mapping state")


def list_records(data_dir: str | Path = "EEG Data") -> list[Path]:
    records = sorted(Path(data_dir).glob("*.mat"), key=_record_number)
    record_ids = [_record_number(path) for path in records]
    expected_ids = list(range(1, 35))
    if record_ids != expected_ids:
        missing = sorted(set(expected_ids) - set(record_ids))
        duplicates = sorted({record_id for record_id in record_ids if record_ids.count(record_id) > 1})
        unexpected = sorted(set(record_ids) - set(expected_ids))
        raise ValueError(
            "Expected one MATLAB record for every identifier from 1 to 34; "
            f"found {len(records)} files in {data_dir}. "
            f"Missing={missing}, duplicates={duplicates}, unexpected={unexpected}"
        )
    return records


def load_raw_matrix(path: str | Path) -> np.ndarray:
    """Load the public MATLAB o.data matrix as samples by columns."""
    path = Path(path)
    mat = sio.loadmat(path)
    if "o" not in mat:
        raise KeyError(f"{path.name} does not contain the expected 'o' object")
    obj = mat["o"]
    try:
        raw = obj[0, 0]["data"]
    except (IndexError, TypeError, ValueError):
        raw = obj.data
    raw = np.asarray(raw, dtype=np.float64)
    if raw.ndim == 2 and raw.shape[0] == 25 and raw.shape[1] != 25:
        raw = raw.T
    if raw.ndim != 2 or raw.shape[1] != 25:
        raise ValueError(f"Unexpected o.data shape in {path.name}: {raw.shape}")
    return raw


def load_record(path: str | Path) -> np.ndarray:
    eeg = load_raw_matrix(path)[:, CHANNELS]
    if not np.isfinite(eeg).all():
        raise ValueError(f'{path}: nonfinite selected EEG; no silent imputation')
    return eeg


def included_primary(record_id, samples):
    return record_subject_trial(record_id)[1] > 2 and samples >= 30 * 60 * FS


def descriptor_signature(data_dir):
    """Reject legacy caches and changes to raw data, channel identity or code."""
    inputs = {}
    for path in list_records(data_dir):
        h = hashlib.sha256()
        with path.open('rb') as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b''):
                h.update(block)
        inputs[path.name] = h.hexdigest()
    spec = dict(channels=CHANNELS, names=CHANNEL_NAMES, fs=FS, window=WINDOW,
                step=STEP, bands=BANDS, filter='causal broad and bands; no notch',
                code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), inputs=inputs)
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()


def design_band(low: float, high: float) -> np.ndarray:
    return butter(4, (low, high), btype="bandpass", fs=FS, output="sos")


def filter_record(eeg: np.ndarray, low: float = 0.5, high: float = 50.0) -> np.ndarray:
    """Apply the causal fourth-order Butterworth filter used by the pipeline."""
    return sosfilt(design_band(low, high), eeg, axis=0)


def protocol_label(centre_sec: float) -> int | None:
    """Assign a protocol label, excluding windows centred in transition intervals."""
    minute = centre_sec / 60.0
    if 9.0 < minute < 11.0 or 19.0 < minute < 21.0:
        return None
    if minute <= 9.0:
        return 0
    if minute <= 19.0:
        return 1
    return 2


def _save_csv(rows: list[dict], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"No rows available for {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def audit_dataset(data_dir="EEG Data", output_csv=TABLE_DIR / "record_integrity.csv") -> list[dict]:
    """Audit duration, matrix shape, finite values, channel mapping, and abrupt jumps."""
    rows = []
    for path in list_records(data_dir):
        record_id = _record_number(path)
        subject, trial = record_subject_trial(record_id)
        raw = load_raw_matrix(path)
        eeg = raw[:, CHANNELS]
        differences = np.diff(eeg, axis=0)
        centre = np.nanmedian(differences, axis=0)
        mad = np.nanmedian(np.abs(differences - centre), axis=0)
        threshold = np.maximum(20.0 * 1.4826 * mad, np.finfo(float).eps)
        robust_jumps = np.abs(differences - centre) > threshold
        rows.append({
            "record_id": record_id,
            "file": path.name,
            "subject": subject,
            "trial": trial,
            "familiarisation_excluded": trial <= 2,
            "incomplete_record_excluded": len(raw) < 30 * 60 * FS,
            "included_in_analysis": included_primary(record_id, len(raw)),
            "samples": raw.shape[0],
            "columns": raw.shape[1],
            "duration_min": round(raw.shape[0] / FS / 60.0, 3),
            "non_finite_selected_eeg": int((~np.isfinite(eeg)).sum()),
            "constant_selected_channels": int(np.sum(np.nanstd(eeg, axis=0) == 0)),
            "robust_jump_samples": int(np.any(robust_jumps, axis=1).sum()),
            "selected_indices_zero_based": ",".join(map(str, CHANNELS)),
            "storage_channel_labels": ",".join(CHANNEL_NAMES),
            "channel_interpretation": CHANNEL_NOTE,
        })
    _save_csv(rows, output_csv)
    return rows


def plot_record_integrity(audit_rows, output=FIGURE_DIR / "eda_record_integrity.png"):
    """Summarise all record durations and integrity flags."""
    record_ids = np.asarray([row["record_id"] for row in audit_rows])
    durations = np.asarray([row["duration_min"] for row in audit_rows])
    subjects = np.asarray([row["subject"] for row in audit_rows])
    excluded = np.asarray([not row["included_in_analysis"] for row in audit_rows])
    jumps = np.asarray([row["robust_jump_samples"] for row in audit_rows])
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), constrained_layout=True)
    colours = plt.cm.tab10((subjects - 1) % 10)
    # Matplotlib accepts only one scalar ``alpha`` for a BarContainer. Encode
    # the per-record opacity in each RGBA face colour instead.
    colours[:, 3] = np.where(excluded, 0.35, 0.9)
    axes[0].bar(record_ids, durations, color=colours)
    axes[0].set(xlabel="Record identifier", ylabel="Duration (min)", title="Duration, participant mapping, and declared record exclusions")
    axes[0].legend(handles=[plt.Line2D([], [], marker="s", linestyle="", color=plt.cm.tab10(i), label=f"Participant {i + 1}") for i in range(5)], ncol=5, fontsize=8)
    axes[1].bar(record_ids, jumps, color="#9b59b6")
    axes[1].set(xlabel="Record identifier", ylabel="Robust jump flags", title="Abrupt sample changes requiring visual inspection")
    output = Path(output); output.parent.mkdir(parents=True, exist_ok=True); fig.savefig(output, dpi=220)
    return fig


def blackman_spectrum(segment: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute the source-style Blackman-windowed one-sided power spectrum."""
    segment = np.asarray(segment, dtype=float)
    segment = segment - segment.mean(axis=0, keepdims=True)
    taper = np.blackman(segment.shape[0])[:, None]
    spectrum = np.fft.rfft(segment * taper, axis=0)
    power = np.abs(spectrum) ** 2 / (FS * np.sum(taper[:, 0] ** 2))
    power[1:-1] *= 2.0
    return np.fft.rfftfreq(segment.shape[0], d=1.0 / FS), power


def plot_source_spectrum_and_proposed_bands(record_path, start_sec=60.0, output=FIGURE_DIR / "eda_blackman_band_comparison.png"):
    """Compare Acı-style spectra with the implemented broad and narrow bands."""
    eeg = load_record(record_path)
    filtered = filter_record(eeg)
    start, stop = int(start_sec * FS), int(start_sec * FS) + WINDOW
    if stop > len(eeg):
        raise ValueError("Requested 15 s segment extends beyond the record")
    raw_segment, filtered_segment = eeg[start:stop], filtered[start:stop]
    frequency, raw_power = blackman_spectrum(raw_segment)
    _, filtered_power = blackman_spectrum(filtered_segment)
    time = np.arange(WINDOW) / FS
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), constrained_layout=True)
    axes[0].plot(time, raw_segment[:, 2], alpha=0.55, label=f"Unfiltered {CHANNEL_NAMES[2]}")
    axes[0].plot(time, filtered_segment[:, 2], linewidth=1.1, label=f"0.5-50 Hz {CHANNEL_NAMES[2]}")
    axes[0].set(xlabel="Time within window (s)", ylabel="Amplitude (input units)", title="Representative 15 s waveform; storage label, not scalp location")
    axes[0].legend()
    axes[1].semilogy(frequency, raw_power.mean(axis=1), alpha=0.55, label="Unfiltered")
    axes[1].semilogy(frequency, filtered_power.mean(axis=1), linewidth=1.3, label="0.5-50 Hz filtered")
    axes[1].axvspan(1, 5, color="#f4a261", alpha=0.18, label="Acı et al.: 1-5 Hz")
    axes[1].axvspan(10, 15, color="#e76f51", alpha=0.15, label="Acı et al.: 10-15 Hz")
    for name, (low, high) in BANDS.items():
        axes[1].axvline(low, color="grey", alpha=0.3, linewidth=0.8)
        axes[1].text((low + high) / 2, 0.94, name, transform=axes[1].get_xaxis_transform(), ha="center", fontsize=8)
    axes[1].set(xlim=(0, 50), xlabel="Frequency (Hz)", ylabel="Blackman power spectrum", title="Source-reported regions and proposed bands")
    axes[1].legend(ncol=2, fontsize=8)
    output = Path(output); output.parent.mkdir(parents=True, exist_ok=True); fig.savefig(output, dpi=220)
    return fig


def plot_waveform_and_psd(record_path, output=FIGURE_DIR / "eda_blackman_band_comparison.png", channel=None):
    """Compatibility alias for the revised Blackman-spectrum analysis."""
    del channel
    return plot_source_spectrum_and_proposed_bands(record_path, output=output)


def _band_filtered_records(eeg: np.ndarray) -> dict[str, np.ndarray]:
    broad = filter_record(eeg)
    return {name: sosfilt(design_band(*limits), broad, axis=0) for name, limits in BANDS.items()}


def plot_band_amplitude_by_protocol(record_path, output=FIGURE_DIR / "eda_band_amplitude_transitions.png"):
    """Show band trajectories together with centre-time labels and exclusions."""
    eeg = load_record(record_path)
    bands = _band_filtered_records(eeg)
    centres, labels, rows = [], [], []
    for start in range(0, len(eeg) - WINDOW + 1, STEP):
        centre_sec = (start + WINDOW / 2.0) / FS
        centres.append(centre_sec / 60.0)
        labels.append(protocol_label(centre_sec))
        rows.append([np.log10(np.var(signal[start:start + WINDOW], axis=0, ddof=0) + 1e-9).mean() for signal in bands.values()])
    rows = np.asarray(rows)
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True, constrained_layout=True)
    for index, name in enumerate(BANDS):
        axes[0].plot(centres, rows[:, index], label=name, linewidth=1.1)
    for low, high in TRANSITIONS_MIN:
        axes[0].axvspan(low, high, color="grey", alpha=0.16); axes[1].axvspan(low, high, color="grey", alpha=0.16)
    axes[0].set(ylabel="Mean log variance", title="Band-amplitude trajectories across the protocol"); axes[0].legend(ncol=4)
    plotted = [-1 if label is None else label for label in labels]
    axes[1].step(centres, plotted, where="mid", color="#2a6fbb")
    axes[1].set(yticks=[-1, 0, 1, 2], yticklabels=["Excluded", *CLASS_NAMES], xlabel="Protocol time (min)", title="Centre-time labels and transition exclusions")
    output = Path(output); output.parent.mkdir(parents=True, exist_ok=True); fig.savefig(output, dpi=220)
    return fig


def collect_covariance_audit(data_dir="EEG Data", development_subjects=(1, 2, 3, 4, 5), max_windows_per_record=24) -> list[dict]:
    """Compare source SCM, ML SCM, OAS, and OAS plus loading on identical windows."""
    rows = []
    for path in list_records(data_dir):
        record_id = _record_number(path)
        subject, trial = record_subject_trial(record_id)
        if trial <= 2 or subject not in development_subjects:
            continue
        eeg = load_record(path)
        if not included_primary(record_id, len(eeg)):
            continue
        bands = _band_filtered_records(eeg)
        starts = np.arange(0, len(next(iter(bands.values()))) - WINDOW + 1, STEP)
        if len(starts) > max_windows_per_record:
            starts = starts[np.linspace(0, len(starts) - 1, max_windows_per_record, dtype=int)]
        for start in starts:
            centre_sec = (start + WINDOW / 2.0) / FS
            if protocol_label(centre_sec) is None:
                continue
            for band_name, signal in bands.items():
                epoch = signal[start:start + WINDOW]
                centred = epoch - epoch.mean(axis=0, keepdims=True)
                source_scm = centred.T @ centred / (len(centred) - 1)
                ml_scm = centred.T @ centred / len(centred)
                oas_cov, shrinkage = oas(centred, assume_centered=True)
                loaded = oas_cov + 1e-6 * np.eye(oas_cov.shape[0])
                relative = np.linalg.norm(source_scm - ml_scm, "fro") / np.linalg.norm(source_scm, "fro")
                ratio = np.trace(ml_scm) / np.trace(source_scm)
                for stage, matrix in {"Source SCM (L-1)": source_scm, "ML SCM (L)": ml_scm, "OAS": oas_cov, "OAS + 1e-6 I": loaded}.items():
                    eigenvalues = np.linalg.eigvalsh(matrix)
                    rows.append({"record_id": record_id, "subject": subject, "centre_sec": round(centre_sec, 3), "band": band_name, "stage": stage, "condition_number": float(np.linalg.cond(matrix)), "minimum_eigenvalue": float(eigenvalues[0]), "trace": float(np.trace(matrix)), "oas_shrinkage": float(shrinkage), "source_to_ml_relative_frobenius_change": float(relative), "ml_to_source_trace_ratio": float(ratio)})
    return rows


def plot_covariance_conditioning(record_path=None, output=FIGURE_DIR / "eda_covariance_adaptation.png", data_dir="EEG Data", development_subjects=(1, 2, 3, 4, 5)):
    """Plot denominator, OAS, and loading effects as distinct stages."""
    if record_path is not None:
        development_subjects = (record_subject_trial(_record_number(Path(record_path)))[0],)
    rows = collect_covariance_audit(data_dir, development_subjects)
    if not rows:
        raise ValueError(
            "The covariance audit produced no rows. Check the selected development "
            "subjects, record exclusions, and available window durations."
        )
    _save_csv(rows, TABLE_DIR / "covariance_adaptation_windows.csv")
    stages = ["Source SCM (L-1)", "ML SCM (L)", "OAS", "OAS + 1e-6 I"]
    condition_data = [np.log10([max(row["condition_number"], 1.0) for row in rows if row["stage"] == stage]) for stage in stages]
    stage_eigenvalues = [np.asarray([row["minimum_eigenvalue"] for row in rows if row["stage"] == stage]) for stage in stages]
    eigen_data = [np.log10(np.maximum(values, np.finfo(float).tiny)) for values in stage_eigenvalues]
    nonpositive_eigen_counts = [int(np.sum(values <= 0.0)) for values in stage_eigenvalues]
    relative = np.asarray([row["source_to_ml_relative_frobenius_change"] for row in rows if row["stage"] == "ML SCM (L)"])
    shrinkage = [row["oas_shrinkage"] for row in rows if row["stage"] == "OAS"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    axes[0, 0].boxplot(condition_data, tick_labels=stages, showfliers=False); axes[0, 0].tick_params(axis="x", rotation=20)
    axes[0, 0].set(ylabel="log10(condition number)", title="Conditioning at each stage (outliers > 1.5 IQR omitted)")
    axes[0, 1].boxplot(eigen_data, tick_labels=stages, showfliers=False); axes[0, 1].tick_params(axis="x", rotation=20)
    ymin, ymax = axes[0, 1].get_ylim()
    axes[0, 1].set_ylim(ymin, ymax + 0.14 * (ymax - ymin))
    axes[0, 1].set(ylabel="log10(minimum positive eigenvalue)", title="Positive-definiteness margin")
    for position, count in enumerate(nonpositive_eigen_counts, start=1):
        axes[0, 1].text(
            position,
            0.97,
            f"n<=0: {count}",
            transform=axes[0, 1].get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=7.5,
        )
    # For a fixed L, changing the SCM denominator from L-1 to L has the exact
    # relative effect 1/L. A histogram only magnifies floating-point noise, so
    # compare the observed median directly with the analytical value.
    expected_relative_percent = 100.0 / WINDOW
    observed_relative_percent = 100.0 * float(np.median(relative))
    axes[1, 0].bar(["Observed median"], [observed_relative_percent], color="#4c78a8", width=0.55)
    axes[1, 0].axhline(expected_relative_percent, color="#d62728", linestyle="--", label=r"Theory: $100/L$")
    axes[1, 0].set(
        ylabel="Relative Frobenius change (%)",
        title="SCM denominator effect: L-1 versus L",
        ylim=(0.0, max(expected_relative_percent, observed_relative_percent) * 1.3),
    )
    axes[1, 0].legend(fontsize=8)
    axes[1, 1].hist(shrinkage, bins=30, color="#e76f51"); axes[1, 1].set(xlabel="OAS shrinkage coefficient", ylabel="Windows x bands", title="Estimated shrinkage strength")
    output = Path(output); output.parent.mkdir(parents=True, exist_ok=True); fig.savefig(output, dpi=220)
    return fig, rows


def collect_window_counts(data_dir="EEG Data") -> tuple[np.ndarray, list[dict]]:
    """Count retained labels and transition-excluded windows from raw durations."""
    counts, rows = np.zeros(3, dtype=int), []
    for path in list_records(data_dir):
        record_id = _record_number(path); subject, trial = record_subject_trial(record_id)
        raw = load_raw_matrix(path)
        if not included_primary(record_id, len(raw)):
            continue
        local, excluded = np.zeros(3, dtype=int), 0
        for start in range(0, len(raw) - WINDOW + 1, STEP):
            label = protocol_label((start + WINDOW / 2.0) / FS)
            if label is None: excluded += 1
            else: local[label] += 1
        counts += local
        rows.append({"record_id": record_id, "subject": subject, "focused": int(local[0]), "unfocused": int(local[1]), "drowsy": int(local[2]), "transition_excluded": excluded})
    return counts, rows


def plot_class_and_transition_counts(data_dir="EEG Data", output=FIGURE_DIR / "eda_class_transition_counts.png"):
    counts, rows = collect_window_counts(data_dir); _save_csv(rows, TABLE_DIR / "window_counts_by_record.csv")
    excluded = sum(row["transition_excluded"] for row in rows)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), constrained_layout=True)
    axes[0].bar(CLASS_NAMES, counts, color=["#2f80c1", "#3d9b62", "#c94f5d"]); axes[0].set(ylabel="Retained windows", title="Class distribution after exclusions")
    axes[1].bar(["Retained", "Transition excluded"], [counts.sum(), excluded], color=["#4c78a8", "#b0b0b0"]); axes[1].set(ylabel="Candidate windows", title="Effect of centre-time exclusion")
    output = Path(output); output.parent.mkdir(parents=True, exist_ok=True); fig.savefig(output, dpi=220)
    return fig, counts, rows


def plot_saved_feature_audit(
    npz_path="master_features.npz",
    output=FIGURE_DIR / "eda_saved_features.png",
):
    """Legacy entry point for auditing the stored 112 + 28 feature archive.

    This plot is retained for compatibility with the earlier notebook.  It is
    descriptive only because the archive does not contain participant IDs and
    therefore cannot demonstrate fold-safe fitting.  The separate
    ``plot_fold_fitted_feature_distributions`` function performs that audit
    directly from the raw records.
    """
    data = np.load(npz_path)
    if not {"X", "y"}.issubset(data.files):
        raise KeyError(f"{npz_path} must contain X and y arrays; found {data.files}")
    features, labels = data["X"], data["y"].astype(int)
    if features.ndim != 2 or features.shape[1] != 140:
        raise ValueError(f"Expected a (windows, 140) feature matrix, found {features.shape}")
    if len(features) != len(labels):
        raise ValueError("X and y contain different numbers of windows")

    counts = np.bincount(labels, minlength=3)
    amplitude_columns = np.r_[28:35, 63:70, 98:105, 133:140]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    axes[0].bar(CLASS_NAMES, counts, color=["#2f80c1", "#3d9b62", "#c94f5d"])
    axes[0].set(ylabel="Stored windows", title="Class distribution in master_features.npz")
    axes[1].violinplot(
        [features[labels == label][:, amplitude_columns].ravel() for label in range(3)],
        showmeans=True,
        showextrema=False,
    )
    axes[1].set(
        xticks=[1, 2, 3],
        xticklabels=CLASS_NAMES,
        ylabel="Stored amplitude coordinate",
        title="Stored 28-dimensional amplitude branch",
    )
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220)
    return fig


def extract_eda_descriptors(data_dir="EEG Data", cache_path="eda_cache/author_channels/descriptors.npz", rebuild=False):
    """Extract OAS covariances and log-variance features while retaining provenance."""
    cache_path = Path(cache_path)
    signature = descriptor_signature(data_dir)
    if cache_path.exists() and not rebuild:
        with np.load(cache_path, allow_pickle=False) as data:
            if 'signature' not in data or str(data['signature'].item()) != signature:
                raise ValueError('Legacy or mismatched EDA cache: rebuild from raw data with rebuild=True')
            return tuple(data[key] for key in ("covariances", "amplitudes", "labels", "subjects", "records", "centre_times"))
    values = ([], [], [], [], [], [])
    covariances, amplitudes, labels, subjects, records, centre_times = values
    for path in list_records(data_dir):
        record_id = _record_number(path); subject, trial = record_subject_trial(record_id)
        if trial <= 2:
            continue
        eeg = load_record(path)
        if not included_primary(record_id, len(eeg)):
            continue
        bands = _band_filtered_records(eeg)
        length = len(next(iter(bands.values())))
        for start in range(0, length - WINDOW + 1, STEP):
            centre_sec = (start + WINDOW / 2.0) / FS; label = protocol_label(centre_sec)
            if label is None:
                continue
            cov_by_band, amp_by_band = [], []
            for signal in bands.values():
                epoch = signal[start:start + WINDOW]; centred = epoch - epoch.mean(axis=0, keepdims=True)
                covariance, _ = oas(centred, assume_centered=True)
                cov_by_band.append(covariance + 1e-6 * np.eye(covariance.shape[0]))
                amp_by_band.append(np.log10(np.var(centred, axis=0, ddof=0) + 1e-9))
            covariances.append(cov_by_band); amplitudes.append(amp_by_band); labels.append(label)
            subjects.append(subject); records.append(record_id); centre_times.append(centre_sec)
    arrays = tuple(np.asarray(value) for value in values)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, covariances=arrays[0], amplitudes=arrays[1], labels=arrays[2], subjects=arrays[3], records=arrays[4], centre_times=arrays[5], signature=np.asarray(signature), channels=np.asarray(CHANNELS), channel_names=np.asarray(CHANNEL_NAMES))
    return arrays


def fold_fitted_features(covariances, amplitudes, subjects, held_out_subject=5):
    """Fit tangent references and scalers on development participants only."""
    try:
        from pyriemann.tangentspace import TangentSpace
    except ImportError as exc:
        raise ImportError("Fold-fitted tangent EDA requires pyriemann") from exc
    train, test = subjects != held_out_subject, subjects == held_out_subject
    if not np.any(train) or not np.any(test):
        raise ValueError(f"Invalid held-out subject: {held_out_subject}")
    spatial_train, spatial_test = [], []
    for band_index in range(covariances.shape[1]):
        tangent = TangentSpace(metric="riemann")
        spatial_train.append(tangent.fit_transform(covariances[train, band_index]))
        spatial_test.append(tangent.transform(covariances[test, band_index]))
    raw_spatial_train, raw_spatial_test = np.concatenate(spatial_train, axis=1), np.concatenate(spatial_test, axis=1)
    raw_amplitude_train, raw_amplitude_test = amplitudes[train].reshape(train.sum(), -1), amplitudes[test].reshape(test.sum(), -1)
    spatial_scaler, amplitude_scaler = StandardScaler().fit(raw_spatial_train), StandardScaler().fit(raw_amplitude_train)
    return {"raw_spatial_train": raw_spatial_train, "raw_spatial_test": raw_spatial_test, "scaled_spatial_train": spatial_scaler.transform(raw_spatial_train), "scaled_spatial_test": spatial_scaler.transform(raw_spatial_test), "raw_amplitude_train": raw_amplitude_train, "raw_amplitude_test": raw_amplitude_test, "scaled_amplitude_train": amplitude_scaler.transform(raw_amplitude_train), "scaled_amplitude_test": amplitude_scaler.transform(raw_amplitude_test)}


def plot_fold_fitted_feature_distributions(data_dir="EEG Data", held_out_subject=5, output=FIGURE_DIR / "eda_fold_fitted_scaling.png", cache_path="eda_cache/descriptors.npz"):
    """Compare raw and fold-scaled branches without fitting on the held-out subject."""
    covariances, amplitudes, _, subjects, _, _ = extract_eda_descriptors(data_dir, cache_path)
    features = fold_fitted_features(covariances, amplitudes, subjects, held_out_subject)
    rng = np.random.default_rng(2026)
    def bounded(values, maximum=120_000):
        flat = values.ravel()
        return flat if len(flat) <= maximum else flat[rng.choice(len(flat), maximum, replace=False)]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    specs = [("raw_spatial", "Tangent coordinates before scaling"), ("scaled_spatial", "Tangent coordinates after development-fold scaling"), ("raw_amplitude", "Log-variance coordinates before scaling"), ("scaled_amplitude", "Log-variance coordinates after development-fold scaling")]
    for axis, (prefix, title) in zip(axes.ravel(), specs):
        train_values, test_values = bounded(features[f"{prefix}_train"]), bounded(features[f"{prefix}_test"])
        lower, upper = np.nanpercentile(np.concatenate([train_values, test_values]), [0.5, 99.5]); bins = np.linspace(lower, upper, 70)
        axis.hist(train_values, bins=bins, density=True, histtype="step", linewidth=1.4, label="Development subjects")
        axis.hist(test_values, bins=bins, density=True, histtype="step", linewidth=1.4, label=f"Held-out subject {held_out_subject}")
        axis.set(title=title, xlabel="Coordinate value", ylabel="Density"); axis.legend(fontsize=8)
    output = Path(output); output.parent.mkdir(parents=True, exist_ok=True); fig.savefig(output, dpi=220)
    return fig, features


def run_thesis_eda(data_dir="EEG Data", example_record=3, held_out_subject=None, include_fold_features=True):
    """Run every analysis described in Thesis Section 3.4."""
    by_id = {_record_number(path): path for path in list_records(data_dir)}
    if held_out_subject is not None and held_out_subject not in range(1, 6):
        raise ValueError(f"held_out_subject must be one of 1, 2, 3, 4, or 5; received {held_out_subject}")
    if example_record not in EXPECTED_ANALYSIS_RECORD_IDS:
        raise ValueError(
            f"example_record must be an included analysis record; received {example_record}. "
            f"Valid identifiers are {sorted(EXPECTED_ANALYSIS_RECORD_IDS)}"
        )
    audit_rows = audit_dataset(data_dir)
    figures = {"record_integrity": plot_record_integrity(audit_rows), "blackman_band_comparison": plot_source_spectrum_and_proposed_bands(by_id[example_record]), "protocol_transitions": plot_band_amplitude_by_protocol(by_id[example_record])}
    figures["covariance_adaptation"], covariance_rows = plot_covariance_conditioning(data_dir=data_dir, development_subjects=(1, 2, 3, 4, 5))
    figures["class_counts"], counts, count_rows = plot_class_and_transition_counts(data_dir)
    if include_fold_features:
        if held_out_subject is None:
            from baseline_eda import export_scaling
            covs, amps, _, subjects, _, _ = extract_eda_descriptors(data_dir, rebuild=True)
            export_scaling(covs, amps, subjects, FIGURE_DIR)
            figures["descriptive_scaling"] = FIGURE_DIR / 'figure_3_7.png'
        else:
            figures["fold_fitted_scaling"], _ = plot_fold_fitted_feature_distributions(data_dir=data_dir, held_out_subject=held_out_subject)
    summary = {"records": len(audit_rows), "analysed_records": sum(row["included_in_analysis"] for row in audit_rows), "class_counts": dict(zip(CLASS_NAMES, counts.tolist())), "transition_excluded": int(sum(row["transition_excluded"] for row in count_rows)), "covariance_audit_rows": len(covariance_rows), "held_out_subject_not_used_for_fitting": held_out_subject}
    return figures, summary


if __name__ == "__main__":
    _, eda_summary = run_thesis_eda()
    print(eda_summary)
