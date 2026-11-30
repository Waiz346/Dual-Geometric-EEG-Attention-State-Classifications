"""Project 1 Chapter 3 experiment with automatic classification visualisation.

Standalone successor to latest2_fold_safe.py. Run --plan first; --run launches
the declared matrix. --smoke uses a small deterministic subset of REAL windows
and two epochs solely to verify execution. See EXPERIMENT_PROJECT1_CROSSCHECK.md.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import re
import subprocess
import warnings
from dataclasses import asdict, dataclass, replace
from functools import partial
from pathlib import Path

# Must precede CUDA initialisation for deterministic CUDA matrix products.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import scipy.io as sio
from scipy.signal import butter, iirnotch, sosfilt, tf2sos, sosfreqz
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.utils.class_weight import compute_class_weight
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from pyriemann.geometry.base import invsqrtm
from pyriemann.geometry.mean import gmean
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[2] if (Path(__file__).resolve().parents[2] / 'EEG Data').exists() else Path(__file__).resolve().parent
VERSION = "dual-geometric-eeg-loso-pipeline"
# Dataset creator's clarification identifies EEG slots 2,3,6,7,8,9,14
# (one-based within the 14 EEG fields). o.data has three preceding fields.
# These are SDK STORAGE labels, not a verified remapped scalp-site crosswalk.
CHANNELS = (4, 5, 8, 9, 10, 11, 16)  # zero-based full o.data columns
CHANNEL_NAMES = ("ED_F7", "ED_F3", "ED_P7", "ED_O1", "ED_O2", "ED_P8", "ED_AF4")
CHANNEL_SOURCE = "https://www.kaggle.com/datasets/inancigdem/eeg-data-for-mental-attention-state-detection/discussion/104782"
REPORTED_SCALP_SITES = ("F3", "F4", "Fz", "C3", "C4", "Cz", "Pz")  # unordered; crosswalk unavailable
BANDS = {"Delta": (0.5, 4.), "Theta": (4., 8.), "Alpha": (8., 13.), "Beta": (13., 30.)}
CLASSES = ("Focused", "Unfocused", "Drowsy")
MODELS = {
    "amplitude_only": {"variant": "amplitude", "geometry": "poincare"},
    "covariance_only": {"variant": "spatial", "geometry": "poincare"},
    "fused_euclidean": {"variant": "fused", "geometry": "euclidean"},
    "fused_poincare": {"variant": "fused", "geometry": "poincare"},
}
CONDITIONS = ("zero_calibration", "calibrated")
SCALAR_METRICS = ("accuracy", "macro_precision", "macro_recall", "macro_f1", "kappa")
PREDICTION_TYPES = ("raw", "causal_smoothed", "retrospective_smoothed", "majority_baseline")


@dataclass(frozen=True)
class Config:
    protocol: str = "primary"
    fs: int = 128
    window_sec: float = 15.
    step_sec: float = 2.
    duration_policy: str = "minimum_30min"
    notch: bool = True
    notch_hz: float = 50.
    notch_q: float = 30.
    calibration_sec: float = 120.
    epochs: int = 75
    schedule_horizon: int = 75
    patience: int = 12
    min_delta: float = 1e-5
    batch_size: int = 64
    inference_batch_size: int = 512
    lr: float = 5e-4
    min_lr: float = 1e-5
    weight_decay: float = 1e-3
    betas: tuple = (0.9, 0.999)
    adam_epsilon: float = 1e-8
    std_epsilon: float = 1e-8
    riemann_mean_tolerance: float = 1e-8
    riemann_mean_maxiter: int = 500
    seeds: tuple = (2026, 2027, 2028)
    # Nine centres at 2 s span 16 s. Retrospective radius is 8 s each way.
    causal_span_sec: float = 16.
    retrospective_radius_sec: float = 8.
    smoke: bool = False


PROTOCOLS = {
    "primary": Config(),
    "include_short": Config(protocol="include_short", duration_policy="include_short"),
    "common_duration": Config(protocol="common_duration", duration_policy="common_duration"),
    "no_notch": Config(protocol="no_notch", notch=False),
    "nonoverlap": Config(protocol="nonoverlap", step_sec=15.),
}


def jsonable(value):
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, np.generic):
        return jsonable(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(jsonable(value), indent=2, allow_nan=False), encoding="utf-8")
    pending.replace(path)


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def digest(value):
    return hashlib.sha256(json.dumps(jsonable(value), sort_keys=True).encode()).hexdigest()


def file_digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def record_subject_trial(record_id):
    if not 1 <= record_id <= 34:
        raise ValueError(f"Record ID outside 1..34: {record_id}")
    for upper, subject, offset in ((7, 1, 0), (14, 2, 7), (21, 3, 14), (28, 4, 21), (34, 5, 28)):
        if record_id <= upper:
            return subject, record_id - offset
    raise AssertionError("Unreachable record ID")


def record_number(path):
    match = re.fullmatch(r"eeg_record(\d+)", Path(path).stem, re.IGNORECASE)
    if match is None:
        raise ValueError(f"Expected eeg_record<ID>.mat, found {path}")
    return int(match[1])


def load_raw_matrix(path):
    mat = sio.loadmat(path, simplify_cells=True)
    if "o" not in mat or not isinstance(mat["o"], dict) or "data" not in mat["o"]:
        raise ValueError(f"{path}: expected MATLAB object o.data")
    raw = np.asarray(mat["o"]["data"], dtype=np.float64)
    if raw.ndim != 2:
        raise ValueError(f"{path}: o.data must be a matrix")
    if raw.shape[0] == 25 and raw.shape[1] != 25:
        raw = raw.T
    if raw.shape[1] != 25:
        raise ValueError(f"{path}: expected 25 o.data columns, got {raw.shape}")
    return raw


def inventory(data_dir, cfg):
    files = sorted(Path(data_dir).glob("*.mat"), key=record_number)
    ids = [record_number(p) for p in files]
    if ids != list(range(1, 35)):
        raise ValueError(f"Expected exactly records 1..34, found {ids}")
    rows = []
    for path in files:
        raw = load_raw_matrix(path)
        subject, trial = record_subject_trial(record_number(path))
        eeg = raw[:, CHANNELS]
        reasons = []
        if trial <= 2:
            reasons.append("habituation")
        if len(raw) < 1800 * cfg.fs and cfg.duration_policy == "minimum_30min":
            reasons.append("duration_below_30min")
        finite = bool(np.isfinite(eeg).all())
        if not finite:
            raise ValueError(f"{path}: non-finite selected EEG; no imputation or undeclared deletion")
        rows.append(dict(record_id=record_number(path), subject=subject, trial=trial,
                         path=str(path.resolve()), sha256=file_digest(path),
                         samples=len(raw), duration_sec=len(raw) / cfg.fs,
                         constant_channels=[CHANNEL_NAMES[j] for j in range(7) if np.ptp(eeg[:, j]) == 0],
                         excluded=bool(reasons), exclusion_reasons=reasons))
    common = min(r["samples"] for r in rows if r["trial"] > 2)
    for row in rows:
        row["used_samples"] = min(row["samples"], common) if cfg.duration_policy == "common_duration" else row["samples"]
    return rows


def protocol_labels(centres):
    centres = np.asarray(centres)
    labels = np.where(centres <= 540, 0, np.where(centres <= 1140, 1, 2))
    excluded = ((centres > 540) & (centres < 660)) | ((centres > 1140) & (centres < 1260))
    return np.where(excluded, -1, labels)


def window_roles(starts, cfg):
    """Intervals are [start, end); start>=120 and end<=120 share no samples."""
    window = round(cfg.window_sec * cfg.fs)
    boundary = round(cfg.calibration_sec * cfg.fs)
    starts = np.asarray(starts)
    return starts + window <= boundary, starts >= boundary


def filter_chain(eeg, cfg):
    # scipy sosfilt defaults to zero state. Each call is for exactly one record.
    source = eeg
    if cfg.notch:
        source = sosfilt(tf2sos(*iirnotch(cfg.notch_hz, cfg.notch_q, fs=cfg.fs)), source, axis=0)
    broad = sosfilt(butter(4, (0.5, 50.), btype="bandpass", fs=cfg.fs, output="sos"), source, axis=0)
    return {name: sosfilt(butter(4, limits, btype="bandpass", fs=cfg.fs, output="sos"), broad, axis=0)
            for name, limits in BANDS.items()}


def safe_standardize(values, mean, std, epsilon=1e-8, denominator_addition=0.):
    if not all(np.isfinite(v).all() for v in (values, mean, std)):
        raise ValueError("Non-finite standardisation input")
    degenerate = std <= epsilon
    result = np.zeros_like(values, dtype=np.float64)
    np.divide(values - mean, std + denominator_addition, out=result, where=~degenerate)
    return result, degenerate


def spd_audit(covs):
    eigenvalues = np.linalg.eigvalsh(covs)
    minimum, maximum = eigenvalues[:, 0], eigenvalues[:, -1]
    return dict(minimum_eigenvalue=float(minimum.min()),
                nonpositive_count=int(np.sum(minimum <= 0)),
                maximum_condition_number=float(np.max(np.divide(maximum, minimum,
                    out=np.full_like(maximum, np.inf), where=minimum > 0))),
                maximum_asymmetry=float(np.max(np.abs(covs - covs.swapaxes(-1, -2)))))


def riemann_reference(covs, cfg, sample_weight=None):
    """Do not silently accept the library's non-convergence fallback matrix."""
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="Convergence not reached")
        try:
            return gmean(covs, metric="riemann", sample_weight=sample_weight,
                         tol=cfg.riemann_mean_tolerance, maxiter=cfg.riemann_mean_maxiter)
        except UserWarning as exc:
            raise RuntimeError("Riemannian reference did not converge; no model results were accepted") from exc


@dataclass
class Descriptors:
    covs: np.ndarray
    amps: np.ndarray
    y: np.ndarray
    subjects: np.ndarray
    records: np.ndarray
    starts: np.ndarray


def extract_descriptors(rows, cfg, cache_dir):
    """Cache only local window descriptors; never reuse the pooled EDA archive."""
    chunks, audits = [], []
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    source_hash = file_digest(__file__)
    dependency_versions = {name: importlib.metadata.version(name) for name in ("numpy", "scipy", "scikit-learn", "pyriemann")}
    for row in rows:
        if row["excluded"]:
            continue
        key = digest(dict(version=VERSION, source=source_hash, raw=row["sha256"],
                          used_samples=row["used_samples"], cfg=asdict(cfg), dependencies=dependency_versions))
        path = cache_dir / f"record_{row['record_id']}_{key[:20]}.npz"
        if path.exists():
            with np.load(path, allow_pickle=False) as z:
                chunks.append({k: z[k] for k in ("covs", "amps", "y", "subjects", "records", "starts")})
                audits.append(json.loads(str(z["audit"])))
            continue
        print(f"Extracting {cfg.protocol}: record {row['record_id']}", flush=True)
        window = round(cfg.window_sec * cfg.fs)
        starts = np.arange(0, row["used_samples"] - window + 1, round(cfg.step_sec * cfg.fs))
        labels = protocol_labels((starts + window / 2) / cfg.fs)
        transition_count = int(np.sum(labels < 0))
        starts, labels = starts[labels >= 0], labels[labels >= 0]
        pre_count = np.bincount(labels, minlength=3).tolist()
        if cfg.smoke:
            baseline, scored = window_roles(starts, cfg)
            chosen = []
            # Small REAL-window subset, with all states and session baselines.
            for mask in [baseline] + [scored & (labels == k) for k in range(3)]:
                indices = np.flatnonzero(mask)
                if len(indices):
                    chosen.extend(indices[np.linspace(0, len(indices) - 1, min(4, len(indices)), dtype=int)])
            chosen = np.unique(chosen)
            starts, labels = starts[chosen], labels[chosen]
        filtered = filter_chain(load_raw_matrix(row["path"])[:row["used_samples"], CHANNELS], cfg)
        all_covs, all_amps, stages = [], [], {}
        for band, signal in filtered.items():
            cov_batches, amp_batches, ml_batches, oas_batches = [], [], [], []
            for offset in range(0, len(starts), 128):
                epochs = np.stack([signal[s:s + window].T for s in starts[offset:offset + 128]])
                epochs -= epochs.mean(axis=2, keepdims=True)
                ml = epochs @ epochs.swapaxes(-1, -2) / window
                cov = Covariances(estimator="oas").transform(epochs)
                loaded = cov + 1e-6 * np.eye(7)
                ml_batches.append(ml)
                oas_batches.append(cov)
                cov_batches.append(loaded)
                amp_batches.append(np.log10(epochs.var(axis=2, ddof=0) + 1e-9))
            cov = np.concatenate(cov_batches)
            stages[band] = {"ml": spd_audit(np.concatenate(ml_batches)),
                            "oas": spd_audit(np.concatenate(oas_batches)), "loaded": spd_audit(cov)}
            if stages[band]["loaded"]["nonpositive_count"] or not np.isfinite(cov).all():
                raise ValueError(f"Invalid loaded covariances for record {row['record_id']}, {band}")
            all_covs.append(cov)
            all_amps.append(np.concatenate(amp_batches))
        baseline, scored = window_roles(starts, cfg)
        chunk = dict(covs=np.stack(all_covs, axis=1), amps=np.stack(all_amps, axis=1),
                     y=labels, starts=starts, subjects=np.full(len(starts), row["subject"]),
                     records=np.full(len(starts), row["record_id"]))
        audit = dict(record_id=row["record_id"], subject=row["subject"],
                     pre_calibration_class_counts=pre_count, transition_excluded=transition_count,
                     extracted_windows=len(starts), baseline_windows=int(baseline.sum()),
                     boundary_crossing_windows=int((~baseline & ~scored).sum()),
                     scored_windows=int(scored.sum()), scored_class_counts=np.bincount(labels[scored], minlength=3).tolist(),
                     covariance_stages=stages, smoke=cfg.smoke)
        np.savez_compressed(path, **chunk, audit=json.dumps(jsonable(audit)))
        chunks.append(chunk)
        audits.append(audit)
    if not chunks:
        raise ValueError("No retained records")
    data = Descriptors(**{k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]})
    return data, audits


def session_calibration(data, cfg):
    """Only own-session, wholly contained, unlabelled baseline windows are read.

    Invalid calibration excludes that session from BOTH paired conditions.
    No baseline-derived value is used to transform zero-calibration features.
    """
    covs, amps = data.covs.copy(), data.amps.copy()
    valid = np.ones(len(data.y), dtype=bool)
    audit, references = [], {}
    baseline, _ = window_roles(data.starts, cfg)
    for rid in np.unique(data.records):
        local = data.records == rid
        base = local & baseline
        try:
            if base.sum() < 2:
                raise ValueError("Fewer than two wholly contained baseline windows")
            mean, std = data.amps[base].mean(axis=0), data.amps[base].std(axis=0, ddof=0)
            amps[local], degenerate = safe_standardize(data.amps[local], mean, std,
                                                       cfg.std_epsilon, cfg.std_epsilon)
            refs = []
            for band in range(4):
                ref = riemann_reference(data.covs[base, band], cfg)
                if not np.isfinite(ref).all() or np.linalg.eigvalsh(ref).min() <= 0:
                    raise ValueError("Invalid session covariance reference")
                whitening = invsqrtm(ref)
                covs[local, band] = whitening @ data.covs[local, band] @ whitening
                refs.append(ref)
            references[str(int(rid))] = dict(covariance=np.asarray(refs), amplitude_mean=mean,
                                            amplitude_std=std, degenerate=degenerate,
                                            baseline_start_samples=data.starts[base])
            audit.append(dict(record_id=int(rid), valid=True, baseline_windows=int(base.sum()),
                              degenerate_amplitude_coordinates=int(degenerate.sum()), reason=None))
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
            valid[local] = False
            audit.append(dict(record_id=int(rid), valid=False, baseline_windows=int(base.sum()),
                              degenerate_amplitude_coordinates=None, reason=str(exc)))
    aligned = replace(data, covs=covs, amps=amps)
    return aligned, valid, audit, references


def fit_features(data, train_idx, eval_idx, cfg):
    """Indices contain scored rows only; references/scalers never see evaluation rows."""
    if np.intersect1d(data.subjects[train_idx], data.subjects[eval_idx]).size:
        raise ValueError("Training and evaluation participants overlap")
    if not len(train_idx) or not len(eval_idx):
        raise ValueError("Empty training or evaluation partition")
    spatial_train, spatial_eval, refs = [], [], []
    for band in range(4):
        ts = TangentSpace(metric={"mean": partial(riemann_reference, cfg=cfg), "map": "riemann"}, tsupdate=False)
        spatial_train.append(ts.fit_transform(data.covs[train_idx, band]))
        spatial_eval.append(ts.transform(data.covs[eval_idx, band]))
        refs.append(ts.reference_)
    spatial_train, spatial_eval = np.concatenate(spatial_train, axis=1), np.concatenate(spatial_eval, axis=1)
    amp_train, amp_eval = data.amps[train_idx].reshape(-1, 28), data.amps[eval_idx].reshape(-1, 28)
    state = dict(tangent_references=np.asarray(refs), train_subjects=np.unique(data.subjects[train_idx]))
    transformed = []
    for name, train, evaluation in (("spatial", spatial_train, spatial_eval), ("amplitude", amp_train, amp_eval)):
        mean, std = train.mean(axis=0), train.std(axis=0, ddof=0)
        a, bad = safe_standardize(train, mean, std, cfg.std_epsilon)
        b, _ = safe_standardize(evaluation, mean, std, cfg.std_epsilon)
        state.update({name + "_mean": mean, name + "_std": std, name + "_degenerate": bad})
        transformed.extend([a.astype(np.float32), b.astype(np.float32)])
    return (*transformed, state)  # spatial train/eval, amplitude train/eval


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


class PoincareBall:
    def __init__(self, c=1., eps=1e-5):
        self.c, self.eps = c, eps

    def project(self, x):
        norm = x.norm(dim=-1, keepdim=True).clamp_min(1e-15)
        # Round inward by two machine epsilons so float32 norm rounding cannot
        # exceed the report's 1-1e-5 upper bound after multiplication.
        maximum = (1. - self.eps - 2*torch.finfo(x.dtype).eps) / np.sqrt(self.c)
        return x * (maximum / norm).clamp(max=1.)

    def expmap0(self, v):
        norm = v.norm(dim=-1, keepdim=True).clamp_min(1e-15)
        return self.project(torch.tanh(np.sqrt(self.c) * norm) * v / (np.sqrt(self.c) * norm))

    def mobius_add(self, x, y):
        c = self.c
        x2, y2, xy = (x*x).sum(-1, keepdim=True), (y*y).sum(-1, keepdim=True), (x*y).sum(-1, keepdim=True)
        return self.project(((1+2*c*xy+c*y2)*x + (1-c*x2)*y) / (1+2*c*xy+c*c*x2*y2).clamp_min(1e-12))

    def distance(self, x, y):
        delta = self.mobius_add(-x, y).norm(dim=-1).clamp(max=(1.-self.eps)/np.sqrt(self.c))
        return 2. * torch.atanh(np.sqrt(self.c)*delta) / np.sqrt(self.c)


class DualGeometricClassifier(nn.Module):
    def __init__(self, variant="fused", geometry="poincare"):
        super().__init__()
        if variant not in {"spatial", "amplitude", "fused"} or geometry not in {"euclidean", "poincare"}:
            raise ValueError("Unknown model configuration")
        self.variant, self.geometry = variant, geometry
        self.ball = PoincareBall()
        # Retain registered unused modules to match the report's exact counts.
        self.spatial_encoder = nn.Sequential(nn.Linear(112, 32), nn.BatchNorm1d(32), nn.ELU(), nn.Dropout(.6))
        self.amplitude_encoder = nn.Sequential(nn.Linear(28, 16), nn.BatchNorm1d(16), nn.ELU(), nn.Dropout(.6))
        self.attention = nn.Sequential(nn.Linear(48, 16), nn.ELU(), nn.Linear(16, 2), nn.Softmax(dim=1))
        width = 48 if variant == "fused" else (32 if variant == "spatial" else 16)
        self.fusion = nn.Linear(width, 32)
        self.prototypes = nn.Parameter(torch.randn(3, 32) * .01)
        self.log_scale = nn.Parameter(torch.tensor(float(np.log(np.expm1(5.))), dtype=torch.float32))

    def forward(self, spatial, amplitude, return_details=False):
        zs = self.spatial_encoder(spatial) if self.variant != "amplitude" else None
        za = self.amplitude_encoder(amplitude) if self.variant != "spatial" else None
        if self.variant == "fused":
            weights = self.attention(torch.cat((zs, za), dim=1))
            representation = torch.cat((zs*weights[:, :1], za*weights[:, 1:]), dim=1)
        else:
            fixed = [1., 0.] if self.variant == "spatial" else [0., 1.]
            weights = spatial.new_tensor(fixed).expand(len(spatial), -1)
            representation = zs if self.variant == "spatial" else za
        tangent = self.fusion(representation)
        if self.geometry == "poincare":
            embedding, prototypes = self.ball.expmap0(tangent), self.ball.project(self.prototypes)
            distances = self.ball.distance(embedding[:, None, :], prototypes[None, :, :])
        else:
            embedding, prototypes = tangent, self.prototypes
            # Direct differences avoid cdist's approximate matmul distance path.
            distances = (embedding[:, None, :] - prototypes[None, :, :]).norm(dim=-1)
        logits = -nn.functional.softplus(self.log_scale) * distances
        return (logits, embedding, weights, distances) if return_details else logits

    def parameter_counts(self):
        active = ("fusion", "prototypes", "log_scale")
        if self.variant != "amplitude":
            active += ("spatial_encoder",)
        if self.variant != "spatial":
            active += ("amplitude_encoder",)
        if self.variant == "fused":
            active += ("attention",)
        return dict(registered=sum(p.numel() for p in self.parameters()),
                    active=sum(p.numel() for n, p in self.named_parameters() if n.split(".")[0] in active))


def score(y, predicted):
    y, predicted = np.asarray(y), np.asarray(predicted)
    if not len(y):
        raise ValueError("Cannot score an empty partition")
    cm = confusion_matrix(y, predicted, labels=[0, 1, 2])
    precision, recall, f1, support = precision_recall_fscore_support(y, predicted, labels=[0, 1, 2], zero_division=0)
    accuracy = float(accuracy_score(y, predicted))
    expected = float(np.dot(cm.sum(axis=0).astype(float), cm.sum(axis=1)) / len(y)**2)
    kappa = None if expected == 1. else (accuracy - expected) / (1. - expected)
    return dict(accuracy=accuracy, macro_precision=float(precision.mean()), macro_recall=float(recall.mean()),
                macro_f1=float(f1.mean()), kappa=kappa, confusion_matrix=cm.tolist(),
                class_counts=support.tolist(), n_windows=len(y),
                per_class={name: dict(precision=float(precision[k]), recall=float(recall[k]), f1=float(f1[k]),
                                     support=int(support[k])) for k, name in enumerate(CLASSES)})


def smooth_predictions(predictions, records, starts, cfg, retrospective=False):
    """Time-based neighbourhoods inside contiguous runs; tie => lowest class."""
    predictions, records, starts = map(np.asarray, (predictions, records, starts))
    if len(predictions) != len(records) or len(records) != len(starts):
        raise ValueError("Prediction provenance length mismatch")
    if not len(predictions):
        return predictions.copy()
    step = round(cfg.step_sec * cfg.fs)
    new_run = (records[1:] != records[:-1]) | (np.diff(starts) != step)
    bounds = np.r_[0, np.flatnonzero(new_run) + 1, len(starts)]
    output = predictions.copy()
    left_sec = cfg.retrospective_radius_sec if retrospective else cfg.causal_span_sec
    right_sec = cfg.retrospective_radius_sec if retrospective else 0.
    for first, stop in zip(bounds[:-1], bounds[1:]):
        times = starts[first:stop]
        for j in range(first, stop):
            lo = first + np.searchsorted(times, starts[j] - round(left_sec * cfg.fs), side="left")
            hi = first + np.searchsorted(times, starts[j] + round(right_sec * cfg.fs), side="right")
            output[j] = np.bincount(predictions[lo:hi], minlength=3).argmax()
    return output


def smoothing_metadata(cfg):
    past = int(cfg.causal_span_sec // cfg.step_sec)
    radius = int(cfg.retrospective_radius_sec // cfg.step_sec)
    return dict(causal_max_positions=past + 1, causal_requested_span_sec=cfg.causal_span_sec,
                causal_actual_centre_span_sec=past * cfg.step_sec,
                causal_eeg_coverage_sec=past * cfg.step_sec + cfg.window_sec,
                retrospective_max_positions=2*radius + 1,
                retrospective_requested_radius_sec=cfg.retrospective_radius_sec,
                retrospective_actual_centre_span_sec=2*radius*cfg.step_sec,
                retrospective_eeg_coverage_sec=2*radius*cfg.step_sec+cfg.window_sec,
                resets="record boundary or nonconsecutive retained start samples", tie="lowest class index")


def model_state_digest(model):
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class Trainer:
    """One inner rotation, with a private batch generator and dropout RNG state."""
    def __init__(self, spatial, amplitude, y, name, seed, cfg, device):
        if len(y) < cfg.batch_size or set(np.unique(y)) != {0, 1, 2}:
            raise ValueError("Training needs all three classes and at least one full batch")
        set_seed(seed)
        self.cfg, self.device = cfg, device
        self.model = DualGeometricClassifier(**MODELS[name]).to(device)
        self.initial_hash = model_state_digest(self.model)
        self.weights = compute_class_weight("balanced", classes=np.arange(3), y=y)
        self.loss_fn = nn.CrossEntropyLoss(weight=torch.as_tensor(self.weights, dtype=torch.float32, device=device))
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay,
                                          betas=cfg.betas, eps=cfg.adam_epsilon)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=cfg.schedule_horizon, eta_min=cfg.min_lr)
        self.loader = DataLoader(TensorDataset(torch.as_tensor(spatial), torch.as_tensor(amplitude),
                                               torch.as_tensor(y, dtype=torch.long)),
                                 batch_size=cfg.batch_size, shuffle=True, drop_last=True,
                                 generator=torch.Generator().manual_seed(seed), num_workers=0)
        self.cpu_rng = torch.get_rng_state()
        self.cuda_rng = torch.cuda.get_rng_state_all() if device.type == "cuda" else None

    def train_epoch(self):
        torch.set_rng_state(self.cpu_rng)
        if self.cuda_rng is not None:
            torch.cuda.set_rng_state_all(self.cuda_rng)
        self.model.train()
        used_lr = self.optimizer.param_groups[0]["lr"]
        weighted_sum, weight_sum = 0., 0.
        for spatial, amplitude, y in self.loader:
            spatial, amplitude, y = spatial.to(self.device), amplitude.to(self.device), y.to(self.device)
            self.optimizer.zero_grad(set_to_none=True)
            loss = self.loss_fn(self.model(spatial, amplitude), y)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            loss.backward()
            for parameter in self.model.parameters():
                if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                    raise FloatingPointError("Non-finite gradient")
            self.optimizer.step()
            denominator = float(self.loss_fn.weight[y].sum())
            weighted_sum += float(loss.detach()) * denominator
            weight_sum += denominator
        self.scheduler.step()
        self.cpu_rng = torch.get_rng_state()
        if self.cuda_rng is not None:
            self.cuda_rng = torch.cuda.get_rng_state_all()
        return dict(weighted_training_loss=weighted_sum/weight_sum, learning_rate=used_lr,
                    used_windows=len(self.loader)*self.cfg.batch_size,
                    dropped_windows=len(self.loader.dataset) % self.cfg.batch_size)


def predict(model, spatial, amplitude, cfg, device):
    model.eval()
    chunks = [[], [], [], []]
    with torch.no_grad():
        for first in range(0, len(spatial), cfg.inference_batch_size):
            end = first + cfg.inference_batch_size
            outputs = model(torch.as_tensor(spatial[first:end], dtype=torch.float32, device=device),
                            torch.as_tensor(amplitude[first:end], dtype=torch.float32, device=device), True)
            for bucket, value in zip(chunks, outputs):
                bucket.append(value.cpu())
    result = [torch.cat(bucket).numpy() for bucket in chunks]
    if not all(np.isfinite(a).all() for a in result):
        raise FloatingPointError("Non-finite predictions")
    return result


def unweighted_cross_entropy(logits, y):
    return float(nn.functional.cross_entropy(torch.as_tensor(logits, dtype=torch.float64), torch.as_tensor(y, dtype=torch.long)))


def epoch_selection(aggregate_losses, cfg):
    """Apply patience to significant improvements; pick earliest actual minimum."""
    significant_best, stale, stop = float("inf"), 0, len(aggregate_losses)
    for i, value in enumerate(aggregate_losses):
        if not np.isfinite(value):
            raise FloatingPointError("Non-finite aggregate validation loss")
        if value < significant_best - cfg.min_delta:
            significant_best, stale = value, 0
        else:
            stale += 1
        if stale >= cfg.patience:
            stop = i + 1
            break
    return int(np.argmin(aggregate_losses[:stop])) + 1, stop


def make_partitions(data, scored, outer_subject, cfg):
    """Fit all four inner transforms separately, plus a fresh outer refit."""
    development = [s for s in range(1, 6) if s != outer_subject]
    outer_train = np.flatnonzero(scored & (data.subjects != outer_subject))
    outer_test = np.flatnonzero(scored & (data.subjects == outer_subject))
    rotations = []
    for val_subject in development:
        train = np.flatnonzero(scored & (data.subjects != outer_subject) & (data.subjects != val_subject))
        val = np.flatnonzero(scored & (data.subjects == val_subject))
        xs, xv, xa, av, state = fit_features(data, train, val, cfg)
        rotations.append(dict(validation_subject=val_subject, training_subjects=sorted(set(data.subjects[train].tolist())),
                              train_idx=train, val_idx=val, xs=xs, xv=xv, xa=xa, av=av,
                              y=data.y[train], vy=data.y[val], transforms=state))
    final = fit_features(data, outer_train, outer_test, cfg)
    return rotations, (outer_train, outer_test, final)


def select_epoch(rotations, model_name, seed, outer_subject, cfg, device):
    trainers = [Trainer(r["xs"], r["xa"], r["y"], model_name,
                        seed + 100*outer_subject + r["validation_subject"], cfg, device) for r in rotations]
    curves = [[] for _ in rotations]
    aggregate = []
    significant_best, stale = float("inf"), 0
    for epoch in range(cfg.epochs):
        losses = []
        for rotation, trainer, curve in zip(rotations, trainers, curves):
            training = trainer.train_epoch()
            logits, _, _, _ = predict(trainer.model, rotation["xv"], rotation["av"], cfg, device)
            loss = unweighted_cross_entropy(logits, rotation["vy"])
            curve.append(dict(epoch=epoch+1, validation_loss=loss,
                              validation_macro_f1=score(rotation["vy"], logits.argmax(axis=1))["macro_f1"], **training))
            losses.append(loss)
        aggregate.append(float(np.mean(losses)))  # equal weight to each participant
        if aggregate[-1] < significant_best - cfg.min_delta:
            significant_best, stale = aggregate[-1], 0
        else:
            stale += 1
        if epoch == 0 or (epoch+1) % 10 == 0:
            print(f"  {model_name} seed {seed}: epoch {epoch+1}, mean inner loss {aggregate[-1]:.5f}", flush=True)
        if stale >= cfg.patience:
            break
    details = [dict(validation_subject=r["validation_subject"], training_subjects=r["training_subjects"],
                    seed=seed+100*outer_subject+r["validation_subject"],
                    n_training_windows=len(r["y"]), n_validation_windows=len(r["vy"]),
                    initial_state_sha256=t.initial_hash, training_class_weights=t.weights,
                    curve=c) for r, t, c in zip(rotations, trainers, curves)]
    selected = int(np.argmin(aggregate)) + 1
    return dict(selected_epoch=selected, stopping_epoch=len(aggregate),
                aggregate_validation_losses=aggregate, best_validation_loss=aggregate[selected-1],
                inner_validation_macro_f1=float(np.mean([c[selected-1]["validation_macro_f1"] for c in curves])),
                rotations=details)


def latent_diagnostics(embeddings, logits, geometry):
    norms, ordered = np.linalg.norm(embeddings, axis=1), np.sort(logits, axis=1)
    return dict(embedding_norm_mean=float(norms.mean()), embedding_norm_std=float(norms.std(ddof=0)),
                boundary_saturation_rate_ge_0_99=float(np.mean(norms >= .99)) if geometry == "poincare" else None,
                top_two_logit_margin_mean=float(np.mean(ordered[:, -1]-ordered[:, -2])))


def run_fold(data, scored, cfg, condition, model_name, seed, outer_subject, partitions, output, signature, device):
    rotations, (train_idx, test_idx, final) = partitions
    selection = select_epoch(rotations, model_name, seed, outer_subject, cfg, device)
    xs, xt, xa, at, transform_state = final
    fold_seed = seed + 100*outer_subject
    trainer = Trainer(xs, xa, data.y[train_idx], model_name, fold_seed, cfg, device)
    curve = [trainer.train_epoch() for _ in range(selection["selected_epoch"])]
    logits, embeddings, weights, distances = predict(trainer.model, xt, at, cfg, device)
    raw = logits.argmax(axis=1)
    record_ids, starts = data.records[test_idx], data.starts[test_idx]
    majority_class = int(np.bincount(data.y[train_idx], minlength=3).argmax())
    predictions = dict(raw=raw,
        causal_smoothed=smooth_predictions(raw, record_ids, starts, cfg),
        retrospective_smoothed=smooth_predictions(raw, record_ids, starts, cfg, retrospective=True),
        majority_baseline=np.full(len(test_idx), majority_class))
    sessions = []
    for rid in np.unique(record_ids):
        mask = record_ids == rid
        sessions.append(dict(record_id=int(rid), subject=outer_subject,
                             metrics={key: score(data.y[test_idx][mask], value[mask]) for key, value in predictions.items()}))
    payload = dict(version=VERSION, signature=signature, smoke=cfg.smoke, protocol=cfg.protocol,
                   condition=condition, model_name=model_name, seed=seed, fold_seed=fold_seed,
                   held_out_subject=outer_subject, development_subjects=sorted(set(data.subjects[train_idx].tolist())),
                   selected_epoch=selection["selected_epoch"], selection=selection, final_training_curve=curve,
                   training_class_weights=trainer.weights, parameter_counts=trainer.model.parameter_counts(),
                   final_initial_state_sha256=trainer.initial_hash,
                   n_train_windows=len(train_idx), train_class_counts=np.bincount(data.y[train_idx], minlength=3),
                   n_test_windows=len(test_idx), majority_class=majority_class,
                   evaluation_rows_sha256=digest(dict(record=record_ids, start=starts, y=data.y[test_idx])),
                   metrics={key: score(data.y[test_idx], value) for key, value in predictions.items()},
                   sessions=sessions, latent_stability=latent_diagnostics(embeddings, logits, MODELS[model_name]["geometry"]),
                   smoothing=smoothing_metadata(cfg))
    output.mkdir(parents=True, exist_ok=True)
    probabilities = torch.softmax(torch.as_tensor(logits), dim=1).numpy()
    entropy = -(probabilities * np.log(np.maximum(probabilities, 1e-30))).sum(axis=1)
    model = trainer.model
    prototypes = model.ball.project(model.prototypes) if model.geometry == "poincare" else model.prototypes
    np.savez_compressed(output / "predictions.npz", y=data.y[test_idx], **predictions,
                        subject=data.subjects[test_idx], record_id=record_ids, start_sample=starts,
                        end_sample=starts+round(cfg.window_sec*cfg.fs),
                        centre_sec=(starts+cfg.window_sec*cfg.fs/2)/cfg.fs,
                        logits=logits, probabilities=probabilities, entropy=entropy,
                        embeddings=embeddings, attention=weights, distances=distances,
                        prototypes=prototypes.detach().cpu().numpy(), standardized_log_variance=at)
    np.savez_compressed(output / "transforms.npz", **transform_state)
    # State dict, including BN buffers, supports downstream explanatory visualisation.
    torch.save(dict(model_state={k: v.detach().cpu() for k, v in model.state_dict().items()},
                    model_config=MODELS[model_name], config=asdict(cfg), signature=signature), output / "model.pt")
    write_json(output / "metrics.json", payload)  # commit marker: written last
    print(f"Finished {cfg.protocol}/{condition}/{model_name}/seed_{seed}/subject_{outer_subject}; "
          f"selected epoch {selection['selected_epoch']}", flush=True)
    return payload


def runtime_metadata(device):
    versions = {name: importlib.metadata.version(name) for name in ("numpy", "scipy", "scikit-learn", "pyriemann", "torch")}
    driver = None
    if torch.cuda.is_available():
        try:
            result = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                    capture_output=True, text=True, check=True, timeout=10)
            driver = result.stdout.strip().splitlines()[0]
        except (OSError, subprocess.SubprocessError, IndexError):
            pass
    return dict(python=platform.python_version(), packages=versions, platform=platform.platform(), device=str(device),
                cuda_runtime=torch.version.cuda, cuda_driver=driver,
                cudnn=torch.backends.cudnn.version(), gpu_names=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
                torch_threads=torch.get_num_threads(), deterministic_algorithms=True)


def frozen_manifest(output, cfg, rows, metadata):
    sources = {name: file_digest(ROOT/name) for name in ("Project 1.docx", "Project 1.pdf") if (ROOT/name).exists()}
    payload = dict(version=VERSION, code_sha256=file_digest(__file__), config=asdict(cfg),
                   visualization_code_sha256=file_digest((Path(__file__).resolve().parent.parent/"04_visualisation"/"classification_visualiser.py") if (Path(__file__).resolve().parent.parent/"04_visualisation"/"classification_visualiser.py").exists() else ROOT/"classification_visualiser.py"),
                   source_documents=sources, inventory=rows, runtime=metadata,
                   channel_mapping=dict(zip(CHANNEL_NAMES, CHANNELS)),
                   channel_mapping_semantics="SDK storage labels to zero-based full o.data column indices; not anatomical labels",
                   channel_source=CHANNEL_SOURCE, reported_scalp_sites_unordered=REPORTED_SCALP_SITES,
                   anatomical_crosswalk="Unavailable; no channel-specific scalp interpretation is made",
                   class_names=CLASSES, bands=BANDS,
                   baseline_assumption="Instructed focused phase, not a state-neutral resting baseline",
                   eda_exposure="All five participants were exposed during descriptive EDA; no EDA-fitted transforms reused",
                   batch_policy="shuffle=True, drop_last=True, num_workers=0; used/dropped windows logged per epoch",
                   stronger_branch_rule="Equal mean inner macro-F1 at each run's selected epoch across four rotations and three seeds; exact tie covariance",
                   duration_common_samples=min(r["samples"] for r in rows if r["trial"] > 2))
    signature = digest(payload)
    path = output/"manifest.json"
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        if previous["signature"] != signature:
            raise ValueError(f"Frozen configuration/data/runtime changed at {path}; use a new output directory")
    else:
        write_json(path, dict(signature=signature, **payload))
    return signature


def filter_response(cfg):
    f = np.linspace(0., cfg.fs/2, 1025)
    broad = butter(4, (0.5, 50.), btype="bandpass", fs=cfg.fs, output="sos")
    _, h_broad = sosfreqz(broad, worN=f, fs=cfg.fs)
    h_notch = np.ones_like(h_broad)
    if cfg.notch:
        notch = tf2sos(*iirnotch(cfg.notch_hz, cfg.notch_q, fs=cfg.fs))
        _, h_notch = sosfreqz(notch, worN=f, fs=cfg.fs)
    return [dict(frequency_hz=float(freq), broad_gain=float(abs(a)), notch_gain=float(abs(b)),
                 configured_gain=float(abs(a*b))) for freq, a, b in zip(f, h_broad, h_notch)]


def run_protocol(cfg, args, device):
    output = Path(args.output)/("smoke" if cfg.smoke else "definitive")/cfg.protocol
    rows = inventory(args.data_dir, cfg)
    signature = frozen_manifest(output, cfg, rows, runtime_metadata(device))
    write_json(output/"execution_request.json", dict(models=args.models, conditions=args.conditions, seeds=args.seeds,
                                                   subjects=args.subjects, resume=args.resume))
    data, audits = extract_descriptors(rows, cfg, Path(args.cache)/cfg.protocol)
    aligned, valid, calibration_audit, references = session_calibration(data, cfg)
    # Common evaluable sessions, with zero transforms still using raw descriptors.
    _, post_boundary = window_roles(data.starts, cfg)
    scored = valid & post_boundary
    if set(np.unique(data.subjects[scored])) != set(range(1, 6)):
        raise ValueError("Each of the five participants must retain evaluable sessions")
    write_json(output/"descriptor_audit.json", audits)
    write_json(output/"calibration_audit.json", calibration_audit)
    write_csv(output/"filter_response.csv", filter_response(cfg))
    np.savez_compressed(output/"window_provenance.npz", subject=data.subjects, record_id=data.records,
                        start_sample=data.starts, end_sample=data.starts+round(cfg.window_sec*cfg.fs),
                        y=data.y, paired_evaluable=scored)
    ref_arrays = {f"record_{rid}_{key}": value for rid, state in references.items() for key, value in state.items()}
    np.savez_compressed(output/"session_calibration_references.npz", **ref_arrays)
    if args.prepare:
        return output
    for condition in args.conditions:
        prepared = aligned if condition == "calibrated" else data
        for subject in args.subjects:
            pending = []
            for name in args.models:
                for seed in args.seeds:
                    target = output/condition/name/f"seed_{seed}"/f"subject_{subject}"
                    marker = target/"metrics.json"
                    if marker.exists():
                        saved = json.loads(marker.read_text(encoding="utf-8"))
                        if saved["signature"] != signature:
                            raise ValueError(f"Run signature mismatch: {marker}")
                        if not args.resume:
                            raise FileExistsError(f"Completed run exists: {marker}; use --resume or a new --output")
                        if all((target/n).exists() for n in ("predictions.npz", "transforms.npz", "model.pt")):
                            continue
                    pending.append((name, seed, target))
            if not pending:
                continue
            print(f"Fitting isolated transforms: {cfg.protocol}/{condition}, outer participant {subject}", flush=True)
            partitions = make_partitions(prepared, scored, subject, cfg)
            for name, seed, target in pending:
                run_fold(prepared, scored, cfg, condition, name, seed, subject, partitions, target, signature, device)
    return output


def descriptive_summary(values):
    valid = [float(v) for v in values if v is not None and np.isfinite(v)]
    return dict(mean=float(np.mean(valid)) if valid else None,
                sample_sd=float(np.std(valid, ddof=1)) if len(valid) > 1 else None,
                n_defined=len(valid), n_undefined=len(values)-len(valid))


def seed_mean(values):
    # A partly undefined seed metric stays undefined, with counts in source rows.
    return None if not values or any(v is None for v in values) else float(np.mean(values))


def choose_stronger_branch(covariance_runs, amplitude_runs, expected_seeds):
    def validation_mean(runs):
        if set(runs) != set(expected_seeds):
            raise ValueError("Stronger-branch selection requires every declared seed for both branches")
        return float(np.mean([runs[s]["selection"]["inner_validation_macro_f1"] for s in expected_seeds]))
    c, a = validation_mean(covariance_runs), validation_mean(amplitude_runs)
    return ("covariance_only" if c >= a else "amplitude_only"), c, a


def aggregate_protocol(output):
    """Complete seed sets only; no treating seeds/sessions/windows as subjects."""
    output = Path(output)
    manifest = json.loads((output/"manifest.json").read_text(encoding="utf-8"))
    seeds = manifest["config"]["seeds"]
    collected, row_hashes = {}, {}
    raw_rows, session_rows = [], []
    for path in sorted(output.glob("*/*/seed_*/subject_*/metrics.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        if run["signature"] != manifest["signature"]:
            raise ValueError(f"Mixed run signatures in {output}")
        c, m, s, seed = run["condition"], run["model_name"], run["held_out_subject"], run["seed"]
        if c not in CONDITIONS or m not in MODELS or s not in range(1, 6) or seed not in seeds:
            raise ValueError(f"Undeclared result: {path}")
        if seed in collected.get((c, m, s), {}):
            raise ValueError(f"Duplicate result: {path}")
        fingerprint = run["evaluation_rows_sha256"]
        if s in row_hashes and row_hashes[s] != fingerprint:
            raise ValueError(f"Unpaired evaluation rows for participant {s}")
        row_hashes[s] = fingerprint
        collected.setdefault((c, m, s), {})[seed] = run
        for prediction_type in PREDICTION_TYPES:
            raw_rows.append(dict(condition=c, model=m, subject=s, seed=seed, prediction=prediction_type,
                                 **{k: run["metrics"][prediction_type][k] for k in SCALAR_METRICS},
                                 n_windows=run["metrics"][prediction_type]["n_windows"],
                                 class_counts=json.dumps(run["metrics"][prediction_type]["class_counts"])))
            for session in run["sessions"]:
                metrics = session["metrics"][prediction_type]
                session_rows.append(dict(condition=c, model=m, subject=s, record_id=session["record_id"], seed=seed,
                                         prediction=prediction_type, **{k: metrics[k] for k in SCALAR_METRICS},
                                         n_windows=metrics["n_windows"], class_counts=json.dumps(metrics["class_counts"])))
    expected = [(c, m, s, seed) for c in CONDITIONS for m in MODELS for s in range(1, 6) for seed in seeds]
    for c in CONDITIONS:
        for s in range(1, 6):
            euclidean = collected.get((c, "fused_euclidean", s), {})
            poincare = collected.get((c, "fused_poincare", s), {})
            for seed in set(euclidean) & set(poincare):
                a, b = euclidean[seed], poincare[seed]
                if a["final_initial_state_sha256"] != b["final_initial_state_sha256"]:
                    raise ValueError("Fused geometries did not use matched final initialisation")
                ar, br = a["selection"]["rotations"], b["selection"]["rotations"]
                if [(r["validation_subject"], r["initial_state_sha256"]) for r in ar] != [(r["validation_subject"], r["initial_state_sha256"]) for r in br]:
                    raise ValueError("Fused geometries did not use matched inner initialisation")
    missing = [dict(condition=c, model=m, subject=s, seed=seed) for c, m, s, seed in expected
               if seed not in collected.get((c, m, s), {})]
    means, participant_rows, summaries = {}, [], {}
    for (c, m, s), runs in sorted(collected.items()):
        if set(runs) != set(seeds):
            continue
        for p in PREDICTION_TYPES:
            metrics = {metric: seed_mean([runs[seed]["metrics"][p][metric] for seed in seeds]) for metric in SCALAR_METRICS}
            means[c, m, s, p] = metrics
            participant_rows.append(dict(condition=c, model=m, subject=s, prediction=p, n_seeds=len(seeds), **metrics))
    for c in CONDITIONS:
        for m in MODELS:
            for p in PREDICTION_TYPES:
                available = {str(s): means[c, m, s, p] for s in range(1, 6) if (c, m, s, p) in means}
                if available:
                    summaries[f"{c}/{m}/{p}"] = dict(participant_seed_means=available,
                        n_participants=len(available), complete_five_participants=len(available) == 5,
                        across_participant={k: descriptive_summary([row[k] for row in available.values()]) for k in SCALAR_METRICS})
    selections, contrasts = [], []

    def append_contrast(name, left, right, subject, prediction):
        if left not in means or right not in means:
            return
        for metric in SCALAR_METRICS:
            a, b = means[left][metric], means[right][metric]
            contrasts.append(dict(contrast=name, subject=subject, prediction=prediction, metric=metric,
                                  difference=None if a is None or b is None else a-b))

    for c in CONDITIONS:
        for s in range(1, 6):
            cov, amp = collected.get((c, "covariance_only", s), {}), collected.get((c, "amplitude_only", s), {})
            stronger = None
            if set(cov) == set(amp) == set(seeds):
                stronger, cov_val, amp_val = choose_stronger_branch(cov, amp, seeds)
                selections.append(dict(condition=c, subject=s, selected_branch=stronger,
                                       covariance_inner_macro_f1=cov_val, amplitude_inner_macro_f1=amp_val))
            for p in PREDICTION_TYPES:
                pairs = [("covariance_minus_amplitude", "covariance_only", "amplitude_only"),
                         ("fusion_minus_covariance", "fused_poincare", "covariance_only"),
                         ("fusion_minus_amplitude", "fused_poincare", "amplitude_only"),
                         ("poincare_minus_euclidean", "fused_poincare", "fused_euclidean")]
                if stronger:
                    pairs.append(("fusion_minus_development_selected_branch", "fused_poincare", stronger))
                for name, a, b in pairs:
                    append_contrast(f"{c}/{name}", (c, a, s, p), (c, b, s, p), s, p)
    for m in MODELS:
        for s in range(1, 6):
            for p in PREDICTION_TYPES:
                append_contrast(f"calibrated_minus_zero/{m}", ("calibrated", m, s, p), ("zero_calibration", m, s, p), s, p)
            for c in CONDITIONS:
                for p in ("causal_smoothed", "retrospective_smoothed"):
                    append_contrast(f"{c}/{m}/{p}_minus_raw", (c, m, s, p), (c, m, s, "raw"), s, p)
    contrast_summaries = {}
    for row in contrasts:
        key = f"{row['contrast']}/{row['prediction']}/{row['metric']}"
        contrast_summaries.setdefault(key, {})[str(row["subject"])] = row["difference"]
    contrast_summaries = {k: dict(participant_differences=v, across_participant=descriptive_summary(list(v.values())))
                          for k, v in contrast_summaries.items()}
    summary = dict(version=VERSION, signature=manifest["signature"], smoke=manifest["config"]["smoke"],
                   complete=not missing, expected_final_fits=len(expected), completed_final_fits=sum(map(len, collected.values())),
                   missing=missing, primary_prediction="raw", primary_metric="macro_f1", participant_summaries=summaries,
                   branch_selection=selections, paired_contrasts=contrast_summaries,
                   interpretation="Five participants; session and seed rows are nested. No window-wise inference or population-superiority claim.")
    write_json(output/"summary.json", summary)
    write_csv(output/"fold_seed_metrics.csv", raw_rows)
    write_csv(output/"session_seed_metrics.csv", session_rows)
    # Average seeds inside each session, leaving participant nesting explicit.
    session_groups = {}
    for row in session_rows:
        key = (row["condition"], row["model"], row["subject"], row["record_id"], row["prediction"])
        session_groups.setdefault(key, {})[row["seed"]] = row
    session_means = []
    for key, rows in sorted(session_groups.items()):
        if set(rows) == set(seeds):
            c, m, s, rid, p = key
            session_means.append(dict(condition=c, model=m, subject=s, record_id=rid, prediction=p,
                                     n_seeds=len(seeds), n_windows=rows[seeds[0]]["n_windows"],
                                     class_counts=rows[seeds[0]]["class_counts"],
                                     **{metric: seed_mean([rows[seed][metric] for seed in seeds]) for metric in SCALAR_METRICS}))
    write_csv(output/"session_seed_means.csv", session_means)
    write_csv(output/"participant_seed_means.csv", participant_rows)
    write_csv(output/"paired_participant_differences.csv", contrasts)
    write_csv(output/"development_selected_branches.csv", selections)
    return summary


def aggregate_sensitivities(root):
    root = Path(root)
    primary_path = root/"primary"/"summary.json"
    if not primary_path.exists():
        return
    primary = json.loads(primary_path.read_text(encoding="utf-8"))
    primary_manifest = json.loads((root/"primary"/"manifest.json").read_text(encoding="utf-8"))
    rows = []
    for name in PROTOCOLS:
        path = root/name/"summary.json"
        if name == "primary" or not path.exists():
            continue
        sensitivity = json.loads(path.read_text(encoding="utf-8"))
        # Only fully completed matrices enter cross-protocol performance contrasts.
        if not primary["complete"] or not sensitivity["complete"]:
            continue
        other_manifest = json.loads((root/name/"manifest.json").read_text(encoding="utf-8"))
        for key in ("version", "code_sha256", "runtime", "source_documents"):
            if primary_manifest[key] != other_manifest[key]:
                raise ValueError(f"Cannot compare {name} against primary: different {key}")
        if [r["sha256"] for r in primary_manifest["inventory"]] != [r["sha256"] for r in other_manifest["inventory"]]:
            raise ValueError("Cannot compare sensitivity matrices from different raw data")
        for key, primary_summary in primary["participant_summaries"].items():
            alternate = sensitivity["participant_summaries"][key]["participant_seed_means"]
            for s, metrics in primary_summary["participant_seed_means"].items():
                for metric in SCALAR_METRICS:
                    a, b = alternate[s][metric], metrics[metric]
                    rows.append(dict(sensitivity=name, comparison=key, subject=int(s), metric=metric,
                                     difference=None if a is None or b is None else a-b))
    # Write even an empty result to avoid retaining a stale earlier comparison.
    write_json(root/"sensitivity_comparisons.json", dict(participant_differences=rows,
        note="Sensitivity minus primary after within-participant seed averaging; duration/step policies change scored windows and class composition."))
    write_csv(root/"sensitivity_participant_differences.csv", rows)


def experiment_plan(configs, args):
    final_per = len(args.models)*len(args.conditions)*len(args.seeds)*len(args.subjects)
    return dict(version=VERSION, action="smoke verification" if args.smoke else "definitive protocol",
                protocols=[asdict(cfg) for cfg in configs], models=args.models, conditions=args.conditions,
                subjects=args.subjects, seeds=args.seeds, final_fits=final_per*len(configs),
                inner_fits=4*final_per*len(configs),
                complete_core="4 models x 5 outer participants x 3 seeds x 2 conditions = 120 final fits + 480 inner fits",
                five_protocol_total="600 final fits + 2400 inner fits; no synthetic EEG or automatic outer-score tuning",
                data_dir=str(Path(args.data_dir).resolve()), output=str(Path(args.output).resolve()))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--plan", action="store_true", help="Print the run plan (default); do not train")
    action.add_argument("--run", action="store_true", help="Execute the selected definitive experiment matrix")
    action.add_argument("--prepare", action="store_true", help="Audit and cache descriptors only")
    action.add_argument("--smoke", action="store_true", help="Two epochs on sparse real windows; verification only")
    action.add_argument("--aggregate", action="store_true", help="Regenerate summaries from saved metrics only")
    parser.add_argument("--protocols", nargs="+", choices=tuple(PROTOCOLS)+("all",), default=["primary"])
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=list(CONDITIONS))
    parser.add_argument("--seeds", nargs="+", type=int, choices=(2026, 2027, 2028))
    parser.add_argument("--subjects", nargs="+", type=int, choices=range(1, 6))
    parser.add_argument("--data-dir", default=str(ROOT/"EEG Data"))
    parser.add_argument("--output", default=str(ROOT/"training_results"))
    parser.add_argument("--cache", default=str(ROOT/"feature_cache"))
    parser.add_argument("--no-visualization", action="store_true", help="Skip automatic HTML/MP4 process illustration")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--resume", action="store_true", help="Skip completed runs with matching frozen manifests")
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error("--threads must be positive")
    args.seeds = args.seeds or ([2026] if args.smoke else [2026, 2027, 2028])
    args.subjects = args.subjects or ([5] if args.smoke else list(range(1, 6)))
    args.protocols = list(PROTOCOLS) if "all" in args.protocols else args.protocols
    for name in ("models", "conditions", "subjects", "seeds", "protocols"):
        if len(getattr(args, name)) != len(set(getattr(args, name))):
            parser.error(f"Duplicate --{name} values")
    configs = [replace(PROTOCOLS[p], smoke=True, epochs=2, seeds=tuple(args.seeds)) if args.smoke else PROTOCOLS[p]
               for p in args.protocols]
    print(json.dumps(jsonable(experiment_plan(configs, args)), indent=2), flush=True)
    if not (args.run or args.smoke or args.prepare or args.aggregate):
        return
    torch.set_num_threads(args.threads)
    device_name = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device_name == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but this PyTorch installation cannot use CUDA")
    device = torch.device(device_name)
    for cfg in configs:
        if args.aggregate:
            output = Path(args.output)/"definitive"/cfg.protocol
            aggregate_protocol(output)
        else:
            output = run_protocol(cfg, args, device)
            if not args.prepare:
                summary = aggregate_protocol(output)
                print(f"Saved {output}; {summary['completed_final_fits']}/{summary['expected_final_fits']} final fits present", flush=True)
                if not args.no_visualization:
                    from classification_visualiser import export_protocol
                    export_protocol(output, max_frames=24 if cfg.smoke else 0)
    if not args.prepare:
        aggregate_sensitivities(Path(args.output)/("smoke" if args.smoke else "definitive"))


if __name__ == "__main__":
    main()
