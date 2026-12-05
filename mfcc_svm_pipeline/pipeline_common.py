"""Shared integrity, modeling, metrics, and serialization helpers."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy.special import expit
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC

from config import (
    CLASS_MAPPING,
    EXPECTED_CLASS_COUNTS,
    EXPECTED_MANIFEST_SHA256,
    EXPECTED_ROWS,
    EXPERIMENT_SEED,
    GROUPED_CV_FOLDS,
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=False), encoding="utf-8")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def verify_manifest(path: Path, split: str, *, allow_test: bool = False) -> list[dict[str, str]]:
    if split == "test" and not allow_test:
        raise RuntimeError("Safety refusal: the locked test manifest is not permitted in this stage")
    if split not in EXPECTED_ROWS:
        raise ValueError(f"Unknown split: {split}")
    actual_hash = sha256(path)
    if actual_hash != EXPECTED_MANIFEST_SHA256[split]:
        raise RuntimeError(f"{split} manifest SHA-256 mismatch: {actual_hash}")
    rows = read_csv(path)
    labels = np.asarray([int(row["supervised_label"]) for row in rows], dtype=np.uint8)
    if len(rows) != EXPECTED_ROWS[split]:
        raise RuntimeError(f"Expected {EXPECTED_ROWS[split]} {split} rows, found {len(rows)}")
    for label, expected in EXPECTED_CLASS_COUNTS[split].items():
        if int(np.sum(labels == label)) != expected:
            raise RuntimeError(f"Unexpected class count in {split} for label {label}")
    if any(row.get("split") != split for row in rows):
        raise RuntimeError(f"{split} manifest contains rows assigned to another split")
    sample_ids = [row["sample_id"] for row in rows]
    if len(set(sample_ids)) != len(sample_ids):
        raise RuntimeError(f"Duplicate sample IDs found in {split}")
    return rows


def source_groups(rows: list[dict[str, str]]) -> np.ndarray:
    groups = [
        row.get("source_group_id", "").strip()
        or row.get("source_recording_id", "").strip()
        or row["sample_id"]
        for row in rows
    ]
    return np.asarray(groups, dtype=object)


def labels_from_rows(rows: list[dict[str, str]]) -> np.ndarray:
    return np.asarray([int(row["supervised_label"]) for row in rows], dtype=np.uint8)


def cache_paths(cache_dir: Path, split: str) -> tuple[Path, Path, Path]:
    return (
        cache_dir / f"x_{split}_mfcc_bank.npy",
        cache_dir / f"y_{split}.npy",
        cache_dir / f"{split}_cache_metadata.json",
    )


def load_cache(cache_dir: Path, split: str) -> tuple[np.ndarray, np.ndarray, dict]:
    x_path, y_path, metadata_path = cache_paths(cache_dir, split)
    if not x_path.exists() or not y_path.exists() or not metadata_path.exists():
        raise FileNotFoundError(f"Missing {split} cache; run prepare_features.py first")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("manifest_sha256") != EXPECTED_MANIFEST_SHA256[split]:
        raise RuntimeError(f"Stale or incorrect {split} cache metadata")
    x = np.load(x_path, mmap_mode="r")
    y = np.load(y_path, mmap_mode="r")
    if x.shape[0] != EXPECTED_ROWS[split] or y.shape != (EXPECTED_ROWS[split],):
        raise RuntimeError(f"Invalid {split} cache shapes: X={x.shape}, y={y.shape}")
    return x, y, metadata


LINEAR_SVC_MAX_ITER = 50_000


def build_svm_classifier(configuration: dict) -> LinearSVC | SVC:
    kernel = str(configuration["kernel"])
    shared = {
        "C": float(configuration["C"]),
        "class_weight": configuration.get("class_weight"),
        "random_state": EXPERIMENT_SEED,
    }
    if kernel == "linear":
        return LinearSVC(
            **shared,
            dual="auto",
            penalty="l2",
            loss="squared_hinge",
            tol=1e-4,
            max_iter=LINEAR_SVC_MAX_ITER,
        )
    if kernel == "rbf":
        return SVC(
            **shared,
            kernel="rbf",
            gamma=float(configuration["gamma"]),
            cache_size=4096,
            shrinking=True,
            tol=1e-3,
            max_iter=-1,
        )
    raise ValueError(f"Unsupported SVM kernel: {kernel}")


def uncalibrated_pipeline(configuration: dict) -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("svm", build_svm_classifier(configuration)),
        ]
    )


def classifier_diagnostics(model: Pipeline) -> dict[str, Any]:
    classifier = model.named_steps["svm"]
    if isinstance(classifier, LinearSVC):
        iterations = int(np.max(np.atleast_1d(classifier.n_iter_)))
        return {
            "solver": "LinearSVC/LIBLINEAR",
            "kernel": "linear",
            "iterations": iterations,
            "maximum_iterations": LINEAR_SVC_MAX_ITER,
            "converged": iterations < LINEAR_SVC_MAX_ITER,
            "complexity_measure": "nonzero_linear_coefficients",
            "complexity_count": int(np.count_nonzero(classifier.coef_)),
            "support_vectors": None,
        }
    return {
        "solver": "SVC/LIBSVM",
        "kernel": "rbf",
        "iterations": None,
        "maximum_iterations": None,
        "converged": bool(classifier.fit_status_ == 0),
        "complexity_measure": "support_vectors",
        "complexity_count": int(np.sum(classifier.n_support_)),
        "support_vectors": int(np.sum(classifier.n_support_)),
    }


def grouped_cv_splits(
    labels: np.ndarray,
    groups: np.ndarray,
    *,
    folds: int = GROUPED_CV_FOLDS,
    seed: int = EXPERIMENT_SEED,
) -> list[tuple[np.ndarray, np.ndarray]]:
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    dummy = np.zeros((len(labels), 1), dtype=np.uint8)
    splits = list(splitter.split(dummy, labels, groups))
    for train_indices, validation_indices in splits:
        if set(groups[train_indices]) & set(groups[validation_indices]):
            raise RuntimeError("Source-group leakage detected inside grouped CV")
        if set(np.unique(labels[validation_indices])) != {0, 1}:
            raise RuntimeError("A grouped CV fold is missing one class")
    return splits


def calibrated_pipeline(
    configuration: dict,
    labels: np.ndarray,
    groups: np.ndarray,
) -> CalibratedClassifierCV:
    # Precomputed group-safe splits prevent neighboring 3-second clips from the
    # same source recording appearing in both calibration train and holdout data.
    splits = grouped_cv_splits(labels, groups)
    return CalibratedClassifierCV(
        estimator=uncalibrated_pipeline(configuration),
        method="sigmoid",
        cv=splits,
        n_jobs=1,
        ensemble=False,
    )


def decision_metrics(labels: np.ndarray, scores: np.ndarray) -> dict[str, float | int]:
    predictions = (np.asarray(scores) >= 0.0).astype(np.uint8)
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    return {
        "pr_auc_average_precision": float(average_precision_score(labels, scores)),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "accuracy_at_decision_zero": float(accuracy_score(labels, predictions)),
        "balanced_accuracy_at_decision_zero": float(balanced_accuracy_score(labels, predictions)),
        "precision_at_decision_zero": float(precision_score(labels, predictions, zero_division=0)),
        "recall_at_decision_zero": float(recall_score(labels, predictions, zero_division=0)),
        "f1_at_decision_zero": float(f1_score(labels, predictions, zero_division=0)),
        "proxy_log_loss_expit_decision": float(
            log_loss(labels, np.clip(expit(scores), 1e-7, 1 - 1e-7), labels=[0, 1])
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def probability_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> dict[str, float | int]:
    scores = np.asarray(probabilities, dtype=np.float64)
    predictions = (scores >= threshold).astype(np.uint8)
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    sensitivity = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    negative_predictive_value = tn / (tn + fn) if tn + fn else 0.0
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall_sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "matthews_correlation_coefficient": float(matthews_corrcoef(labels, predictions)),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "pr_auc_average_precision": float(average_precision_score(labels, scores)),
        "binary_log_loss": float(
            log_loss(labels, np.clip(scores, 1e-7, 1 - 1e-7), labels=[0, 1])
        ),
        "false_positive_rate": float(1.0 - specificity),
        "false_negative_rate": float(1.0 - sensitivity),
        "negative_predictive_value": float(negative_predictive_value),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "samples": int(len(labels)),
    }


def candidate_thresholds(scores: np.ndarray) -> np.ndarray:
    unique_scores = np.unique(np.asarray(scores, dtype=np.float64))
    midpoints = (
        unique_scores[:-1] + (unique_scores[1:] - unique_scores[:-1]) / 2.0
        if len(unique_scores) > 1
        else np.empty(0, dtype=np.float64)
    )
    return np.unique(np.clip(np.concatenate(([0.0, 0.5, 1.0], midpoints)), 0.0, 1.0))


def evaluate_thresholds(labels: np.ndarray, scores: np.ndarray) -> dict[str, np.ndarray]:
    thresholds = candidate_thresholds(scores)
    negative_scores = np.sort(scores[labels == 0])
    positive_scores = np.sort(scores[labels == 1])
    tn = np.searchsorted(negative_scores, thresholds, side="left").astype(np.int64)
    fn = np.searchsorted(positive_scores, thresholds, side="left").astype(np.int64)
    fp = len(negative_scores) - tn
    tp = len(positive_scores) - fn
    sensitivity = tp / len(positive_scores)
    specificity = tn / len(negative_scores)
    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp, dtype=np.float64), where=(tp + fp) != 0)
    f1 = np.divide(
        2.0 * precision * sensitivity,
        precision + sensitivity,
        out=np.zeros_like(precision),
        where=(precision + sensitivity) != 0,
    )
    unique_scores = np.unique(scores)
    insertion = np.searchsorted(unique_scores, thresholds, side="left")
    left = np.clip(insertion - 1, 0, len(unique_scores) - 1)
    right = np.clip(insertion, 0, len(unique_scores) - 1)
    score_margin = np.minimum(
        np.abs(thresholds - unique_scores[left]),
        np.abs(unique_scores[right] - thresholds),
    )
    return {
        "threshold": thresholds,
        "accuracy": (tp + tn) / (len(positive_scores) + len(negative_scores)),
        "balanced_accuracy": (sensitivity + specificity) / 2.0,
        "precision": precision,
        "recall_sensitivity": sensitivity,
        "specificity": specificity,
        "f1": f1,
        "youden_j": sensitivity + specificity - 1.0,
        "score_margin": score_margin,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def selected_threshold_index(results: dict[str, np.ndarray]) -> int:
    candidates = np.arange(len(results["threshold"]))
    for name, tolerance in (("balanced_accuracy", 1e-12), ("f1", 1e-12), ("score_margin", 1e-15)):
        best = np.max(results[name][candidates])
        candidates = candidates[np.isclose(results[name][candidates], best, atol=tolerance, rtol=0)]
    return int(candidates[0])


def threshold_metric_record(results: dict[str, np.ndarray], index: int) -> dict[str, float | int]:
    names = (
        "threshold", "accuracy", "balanced_accuracy", "precision", "recall_sensitivity",
        "specificity", "f1", "youden_j", "tn", "fp", "fn", "tp",
    )
    record: dict[str, float | int] = {}
    for name in names:
        value = results[name][index].item()
        record[name] = int(value) if name in {"tn", "fp", "fn", "tp"} else float(value)
    record["minimum_score_margin"] = float(results["score_margin"][index])
    return record


def save_joblib_atomic(model: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    joblib.dump(model, temporary, compress=3)
    os.replace(temporary, path)


def timed_predict_proba(model: Any, features: np.ndarray) -> tuple[np.ndarray, float]:
    started = time.perf_counter()
    probabilities = np.asarray(model.predict_proba(features)[:, 1], dtype=np.float64)
    return probabilities, time.perf_counter() - started


def classification_mapping() -> dict[str, int]:
    return dict(CLASS_MAPPING)
