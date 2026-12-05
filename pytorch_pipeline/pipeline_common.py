"""Shared safeguards and utilities for the BeeHave PyTorch experiment."""

from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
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


SEED = 20261003
FINAL_SEED = 20261007
SPLIT_DIR = Path(r"E:\BeeHave\dataset\dataset_split_20261003")
TRAIN_MANIFEST = SPLIT_DIR / "train_manifest.csv"
VALIDATION_MANIFEST = SPLIT_DIR / "validation_manifest.csv"
TEST_MANIFEST = SPLIT_DIR / "test_manifest.csv"
EXPECTED_COUNTS = {
    "train": {"rows": 11094, "non_bee": 5190, "bee": 5904},
    "validation": {"rows": 2255, "non_bee": 1055, "bee": 1200},
    "test": {"rows": 2225, "non_bee": 1042, "bee": 1183},
}
EXPECTED_HASHES = {
    "train": "87590249eba9e8a906e6416c38b74207e2dc8a97fb0e4cef75b1acff910d55f5",
    "validation": "900f1a7114192b67daf0206c9640c28d7d5da36013a02cb1c62709d2a63c3841",
    "test": "9ef2faf2ff622a95eee3967356dd3927b8565bc71160b490840dd5f323b410cc",
}
FILTER_NAME = "bandpass_80_7600"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_manifest_hash(split: str, *, allow_test: bool = False) -> str:
    if split == "test" and not allow_test:
        raise RuntimeError("Safety refusal: locked test manifest access was not authorized for this phase")
    paths = {"train": TRAIN_MANIFEST, "validation": VALIDATION_MANIFEST, "test": TEST_MANIFEST}
    observed = sha256_file(paths[split])
    if observed != EXPECTED_HASHES[split]:
        raise RuntimeError(f"{split} manifest SHA-256 mismatch: {observed}")
    return observed


def set_reproducible_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def binary_metrics(labels: np.ndarray, probabilities: np.ndarray, threshold: float = 0.5) -> dict:
    labels = np.asarray(labels, dtype=np.uint8)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    predictions = (probabilities >= threshold).astype(np.uint8)
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall_sensitivity": float(recall_score(labels, predictions, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "matthews_correlation_coefficient": float(matthews_corrcoef(labels, predictions)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "pr_auc_average_precision": float(average_precision_score(labels, probabilities)),
        "binary_log_loss": float(log_loss(labels, np.clip(probabilities, 1e-7, 1 - 1e-7))),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
