#!/usr/bin/env python3
"""Fit and calibrate the selected MFCC + SVM using training data only."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from config import (
    CONFIRMATION_DIR,
    FEATURE_CACHE_DIR,
    FINAL_MODEL_DIR,
    TRAIN_MANIFEST,
    VALIDATION_MANIFEST,
)
from mfcc_features import selected_column_indices, selected_feature_names
from pipeline_common import (
    calibrated_pipeline,
    classifier_diagnostics,
    labels_from_rows,
    load_cache,
    probability_metrics,
    read_csv,
    save_joblib_atomic,
    sha256,
    source_groups,
    timed_predict_proba,
    write_json,
)


def write_validation_predictions(
    path: Path,
    rows: list[dict[str, str]],
    probabilities: np.ndarray,
) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["sample_id", "source_group_id", "true_label", "bee_probability"],
        )
        writer.writeheader()
        for row, probability in zip(rows, probabilities, strict=True):
            writer.writerow(
                {
                    "sample_id": row["sample_id"],
                    "source_group_id": row.get("source_group_id", ""),
                    "true_label": int(row["supervised_label"]),
                    "bee_probability": f"{float(probability):.12g}",
                }
            )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--selection",
        type=Path,
        default=CONFIRMATION_DIR / "selected_configuration.json",
    )
    parser.add_argument("--cache-dir", type=Path, default=FEATURE_CACHE_DIR)
    parser.add_argument("--output", type=Path, default=FINAL_MODEL_DIR)
    parser.add_argument("--print-config", action="store_true")
    args = parser.parse_args()
    protocol = {
        "stage": "final_mfcc_svm_training",
        "fit_data": "training split only",
        "feature_scaling": "StandardScaler inside every fit fold",
        "probability_calibration": "sigmoid/Platt calibration from 5-fold StratifiedGroupKFold out-of-fold training scores",
        "calibration_group": "source_group_id",
        "validation_role": "prediction and later threshold selection only; not fitted",
        "test_set_used": False,
        "not_applicable": [
            "epochs", "early stopping", "optimizer", "learning-rate scheduler",
        ],
    }
    if args.print_config:
        selection = json.loads(args.selection.read_text(encoding="utf-8")) if args.selection.exists() else None
        print(json.dumps({"protocol": protocol, "selection": selection}, indent=2))
        return 0
    if args.selection.resolve() != (CONFIRMATION_DIR / "selected_configuration.json"):
        raise SystemExit("Safety refusal: unexpected configuration selection")
    if args.cache_dir.resolve() != FEATURE_CACHE_DIR or args.output.resolve() != FINAL_MODEL_DIR:
        raise SystemExit("Safety refusal: non-canonical cache or output path")
    if args.output.exists():
        raise SystemExit(f"Safety refusal: final-model output already exists: {args.output}")
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    if selection.get("status") != "complete" or selection.get("test_set_used") is not False:
        raise RuntimeError("Candidate confirmation is incomplete or invalid")
    configuration = selection["selected_configuration"]
    columns = selected_column_indices(
        int(configuration["n_mfcc"]),
        int(configuration["delta_order"]),
        str(configuration["statistic_set"]),
    )
    train_rows = read_csv(TRAIN_MANIFEST)
    validation_rows = read_csv(VALIDATION_MANIFEST)
    groups = source_groups(train_rows)
    x_train_bank, y_train, _ = load_cache(args.cache_dir, "train")
    x_validation_bank, y_validation, _ = load_cache(args.cache_dir, "validation")
    if not np.array_equal(y_train, labels_from_rows(train_rows)):
        raise RuntimeError("Training labels do not match manifest order")
    if not np.array_equal(y_validation, labels_from_rows(validation_rows)):
        raise RuntimeError("Validation labels do not match manifest order")
    x_train = np.asarray(x_train_bank[:, columns], dtype=np.float32)
    x_validation = np.asarray(x_validation_bank[:, columns], dtype=np.float32)
    model = calibrated_pipeline(configuration, y_train, groups)
    started = time.perf_counter()
    model.fit(x_train, y_train)
    fit_seconds = time.perf_counter() - started
    probabilities, prediction_seconds = timed_predict_proba(model, x_validation)
    metrics = probability_metrics(y_validation, probabilities, 0.5)

    args.output.mkdir(parents=True)
    model_path = args.output / "beehave_mfcc_svm_final.joblib"
    save_joblib_atomic(model, model_path)
    predictions_path = args.output / "validation_predictions.csv"
    write_validation_predictions(predictions_path, validation_rows, probabilities)
    calibrated = model.calibrated_classifiers_[0]
    fitted_pipeline = calibrated.estimator
    diagnostics = classifier_diagnostics(fitted_pipeline)
    if not diagnostics["converged"]:
        raise RuntimeError("Frozen final SVM did not converge")
    metadata = {
        "status": "complete",
        "model_role": "frozen MFCC+SVM candidate before validation-only threshold tuning",
        "algorithm": "RBF or linear C-Support Vector Classification selected by validation and grouped confirmation",
        "configuration": configuration,
        "selected_source_optuna_trial": selection["selected_source_optuna_trial"],
        "feature_dimension": int(len(columns)),
        "selected_feature_names": selected_feature_names(
            int(configuration["n_mfcc"]),
            int(configuration["delta_order"]),
            str(configuration["statistic_set"]),
        ),
        "classifier_diagnostics": diagnostics,
        "training_rows": len(y_train),
        "validation_rows": len(y_validation),
        "fit_seconds": fit_seconds,
        "validation_prediction_seconds": prediction_seconds,
        "validation_mean_model_prediction_ms_per_sample": prediction_seconds / len(y_validation) * 1000.0,
        "validation_metrics_at_temporary_threshold_0_5": metrics,
        "model": str(model_path),
        "model_sha256": sha256(model_path),
        "model_size_bytes": model_path.stat().st_size,
        "validation_predictions": str(predictions_path),
        "validation_predictions_sha256": sha256(predictions_path),
        "train_manifest_sha256": sha256(TRAIN_MANIFEST),
        "validation_manifest_sha256": sha256(VALIDATION_MANIFEST),
        "probability_calibration": protocol["probability_calibration"],
        "test_set_used": False,
        "next_stage": "validation-only threshold tuning using the same decision rule as both CNNs",
    }
    write_json(args.output / "training_protocol.json", protocol)
    write_json(args.output / "final_training_complete.json", metadata)
    print(json.dumps(metadata, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
