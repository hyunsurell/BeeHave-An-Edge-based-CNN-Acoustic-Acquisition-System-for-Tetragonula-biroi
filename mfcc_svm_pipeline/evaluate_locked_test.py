#!/usr/bin/env python3
"""One-time locked-test evaluation of the frozen MFCC + SVM."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    auc,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)

from config import (
    FEATURE_CACHE_DIR,
    FINAL_MODEL_DIR,
    TEST_MANIFEST,
    TEST_RESULTS_DIR,
    THRESHOLD_DIR,
)
from mfcc_features import selected_column_indices
from pipeline_common import (
    labels_from_rows,
    load_cache,
    probability_metrics,
    sha256,
    timed_predict_proba,
    verify_manifest,
    write_json,
)
from prepare_features import build_feature_cache


def write_predictions(
    path: Path,
    rows: list[dict[str, str]],
    scores: np.ndarray,
    predictions: np.ndarray,
) -> None:
    fields = [
        "sample_id", "source_collection", "source_group_id", "source_recording_id",
        "true_label", "bee_probability", "predicted_label", "predicted_class", "correct",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader()
        for row, score, prediction in zip(rows, scores, predictions, strict=True):
            true_label = int(row["supervised_label"])
            writer.writerow(
                {
                    "sample_id": row["sample_id"],
                    "source_collection": row.get("source_collection", ""),
                    "source_group_id": row.get("source_group_id", ""),
                    "source_recording_id": row.get("source_recording_id", ""),
                    "true_label": true_label,
                    "bee_probability": f"{float(score):.12g}",
                    "predicted_label": int(prediction),
                    "predicted_class": "bee_present" if prediction else "non_bee",
                    "correct": int(prediction == true_label),
                }
            )


def write_per_source_metrics(
    path: Path,
    rows: list[dict[str, str]],
    labels: np.ndarray,
    predictions: np.ndarray,
) -> None:
    grouped: dict[tuple[str, str], list[int]] = {}
    for index, row in enumerate(rows):
        key = (
            row.get("source_collection", ""),
            row.get("source_group_id", "") or row.get("source_recording_id", ""),
        )
        grouped.setdefault(key, []).append(index)
    records = []
    for (collection, group), indices in sorted(grouped.items()):
        chosen = np.asarray(indices, dtype=np.int64)
        y_true, y_pred = labels[chosen], predictions[chosen]
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        records.append(
            {
                "source_collection": collection,
                "source_group_id": group,
                "samples": len(indices),
                "accuracy": float(np.mean(y_true == y_pred)),
                "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            }
        )
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)


def save_figures(output: Path, labels: np.ndarray, scores: np.ndarray, metrics: dict) -> None:
    matrix = np.asarray([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]])
    figure, axis = plt.subplots(figsize=(6, 5.5))
    image = axis.imshow(matrix, cmap="Blues")
    for row in range(2):
        for column in range(2):
            axis.text(column, row, str(matrix[row, column]), ha="center", va="center", fontsize=14)
    axis.set_xticks([0, 1], ["Non-bee", "Bee"]); axis.set_yticks([0, 1], ["Non-bee", "Bee"])
    axis.set(xlabel="Predicted class", ylabel="True class", title="MFCC+SVM locked-test confusion matrix")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout(); figure.savefig(output / "confusion_matrix.png", dpi=180); plt.close(figure)

    fpr, tpr, _ = roc_curve(labels, scores)
    precision, recall, _ = precision_recall_curve(labels, scores)
    metrics["pr_auc_trapezoidal"] = float(auc(recall, precision))
    figure, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    axes[0].plot(fpr, tpr, label=f"ROC-AUC={metrics['roc_auc']:.6f}")
    axes[0].plot([0, 1], [0, 1], "--", color="gray")
    axes[0].set(xlabel="False-positive rate", ylabel="True-positive rate", title="Locked-test ROC")
    axes[0].legend(); axes[0].grid(alpha=0.25)
    axes[1].plot(recall, precision, label=f"PR-AUC={metrics['pr_auc_trapezoidal']:.6f}")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Locked-test precision-recall")
    axes[1].legend(); axes[1].grid(alpha=0.25)
    figure.tight_layout(); figure.savefig(output / "roc_and_precision_recall_curves.png", dpi=180); plt.close(figure)

    figure, axis = plt.subplots(figsize=(9, 5.5))
    axis.hist(scores[labels == 0], bins=np.linspace(0, 1, 51), alpha=0.7, label="Non-bee")
    axis.hist(scores[labels == 1], bins=np.linspace(0, 1, 51), alpha=0.7, label="Bee")
    axis.axvline(metrics["threshold"], color="black", linestyle="--", label="Frozen threshold")
    axis.set(xlabel="Calibrated bee probability", ylabel="Test samples", title="Locked-test score distribution")
    axis.legend(); figure.tight_layout(); figure.savefig(output / "test_score_distribution.png", dpi=180); plt.close(figure)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=FINAL_MODEL_DIR)
    parser.add_argument("--threshold-dir", type=Path, default=THRESHOLD_DIR)
    parser.add_argument("--cache-dir", type=Path, default=FEATURE_CACHE_DIR)
    parser.add_argument("--output", type=Path, default=TEST_RESULTS_DIR)
    parser.add_argument("--print-config", action="store_true")
    args = parser.parse_args()
    protocol = {
        "stage": "one_time_mfcc_svm_locked_test",
        "test_rows": 2_225,
        "classification_mapping": {"non_bee": 0, "bee_present": 1},
        "decision_rule": "bee_present when calibrated probability >= frozen validation threshold",
        "model_selection_from_test": False,
        "threshold_selection_from_test": False,
        "single_prediction_pass": True,
    }
    if args.print_config:
        print(json.dumps(protocol, indent=2))
        return 0
    if (
        args.model_dir.resolve() != FINAL_MODEL_DIR
        or args.threshold_dir.resolve() != THRESHOLD_DIR
        or args.cache_dir.resolve() != FEATURE_CACHE_DIR
        or args.output.resolve() != TEST_RESULTS_DIR
    ):
        raise SystemExit("Safety refusal: non-canonical locked-test paths")
    if args.output.exists():
        raise SystemExit(f"Safety refusal: locked-test output already exists: {args.output}")
    training = json.loads((args.model_dir / "final_training_complete.json").read_text(encoding="utf-8"))
    threshold_document = json.loads((args.threshold_dir / "selected_threshold.json").read_text(encoding="utf-8"))
    model_path = Path(training["model"])
    if training.get("status") != "complete" or training.get("test_set_used") is not False:
        raise RuntimeError("Final model metadata is invalid")
    if threshold_document.get("status") != "frozen_for_one_time_locked_test_evaluation":
        raise RuntimeError("Threshold was not frozen before locked testing")
    if threshold_document.get("test_set_used") is not False:
        raise RuntimeError("Threshold document improperly indicates test use")
    if sha256(model_path) != training["model_sha256"]:
        raise RuntimeError("Final model hash mismatch")
    if threshold_document["final_model_sha256"] != training["model_sha256"]:
        raise RuntimeError("Threshold belongs to a different model")

    # Opening and featurizing the locked test starts only after all preceding
    # model and threshold integrity gates pass.
    test_rows = verify_manifest(TEST_MANIFEST, "test", allow_test=True)
    x_path, y_path, metadata_path = (
        args.cache_dir / "x_test_mfcc_bank.npy",
        args.cache_dir / "y_test.npy",
        args.cache_dir / "test_cache_metadata.json",
    )
    if not (x_path.exists() and y_path.exists() and metadata_path.exists()):
        feature_metadata = build_feature_cache("test", args.cache_dir, allow_test=True)
    else:
        feature_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    x_test_bank, y_test, _ = load_cache(args.cache_dir, "test")
    if not np.array_equal(y_test, labels_from_rows(test_rows)):
        raise RuntimeError("Test-cache labels do not match manifest order")
    configuration = training["configuration"]
    columns = selected_column_indices(
        int(configuration["n_mfcc"]),
        int(configuration["delta_order"]),
        str(configuration["statistic_set"]),
    )
    x_test = np.asarray(x_test_bank[:, columns], dtype=np.float32)
    model = joblib.load(model_path)
    scores, prediction_seconds = timed_predict_proba(model, x_test)
    threshold = float(threshold_document["selected_threshold"])
    predictions = (scores >= threshold).astype(np.uint8)
    metrics = probability_metrics(y_test, scores, threshold)
    metrics.update(
        {
            "test_samples": len(y_test),
            "test_non_bee": int(np.sum(y_test == 0)),
            "test_bee": int(np.sum(y_test == 1)),
            "single_prediction_pass_seconds": prediction_seconds,
            "mean_model_prediction_milliseconds_per_sample": prediction_seconds / len(y_test) * 1000.0,
            "feature_cache_build_seconds": feature_metadata.get("elapsed_seconds"),
            "model_size_bytes": model_path.stat().st_size,
        }
    )
    args.output.mkdir(parents=True)
    save_figures(args.output, y_test, scores, metrics)
    predictions_path = args.output / "test_predictions.csv"
    write_predictions(predictions_path, test_rows, scores, predictions)
    write_per_source_metrics(args.output / "per_source_metrics.csv", test_rows, y_test, predictions)
    write_json(
        args.output / "classification_report.json",
        classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["non_bee", "bee_present"],
            output_dict=True,
            zero_division=0,
        ),
    )
    write_json(args.output / "test_metrics.json", metrics)
    write_json(args.output / "evaluation_protocol.json", protocol)
    completion = {
        "status": "complete",
        "evaluation_type": "one_time_locked_test",
        "model_sha256": training["model_sha256"],
        "test_manifest_sha256": sha256(TEST_MANIFEST),
        "test_predictions_sha256": sha256(predictions_path),
        "frozen_threshold": threshold,
        "official_metrics": metrics,
        "warning": "Do not retune MFCC, SVM, calibration, or threshold using these test results.",
    }
    write_json(args.output / "locked_test_evaluation_complete.json", completion)
    (args.output / "test_evaluation_report.md").write_text(
        "# MFCC + SVM one-time locked-test evaluation\n\n"
        f"- Threshold: {threshold:.12g}\n"
        f"- Accuracy: {metrics['accuracy']:.9f}\n"
        f"- Balanced accuracy: {metrics['balanced_accuracy']:.9f}\n"
        f"- Precision: {metrics['precision']:.9f}\n"
        f"- Recall/sensitivity: {metrics['recall_sensitivity']:.9f}\n"
        f"- Specificity: {metrics['specificity']:.9f}\n"
        f"- F1: {metrics['f1']:.9f}\n"
        f"- ROC-AUC: {metrics['roc_auc']:.9f}\n"
        f"- PR-AUC: {metrics['pr_auc_average_precision']:.9f}\n"
        f"- TN={metrics['tn']}, FP={metrics['fp']}, FN={metrics['fn']}, TP={metrics['tp']}\n\n"
        "These results must not be used to retune the reported model.\n",
        encoding="utf-8",
    )
    print(json.dumps(completion, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

