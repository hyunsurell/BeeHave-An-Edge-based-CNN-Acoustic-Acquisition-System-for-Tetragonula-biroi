#!/usr/bin/env python
"""One-time evaluation of the frozen PyTorch model on the locked test set."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    auc,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from audio_features import FeatureConfig, ManifestAudioReader, extract_feature, read_manifest
from pipeline_common import sha256_file, write_json
from pytorch_model import BeeHaveCNN, ModelConfig, keras_equivalent_parameter_count
from run_optuna_search import MemmapBatches


EXPECTED_TEST_MANIFEST = Path(r"E:\BeeHave\dataset\dataset_split_20261003\test_manifest.csv")
EXPECTED_TEST_SHA256 = "9ef2faf2ff622a95eee3967356dd3927b8565bc71160b490840dd5f323b410cc"
EXPECTED_MODEL = Path(r"E:\BeeHave\results\pytorch_final_training_20261004\beehave_pytorch_final.pt")
EXPECTED_THRESHOLD_DOCUMENT = Path(
    r"E:\BeeHave\results\pytorch_threshold_tuning_20261004\selected_threshold.json"
)
EXPECTED_MODEL_SHA256 = "2603ab2c2f78fb20b843511c556e4ad4a6155d1a7d44b7863941d1b353befef5"
EXPECTED_THRESHOLD = 0.59867800775
EXPECTED_ROWS = 2_225
EXPECTED_NEGATIVES = 1_042
EXPECTED_POSITIVES = 1_183
EXPECTED_PARAMETER_COUNT = 183_683
FILTER_NAME = "bandpass_80_7600"


def build_test_cache(rows: list[dict[str, str]], config: FeatureConfig, x_path: Path, y_path: Path) -> None:
    partial_x = x_path.with_name(x_path.stem + ".partial.npy")
    partial_y = y_path.with_name(y_path.stem + ".partial.npy")
    for path in (partial_x, partial_y):
        if path.exists():
            path.unlink()
    x = np.lib.format.open_memmap(
        partial_x,
        mode="w+",
        dtype=np.float16,
        shape=(len(rows), config.image_height, config.image_width, 1),
    )
    y = np.lib.format.open_memmap(partial_y, mode="w+", dtype=np.uint8, shape=(len(rows),))
    with ManifestAudioReader(config) as reader:
        for index, row in enumerate(rows):
            x[index] = extract_feature(
                reader.read(row),
                FILTER_NAME,
                config,
                training=False,
                sample_id=row["sample_id"],
            ).astype(np.float16)
            y[index] = int(row["supervised_label"])
            if (index + 1) % 250 == 0 or index + 1 == len(rows):
                print(f"[locked test] preprocessed {index + 1}/{len(rows)}", flush=True)
    x.flush()
    y.flush()
    del x, y
    partial_x.replace(x_path)
    partial_y.replace(y_path)


@torch.inference_mode()
def predict_once(model: BeeHaveCNN, batches: MemmapBatches, device: torch.device) -> np.ndarray:
    model.eval()
    scores = []
    for inputs, _labels in batches.batches(device):
        scores.append(torch.sigmoid(model(inputs)).cpu().numpy())
    return np.concatenate(scores).astype(np.float64)


def compute_metrics(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    predictions = (scores >= threshold).astype(np.uint8)
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    specificity = tn / (tn + fp)
    false_positive_rate = fp / (fp + tn)
    false_negative_rate = fn / (fn + tp)
    negative_predictive_value = tn / (tn + fn) if tn + fn else 0.0
    clipped = np.clip(np.asarray(scores, dtype=np.float64), 1e-7, 1 - 1e-7)
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall_sensitivity": float(recall_score(labels, predictions, zero_division=0)),
        "specificity": float(specificity),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "matthews_correlation_coefficient": float(matthews_corrcoef(labels, predictions)),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "pr_auc_average_precision": float(average_precision_score(labels, scores)),
        "binary_log_loss": float(log_loss(labels, clipped, labels=[0, 1])),
        "false_positive_rate": float(false_positive_rate),
        "false_negative_rate": float(false_negative_rate),
        "negative_predictive_value": float(negative_predictive_value),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "test_samples": int(len(labels)),
        "test_non_bee": int(np.sum(labels == 0)),
        "test_bee": int(np.sum(labels == 1)),
    }


def write_predictions(path: Path, rows: list[dict[str, str]], scores: np.ndarray, predictions: np.ndarray) -> None:
    fields = [
        "sample_id",
        "source_collection",
        "source_group_id",
        "source_recording_id",
        "true_label",
        "bee_probability",
        "predicted_label",
        "predicted_class",
        "correct",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row, score, prediction in zip(rows, scores, predictions, strict=True):
            true_label = int(row["supervised_label"])
            writer.writerow(
                {
                    "sample_id": row["sample_id"],
                    "source_collection": row.get("source_collection", ""),
                    "source_group_id": row.get("source_group_id", ""),
                    "source_recording_id": row.get("source_recording_id", ""),
                    "true_label": true_label,
                    "bee_probability": f"{float(score):.17g}",
                    "predicted_label": int(prediction),
                    "predicted_class": "bee_present" if prediction else "non_bee",
                    "correct": int(prediction == true_label),
                }
            )


def write_per_source_metrics(path: Path, rows: list[dict[str, str]], labels: np.ndarray, predictions: np.ndarray) -> None:
    groups: dict[tuple[str, str], list[int]] = {}
    for index, row in enumerate(rows):
        collection = row.get("source_collection", "")
        group = row.get("source_group_id", "") or row.get("source_recording_id", "")
        groups.setdefault((collection, group), []).append(index)
    output_rows = []
    for (collection, group), indices in sorted(groups.items()):
        chosen = np.asarray(indices, dtype=np.int64)
        y_true = labels[chosen]
        y_pred = predictions[chosen]
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        output_rows.append(
            {
                "source_collection": collection,
                "source_group_id": group,
                "samples": len(indices),
                "bee_samples": int(np.sum(y_true == 1)),
                "non_bee_samples": int(np.sum(y_true == 0)),
                "accuracy": float(accuracy_score(y_true, y_pred)),
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
            }
        )
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)


def save_confusion_matrix(metrics: dict, path: Path) -> None:
    matrix = np.asarray([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]])
    figure, axis = plt.subplots(figsize=(6, 5.5))
    image = axis.imshow(matrix, cmap="Blues")
    for row in range(2):
        for column in range(2):
            axis.text(column, row, str(matrix[row, column]), ha="center", va="center", fontsize=14)
    axis.set_xticks([0, 1], ["Non-bee", "Bee"])
    axis.set_yticks([0, 1], ["Non-bee", "Bee"])
    axis.set_xlabel("Predicted class")
    axis.set_ylabel("True class")
    axis.set_title(f"PyTorch locked-test confusion matrix (threshold {metrics['threshold']:.10g})")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def save_curves(labels: np.ndarray, scores: np.ndarray, metrics: dict, path: Path) -> None:
    fpr, tpr, _ = roc_curve(labels, scores)
    precision, recall, _ = precision_recall_curve(labels, scores)
    metrics["pr_auc_trapezoidal"] = float(auc(recall, precision))
    figure, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    axes[0].plot(fpr, tpr, label=f"ROC-AUC = {metrics['roc_auc']:.6f}")
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="gray")
    axes[0].set(xlabel="False-positive rate", ylabel="True-positive rate", title="PyTorch locked-test ROC curve")
    axes[0].legend()
    axes[0].grid(alpha=0.25)
    axes[1].plot(recall, precision, label=f"PR-AUC = {metrics['pr_auc_trapezoidal']:.6f}")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="PyTorch locked-test precision-recall curve")
    axes[1].legend()
    axes[1].grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def save_score_distribution(labels: np.ndarray, scores: np.ndarray, threshold: float, path: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    bins = np.linspace(0, 1, 51)
    axes[0].hist(scores[labels == 0], bins=bins, alpha=0.7, label="Non-bee (0)")
    axes[0].hist(scores[labels == 1], bins=bins, alpha=0.7, label="Bee (1)")
    axes[0].axvline(threshold, color="black", linestyle="--", label="Frozen threshold")
    axes[0].set(xlabel="Bee probability", ylabel="Test samples", title="PyTorch locked-test score distribution")
    axes[0].legend()
    clipped = np.clip(np.asarray(scores, dtype=np.float64), 1e-7, 1 - 1e-7)
    logits = np.log(clipped / (1 - clipped))
    threshold_safe = np.clip(float(threshold), 1e-7, 1 - 1e-7)
    threshold_logit = np.log(threshold_safe / (1 - threshold_safe))
    axes[1].hist(logits[labels == 0], bins=50, alpha=0.7, label="Non-bee (0)")
    axes[1].hist(logits[labels == 1], bins=50, alpha=0.7, label="Bee (1)")
    axes[1].axvline(threshold_logit, color="black", linestyle="--")
    axes[1].set(xlabel="Prediction logit", ylabel="Test samples", title="PyTorch locked-test log-odds distribution")
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-manifest", type=Path, default=EXPECTED_TEST_MANIFEST)
    parser.add_argument("--model", type=Path, default=EXPECTED_MODEL)
    parser.add_argument("--threshold-document", type=Path, default=EXPECTED_THRESHOLD_DOCUMENT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    test_manifest = args.test_manifest.resolve()
    model_path = args.model.resolve()
    threshold_path = args.threshold_document.resolve()
    output_dir = args.output.resolve()
    if test_manifest != EXPECTED_TEST_MANIFEST:
        raise SystemExit(f"Safety refusal: expected locked test manifest {EXPECTED_TEST_MANIFEST}")
    if model_path != EXPECTED_MODEL:
        raise SystemExit(f"Safety refusal: expected final model {EXPECTED_MODEL}")
    if threshold_path != EXPECTED_THRESHOLD_DOCUMENT:
        raise SystemExit(f"Safety refusal: expected threshold document {EXPECTED_THRESHOLD_DOCUMENT}")
    if output_dir.exists():
        raise SystemExit(f"Safety refusal: output already exists: {output_dir}")
    if args.batch_size != 32:
        raise SystemExit("Safety refusal: approved evaluation batch size is 32")
    if not torch.cuda.is_available():
        raise SystemExit("Safety refusal: verified CUDA GPU is unavailable")
    if sha256_file(test_manifest) != EXPECTED_TEST_SHA256:
        raise SystemExit("Locked test manifest SHA-256 mismatch")
    if sha256_file(model_path) != EXPECTED_MODEL_SHA256:
        raise SystemExit("Final PyTorch model SHA-256 mismatch")

    threshold_document = json.loads(threshold_path.read_text(encoding="utf-8"))
    threshold = float(threshold_document["selected_threshold"])
    if not np.isclose(threshold, EXPECTED_THRESHOLD, atol=1e-15, rtol=0):
        raise SystemExit("Frozen threshold mismatch")
    if threshold_document.get("status") != "frozen_for_one_time_locked_test_evaluation":
        raise SystemExit("Threshold is not marked frozen")
    if threshold_document.get("test_set_used") is not False:
        raise SystemExit("Threshold document indicates prior test use")
    if threshold_document.get("final_model_sha256") != EXPECTED_MODEL_SHA256:
        raise SystemExit("Threshold document points to a different model")

    test_rows = read_manifest(test_manifest)
    labels = np.asarray([int(row["supervised_label"]) for row in test_rows], dtype=np.uint8)
    if len(test_rows) != EXPECTED_ROWS:
        raise RuntimeError(f"Expected {EXPECTED_ROWS} test rows, found {len(test_rows)}")
    if int(np.sum(labels == 0)) != EXPECTED_NEGATIVES or int(np.sum(labels == 1)) != EXPECTED_POSITIVES:
        raise RuntimeError("Locked-test class counts changed")
    if any(row.get("split") != "test" for row in test_rows):
        raise RuntimeError("Locked manifest contains non-test rows")
    if len({row["sample_id"] for row in test_rows}) != len(test_rows):
        raise RuntimeError("Duplicate sample IDs in locked test manifest")

    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    if checkpoint.get("framework") != "PyTorch" or checkpoint.get("preprocessing") != FILTER_NAME:
        raise RuntimeError("Final checkpoint metadata is invalid")
    feature_config = FeatureConfig()
    if checkpoint.get("feature_config") != feature_config.to_dict():
        raise RuntimeError("Checkpoint feature configuration changed")
    model_config = ModelConfig(**checkpoint["model_config"])
    model = BeeHaveCNN(model_config)
    if keras_equivalent_parameter_count(model) != EXPECTED_PARAMETER_COUNT:
        raise RuntimeError("Final model parameter count changed")
    model.load_state_dict(checkpoint["state_dict"], strict=True)

    output_dir.mkdir(parents=True)
    cache_dir = output_dir / "temporary_test_feature_cache"
    cache_dir.mkdir()
    x_test_path = cache_dir / "x_test.npy"
    y_test_path = cache_dir / "y_test.npy"
    protocol = {
        "evaluation_type": "one_time_pytorch_locked_test",
        "framework": "PyTorch",
        "test_manifest": str(test_manifest),
        "test_manifest_sha256": EXPECTED_TEST_SHA256,
        "model": str(model_path),
        "model_sha256": EXPECTED_MODEL_SHA256,
        "threshold_document": str(threshold_path),
        "frozen_threshold": threshold,
        "classification_mapping": {"non_bee": 0, "bee_present": 1},
        "decision_rule": "bee_present when probability >= frozen threshold",
        "preprocessing": FILTER_NAME,
        "training_augmentation_used": False,
        "expected_test_rows": EXPECTED_ROWS,
        "approved_inference_passes": 1,
        "status": "preprocessing_before_single_inference_pass",
    }
    write_json(output_dir / "evaluation_protocol.json", protocol)
    build_test_cache(test_rows, feature_config, x_test_path, y_test_path)

    device = torch.device("cuda:0")
    model = model.to(device)
    test_batches = MemmapBatches(x_test_path, y_test_path, args.batch_size, False, seed=0)
    try:
        loaded_labels = np.asarray(test_batches.y, dtype=np.uint8)
        if not np.array_equal(labels, loaded_labels):
            raise RuntimeError("Cached test labels do not match manifest order")
        print("Running exactly one frozen PyTorch prediction pass on the locked test set...", flush=True)
        started = time.perf_counter()
        scores = predict_once(model, test_batches, device)
        torch.cuda.synchronize(device)
        inference_seconds = float(time.perf_counter() - started)
        if len(scores) != EXPECTED_ROWS or not np.all(np.isfinite(scores)):
            raise RuntimeError("Invalid locked-test prediction output")
        predictions = (scores >= threshold).astype(np.uint8)

        # Persist raw predictions and core metrics before any visualization.
        predictions_path = output_dir / "test_predictions.csv"
        write_predictions(predictions_path, test_rows, scores, predictions)
        metrics = compute_metrics(labels, scores, threshold)
        metrics["single_prediction_pass_seconds"] = inference_seconds
        metrics["mean_inference_milliseconds_per_sample"] = inference_seconds * 1000.0 / len(labels)
        write_json(output_dir / "test_metrics.json", metrics)
        protocol["status"] = "single_inference_pass_complete"
        protocol["inference_passes_completed"] = 1
        protocol["test_predictions_sha256"] = sha256_file(predictions_path)
        write_json(output_dir / "evaluation_protocol.json", protocol)

        write_json(
            output_dir / "classification_report.json",
            classification_report(
                labels,
                predictions,
                labels=[0, 1],
                target_names=["non_bee", "bee_present"],
                output_dict=True,
                zero_division=0,
            ),
        )
        write_per_source_metrics(output_dir / "per_source_metrics.csv", test_rows, labels, predictions)
        save_curves(labels, scores, metrics, output_dir / "roc_and_precision_recall_curves.png")
        write_json(output_dir / "test_metrics.json", metrics)
        save_confusion_matrix(metrics, output_dir / "confusion_matrix.png")
        save_score_distribution(labels, scores, threshold, output_dir / "test_score_distribution.png")
        report = f"""# BeeHave PyTorch one-time locked-test evaluation

- Frozen threshold: {threshold:.12g}
- Test samples: {len(labels)} ({int(np.sum(labels == 1))} bee, {int(np.sum(labels == 0))} non-bee)
- Accuracy: {metrics['accuracy']:.9f}
- Balanced accuracy: {metrics['balanced_accuracy']:.9f}
- Precision: {metrics['precision']:.9f}
- Recall/sensitivity: {metrics['recall_sensitivity']:.9f}
- Specificity: {metrics['specificity']:.9f}
- F1: {metrics['f1']:.9f}
- Matthews correlation coefficient: {metrics['matthews_correlation_coefficient']:.9f}
- ROC-AUC: {metrics['roc_auc']:.9f}
- PR-AUC (average precision): {metrics['pr_auc_average_precision']:.9f}
- Binary log loss: {metrics['binary_log_loss']:.9f}
- TN={metrics['tn']}, FP={metrics['fp']}, FN={metrics['fn']}, TP={metrics['tp']}

These are the official results of the frozen PyTorch model and threshold on the locked internal test split. They must not be used to retune this reported model.
"""
        (output_dir / "test_evaluation_report.md").write_text(report, encoding="utf-8")
        completion = {
            "status": "complete",
            "evaluation_type": "one_time_pytorch_locked_test",
            "framework": "PyTorch",
            "model_sha256": EXPECTED_MODEL_SHA256,
            "test_manifest_sha256": EXPECTED_TEST_SHA256,
            "test_predictions_sha256": sha256_file(predictions_path),
            "frozen_threshold": threshold,
            "test_rows": len(labels),
            "inference_passes_completed": 1,
            "official_metrics": metrics,
            "warning": "Do not retune the model, preprocessing, or threshold using these test results.",
        }
        write_json(output_dir / "locked_test_evaluation_complete.json", completion)
        shutil.copy2(Path(__file__).resolve(), output_dir / "evaluate_locked_test.py")
        print(json.dumps(completion, indent=2), flush=True)
    finally:
        test_batches.close()
        del model, test_batches
        torch.cuda.empty_cache()
    shutil.rmtree(cache_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
