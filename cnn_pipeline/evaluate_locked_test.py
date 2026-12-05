#!/usr/bin/env python3
"""One-time evaluation of the frozen BeeHave model on the locked test set."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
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


EXPECTED_TEST_MANIFEST = Path(r"E:\BeeHave\dataset\dataset_split_20261003\test_manifest.csv")
EXPECTED_TEST_SHA256 = "9ef2faf2ff622a95eee3967356dd3927b8565bc71160b490840dd5f323b410cc"
EXPECTED_MODEL = Path(
    r"E:\BeeHave\results\final_training_rmsprop_scheduler_20261004\beehave_cnn_final.keras"
)
EXPECTED_THRESHOLD_DOCUMENT = Path(
    r"E:\BeeHave\results\threshold_tuning_20261004\selected_threshold.json"
)
EXPECTED_MODEL_SHA256 = "4c781e2248e01efa997f3084a809a0088ecd8104946275d0e18eb84eb839201b"
EXPECTED_THRESHOLD = 0.5075232992
EXPECTED_ROWS = 2_225
EXPECTED_NEGATIVES = 1_042
EXPECTED_POSITIVES = 1_183
FILTER_NAME = "bandpass_80_7600"


class MemmapSequence(tf.keras.utils.PyDataset):
    def __init__(self, x_path: Path, y_path: Path, batch_size: int):
        super().__init__()
        self.x = np.load(x_path, mmap_mode="r")
        self.y = np.load(y_path, mmap_mode="r")
        self.batch_size = batch_size

    def __len__(self) -> int:
        return int(np.ceil(len(self.y) / self.batch_size))

    def __getitem__(self, index: int):
        chosen = slice(index * self.batch_size, (index + 1) * self.batch_size)
        return np.asarray(self.x[chosen], dtype=np.float32), np.asarray(self.y[chosen], dtype=np.float32)

    def close(self) -> None:
        for name in ("x", "y"):
            array = getattr(self, name, None)
            mmap = getattr(array, "_mmap", None)
            if mmap is not None:
                mmap.close()
            setattr(self, name, None)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def build_test_cache(
    rows: list[dict[str, str]],
    config: FeatureConfig,
    x_path: Path,
    y_path: Path,
) -> None:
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
            audio = reader.read(row)
            x[index] = extract_feature(
                audio,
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


def compute_metrics(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    predictions = (scores >= threshold).astype(np.uint8)
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    specificity = tn / (tn + fp)
    false_positive_rate = fp / (fp + tn)
    false_negative_rate = fn / (fn + tp)
    negative_predictive_value = tn / (tn + fn) if tn + fn else 0.0
    clipped = np.clip(scores, 1e-7, 1.0 - 1e-7)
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


def write_predictions(
    path: Path,
    rows: list[dict[str, str]],
    scores: np.ndarray,
    predictions: np.ndarray,
) -> None:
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
                    "bee_probability": f"{float(score):.10f}",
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
    axis.set_title(f"Locked-test confusion matrix (threshold {metrics['threshold']:.10g})")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def save_curves(labels: np.ndarray, scores: np.ndarray, metrics: dict, path: Path) -> None:
    fpr, tpr, _ = roc_curve(labels, scores)
    precision, recall, _ = precision_recall_curve(labels, scores)
    pr_auc_trapezoidal = float(auc(recall, precision))
    metrics["pr_auc_trapezoidal"] = pr_auc_trapezoidal
    figure, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    axes[0].plot(fpr, tpr, label=f"ROC-AUC = {metrics['roc_auc']:.6f}")
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="gray")
    axes[0].set_xlabel("False-positive rate")
    axes[0].set_ylabel("True-positive rate")
    axes[0].set_title("Locked-test ROC curve")
    axes[0].legend()
    axes[0].grid(alpha=0.25)
    axes[1].plot(recall, precision, label=f"PR-AUC = {pr_auc_trapezoidal:.6f}")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Locked-test precision-recall curve")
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
    axes[0].set_xlabel("Bee probability")
    axes[0].set_ylabel("Test samples")
    axes[0].set_title("Locked-test score distribution")
    axes[0].legend()
    # Model outputs are float32, so 1 - 1e-10 rounds back to exactly 1.0.
    # A float32-safe epsilon prevents infinite logits for saturated scores.
    clipped = np.clip(np.asarray(scores, dtype=np.float64), 1e-7, 1 - 1e-7)
    logits = np.log(clipped / (1 - clipped))
    threshold_logit = np.log(threshold / (1 - threshold))
    axes[1].hist(logits[labels == 0], bins=50, alpha=0.7, label="Non-bee (0)")
    axes[1].hist(logits[labels == 1], bins=50, alpha=0.7, label="Bee (1)")
    axes[1].axvline(threshold_logit, color="black", linestyle="--")
    axes[1].set_xlabel("Prediction logit")
    axes[1].set_ylabel("Test samples")
    axes[1].set_title("Locked-test log-odds distribution")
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
        raise SystemExit(f"Safety refusal: expected frozen threshold document {EXPECTED_THRESHOLD_DOCUMENT}")
    if output_dir.exists():
        raise SystemExit(f"Safety refusal: output already exists: {output_dir}")
    if args.batch_size != 32:
        raise SystemExit("Safety refusal: approved evaluation batch size is 32")
    if sha256(test_manifest) != EXPECTED_TEST_SHA256:
        raise SystemExit("Locked test manifest hash mismatch")
    if sha256(model_path) != EXPECTED_MODEL_SHA256:
        raise SystemExit("Final model hash mismatch")
    threshold_document = json.loads(threshold_path.read_text(encoding="utf-8"))
    threshold = float(threshold_document["selected_threshold"])
    if not np.isclose(threshold, EXPECTED_THRESHOLD, atol=1e-15, rtol=0):
        raise SystemExit("Frozen threshold mismatch")
    if threshold_document.get("status") != "frozen_for_one_time_locked_test_evaluation":
        raise SystemExit("Threshold is not marked frozen")
    if threshold_document.get("test_set_used") is not False:
        raise SystemExit("Threshold document unexpectedly indicates prior test use")
    if threshold_document.get("final_model_sha256") != EXPECTED_MODEL_SHA256:
        raise SystemExit("Threshold document points to a different model")

    test_rows = read_manifest(test_manifest)
    labels = np.asarray([int(row["supervised_label"]) for row in test_rows], dtype=np.uint8)
    if len(test_rows) != EXPECTED_ROWS:
        raise RuntimeError(f"Expected {EXPECTED_ROWS} test rows, found {len(test_rows)}")
    if int(np.sum(labels == 0)) != EXPECTED_NEGATIVES or int(np.sum(labels == 1)) != EXPECTED_POSITIVES:
        raise RuntimeError("Locked test class counts differ from the sealed split")
    if any(row.get("split") != "test" for row in test_rows):
        raise RuntimeError("Locked manifest contains non-test rows")
    if len({row["sample_id"] for row in test_rows}) != len(test_rows):
        raise RuntimeError("Duplicate sample IDs in locked test manifest")

    output_dir.mkdir(parents=True)
    cache_dir = output_dir / "temporary_test_feature_cache"
    cache_dir.mkdir()
    x_test_path = cache_dir / "x_test.npy"
    y_test_path = cache_dir / "y_test.npy"
    protocol = {
        "evaluation_type": "one_time_locked_test",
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
    }
    write_json(output_dir / "evaluation_protocol.json", protocol)
    build_test_cache(test_rows, FeatureConfig(), x_test_path, y_test_path)

    model = tf.keras.models.load_model(model_path)
    if model.input_shape != (None, 128, 128, 1):
        raise RuntimeError(f"Unexpected model input shape: {model.input_shape}")
    if model.count_params() != 84_497:
        raise RuntimeError(f"Unexpected parameter count: {model.count_params()}")
    test_sequence = MemmapSequence(x_test_path, y_test_path, args.batch_size)
    try:
        print("Running the single frozen-model prediction pass on the locked test set...", flush=True)
        scores = model.predict(test_sequence, verbose=2).reshape(-1)
        loaded_labels = np.asarray(test_sequence.y, dtype=np.uint8)
        if not np.array_equal(labels, loaded_labels):
            raise RuntimeError("Cached test labels do not match manifest order")
        predictions = (scores >= threshold).astype(np.uint8)
        metrics = compute_metrics(labels, scores, threshold)
        save_curves(labels, scores, metrics, output_dir / "roc_and_precision_recall_curves.png")
        write_json(output_dir / "test_metrics.json", metrics)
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
        predictions_path = output_dir / "test_predictions.csv"
        write_predictions(predictions_path, test_rows, scores, predictions)
        write_per_source_metrics(output_dir / "per_source_metrics.csv", test_rows, labels, predictions)
        save_confusion_matrix(metrics, output_dir / "confusion_matrix.png")
        save_score_distribution(labels, scores, threshold, output_dir / "test_score_distribution.png")
        report = f"""# BeeHave one-time locked-test evaluation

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

These are the official results of the frozen model and threshold on the locked internal test split. The test results must not be used to retune this reported model.
"""
        (output_dir / "test_evaluation_report.md").write_text(report, encoding="utf-8")
        completion = {
            "status": "complete",
            "evaluation_type": "one_time_locked_test",
            "model_sha256": EXPECTED_MODEL_SHA256,
            "test_manifest_sha256": EXPECTED_TEST_SHA256,
            "test_predictions_sha256": sha256(predictions_path),
            "frozen_threshold": threshold,
            "test_rows": len(labels),
            "official_metrics": metrics,
            "warning": "Do not retune the model, preprocessing, or threshold using these test results.",
        }
        write_json(output_dir / "locked_test_evaluation_complete.json", completion)
        shutil.copy2(Path(__file__).resolve(), output_dir / "evaluate_locked_test.py")
        print(json.dumps(completion, indent=2), flush=True)
    finally:
        test_sequence.close()
        del model, test_sequence
        tf.keras.backend.clear_session()
    shutil.rmtree(cache_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
