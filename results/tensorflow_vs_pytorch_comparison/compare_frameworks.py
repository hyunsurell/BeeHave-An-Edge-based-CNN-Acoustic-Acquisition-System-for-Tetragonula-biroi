#!/usr/bin/env python
"""Compare frozen TensorFlow and PyTorch locked-test outputs without inference."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest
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


TF_DIR = Path(r"E:\BeeHave\results\locked_test_evaluation_20261004")
PT_DIR = Path(r"E:\BeeHave\results\pytorch_locked_test_evaluation_20261004")
TF_PREDICTIONS = TF_DIR / "test_predictions.csv"
PT_PREDICTIONS = PT_DIR / "test_predictions.csv"
TF_METRICS = TF_DIR / "test_metrics.json"
PT_METRICS = PT_DIR / "test_metrics.json"
TF_MODEL = Path(r"E:\BeeHave\results\final_training_rmsprop_scheduler_20261004\beehave_cnn_final.keras")
PT_MODEL = Path(r"E:\BeeHave\results\pytorch_final_training_20261004\beehave_pytorch_final.pt")
TF_TRAINING = Path(r"E:\BeeHave\results\final_training_rmsprop_scheduler_20261004\training_metadata.json")
PT_TRAINING = Path(r"E:\BeeHave\results\pytorch_final_training_20261004\training_metadata.json")
TEST_MANIFEST = Path(r"E:\BeeHave\dataset\dataset_split_20261003\test_manifest.csv")

EXPECTED = {
    "tensorflow_predictions": "8bf73311dc34176dcad0c05f0cc6a7eb7e0600441235fb8495f3674db7b683be",
    "pytorch_predictions": "31fbb56df489dabb8cf0e2eaeb42505d199f951c0a64f2e898240e3979745b05",
    "tensorflow_model": "4c781e2248e01efa997f3084a809a0088ecd8104946275d0e18eb84eb839201b",
    "pytorch_model": "2603ab2c2f78fb20b843511c556e4ad4a6155d1a7d44b7863941d1b353befef5",
    "test_manifest": "9ef2faf2ff622a95eee3967356dd3927b8565bc71160b490840dd5f323b410cc",
}
EXPECTED_ROWS = 2_225
BOOTSTRAP_ITERATIONS = 10_000
BOOTSTRAP_SEED = 20261004


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def read_predictions(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def computed_metrics(labels: np.ndarray, scores: np.ndarray, predictions: np.ndarray) -> dict:
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall_sensitivity": float(recall_score(labels, predictions, zero_division=0)),
        "specificity": float(tn / (tn + fp)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "matthews_correlation_coefficient": float(matthews_corrcoef(labels, predictions)),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "pr_auc_average_precision": float(average_precision_score(labels, scores)),
        "binary_log_loss": float(log_loss(labels, np.clip(scores.astype(np.float64), 1e-7, 1 - 1e-7))),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def assert_close_metrics(name: str, observed: dict, official: dict) -> None:
    for key, value in observed.items():
        if key in {"tn", "fp", "fn", "tp"}:
            if int(official[key]) != value:
                raise RuntimeError(f"{name} official {key} changed")
        else:
            # TensorFlow probabilities were exported with 10 decimal places, so
            # reconstructing log loss from the CSV loses a few final digits.
            absolute_tolerance = 5e-8 if key == "binary_log_loss" else 2e-9
            if np.isclose(float(official[key]), value, atol=absolute_tolerance, rtol=1e-7):
                continue
            raise RuntimeError(f"{name} official {key} changed: {official[key]} != {value}")


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if total == 0:
        return math.nan, math.nan
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return center - half, center + half


def cluster_bootstrap_accuracy_difference(
    tf_correct: np.ndarray,
    pt_correct: np.ndarray,
    groups: np.ndarray,
) -> dict:
    members: dict[str, np.ndarray] = {}
    for group in np.unique(groups):
        members[str(group)] = np.flatnonzero(groups == group)
    names = np.asarray(sorted(members), dtype=object)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    differences = np.empty(BOOTSTRAP_ITERATIONS, dtype=np.float64)
    for iteration in range(BOOTSTRAP_ITERATIONS):
        selected = rng.choice(names, size=len(names), replace=True)
        indices = np.concatenate([members[str(group)] for group in selected])
        differences[iteration] = np.mean(tf_correct[indices]) - np.mean(pt_correct[indices])
    low, high = np.percentile(differences, [2.5, 97.5])
    return {
        "method": "paired cluster bootstrap resampling source_group_id",
        "iterations": BOOTSTRAP_ITERATIONS,
        "seed": BOOTSTRAP_SEED,
        "clusters": int(len(names)),
        "observed_accuracy_difference_tensorflow_minus_pytorch": float(np.mean(tf_correct) - np.mean(pt_correct)),
        "bootstrap_mean": float(np.mean(differences)),
        "bootstrap_median": float(np.median(differences)),
        "percentile_95_ci": [float(low), float(high)],
        "proportion_tensorflow_difference_gt_zero": float(np.mean(differences > 0)),
        "proportion_equal_zero": float(np.mean(differences == 0)),
    }


def write_paired_csv(path: Path, rows: list[dict], tf_scores: np.ndarray, pt_scores: np.ndarray,
                     tf_predictions: np.ndarray, pt_predictions: np.ndarray) -> None:
    fields = [
        "sample_id", "source_collection", "source_group_id", "source_recording_id", "true_label",
        "tensorflow_probability", "tensorflow_prediction", "tensorflow_correct",
        "pytorch_probability", "pytorch_prediction", "pytorch_correct", "paired_outcome",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for index, row in enumerate(rows):
            label = int(row["true_label"])
            tf_ok = int(tf_predictions[index] == label)
            pt_ok = int(pt_predictions[index] == label)
            if tf_ok and pt_ok:
                outcome = "both_correct"
            elif tf_ok:
                outcome = "tensorflow_only_correct"
            elif pt_ok:
                outcome = "pytorch_only_correct"
            else:
                outcome = "both_wrong"
            writer.writerow({
                "sample_id": row["sample_id"],
                "source_collection": row["source_collection"],
                "source_group_id": row["source_group_id"],
                "source_recording_id": row["source_recording_id"],
                "true_label": label,
                "tensorflow_probability": f"{tf_scores[index]:.17g}",
                "tensorflow_prediction": int(tf_predictions[index]),
                "tensorflow_correct": tf_ok,
                "pytorch_probability": f"{pt_scores[index]:.17g}",
                "pytorch_prediction": int(pt_predictions[index]),
                "pytorch_correct": pt_ok,
                "paired_outcome": outcome,
            })


def write_metrics_csv(path: Path, tf: dict, pt: dict, intervals: dict) -> None:
    metric_labels = [
        ("accuracy", "Accuracy"), ("balanced_accuracy", "Balanced accuracy"),
        ("precision", "Precision"), ("recall_sensitivity", "Recall / sensitivity"),
        ("specificity", "Specificity"), ("f1", "F1-score"),
        ("matthews_correlation_coefficient", "Matthews correlation coefficient"),
        ("roc_auc", "ROC-AUC"), ("pr_auc_average_precision", "PR-AUC (average precision)"),
        ("binary_log_loss", "Binary log loss"),
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["metric", "tensorflow", "pytorch", "tensorflow_minus_pytorch", "interpretation"])
        for key, label in metric_labels:
            direction = "higher is better" if key != "binary_log_loss" else "lower is better"
            writer.writerow([label, f"{tf[key]:.12g}", f"{pt[key]:.12g}", f"{tf[key] - pt[key]:.12g}", direction])
        writer.writerow([])
        writer.writerow(["Accuracy 95% Wilson CI", intervals["tensorflow_accuracy"], intervals["pytorch_accuracy"], "", "marginal intervals; paired test is primary"])


def save_metric_plot(tf: dict, pt: dict, path: Path) -> None:
    keys = ["accuracy", "balanced_accuracy", "precision", "recall_sensitivity", "specificity", "f1",
            "matthews_correlation_coefficient", "roc_auc", "pr_auc_average_precision"]
    labels = ["Accuracy", "Balanced\naccuracy", "Precision", "Recall", "Specificity", "F1", "MCC", "ROC-AUC", "PR-AUC"]
    x = np.arange(len(keys))
    width = 0.37
    tf_values = np.asarray([tf[key] * 100 for key in keys])
    pt_values = np.asarray([pt[key] * 100 for key in keys])
    figure, axis = plt.subplots(figsize=(13, 6.5))
    axis.bar(x - width / 2, tf_values, width, label="TensorFlow/Keras", color="#2878B5")
    axis.bar(x + width / 2, pt_values, width, label="PyTorch", color="#D95319")
    lower = max(0.0, min(tf_values.min(), pt_values.min()) - 0.35)
    axis.set_ylim(lower, 100.12)
    axis.set_ylabel("Score (%)")
    axis.set_title("Locked-test metric comparison (zoomed axis)")
    axis.set_xticks(x, labels)
    axis.grid(axis="y", alpha=0.25)
    axis.legend(loc="lower left")
    for index, (left, right) in enumerate(zip(tf_values, pt_values)):
        axis.text(index, max(left, right) + 0.025, f"Δ {left-right:+.3f} pp", ha="center", va="bottom", fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def save_paired_matrix(table: np.ndarray, path: Path) -> None:
    figure, axis = plt.subplots(figsize=(7, 6))
    image = axis.imshow(table, cmap="Blues")
    for row in range(2):
        for column in range(2):
            axis.text(column, row, f"{table[row, column]:,}", ha="center", va="center", fontsize=18,
                      color="white" if table[row, column] > table.max() / 2 else "black")
    axis.set_xticks([0, 1], ["PyTorch wrong", "PyTorch correct"])
    axis.set_yticks([0, 1], ["TensorFlow wrong", "TensorFlow correct"])
    axis.set_title("Paired correctness on the same 2,225 test clips")
    figure.colorbar(image, ax=axis, label="Test clips")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def save_score_plot(labels: np.ndarray, tf_scores: np.ndarray, pt_scores: np.ndarray,
                    tf_predictions: np.ndarray, pt_predictions: np.ndarray, path: Path) -> None:
    epsilon = 1e-7
    tf_logit = np.log(np.clip(tf_scores, epsilon, 1 - epsilon) / (1 - np.clip(tf_scores, epsilon, 1 - epsilon)))
    pt_logit = np.log(np.clip(pt_scores, epsilon, 1 - epsilon) / (1 - np.clip(pt_scores, epsilon, 1 - epsilon)))
    disagreements = tf_predictions != pt_predictions
    figure, axis = plt.subplots(figsize=(8, 7))
    for label, color, name in [(0, "#2878B5", "Non-bee"), (1, "#D95319", "Bee")]:
        mask = (labels == label) & ~disagreements
        axis.scatter(tf_logit[mask], pt_logit[mask], s=13, alpha=0.35, color=color, label=name)
    axis.scatter(tf_logit[disagreements], pt_logit[disagreements], s=85, facecolors="none", edgecolors="black",
                 linewidths=1.6, label=f"Prediction disagreement (n={int(disagreements.sum())}")
    low = min(tf_logit.min(), pt_logit.min())
    high = max(tf_logit.max(), pt_logit.max())
    axis.plot([low, high], [low, high], linestyle="--", color="gray", linewidth=1)
    axis.set(xlabel="TensorFlow prediction logit", ylabel="PyTorch prediction logit",
             title="Paired prediction-score agreement")
    axis.grid(alpha=0.2)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def save_resource_plot(tf_parameters: int, pt_parameters: int, tf_bytes: int, pt_bytes: int, path: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(10, 5))
    names = ["TensorFlow", "PyTorch"]
    colors = ["#2878B5", "#D95319"]
    axes[0].bar(names, [tf_parameters / 1000, pt_parameters / 1000], color=colors)
    axes[0].set(ylabel="Parameters (thousands)", title="Inference-model parameters")
    axes[1].bar(names, [tf_bytes / 1024, pt_bytes / 1024], color=colors)
    axes[1].set(ylabel="Saved artifact size (KiB)", title="Training-format file size")
    for axis in axes:
        axis.grid(axis="y", alpha=0.25)
        for patch in axis.patches:
            axis.text(patch.get_x() + patch.get_width() / 2, patch.get_height(), f"{patch.get_height():.1f}",
                      ha="center", va="bottom")
    figure.suptitle("Model complexity and file-size comparison")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise SystemExit(f"Safety refusal: output already exists: {output}")

    actual_hashes = {
        "tensorflow_predictions": sha256(TF_PREDICTIONS),
        "pytorch_predictions": sha256(PT_PREDICTIONS),
        "tensorflow_model": sha256(TF_MODEL),
        "pytorch_model": sha256(PT_MODEL),
        "test_manifest": sha256(TEST_MANIFEST),
    }
    if actual_hashes != EXPECTED:
        raise RuntimeError(f"Frozen artifact hash mismatch: {actual_hashes}")

    tf_rows = read_predictions(TF_PREDICTIONS)
    pt_rows = read_predictions(PT_PREDICTIONS)
    if len(tf_rows) != EXPECTED_ROWS or len(pt_rows) != EXPECTED_ROWS:
        raise RuntimeError("Unexpected locked-test row count")
    identity_fields = ["sample_id", "source_collection", "source_group_id", "source_recording_id", "true_label"]
    for index, (tf_row, pt_row) in enumerate(zip(tf_rows, pt_rows)):
        if any(tf_row[field] != pt_row[field] for field in identity_fields):
            raise RuntimeError(f"Prediction files are not aligned at row {index + 2}")

    labels = np.asarray([int(row["true_label"]) for row in tf_rows], dtype=np.uint8)
    groups = np.asarray([row["source_group_id"] for row in tf_rows], dtype=object)
    tf_scores = np.asarray([float(row["bee_probability"]) for row in tf_rows], dtype=np.float64)
    pt_scores = np.asarray([float(row["bee_probability"]) for row in pt_rows], dtype=np.float64)
    tf_predictions = np.asarray([int(row["predicted_label"]) for row in tf_rows], dtype=np.uint8)
    pt_predictions = np.asarray([int(row["predicted_label"]) for row in pt_rows], dtype=np.uint8)
    tf_official = read_json(TF_METRICS)
    pt_official = read_json(PT_METRICS)
    if not np.array_equal(tf_predictions, (tf_scores >= float(tf_official["threshold"])).astype(np.uint8)):
        raise RuntimeError("TensorFlow predictions do not match its frozen threshold")
    if not np.array_equal(pt_predictions, (pt_scores >= float(pt_official["threshold"])).astype(np.uint8)):
        raise RuntimeError("PyTorch predictions do not match its frozen threshold")
    tf_computed = computed_metrics(labels, tf_scores, tf_predictions)
    pt_computed = computed_metrics(labels, pt_scores, pt_predictions)
    assert_close_metrics("TensorFlow", tf_computed, tf_official)
    assert_close_metrics("PyTorch", pt_computed, pt_official)

    tf_correct = tf_predictions == labels
    pt_correct = pt_predictions == labels
    paired_table = np.asarray([
        [np.sum(~tf_correct & ~pt_correct), np.sum(~tf_correct & pt_correct)],
        [np.sum(tf_correct & ~pt_correct), np.sum(tf_correct & pt_correct)],
    ], dtype=int)
    tf_only_correct = int(paired_table[1, 0])
    pt_only_correct = int(paired_table[0, 1])
    discordant = tf_only_correct + pt_only_correct
    mcnemar_p = float(binomtest(min(tf_only_correct, pt_only_correct), discordant, 0.5, alternative="two-sided").pvalue) if discordant else 1.0
    mcnemar = {
        "test": "exact two-sided McNemar test using a binomial distribution",
        "null_hypothesis": "TensorFlow and PyTorch have equal probabilities of a correct prediction on paired clips",
        "both_wrong": int(paired_table[0, 0]),
        "tensorflow_wrong_pytorch_correct": pt_only_correct,
        "tensorflow_correct_pytorch_wrong": tf_only_correct,
        "both_correct": int(paired_table[1, 1]),
        "discordant_pairs": discordant,
        "exact_two_sided_p_value": mcnemar_p,
        "alpha": 0.05,
        "reject_equal_error_rates": bool(mcnemar_p < 0.05),
        "interpretation": "No statistically significant difference in paired error rates." if mcnemar_p >= 0.05 else "Statistically significant difference in paired error rates.",
        "assumption_warning": "Three-second clips from the same source recording are correlated. The ordinary McNemar p-value is reported as requested but should not be treated as fully cluster-independent evidence.",
    }
    cluster_bootstrap = cluster_bootstrap_accuracy_difference(tf_correct, pt_correct, groups)

    tf_accuracy_ci = wilson_interval(int(tf_correct.sum()), len(labels))
    pt_accuracy_ci = wilson_interval(int(pt_correct.sum()), len(labels))
    intervals = {
        "tensorflow_accuracy": [float(tf_accuracy_ci[0]), float(tf_accuracy_ci[1])],
        "pytorch_accuracy": [float(pt_accuracy_ci[0]), float(pt_accuracy_ci[1])],
        "note": "Wilson intervals are marginal. McNemar is the direct paired comparison; cluster bootstrap addresses source grouping.",
    }

    tf_training = read_json(TF_TRAINING)
    pt_training = read_json(PT_TRAINING)
    tf_hp = tf_training["hyperparameters"]
    pt_hp = pt_training["hyperparameters"]
    tf_parameters = int(tf_training["validation_metrics_at_temporary_threshold_0_5"]["parameter_count"])
    pt_parameters = int(pt_training["parameter_count_keras_equivalent"])
    tf_trainable = 84_109
    pt_trainable = int(pt_training["trainable_parameter_count"])
    tf_bytes = TF_MODEL.stat().st_size
    pt_bytes = PT_MODEL.stat().st_size

    output.mkdir(parents=True)
    protocol = {
        "comparison_type": "post-hoc paired comparison of two frozen locked-test evaluations",
        "new_model_inference_performed": False,
        "test_set_used_for_retuning": False,
        "rows": EXPECTED_ROWS,
        "classification_mapping": {"non_bee": 0, "bee_present": 1},
        "shared_test_manifest_sha256": EXPECTED["test_manifest"],
        "input_hashes": actual_hashes,
        "tensorFlow_threshold": float(tf_official["threshold"]),
        "pytorch_threshold": float(pt_official["threshold"]),
        "threshold_note": "Each threshold was independently selected and frozen using validation data only.",
    }
    write_json(output / "comparison_protocol.json", protocol)
    write_paired_csv(output / "paired_test_predictions.csv", tf_rows, tf_scores, pt_scores, tf_predictions, pt_predictions)

    disagreements = []
    for index, row in enumerate(tf_rows):
        if not (tf_correct[index] and pt_correct[index]):
            disagreements.append({
                "sample_id": row["sample_id"],
                "source_collection": row["source_collection"],
                "source_group_id": row["source_group_id"],
                "source_recording_id": row["source_recording_id"],
                "true_label": int(labels[index]),
                "tensorflow_probability": float(tf_scores[index]),
                "tensorflow_prediction": int(tf_predictions[index]),
                "tensorflow_correct": int(tf_correct[index]),
                "pytorch_probability": float(pt_scores[index]),
                "pytorch_prediction": int(pt_predictions[index]),
                "pytorch_correct": int(pt_correct[index]),
            })
    with (output / "all_error_cases.csv").open("w", encoding="utf-8", newline="") as handle:
        fields = list(disagreements[0])
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(disagreements)

    write_metrics_csv(output / "framework_metrics_comparison.csv", tf_official, pt_official, intervals)
    write_json(output / "mcnemar_test.json", mcnemar)
    write_json(output / "cluster_bootstrap_accuracy_difference.json", cluster_bootstrap)

    architecture_rows = [
        ["Framework", "TensorFlow/Keras", "PyTorch"],
        ["Frozen threshold", tf_official["threshold"], pt_official["threshold"]],
        ["Convolution filters", "16, 24, 36, 54", "24, 36, 54, 81"],
        ["Dense units", tf_hp["dense_units"], pt_hp["dense_units"]],
        ["Spatial dropout", tf_hp["spatial_dropout"], pt_hp["spatial_dropout"]],
        ["Dense dropout", tf_hp["dropout"], pt_hp["dropout"]],
        ["L2 strength", tf_hp["l2_strength"], pt_hp["l2_strength"]],
        ["Optimizer", tf_hp["optimizer_name"], pt_hp["optimizer_name"]],
        ["Initial learning rate", tf_hp["learning_rate"], pt_hp["learning_rate"]],
        ["Learning-rate scheduler", tf_training["learning_rate_scheduler"]["name"], "None"],
        ["Saved epoch", tf_training["saved_model_epoch"], pt_training["saved_model_epoch"]],
        ["Inference parameters", tf_parameters, pt_parameters],
        ["Trainable parameters", tf_trainable, pt_trainable],
        ["Saved training artifact bytes", tf_bytes, pt_bytes],
    ]
    with (output / "architecture_and_artifact_comparison.csv").open("w", encoding="utf-8", newline="") as handle:
        csv.writer(handle).writerows(architecture_rows)

    save_metric_plot(tf_official, pt_official, output / "locked_test_metrics_comparison.png")
    save_paired_matrix(paired_table, output / "paired_correctness_matrix.png")
    save_score_plot(labels, tf_scores, pt_scores, tf_predictions, pt_predictions, output / "paired_score_agreement.png")
    save_resource_plot(tf_parameters, pt_parameters, tf_bytes, pt_bytes, output / "model_complexity_comparison.png")

    accuracy_delta_pp = (tf_official["accuracy"] - pt_official["accuracy"]) * 100
    report = f"""# TensorFlow/Keras vs PyTorch: formal locked-test comparison

## Comparison design

Both pipelines used the same train/validation/test split, the same 2,225 locked test clips, the same class mapping (non-bee = 0; bee present = 1), and the same audio preprocessing. Each model used its own validation-selected and frozen threshold: {tf_official['threshold']:.10g} for TensorFlow and {pt_official['threshold']:.12g} for PyTorch. This report was generated only from saved predictions; no model inference, threshold tuning, or test-driven retraining was performed.

## Main results

| Metric | TensorFlow/Keras | PyTorch | TensorFlow − PyTorch |
|---|---:|---:|---:|
| Accuracy | {tf_official['accuracy']:.6%} | {pt_official['accuracy']:.6%} | {accuracy_delta_pp:+.6f} percentage points |
| Balanced accuracy | {tf_official['balanced_accuracy']:.6%} | {pt_official['balanced_accuracy']:.6%} | {(tf_official['balanced_accuracy']-pt_official['balanced_accuracy'])*100:+.6f} pp |
| Precision | {tf_official['precision']:.6%} | {pt_official['precision']:.6%} | {(tf_official['precision']-pt_official['precision'])*100:+.6f} pp |
| Recall / sensitivity | {tf_official['recall_sensitivity']:.6%} | {pt_official['recall_sensitivity']:.6%} | {(tf_official['recall_sensitivity']-pt_official['recall_sensitivity'])*100:+.6f} pp |
| Specificity | {tf_official['specificity']:.6%} | {pt_official['specificity']:.6%} | {(tf_official['specificity']-pt_official['specificity'])*100:+.6f} pp |
| F1-score | {tf_official['f1']:.6%} | {pt_official['f1']:.6%} | {(tf_official['f1']-pt_official['f1'])*100:+.6f} pp |
| MCC | {tf_official['matthews_correlation_coefficient']:.9f} | {pt_official['matthews_correlation_coefficient']:.9f} | {tf_official['matthews_correlation_coefficient']-pt_official['matthews_correlation_coefficient']:+.9f} |
| ROC-AUC | {tf_official['roc_auc']:.9f} | {pt_official['roc_auc']:.9f} | {tf_official['roc_auc']-pt_official['roc_auc']:+.9f} |
| PR-AUC | {tf_official['pr_auc_average_precision']:.9f} | {pt_official['pr_auc_average_precision']:.9f} | {tf_official['pr_auc_average_precision']-pt_official['pr_auc_average_precision']:+.9f} |
| Log loss (lower is better) | {tf_official['binary_log_loss']:.9f} | {pt_official['binary_log_loss']:.9f} | {tf_official['binary_log_loss']-pt_official['binary_log_loss']:+.9f} |

TensorFlow made 8 false negatives and no false positives. PyTorch made 10 false negatives and no false positives. Thus, TensorFlow has the higher point estimate, but the absolute accuracy difference is only {accuracy_delta_pp:.6f} percentage points.

## Paired analysis and McNemar test

The models were both correct on {paired_table[1,1]:,} clips and both wrong on {paired_table[0,0]:,}. TensorFlow alone was correct on {tf_only_correct} clips; PyTorch alone was correct on {pt_only_correct}. The exact two-sided McNemar p-value is **{mcnemar_p:.4f}**. At alpha = 0.05, this does not reject equal paired error rates. Therefore, the two-error advantage for TensorFlow is not statistically significant on this test set.

The ordinary McNemar calculation treats paired clips as independent. Consecutive 3-second clips can be correlated within a source recording, and all observed mistakes came from the same bee recording group. The accompanying source-group cluster bootstrap therefore provides a more cautious uncertainty analysis. Its 95% percentile interval for TensorFlow accuracy minus PyTorch accuracy is [{cluster_bootstrap['percentile_95_ci'][0]*100:+.6f}, {cluster_bootstrap['percentile_95_ci'][1]*100:+.6f}] percentage points.

## Complexity and deployment interpretation

The TensorFlow inference model has {tf_parameters:,} parameters, whereas the PyTorch model has {pt_parameters:,} parameters ({pt_parameters/tf_parameters:.2f}× as many). The saved `.keras` file is {tf_bytes/1024:.1f} KiB and the `.pt` file is {pt_bytes/1024:.1f} KiB. These raw file sizes are not a fair Raspberry Pi runtime comparison because the formats store different metadata and neither is necessarily the final deployment representation.

No valid cross-framework latency conclusion is made here. The saved PyTorch evaluation contains a desktop-GPU timing, while the TensorFlow locked evaluation does not contain a matching timing under the same warm-up, batch size, runtime, and device. Raspberry Pi benchmarking should compare deployment-ready formats under identical hardware and preprocessing conditions.

## Conclusion

TensorFlow/Keras has the best numerical locked-test result: two fewer false negatives, slightly higher accuracy/recall/F1/AUC, and lower log loss. However, McNemar's test does not show a statistically significant difference. The scientifically defensible conclusion is that both performed extremely well on the internal locked split, with TensorFlow holding a small, non-significant point-estimate advantage and using fewer parameters.

This experiment compares the **completed optimized pipelines**, not framework engines in isolation. Optuna selected different architectures and the final learning-rate strategies differed. Performance differences therefore cannot be attributed solely to TensorFlow versus PyTorch.
"""
    (output / "framework_comparison_report.md").write_text(report, encoding="utf-8")

    summary = {
        "status": "complete",
        "test_rows": EXPECTED_ROWS,
        "new_inference_performed": False,
        "tensorflow_errors": int((~tf_correct).sum()),
        "pytorch_errors": int((~pt_correct).sum()),
        "prediction_disagreements": int(np.sum(tf_predictions != pt_predictions)),
        "accuracy_difference_tensorflow_minus_pytorch": float(tf_official["accuracy"] - pt_official["accuracy"]),
        "paired_correctness_table": {
            "both_wrong": int(paired_table[0, 0]),
            "tensorflow_wrong_pytorch_correct": pt_only_correct,
            "tensorflow_correct_pytorch_wrong": tf_only_correct,
            "both_correct": int(paired_table[1, 1]),
        },
        "mcnemar_exact_two_sided_p_value": mcnemar_p,
        "mcnemar_significant_at_0_05": bool(mcnemar_p < 0.05),
        "cluster_bootstrap_accuracy_difference": cluster_bootstrap,
        "conclusion": "TensorFlow has a small numerical advantage, but no statistically significant paired accuracy difference was demonstrated.",
        "causal_limitation": "Different optimized architectures and learning-rate strategies mean this compares complete pipelines, not framework engines in isolation.",
    }
    write_json(output / "comparison_summary.json", summary)
    shutil.copy2(Path(__file__).resolve(), output / "compare_frameworks.py")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
