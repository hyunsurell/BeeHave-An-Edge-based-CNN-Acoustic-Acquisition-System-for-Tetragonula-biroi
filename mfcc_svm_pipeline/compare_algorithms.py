#!/usr/bin/env python3
"""Paired comparison of both Log-Mel CNNs and the frozen Librosa/scikit-learn SVM."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

from config import (
    COMPARISON_BOOTSTRAPS,
    COMPARISON_DIR,
    PYTORCH_TEST_DIR,
    TEST_RESULTS_DIR,
    TENSORFLOW_TEST_DIR,
)
from pipeline_common import probability_metrics, read_csv, sha256, write_json


MODEL_INPUTS = {
    "TensorFlow/Keras Log-Mel CNN": (
        TENSORFLOW_TEST_DIR / "test_predictions.csv",
        TENSORFLOW_TEST_DIR / "test_metrics.json",
    ),
    "PyTorch Log-Mel CNN": (
        PYTORCH_TEST_DIR / "test_predictions.csv",
        PYTORCH_TEST_DIR / "test_metrics.json",
    ),
    "Librosa MFCC + scikit-learn/LIBSVM SVM": (
        TEST_RESULTS_DIR / "test_predictions.csv",
        TEST_RESULTS_DIR / "test_metrics.json",
    ),
}


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    proportion = successes / total
    denominator = 1.0 + z * z / total
    center = (proportion + z * z / (2.0 * total)) / denominator
    radius = z / denominator * np.sqrt(
        proportion * (1.0 - proportion) / total + z * z / (4.0 * total * total)
    )
    return float(center - radius), float(center + radius)


def normalize_predictions(path: Path) -> dict:
    rows = read_csv(path)
    return {
        "rows": rows,
        "sample_ids": np.asarray([row["sample_id"] for row in rows], dtype=object),
        "groups": np.asarray([row["source_group_id"] for row in rows], dtype=object),
        "labels": np.asarray([int(row["true_label"]) for row in rows], dtype=np.uint8),
        "scores": np.asarray([float(row["bee_probability"]) for row in rows], dtype=np.float64),
        "predictions": np.asarray([int(row["predicted_label"]) for row in rows], dtype=np.uint8),
    }


def paired_cluster_bootstrap(
    labels: np.ndarray,
    groups: np.ndarray,
    predictions_a: np.ndarray,
    predictions_b: np.ndarray,
    iterations: int,
    seed: int,
) -> dict:
    unique_groups, inverse = np.unique(groups, return_inverse=True)
    group_sizes = np.bincount(inverse)
    correct_a = np.bincount(inverse, weights=(predictions_a == labels).astype(float))
    correct_b = np.bincount(inverse, weights=(predictions_b == labels).astype(float))
    rng = np.random.default_rng(seed)
    differences = np.empty(iterations, dtype=np.float64)
    for iteration in range(iterations):
        sampled = rng.integers(0, len(unique_groups), size=len(unique_groups))
        denominator = np.sum(group_sizes[sampled])
        differences[iteration] = (
            np.sum(correct_a[sampled]) - np.sum(correct_b[sampled])
        ) / denominator
    observed = float(np.mean(predictions_a == labels) - np.mean(predictions_b == labels))
    return {
        "method": "paired cluster bootstrap resampling source_group_id",
        "iterations": iterations,
        "clusters": len(unique_groups),
        "observed_accuracy_difference_first_minus_second": observed,
        "bootstrap_mean": float(np.mean(differences)),
        "bootstrap_median": float(np.median(differences)),
        "percentile_95_ci": [float(np.percentile(differences, 2.5)), float(np.percentile(differences, 97.5))],
        "proportion_difference_gt_zero": float(np.mean(differences > 0)),
        "proportion_equal_zero": float(np.mean(differences == 0)),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=COMPARISON_DIR)
    parser.add_argument("--bootstrap-iterations", type=int, default=COMPARISON_BOOTSTRAPS)
    parser.add_argument("--print-config", action="store_true")
    args = parser.parse_args()
    protocol = {
        "comparison": "paired three-model comparison on the identical locked test rows",
        "models": list(MODEL_INPUTS),
        "primary_statistical_comparison": "pairwise exact McNemar tests",
        "dependence_aware_interval": "paired source-group cluster bootstrap accuracy difference",
        "bootstrap_iterations": args.bootstrap_iterations,
        "retuning_from_test": False,
        "new_inference_performed": False,
        "note": "SVM is framework-independent; it is compared against both TensorFlow/Keras and PyTorch CNNs.",
    }
    if args.print_config:
        print(json.dumps(protocol, indent=2))
        return 0
    if args.output.resolve() != COMPARISON_DIR or args.bootstrap_iterations != COMPARISON_BOOTSTRAPS:
        raise SystemExit("Safety refusal: non-canonical comparison configuration")
    if args.output.exists():
        raise SystemExit(f"Safety refusal: comparison output already exists: {args.output}")
    data = {name: normalize_predictions(paths[0]) for name, paths in MODEL_INPUTS.items()}
    reference = data["TensorFlow/Keras Log-Mel CNN"]
    for name, values in data.items():
        if not np.array_equal(values["sample_ids"], reference["sample_ids"]):
            raise RuntimeError(f"Sample order mismatch for {name}")
        if not np.array_equal(values["labels"], reference["labels"]):
            raise RuntimeError(f"True-label mismatch for {name}")
        if not np.array_equal(values["groups"], reference["groups"]):
            raise RuntimeError(f"Source-group mismatch for {name}")
    args.output.mkdir(parents=True)
    write_json(args.output / "comparison_protocol.json", protocol)

    metric_records = []
    metrics_by_model: dict[str, dict] = {}
    for name, (_predictions_path, metrics_path) in MODEL_INPUTS.items():
        frozen = json.loads(metrics_path.read_text(encoding="utf-8"))
        metrics = probability_metrics(
            data[name]["labels"], data[name]["scores"], float(frozen["threshold"])
        )
        metrics_by_model[name] = metrics
        correct = int(metrics["tn"] + metrics["tp"])
        ci_low, ci_high = wilson_interval(correct, len(reference["labels"]))
        metric_records.append(
            {
                "model": name,
                **metrics,
                "accuracy_wilson_95ci_low": float(ci_low),
                "accuracy_wilson_95ci_high": float(ci_high),
            }
        )
    with (args.output / "algorithm_metrics_comparison.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(metric_records[0])); writer.writeheader(); writer.writerows(metric_records)

    pairwise = []
    names = list(MODEL_INPUTS)
    for first_index in range(len(names)):
        for second_index in range(first_index + 1, len(names)):
            first, second = names[first_index], names[second_index]
            correct_first = data[first]["predictions"] == reference["labels"]
            correct_second = data[second]["predictions"] == reference["labels"]
            first_wrong_second_correct = int(np.sum(~correct_first & correct_second))
            first_correct_second_wrong = int(np.sum(correct_first & ~correct_second))
            discordant = first_wrong_second_correct + first_correct_second_wrong
            p_value = float(binomtest(min(first_wrong_second_correct, first_correct_second_wrong), discordant, 0.5).pvalue) if discordant else 1.0
            bootstrap = paired_cluster_bootstrap(
                reference["labels"],
                reference["groups"],
                data[first]["predictions"],
                data[second]["predictions"],
                args.bootstrap_iterations,
                seed=20_261_006 + first_index * 10 + second_index,
            )
            pairwise.append(
                {
                    "first_model": first,
                    "second_model": second,
                    "first_wrong_second_correct": first_wrong_second_correct,
                    "first_correct_second_wrong": first_correct_second_wrong,
                    "discordant_pairs": discordant,
                    "exact_two_sided_mcnemar_p_value": p_value,
                    "reject_equal_error_rates_at_0_05": p_value < 0.05,
                    "cluster_bootstrap": bootstrap,
                }
            )
    write_json(args.output / "pairwise_statistical_comparisons.json", pairwise)

    displayed_metrics = ["accuracy", "balanced_accuracy", "precision", "recall_sensitivity", "specificity", "f1"]
    x = np.arange(len(displayed_metrics)); width = 0.25
    figure, axis = plt.subplots(figsize=(14, 6.5))
    for index, name in enumerate(names):
        values = [metrics_by_model[name][metric] for metric in displayed_metrics]
        axis.bar(x + (index - 1) * width, values, width=width, label=name)
    minimum = min(metrics_by_model[name][metric] for name in names for metric in displayed_metrics)
    axis.set_ylim(max(0.0, minimum - 0.02), 1.005)
    axis.set_xticks(x, [metric.replace("_", " ").title() for metric in displayed_metrics], rotation=15)
    axis.set_ylabel("Score"); axis.set_title("Locked-test classification metrics")
    axis.grid(axis="y", alpha=0.25); axis.legend()
    figure.tight_layout(); figure.savefig(args.output / "classification_metrics_comparison.png", dpi=180); plt.close(figure)

    figure, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    for axis, name in zip(axes, names, strict=True):
        metrics = metrics_by_model[name]
        matrix = np.asarray([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]])
        axis.imshow(matrix, cmap="Blues")
        for row in range(2):
            for column in range(2):
                axis.text(column, row, str(matrix[row, column]), ha="center", va="center", fontsize=13)
        axis.set_xticks([0, 1], ["Non-bee", "Bee"]); axis.set_yticks([0, 1], ["Non-bee", "Bee"])
        axis.set(xlabel="Predicted", ylabel="True", title=name)
    figure.tight_layout(); figure.savefig(args.output / "confusion_matrices_comparison.png", dpi=180); plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    for name in names:
        fpr, tpr, _ = roc_curve(reference["labels"], data[name]["scores"])
        precision, recall, _ = precision_recall_curve(reference["labels"], data[name]["scores"])
        axes[0].plot(fpr, tpr, label=f"{name} ({metrics_by_model[name]['roc_auc']:.6f})")
        axes[1].plot(recall, precision, label=f"{name} ({metrics_by_model[name]['pr_auc_average_precision']:.6f})")
    axes[0].plot([0, 1], [0, 1], "--", color="gray")
    axes[0].set(xlabel="False-positive rate", ylabel="True-positive rate", title="ROC curves")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision-recall curves")
    for axis in axes: axis.grid(alpha=0.25); axis.legend(fontsize=8)
    figure.tight_layout(); figure.savefig(args.output / "roc_pr_comparison.png", dpi=180); plt.close(figure)

    input_hashes = {name: sha256(paths[0]) for name, paths in MODEL_INPUTS.items()}
    summary = {
        "status": "complete",
        "rows": len(reference["labels"]),
        "metrics": metrics_by_model,
        "pairwise_statistics": pairwise,
        "input_prediction_sha256": input_hashes,
        "interpretation_limits": [
            "These results measure performance on the shared internal locked test split, not new-field generalization.",
            "Adjacent clips from the same recording are correlated; cluster-bootstrap intervals are therefore emphasized.",
            "The TensorFlow and PyTorch entries use Log-Mel CNNs; the MFCC pipeline uses Librosa features and scikit-learn SVC backed by LIBSVM.",
            "No hyperparameter or threshold was changed after the MFCC + scikit-learn/LIBSVM SVM test results were opened.",
        ],
    }
    write_json(args.output / "comparison_summary.json", summary)
    report_lines = [
        "# Log-Mel CNN versus Librosa MFCC + scikit-learn/LIBSVM SVM", "",
        "All three frozen models were compared on the same 2,225 locked-test clips and class labels.", "",
        "| Model | Accuracy | Balanced accuracy | Precision | Recall | Specificity | F1 | ROC-AUC | PR-AUC | Errors |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in names:
        metric = metrics_by_model[name]
        report_lines.append(
            f"| {name} | {metric['accuracy']:.6f} | {metric['balanced_accuracy']:.6f} | "
            f"{metric['precision']:.6f} | {metric['recall_sensitivity']:.6f} | "
            f"{metric['specificity']:.6f} | {metric['f1']:.6f} | {metric['roc_auc']:.6f} | "
            f"{metric['pr_auc_average_precision']:.6f} | {metric['fp'] + metric['fn']} |"
        )
    report_lines.extend(
        [
            "", "Pairwise McNemar tests and source-group cluster-bootstrap intervals are stored in "
            "`pairwise_statistical_comparisons.json`. Statistical significance and practical edge-device "
            "cost should be interpreted separately.", "",
            "This internal test comparison does not establish field accuracy under a new microphone, hive, "
            "location, or acoustic environment.",
        ]
    )
    (args.output / "comparison_report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
