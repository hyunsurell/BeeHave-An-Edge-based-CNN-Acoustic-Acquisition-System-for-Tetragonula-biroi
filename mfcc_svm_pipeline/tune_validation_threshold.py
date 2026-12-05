#!/usr/bin/env python3
"""Tune and freeze the MFCC + SVM threshold using validation data only."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import auc, precision_recall_curve, roc_curve

from config import FINAL_MODEL_DIR, THRESHOLD_BOOTSTRAPS, THRESHOLD_DIR
from pipeline_common import (
    candidate_thresholds,
    evaluate_thresholds,
    read_csv,
    selected_threshold_index,
    sha256,
    threshold_metric_record,
    write_json,
)


BOOTSTRAP_SEED = 20_261_006


def bootstrap_thresholds(
    labels: np.ndarray,
    scores: np.ndarray,
    iterations: int,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    negative = np.flatnonzero(labels == 0)
    positive = np.flatnonzero(labels == 1)
    selected = np.empty(iterations, dtype=np.float64)
    for iteration in range(iterations):
        indices = np.concatenate(
            (
                rng.choice(negative, size=len(negative), replace=True),
                rng.choice(positive, size=len(positive), replace=True),
            )
        )
        results = evaluate_thresholds(labels[indices], scores[indices])
        selected[iteration] = results["threshold"][selected_threshold_index(results)]
    return selected


def save_figures(
    output: Path,
    labels: np.ndarray,
    scores: np.ndarray,
    results: dict[str, np.ndarray],
    chosen: dict,
    bootstrap: np.ndarray,
) -> dict[str, float]:
    matrix = np.asarray([[chosen["tn"], chosen["fp"]], [chosen["fn"], chosen["tp"]]])
    figure, axis = plt.subplots(figsize=(6, 5.5))
    image = axis.imshow(matrix, cmap="Blues")
    for row in range(2):
        for column in range(2):
            axis.text(column, row, str(matrix[row, column]), ha="center", va="center", fontsize=14)
    axis.set_xticks([0, 1], ["Non-bee", "Bee"])
    axis.set_yticks([0, 1], ["Non-bee", "Bee"])
    axis.set_xlabel("Predicted class")
    axis.set_ylabel("True class")
    axis.set_title(f"MFCC+SVM validation matrix (threshold {chosen['threshold']:.6g})")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    figure.savefig(output / "confusion_matrix_selected_threshold.png", dpi=180)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(11, 6))
    for key, label in (
        ("balanced_accuracy", "Balanced accuracy"),
        ("precision", "Precision"),
        ("recall_sensitivity", "Recall/sensitivity"),
        ("specificity", "Specificity"),
        ("f1", "F1"),
    ):
        axis.plot(results["threshold"], results[key], label=label)
    axis.axvline(chosen["threshold"], color="black", linestyle="--", label="Selected")
    axis.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="Bee threshold", ylabel="Validation metric")
    axis.set_title("MFCC+SVM validation threshold analysis")
    axis.grid(alpha=0.25)
    axis.legend(loc="lower center", ncol=3)
    figure.tight_layout()
    figure.savefig(output / "threshold_metrics.png", dpi=180)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(9, 5.5))
    axis.hist(scores[labels == 0], bins=np.linspace(0, 1, 51), alpha=0.7, label="Non-bee")
    axis.hist(scores[labels == 1], bins=np.linspace(0, 1, 51), alpha=0.7, label="Bee")
    axis.axvline(chosen["threshold"], color="black", linestyle="--", label="Selected")
    axis.set(xlabel="Calibrated bee probability", ylabel="Validation samples")
    axis.set_title("MFCC+SVM validation probability distribution")
    axis.legend()
    figure.tight_layout()
    figure.savefig(output / "validation_score_distribution.png", dpi=180)
    plt.close(figure)

    fpr, tpr, _ = roc_curve(labels, scores)
    precision, recall, _ = precision_recall_curve(labels, scores)
    areas = {"roc_auc_trapezoidal": float(auc(fpr, tpr)), "pr_auc_trapezoidal": float(auc(recall, precision))}
    figure, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    axes[0].plot(fpr, tpr, label=f"AUC={areas['roc_auc_trapezoidal']:.6f}")
    axes[0].plot([0, 1], [0, 1], "--", color="gray")
    axes[0].set(xlabel="False-positive rate", ylabel="True-positive rate", title="Validation ROC")
    axes[0].legend(); axes[0].grid(alpha=0.25)
    axes[1].plot(recall, precision, label=f"AUC={areas['pr_auc_trapezoidal']:.6f}")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Validation precision-recall")
    axes[1].legend(); axes[1].grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(output / "roc_and_precision_recall_curves.png", dpi=180)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(9, 5.5))
    axis.hist(bootstrap, bins=40, alpha=0.8)
    axis.axvline(chosen["threshold"], color="black", linestyle="--", label="Full validation")
    axis.set(xlabel="Selected threshold", ylabel="Bootstrap iterations")
    axis.set_title("Stratified bootstrap threshold stability")
    axis.legend()
    figure.tight_layout()
    figure.savefig(output / "bootstrap_threshold_distribution.png", dpi=180)
    plt.close(figure)
    return areas


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--final-dir", type=Path, default=FINAL_MODEL_DIR)
    parser.add_argument("--output", type=Path, default=THRESHOLD_DIR)
    parser.add_argument("--bootstrap-iterations", type=int, default=THRESHOLD_BOOTSTRAPS)
    parser.add_argument("--print-config", action="store_true")
    args = parser.parse_args()
    protocol = {
        "stage": "validation_only_threshold_tuning",
        "classification_mapping": {"non_bee": 0, "bee_present": 1},
        "decision_rule": "bee_present when calibrated probability >= threshold",
        "selection_rule": "maximum balanced accuracy, then F1, then maximum score margin; lower threshold breaks exact ties",
        "bootstrap": "2000 class-stratified validation resamples, matching the CNN procedure",
        "test_set_used": False,
    }
    if args.print_config:
        print(json.dumps(protocol, indent=2))
        return 0
    if args.final_dir.resolve() != FINAL_MODEL_DIR or args.output.resolve() != THRESHOLD_DIR:
        raise SystemExit("Safety refusal: non-canonical final-model or threshold path")
    if args.bootstrap_iterations != THRESHOLD_BOOTSTRAPS:
        raise SystemExit("Safety refusal: exactly 2000 bootstrap iterations are required")
    if args.output.exists():
        raise SystemExit(f"Safety refusal: threshold output already exists: {args.output}")
    completion_path = args.final_dir / "final_training_complete.json"
    completion = json.loads(completion_path.read_text(encoding="utf-8"))
    model_path = Path(completion["model"])
    if completion.get("status") != "complete" or completion.get("test_set_used") is not False:
        raise RuntimeError("Final SVM training is incomplete or invalid")
    if sha256(model_path) != completion["model_sha256"]:
        raise RuntimeError("Final SVM model hash mismatch")
    predictions_path = args.final_dir / "validation_predictions.csv"
    if sha256(predictions_path) != completion["validation_predictions_sha256"]:
        raise RuntimeError("Validation-prediction hash mismatch")
    rows = read_csv(predictions_path)
    labels = np.asarray([int(row["true_label"]) for row in rows], dtype=np.uint8)
    scores = np.asarray([float(row["bee_probability"]) for row in rows], dtype=np.float64)
    if len(rows) != 2_255 or int(np.sum(labels == 0)) != 1_055 or int(np.sum(labels == 1)) != 1_200:
        raise RuntimeError("Validation predictions do not match the frozen split")
    if not np.all(np.isfinite(scores)) or np.any((scores < 0) | (scores > 1)):
        raise RuntimeError("Invalid calibrated probabilities")

    results = evaluate_thresholds(labels, scores)
    chosen_index = selected_threshold_index(results)
    chosen = threshold_metric_record(results, chosen_index)
    default_matches = np.flatnonzero(np.isclose(results["threshold"], 0.5, atol=1e-15, rtol=0))
    default = threshold_metric_record(results, int(default_matches[0]))
    bootstrap = bootstrap_thresholds(labels, scores, args.bootstrap_iterations, BOOTSTRAP_SEED)
    args.output.mkdir(parents=True)
    with (args.output / "all_threshold_metrics.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        names = list(results)
        writer = csv.writer(handle); writer.writerow(names)
        for index in range(len(results["threshold"])):
            writer.writerow([results[name][index].item() for name in names])
    with (args.output / "bootstrap_thresholds.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle); writer.writerow(["iteration", "threshold"])
        writer.writerows((index + 1, value) for index, value in enumerate(bootstrap))
    areas = save_figures(args.output, labels, scores, results, chosen, bootstrap)
    max_non_bee = float(np.max(scores[labels == 0]))
    min_bee = float(np.min(scores[labels == 1]))
    document = {
        **protocol,
        "selected_threshold": chosen["threshold"],
        "selected_validation_metrics": chosen,
        "default_threshold_0_5_metrics": default,
        "score_separation": {
            "maximum_non_bee_probability": max_non_bee,
            "minimum_bee_probability": min_bee,
            "separation_gap": min_bee - max_non_bee,
        },
        "bootstrap_stability": {
            "iterations": args.bootstrap_iterations,
            "seed": BOOTSTRAP_SEED,
            "median": float(np.median(bootstrap)),
            "mean": float(np.mean(bootstrap)),
            "standard_deviation": float(np.std(bootstrap)),
            "percentile_2_5": float(np.percentile(bootstrap, 2.5)),
            "percentile_97_5": float(np.percentile(bootstrap, 97.5)),
        },
        "curve_areas": areas,
        "validation_rows": len(rows),
        "validation_predictions_sha256": sha256(predictions_path),
        "final_model_sha256": sha256(model_path),
        "status": "frozen_for_one_time_locked_test_evaluation",
        "warning": "Do not alter this threshold after inspecting locked-test results.",
    }
    write_json(args.output / "threshold_protocol.json", protocol)
    write_json(args.output / "selected_threshold.json", document)
    (args.output / "threshold_report.md").write_text(
        "# MFCC + SVM validation-only threshold tuning\n\n"
        f"- Selected threshold: {chosen['threshold']:.12g}\n"
        f"- Balanced accuracy: {chosen['balanced_accuracy']:.9f}\n"
        f"- F1: {chosen['f1']:.9f}\n"
        f"- FP={chosen['fp']}, FN={chosen['fn']}\n"
        f"- Validation samples: {len(rows)}\n"
        "- Locked test used: No\n\n"
        "The threshold is frozen and must not be retuned using the locked test.\n",
        encoding="utf-8",
    )
    print(json.dumps(document, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

