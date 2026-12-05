#!/usr/bin/env python3
"""Tune and freeze BeeHave's classification threshold using validation scores only."""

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
from sklearn.metrics import (
    auc,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)


EXPECTED_FINAL_DIR = Path(
    r"E:\BeeHave\results\pytorch_final_training_20261004"
)
EXPECTED_PREDICTIONS = EXPECTED_FINAL_DIR / "validation_predictions.csv"
EXPECTED_MODEL = EXPECTED_FINAL_DIR / "beehave_pytorch_final.pt"
EXPECTED_COMPLETION = EXPECTED_FINAL_DIR / "final_training_complete.json"
EXPECTED_ROWS = 2_255
EXPECTED_NEGATIVES = 1_055
EXPECTED_POSITIVES = 1_200
BOOTSTRAP_SEED = 20261004


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_predictions(path: Path) -> tuple[list[dict[str, str]], np.ndarray, np.ndarray]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    labels = np.asarray([int(row["supervised_label"]) for row in rows], dtype=np.uint8)
    scores = np.asarray([float(row["bee_probability"]) for row in rows], dtype=np.float64)
    if len(rows) != EXPECTED_ROWS:
        raise RuntimeError(f"Expected {EXPECTED_ROWS} validation rows, found {len(rows)}")
    if int(np.sum(labels == 0)) != EXPECTED_NEGATIVES or int(np.sum(labels == 1)) != EXPECTED_POSITIVES:
        raise RuntimeError("Validation class counts do not match the sealed development split")
    if not np.all(np.isfinite(scores)) or np.any(scores < 0.0) or np.any(scores > 1.0):
        raise RuntimeError("Validation probabilities must be finite and within [0, 1]")
    if set(np.unique(labels)) != {0, 1}:
        raise RuntimeError("Expected binary labels 0 and 1")
    return rows, labels, scores


def candidate_thresholds(scores: np.ndarray) -> np.ndarray:
    unique_scores = np.unique(scores)
    if len(unique_scores) > 1:
        midpoints = unique_scores[:-1] + (unique_scores[1:] - unique_scores[:-1]) / 2.0
    else:
        midpoints = np.empty(0, dtype=np.float64)
    return np.unique(np.clip(np.concatenate(([0.0, 0.5, 1.0], midpoints)), 0.0, 1.0))


def evaluate_thresholds(labels: np.ndarray, scores: np.ndarray) -> dict[str, np.ndarray]:
    thresholds = candidate_thresholds(scores)
    negative_scores = np.sort(scores[labels == 0])
    positive_scores = np.sort(scores[labels == 1])
    negatives = len(negative_scores)
    positives = len(positive_scores)
    tn = np.searchsorted(negative_scores, thresholds, side="left").astype(np.int64)
    fn = np.searchsorted(positive_scores, thresholds, side="left").astype(np.int64)
    fp = negatives - tn
    tp = positives - fn
    sensitivity = tp / positives
    specificity = tn / negatives
    accuracy = (tp + tn) / (positives + negatives)
    balanced_accuracy = (sensitivity + specificity) / 2.0
    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp, dtype=np.float64), where=(tp + fp) != 0)
    f1 = np.divide(
        2.0 * precision * sensitivity,
        precision + sensitivity,
        out=np.zeros_like(precision),
        where=(precision + sensitivity) != 0,
    )
    youden_j = sensitivity + specificity - 1.0

    unique_scores = np.unique(scores)
    insertion = np.searchsorted(unique_scores, thresholds, side="left")
    left_index = np.clip(insertion - 1, 0, len(unique_scores) - 1)
    right_index = np.clip(insertion, 0, len(unique_scores) - 1)
    left_distance = np.abs(thresholds - unique_scores[left_index])
    right_distance = np.abs(unique_scores[right_index] - thresholds)
    score_margin = np.minimum(left_distance, right_distance)

    return {
        "threshold": thresholds,
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "precision": precision,
        "recall_sensitivity": sensitivity,
        "specificity": specificity,
        "f1": f1,
        "youden_j": youden_j,
        "score_margin": score_margin,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def selected_index(results: dict[str, np.ndarray]) -> int:
    candidates = np.arange(len(results["threshold"]))
    best = np.max(results["balanced_accuracy"])
    candidates = candidates[np.isclose(results["balanced_accuracy"][candidates], best, atol=1e-12, rtol=0)]
    best = np.max(results["f1"][candidates])
    candidates = candidates[np.isclose(results["f1"][candidates], best, atol=1e-12, rtol=0)]
    best = np.max(results["score_margin"][candidates])
    candidates = candidates[np.isclose(results["score_margin"][candidates], best, atol=1e-15, rtol=0)]
    # A residual exact tie is deterministic and recall-conservative because
    # thresholds are ascending and the lower threshold is selected.
    return int(candidates[0])


def metric_record(results: dict[str, np.ndarray], index: int) -> dict[str, float | int]:
    return {
        "threshold": float(results["threshold"][index]),
        "accuracy": float(results["accuracy"][index]),
        "balanced_accuracy": float(results["balanced_accuracy"][index]),
        "precision": float(results["precision"][index]),
        "recall_sensitivity": float(results["recall_sensitivity"][index]),
        "specificity": float(results["specificity"][index]),
        "f1": float(results["f1"][index]),
        "youden_j": float(results["youden_j"][index]),
        "minimum_score_margin": float(results["score_margin"][index]),
        "tn": int(results["tn"][index]),
        "fp": int(results["fp"][index]),
        "fn": int(results["fn"][index]),
        "tp": int(results["tp"][index]),
    }


def find_threshold_index(results: dict[str, np.ndarray], threshold: float) -> int:
    matches = np.flatnonzero(np.isclose(results["threshold"], threshold, atol=1e-15, rtol=0))
    if len(matches) != 1:
        raise RuntimeError(f"Threshold {threshold} was not represented exactly once")
    return int(matches[0])


def write_threshold_table(path: Path, results: dict[str, np.ndarray]) -> None:
    names = list(results)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(names)
        for index in range(len(results["threshold"])):
            writer.writerow([results[name][index].item() for name in names])


def bootstrap_thresholds(
    labels: np.ndarray,
    scores: np.ndarray,
    iterations: int,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    negative_indices = np.flatnonzero(labels == 0)
    positive_indices = np.flatnonzero(labels == 1)
    selected = np.empty(iterations, dtype=np.float64)
    for iteration in range(iterations):
        sampled_indices = np.concatenate(
            (
                rng.choice(negative_indices, size=len(negative_indices), replace=True),
                rng.choice(positive_indices, size=len(positive_indices), replace=True),
            )
        )
        results = evaluate_thresholds(labels[sampled_indices], scores[sampled_indices])
        selected[iteration] = results["threshold"][selected_index(results)]
    return selected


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
    axis.set_title(f"Validation confusion matrix at threshold {metrics['threshold']:.8g}")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def save_threshold_plot(results: dict[str, np.ndarray], selected_threshold: float, path: Path) -> None:
    figure, axis = plt.subplots(figsize=(11, 6))
    for key, label in (
        ("balanced_accuracy", "Balanced accuracy"),
        ("precision", "Precision"),
        ("recall_sensitivity", "Recall/sensitivity"),
        ("specificity", "Specificity"),
        ("f1", "F1"),
    ):
        axis.plot(results["threshold"], results[key], label=label)
    axis.axvline(selected_threshold, color="black", linestyle="--", label="Selected threshold")
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1.02)
    axis.set_xlabel("Bee classification threshold")
    axis.set_ylabel("Validation metric")
    axis.set_title("Validation threshold analysis")
    axis.grid(alpha=0.25)
    axis.legend(loc="lower center", ncol=3)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def save_score_distribution(labels: np.ndarray, scores: np.ndarray, threshold: float, path: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    bins = np.linspace(0, 1, 51)
    axes[0].hist(scores[labels == 0], bins=bins, alpha=0.7, label="Non-bee (0)")
    axes[0].hist(scores[labels == 1], bins=bins, alpha=0.7, label="Bee (1)")
    axes[0].axvline(threshold, color="black", linestyle="--", label="Selected threshold")
    axes[0].set_xlabel("Bee probability")
    axes[0].set_ylabel("Validation samples")
    axes[0].set_title("Probability distribution")
    axes[0].legend()
    # Validation probabilities can be exactly 1.0. Float64-safe clipping
    # prevents infinite logits without changing any classifications.
    clipped = np.clip(np.asarray(scores, dtype=np.float64), 1e-7, 1 - 1e-7)
    logits = np.log(clipped / (1 - clipped))
    threshold_clipped = np.clip(float(threshold), 1e-7, 1 - 1e-7)
    threshold_logit = np.log(threshold_clipped / (1 - threshold_clipped))
    axes[1].hist(logits[labels == 0], bins=50, alpha=0.7, label="Non-bee (0)")
    axes[1].hist(logits[labels == 1], bins=50, alpha=0.7, label="Bee (1)")
    axes[1].axvline(threshold_logit, color="black", linestyle="--")
    axes[1].set_xlabel("Prediction logit")
    axes[1].set_ylabel("Validation samples")
    axes[1].set_title("Log-odds view of score separation")
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def save_roc_pr(labels: np.ndarray, scores: np.ndarray, path: Path) -> dict[str, float]:
    fpr, tpr, _ = roc_curve(labels, scores)
    precision, recall, _ = precision_recall_curve(labels, scores)
    roc_auc = float(auc(fpr, tpr))
    pr_auc = float(auc(recall, precision))
    figure, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    axes[0].plot(fpr, tpr, label=f"ROC-AUC = {roc_auc:.6f}")
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="gray")
    axes[0].set_xlabel("False-positive rate")
    axes[0].set_ylabel("True-positive rate")
    axes[0].set_title("Validation ROC curve")
    axes[0].legend()
    axes[0].grid(alpha=0.25)
    axes[1].plot(recall, precision, label=f"PR-AUC = {pr_auc:.6f}")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Validation precision-recall curve")
    axes[1].legend()
    axes[1].grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)
    return {"roc_auc_trapezoidal": roc_auc, "pr_auc_trapezoidal": pr_auc}


def save_bootstrap_plot(values: np.ndarray, selected: float, path: Path) -> None:
    figure, axis = plt.subplots(figsize=(9, 5.5))
    axis.hist(values, bins=40, alpha=0.8)
    axis.axvline(selected, color="black", linestyle="--", label="Full-validation threshold")
    axis.set_xlabel("Selected threshold")
    axis.set_ylabel("Bootstrap resamples")
    axis.set_title("Stratified bootstrap threshold stability")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, default=EXPECTED_PREDICTIONS)
    parser.add_argument("--model", type=Path, default=EXPECTED_MODEL)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap-iterations", type=int, default=2000)
    args = parser.parse_args()

    predictions_path = args.predictions.resolve()
    model_path = args.model.resolve()
    output_dir = args.output.resolve()
    if predictions_path != EXPECTED_PREDICTIONS:
        raise SystemExit(f"Safety refusal: expected validation predictions {EXPECTED_PREDICTIONS}")
    if model_path != EXPECTED_MODEL:
        raise SystemExit(f"Safety refusal: expected final model {EXPECTED_MODEL}")
    if args.bootstrap_iterations != 2000:
        raise SystemExit("Safety refusal: approved procedure requires exactly 2000 bootstrap iterations")
    if output_dir.exists():
        raise SystemExit(f"Safety refusal: output already exists: {output_dir}")
    output_dir.mkdir(parents=True)

    completion = json.loads(EXPECTED_COMPLETION.read_text(encoding="utf-8"))
    observed_predictions_hash = sha256(predictions_path)
    observed_model_hash = sha256(model_path)
    if completion.get("status") != "complete" or completion.get("test_set_used") is not False:
        raise RuntimeError("Final PyTorch training completion artifact is invalid")
    if observed_predictions_hash != completion.get("validation_predictions_sha256"):
        raise RuntimeError("Validation predictions SHA-256 does not match final training")
    if observed_model_hash != completion.get("model_sha256"):
        raise RuntimeError("Final model SHA-256 does not match final training")

    _rows, labels, scores = load_predictions(predictions_path)
    results = evaluate_thresholds(labels, scores)
    chosen_index = selected_index(results)
    chosen = metric_record(results, chosen_index)
    default = metric_record(results, find_threshold_index(results, 0.5))
    write_threshold_table(output_dir / "all_threshold_metrics.csv", results)

    bootstrap = bootstrap_thresholds(
        labels,
        scores,
        iterations=args.bootstrap_iterations,
        seed=BOOTSTRAP_SEED,
    )
    bootstrap_summary = {
        "iterations": args.bootstrap_iterations,
        "seed": BOOTSTRAP_SEED,
        "median": float(np.median(bootstrap)),
        "mean": float(np.mean(bootstrap)),
        "standard_deviation": float(np.std(bootstrap, ddof=0)),
        "percentile_2_5": float(np.percentile(bootstrap, 2.5)),
        "percentile_97_5": float(np.percentile(bootstrap, 97.5)),
        "minimum": float(np.min(bootstrap)),
        "maximum": float(np.max(bootstrap)),
    }
    with (output_dir / "bootstrap_thresholds.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["iteration", "threshold"])
        writer.writerows((index + 1, value) for index, value in enumerate(bootstrap))

    max_non_bee = float(np.max(scores[labels == 0]))
    min_bee = float(np.min(scores[labels == 1]))
    separation = {
        "maximum_non_bee_probability": max_non_bee,
        "minimum_bee_probability": min_bee,
        "perfect_separation_gap": float(min_bee - max_non_bee),
        "default_0_5_inside_gap": bool(max_non_bee < 0.5 <= min_bee),
        "selected_threshold_inside_gap": bool(max_non_bee < chosen["threshold"] <= min_bee),
    }
    curves = save_roc_pr(labels, scores, output_dir / "roc_and_precision_recall_curves.png")
    save_confusion_matrix(chosen, output_dir / "confusion_matrix_selected_threshold.png")
    save_threshold_plot(results, chosen["threshold"], output_dir / "threshold_metrics.png")
    save_score_distribution(labels, scores, chosen["threshold"], output_dir / "validation_score_distribution.png")
    save_bootstrap_plot(bootstrap, chosen["threshold"], output_dir / "bootstrap_threshold_distribution.png")

    selected_document = {
        "classification_mapping": {"non_bee": 0, "bee_present": 1},
        "decision_rule": "predict bee_present when bee_probability >= threshold; otherwise predict non_bee",
        "selected_threshold": chosen["threshold"],
        "selection_rule": "maximum validation balanced accuracy, then F1, then maximum distance from the nearest observed class score",
        "selected_validation_metrics": chosen,
        "default_threshold_0_5_metrics": default,
        "score_separation": separation,
        "bootstrap_stability": bootstrap_summary,
        "curve_areas": curves,
        "validation_rows": len(labels),
        "validation_negatives": int(np.sum(labels == 0)),
        "validation_positives": int(np.sum(labels == 1)),
        "validation_predictions_sha256": observed_predictions_hash,
        "final_model_sha256": observed_model_hash,
        "framework": "PyTorch",
        "test_set_used": False,
        "status": "frozen_for_one_time_locked_test_evaluation",
        "warning": "Threshold performance is internal-validation performance and may shift under new microphones, locations, gains, and environmental conditions.",
    }
    (output_dir / "selected_threshold.json").write_text(
        json.dumps(selected_document, indent=2), encoding="utf-8"
    )
    report = f"""# BeeHave validation-only threshold tuning

- Class mapping: bee present = 1; non-bee = 0
- Decision rule: bee present when probability >= threshold
- Selected threshold: {chosen['threshold']:.12g}
- Default threshold: 0.5
- Selection: balanced accuracy, then F1, then score margin
- Validation samples: {len(labels)} ({int(np.sum(labels == 1))} bee, {int(np.sum(labels == 0))} non-bee)
- Selected-threshold errors: FP={chosen['fp']}, FN={chosen['fn']}
- Selected balanced accuracy: {chosen['balanced_accuracy']:.9f}
- Selected F1: {chosen['f1']:.9f}
- Maximum non-bee score: {max_non_bee:.12g}
- Minimum bee score: {min_bee:.12g}
- Perfect-separation gap: {separation['perfect_separation_gap']:.12g}
- Bootstrap median threshold: {bootstrap_summary['median']:.12g}
- Bootstrap 95% percentile interval: [{bootstrap_summary['percentile_2_5']:.12g}, {bootstrap_summary['percentile_97_5']:.12g}]
- Test set used: No

The threshold is frozen before locked testing. It must not be changed in response to test results.
"""
    (output_dir / "threshold_report.md").write_text(report, encoding="utf-8")
    shutil.copy2(Path(__file__).resolve(), output_dir / "tune_validation_threshold.py")
    (output_dir / "threshold_tuning_complete.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "framework": "PyTorch",
                "selected_threshold": chosen["threshold"],
                "bootstrap_iterations": args.bootstrap_iterations,
                "validation_predictions_sha256": observed_predictions_hash,
                "final_model_sha256": observed_model_hash,
                "test_set_used": False,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps(selected_document, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
