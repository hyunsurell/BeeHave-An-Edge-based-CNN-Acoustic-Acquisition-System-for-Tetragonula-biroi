#!/usr/bin/env python3
"""Complete plots/report from an already-saved locked-test prediction pass."""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


OUTPUT = Path(r"E:\BeeHave\results\locked_test_evaluation_20261004")
MODEL = Path(r"E:\BeeHave\results\final_training_rmsprop_scheduler_20261004\beehave_cnn_final.keras")
TEST_MANIFEST = Path(r"E:\BeeHave\dataset\dataset_split_20261003\test_manifest.csv")
EXPECTED_MODEL_SHA256 = "4c781e2248e01efa997f3084a809a0088ecd8104946275d0e18eb84eb839201b"
EXPECTED_TEST_SHA256 = "9ef2faf2ff622a95eee3967356dd3927b8565bc71160b490840dd5f323b410cc"
EXPECTED_THRESHOLD = 0.5075232992


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    predictions_path = OUTPUT / "test_predictions.csv"
    metrics_path = OUTPUT / "test_metrics.json"
    if not predictions_path.exists() or not metrics_path.exists():
        raise SystemExit("Saved test predictions and metrics are required; inference will not be repeated")
    if sha256(MODEL) != EXPECTED_MODEL_SHA256 or sha256(TEST_MANIFEST) != EXPECTED_TEST_SHA256:
        raise SystemExit("Frozen model or locked-test manifest hash mismatch")
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    if not np.isclose(float(metrics["threshold"]), EXPECTED_THRESHOLD, atol=1e-15, rtol=0):
        raise SystemExit("Saved metrics used an unexpected threshold")
    with predictions_path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 2225:
        raise SystemExit(f"Expected 2225 saved predictions, found {len(rows)}")
    labels = np.asarray([int(row["true_label"]) for row in rows], dtype=np.uint8)
    scores = np.asarray([float(row["bee_probability"]) for row in rows], dtype=np.float64)
    predictions = np.asarray([int(row["predicted_label"]) for row in rows], dtype=np.uint8)
    if int(np.sum(labels == 0)) != 1042 or int(np.sum(labels == 1)) != 1183:
        raise SystemExit("Saved prediction class counts do not match the locked split")
    if not np.array_equal(predictions, (scores >= EXPECTED_THRESHOLD).astype(np.uint8)):
        raise SystemExit("Saved predicted labels do not match the frozen threshold")

    figure, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    bins = np.linspace(0, 1, 51)
    axes[0].hist(scores[labels == 0], bins=bins, alpha=0.7, label="Non-bee (0)")
    axes[0].hist(scores[labels == 1], bins=bins, alpha=0.7, label="Bee (1)")
    axes[0].axvline(EXPECTED_THRESHOLD, color="black", linestyle="--", label="Frozen threshold")
    axes[0].set_xlabel("Bee probability")
    axes[0].set_ylabel("Test samples")
    axes[0].set_title("Locked-test score distribution")
    axes[0].legend()
    clipped = np.clip(scores, 1e-7, 1 - 1e-7)
    logits = np.log(clipped / (1 - clipped))
    threshold_logit = np.log(EXPECTED_THRESHOLD / (1 - EXPECTED_THRESHOLD))
    axes[1].hist(logits[labels == 0], bins=50, alpha=0.7, label="Non-bee (0)")
    axes[1].hist(logits[labels == 1], bins=50, alpha=0.7, label="Bee (1)")
    axes[1].axvline(threshold_logit, color="black", linestyle="--")
    axes[1].set_xlabel("Prediction logit")
    axes[1].set_ylabel("Test samples")
    axes[1].set_title("Locked-test log-odds distribution")
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(OUTPUT / "test_score_distribution.png", dpi=180)
    plt.close(figure)

    report = f"""# BeeHave one-time locked-test evaluation

- Frozen threshold: {EXPECTED_THRESHOLD:.12g}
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
    (OUTPUT / "test_evaluation_report.md").write_text(report, encoding="utf-8")
    completion = {
        "status": "complete",
        "evaluation_type": "one_time_locked_test",
        "model_sha256": EXPECTED_MODEL_SHA256,
        "test_manifest_sha256": EXPECTED_TEST_SHA256,
        "test_predictions_sha256": sha256(predictions_path),
        "frozen_threshold": EXPECTED_THRESHOLD,
        "test_rows": len(labels),
        "official_metrics": metrics,
        "artifact_repair": {
            "inference_repeated": False,
            "reason": "Completed score-distribution plot and final report after float32-saturated probability caused an infinite-logit plotting error.",
            "predictions_modified": False,
            "metrics_modified": False
        },
        "warning": "Do not retune the model, preprocessing, or threshold using these test results."
    }
    (OUTPUT / "locked_test_evaluation_complete.json").write_text(
        json.dumps(completion, indent=2), encoding="utf-8"
    )
    shutil.copy2(Path(__file__).resolve(), OUTPUT / "complete_locked_test_artifacts.py")
    cache_dir = OUTPUT / "temporary_test_feature_cache"
    if cache_dir.exists():
        shutil.rmtree(cache_dir)
    print(json.dumps(completion, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
