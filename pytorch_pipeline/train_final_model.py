#!/usr/bin/env python
"""Train the frozen final PyTorch candidate without accessing the test set."""

from __future__ import annotations

import argparse
import copy
import csv
import gc
import json
import shutil
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn

from audio_features import FeatureConfig, read_manifest
from pipeline_common import (
    EXPECTED_COUNTS,
    FILTER_NAME,
    FINAL_SEED,
    SPLIT_DIR,
    TRAIN_MANIFEST,
    VALIDATION_MANIFEST,
    set_reproducible_seed,
    sha256_file,
    verify_manifest_hash,
    write_json,
)
from pytorch_model import BeeHaveCNN, ModelConfig, build_optimizer, keras_equivalent_parameter_count
from run_optuna_search import MemmapBatches, cache_is_valid, evaluate, metric_values, train_epoch


EXPECTED_CONFIRMATION = Path(
    r"E:\BeeHave\results\pytorch_hyperparameter_confirmation_20261004\selected_configuration.json"
)
EXPECTED_PILOT = Path(
    r"E:\BeeHave\results\pytorch_optimizer_scheduler_pilot_20261004\pilot_recommendation.json"
)
EXPECTED_SEARCH_DIR = Path(r"E:\BeeHave\results\pytorch_optuna_search_20261004")
FINAL_EPOCH_LIMIT = 100
EARLY_STOPPING_PATIENCE = 10
EARLY_STOPPING_MIN_DELTA = 1e-4
EXPECTED_PARAMETER_COUNT = 183_683
EXPECTED_TRAINABLE_PARAMETERS = 183_229
EXPECTED_LEARNING_RATE = 0.00031600011051975446


def validate_rows(rows: list[dict[str, str]], split: str) -> None:
    labels = np.asarray([int(row["supervised_label"]) for row in rows], dtype=np.uint8)
    observed = {
        "rows": len(rows),
        "non_bee": int(np.sum(labels == 0)),
        "bee": int(np.sum(labels == 1)),
    }
    if observed != EXPECTED_COUNTS[split]:
        raise RuntimeError(f"{split} counts changed: {observed}")
    if any(row.get("split") != split for row in rows):
        raise RuntimeError(f"{split} manifest contains another split")


def keras_l2_penalty(model: BeeHaveCNN, l2_strength: float) -> torch.Tensor:
    terms = [module.weight.square().sum() for module in model.modules() if isinstance(module, nn.Conv2d)]
    terms.append(model.dense.weight.square().sum())
    return l2_strength * torch.stack(terms).sum()


def state_to_cpu(model: nn.Module) -> dict[str, torch.Tensor]:
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def save_history_csv(path: Path, history: list[dict]) -> None:
    if not history:
        raise RuntimeError("Cannot save an empty history")
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)


def save_validation_predictions(
    path: Path,
    rows: list[dict[str, str]],
    labels: np.ndarray,
    probabilities: np.ndarray,
) -> None:
    if len(rows) != len(labels) or len(rows) != len(probabilities):
        raise RuntimeError("Validation prediction lengths do not match")
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sample_id", "supervised_label", "class_name", "bee_probability", "prediction_at_0_5"])
        for row, label, probability in zip(rows, labels, probabilities, strict=True):
            writer.writerow(
                [
                    row["sample_id"],
                    int(label),
                    row["class_name"],
                    f"{float(probability):.10g}",
                    int(probability >= 0.5),
                ]
            )


def save_training_plot(history: list[dict], path: Path) -> None:
    epochs = np.asarray([row["epoch"] for row in history])
    figure, axes = plt.subplots(1, 3, figsize=(16, 5))
    axes[0].plot(epochs, [row["train_binary_cross_entropy"] for row in history], label="Training BCE")
    axes[0].plot(epochs, [row["validation_binary_cross_entropy"] for row in history], label="Validation BCE")
    axes[0].plot(epochs, [row["validation_loss_including_l2"] for row in history], label="Validation loss + L2")
    axes[0].set(title="Loss curves", xlabel="Epoch", ylabel="Loss")
    axes[1].plot(epochs, [row["validation_pr_auc"] for row in history], label="Validation PR-AUC")
    axes[1].plot(epochs, [row["validation_roc_auc"] for row in history], label="Validation ROC-AUC")
    axes[1].set(title="Validation ranking metrics", xlabel="Epoch", ylabel="Area")
    axes[2].plot(epochs, [row["validation_accuracy_at_0_5"] for row in history], label="Accuracy")
    axes[2].plot(epochs, [row["validation_balanced_accuracy_at_0_5"] for row in history], label="Balanced accuracy")
    axes[2].plot(epochs, [row["validation_f1_at_0_5"] for row in history], label="F1")
    axes[2].set(title="Validation metrics at threshold 0.5", xlabel="Epoch", ylabel="Score")
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    figure.suptitle("Final BeeHave PyTorch training")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split-dir", type=Path, default=SPLIT_DIR)
    parser.add_argument("--confirmation", type=Path, default=EXPECTED_CONFIRMATION)
    parser.add_argument("--pilot", type=Path, default=EXPECTED_PILOT)
    parser.add_argument("--search-dir", type=Path, default=EXPECTED_SEARCH_DIR)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=FINAL_EPOCH_LIMIT)
    parser.add_argument("--seed", type=int, default=FINAL_SEED)
    args = parser.parse_args()

    if args.split_dir.resolve() != SPLIT_DIR:
        raise SystemExit(f"Safety refusal: expected split directory {SPLIT_DIR}")
    if args.confirmation.resolve() != EXPECTED_CONFIRMATION:
        raise SystemExit(f"Safety refusal: expected confirmation {EXPECTED_CONFIRMATION}")
    if args.pilot.resolve() != EXPECTED_PILOT:
        raise SystemExit(f"Safety refusal: expected pilot recommendation {EXPECTED_PILOT}")
    if args.search_dir.resolve() != EXPECTED_SEARCH_DIR:
        raise SystemExit(f"Safety refusal: expected search directory {EXPECTED_SEARCH_DIR}")
    if args.epochs != FINAL_EPOCH_LIMIT or args.seed != FINAL_SEED:
        raise SystemExit("Safety refusal: approved final-training configuration changed")
    if not torch.cuda.is_available():
        raise SystemExit("Safety refusal: CUDA is unavailable")
    output = args.output.resolve()
    if output.exists():
        raise SystemExit(f"Safety refusal: output already exists: {output}")

    train_hash = verify_manifest_hash("train")
    validation_hash = verify_manifest_hash("validation")
    train_rows = read_manifest(TRAIN_MANIFEST)
    validation_rows = read_manifest(VALIDATION_MANIFEST)
    validate_rows(train_rows, "train")
    validate_rows(validation_rows, "validation")
    confirmation = json.loads(args.confirmation.read_text(encoding="utf-8"))
    pilot = json.loads(args.pilot.read_text(encoding="utf-8"))
    if confirmation.get("selected_source_trial") != 0 or confirmation.get("test_set_used") is not False:
        raise RuntimeError("Confirmation artifact is not the frozen Trial 0 result")
    if (
        pilot.get("recommended_condition") != "rmsprop_fixed"
        or pilot.get("recommended_optimizer") != "rmsprop"
        or pilot.get("recommended_scheduler") is not False
        or pilot.get("test_set_used") is not False
    ):
        raise RuntimeError("Pilot recommendation does not match the approved final condition")
    parameters = dict(confirmation["best_hyperparameters"])
    parameters["optimizer_name"] = "rmsprop"
    parameters["learning_rate"] = float(pilot["recommended_initial_learning_rate"])
    if not np.isclose(parameters["learning_rate"], EXPECTED_LEARNING_RATE, rtol=0, atol=1e-15):
        raise RuntimeError(f"Unexpected final learning rate: {parameters['learning_rate']}")

    cache_dir = args.search_dir.resolve() / "feature_cache"
    feature_config = FeatureConfig()
    cache_paths = (
        cache_dir / "x_train.npy",
        cache_dir / "y_train.npy",
        cache_dir / "x_validation.npy",
        cache_dir / "y_validation.npy",
    )
    if not cache_is_valid(cache_paths[0], cache_paths[1], len(train_rows), feature_config):
        raise RuntimeError("Training feature cache is missing or invalid")
    if not cache_is_valid(cache_paths[2], cache_paths[3], len(validation_rows), feature_config):
        raise RuntimeError("Validation feature cache is missing or invalid")

    output.mkdir(parents=True)
    set_reproducible_seed(args.seed)
    model_config = ModelConfig(**parameters)
    model = BeeHaveCNN(model_config)
    equivalent_count = keras_equivalent_parameter_count(model)
    trainable_count = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    if equivalent_count != EXPECTED_PARAMETER_COUNT or trainable_count != EXPECTED_TRAINABLE_PARAMETERS:
        raise RuntimeError(
            f"Parameter count changed: equivalent={equivalent_count}, trainable={trainable_count}"
        )
    device = torch.device("cuda:0")
    model = model.to(device)
    optimizer = build_optimizer(model, model_config)
    criterion = nn.BCEWithLogitsLoss()
    train_batches = MemmapBatches(cache_paths[0], cache_paths[1], model_config.batch_size, True, args.seed)
    validation_batches = MemmapBatches(cache_paths[2], cache_paths[3], model_config.batch_size, False, args.seed)

    history = []
    significant_best_loss = np.inf
    significant_best_epoch = None
    significant_best_state = None
    raw_minimum_loss = np.inf
    raw_minimum_epoch = None
    epochs_without_significant_improvement = 0
    started = time.perf_counter()
    print(
        f"Starting final PyTorch training: seed={args.seed}, batch={model_config.batch_size}, "
        f"parameters={equivalent_count:,}, max_epochs={args.epochs}, scheduler=None, "
        f"early_stopping_patience={EARLY_STOPPING_PATIENCE}",
        flush=True,
    )
    try:
        for epoch in range(args.epochs):
            train_bce = train_epoch(model, train_batches, optimizer, criterion, device)
            val_bce, probabilities, labels = evaluate(model, validation_batches, criterion, device)
            l2_penalty = float(keras_l2_penalty(model, model_config.l2_strength).detach())
            val_loss = val_bce + l2_penalty
            epoch_metrics = metric_values(labels, probabilities)
            record = {
                "epoch": epoch + 1,
                "train_binary_cross_entropy": train_bce,
                "validation_binary_cross_entropy": val_bce,
                "validation_l2_penalty": l2_penalty,
                "validation_loss_including_l2": val_loss,
                "validation_pr_auc": float(average_precision_score(labels, probabilities)),
                "validation_roc_auc": float(roc_auc_score(labels, probabilities)),
                "validation_accuracy_at_0_5": epoch_metrics["validation_accuracy_at_0_5"],
                "validation_balanced_accuracy_at_0_5": epoch_metrics["validation_balanced_accuracy_at_0_5"],
                "validation_f1_at_0_5": epoch_metrics["validation_f1_at_0_5"],
                "learning_rate": model_config.learning_rate,
            }
            history.append(record)
            if val_loss < raw_minimum_loss:
                raw_minimum_loss = val_loss
                raw_minimum_epoch = epoch + 1
            if val_loss < significant_best_loss - EARLY_STOPPING_MIN_DELTA:
                significant_best_loss = val_loss
                significant_best_epoch = epoch + 1
                significant_best_state = state_to_cpu(model)
                epochs_without_significant_improvement = 0
                torch.save(
                    {
                        "state_dict": significant_best_state,
                        "model_config": model_config.to_dict(),
                        "feature_config": feature_config.to_dict(),
                        "preprocessing": FILTER_NAME,
                        "classification_mapping": {"non_bee": 0, "bee_present": 1},
                        "selected_epoch": significant_best_epoch,
                        "selected_validation_loss_including_l2": significant_best_loss,
                        "early_stopping_min_delta": EARLY_STOPPING_MIN_DELTA,
                        "framework": "PyTorch",
                    },
                    output / "beehave_pytorch_final.pt",
                )
            else:
                epochs_without_significant_improvement += 1
            print(
                f"Epoch {epoch + 1}/{args.epochs} loss={train_bce:.6f} "
                f"val_bce={val_bce:.6f} val_loss={val_loss:.6f} "
                f"val_pr_auc={record['validation_pr_auc']:.9f} "
                f"val_roc_auc={record['validation_roc_auc']:.9f} "
                f"wait={epochs_without_significant_improvement}/{EARLY_STOPPING_PATIENCE}",
                flush=True,
            )
            if epochs_without_significant_improvement >= EARLY_STOPPING_PATIENCE:
                print(f"Early stopping after epoch {epoch + 1}", flush=True)
                break

        if significant_best_state is None or significant_best_epoch is None:
            raise RuntimeError("No final checkpoint was selected")
        model.load_state_dict({name: value.to(device) for name, value in significant_best_state.items()})
        _, probabilities, labels = evaluate(model, validation_batches, criterion, device)
        final_metrics = metric_values(labels, probabilities)
        elapsed = float(time.perf_counter() - started)
        predictions_path = output / "validation_predictions.csv"
        save_validation_predictions(predictions_path, validation_rows, labels, probabilities)
        save_history_csv(output / "training_history.csv", history)
        write_json(output / "training_history.json", history)
        save_training_plot(history, output / "training_curves.png")

        metadata = {
            "model_role": "pytorch_final_candidate_before_threshold_tuning_and_locked_testing",
            "framework": "PyTorch",
            "source_trial": 0,
            "hyperparameters": model_config.to_dict(),
            "preprocessing": FILTER_NAME,
            "feature_configuration": feature_config.to_dict(),
            "seed": args.seed,
            "training_rows": len(train_rows),
            "validation_rows": len(validation_rows),
            "train_manifest_sha256": train_hash,
            "validation_manifest_sha256": validation_hash,
            "test_manifest_read": False,
            "parameter_count_keras_equivalent": equivalent_count,
            "trainable_parameter_count": trainable_count,
            "optimizer": "rmsprop",
            "initial_and_final_learning_rate": model_config.learning_rate,
            "learning_rate_scheduler": None,
            "maximum_epochs": args.epochs,
            "epochs_completed": len(history),
            "early_stopping_monitor": "validation loss including L2 regularization",
            "early_stopping_patience": EARLY_STOPPING_PATIENCE,
            "early_stopping_min_delta": EARLY_STOPPING_MIN_DELTA,
            "early_stopping_restore_best_weights": True,
            "saved_model_epoch": significant_best_epoch,
            "saved_model_epoch_validation_loss": significant_best_loss,
            "raw_minimum_validation_loss_epoch": raw_minimum_epoch,
            "raw_minimum_validation_loss_during_fit": raw_minimum_loss,
            "elapsed_seconds": elapsed,
            "validation_metrics_at_temporary_threshold_0_5": final_metrics,
            "threshold_status": "temporary_default_not_tuned",
            "restart_audit": {
                "initial_attempt_completed_reported_epochs": 0,
                "reason": "The initial attempt stopped after its first validation pass because three history fields used incorrect metric dictionary keys.",
                "checkpoint_created_by_initial_attempt": False,
                "predictions_created_by_initial_attempt": False,
                "test_manifest_read_by_initial_attempt": False,
                "effect_on_restarted_training": "None; the approved run restarted from epoch 1 with the same seed and configuration.",
            },
        }
        write_json(output / "training_metadata.json", metadata)
        audit = {
            "selected_epoch": significant_best_epoch,
            "selected_validation_loss": significant_best_loss,
            "raw_minimum_epoch": raw_minimum_epoch,
            "raw_minimum_validation_loss": raw_minimum_loss,
            "raw_loss_difference_from_selected_epoch": significant_best_loss - raw_minimum_loss,
            "selection_rule": "EarlyStopping significant improvement with min_delta=0.0001 and patience=10",
            "interpretation": "The saved checkpoint follows the pre-registered significant-improvement rule; raw minima smaller by less than min_delta do not replace it.",
        }
        write_json(output / "checkpoint_selection_audit.json", audit)
        for filename in (
            "train_final_model.py",
            "run_optimizer_scheduler_pilot.py",
            "run_optuna_search.py",
            "pytorch_model.py",
            "pipeline_common.py",
            "audio_features.py",
            "experiment_protocol.json",
        ):
            shutil.copy2(Path(__file__).with_name(filename), output / filename)
        model_hash = sha256_file(output / "beehave_pytorch_final.pt")
        predictions_hash = sha256_file(predictions_path)
        completion = {
            "status": "complete",
            "model_sha256": model_hash,
            "validation_predictions_sha256": predictions_hash,
            "epochs_completed": len(history),
            "saved_model_epoch": significant_best_epoch,
            "validation_metrics_at_temporary_threshold_0_5": final_metrics,
            "test_set_used": False,
            "next_step": "Tune and freeze the classification threshold using validation predictions only.",
        }
        write_json(output / "final_training_complete.json", completion)
        print(json.dumps(completion, indent=2), flush=True)
    finally:
        train_batches.close()
        validation_batches.close()
        del model, optimizer, train_batches, validation_batches, significant_best_state
        gc.collect()
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
