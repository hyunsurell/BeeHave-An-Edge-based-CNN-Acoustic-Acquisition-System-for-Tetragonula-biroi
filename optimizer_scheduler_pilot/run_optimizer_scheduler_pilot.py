#!/usr/bin/env python3
"""Controlled optimizer/scheduler pilot for the confirmed BeeHave CNN."""

from __future__ import annotations

import argparse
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
import tensorflow as tf

from audio_features import FeatureConfig, read_manifest
from optuna_model import build_tunable_cnn
from run_optuna_search import (
    EXPECTED_SPLIT,
    FILTER_NAME,
    MemmapSequence,
    build_cache,
    cache_is_valid,
    metric_values,
    write_json,
)


EXPECTED_CONFIRMATION = Path(
    r"E:\BeeHave\results\hyperparameter_confirmation_20261004\selected_configuration.json"
)
PILOT_SEED = 20261006
EXPECTED_PARAMETER_COUNT = 84_497
PILOT_EPOCHS = 20
SCHEDULER_CONFIG = {
    "monitor": "val_loss",
    "factor": 0.5,
    "patience": 3,
    "min_delta": 1e-4,
    "min_lr": 1e-6,
    "cooldown": 0,
}
CONDITIONS = (
    {
        "name": "rmsprop_fixed",
        "optimizer_name": "rmsprop",
        "learning_rate": 0.001185782568514939,
        "scheduler": False,
    },
    {
        "name": "rmsprop_scheduler",
        "optimizer_name": "rmsprop",
        "learning_rate": 0.001185782568514939,
        "scheduler": True,
    },
    {
        "name": "adam_fixed",
        "optimizer_name": "adam",
        "learning_rate": 0.0008397166171207759,
        "scheduler": False,
    },
    {
        "name": "adam_scheduler",
        "optimizer_name": "adam",
        "learning_rate": 0.0008397166171207759,
        "scheduler": True,
    },
)


class LearningRateRecorder(tf.keras.callbacks.Callback):
    def __init__(self) -> None:
        super().__init__()
        self.values: list[float] = []

    def on_epoch_end(self, _epoch: int, _logs: dict | None = None) -> None:
        value = tf.keras.backend.get_value(self.model.optimizer.learning_rate)
        self.values.append(float(value))


def write_history_csv(path: Path, history: dict[str, list[float]]) -> None:
    keys = list(history)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["epoch", *keys])
        for index in range(len(history[keys[0]])):
            writer.writerow([index + 1, *[history[key][index] for key in keys]])


def condition_rank_key(row: dict) -> tuple:
    return (
        float(row["validation_pr_auc"]),
        float(row["validation_roc_auc"]),
        float(row["validation_balanced_accuracy_at_0_5"]),
        float(row["validation_f1_at_0_5"]),
        -float(row["validation_log_loss"]),
    )


def write_comparison_csv(path: Path, rows: list[dict]) -> None:
    columns = [
        "rank",
        "condition",
        "optimizer",
        "scheduler",
        "initial_learning_rate",
        "final_learning_rate",
        "best_epoch_by_validation_loss",
        "best_validation_loss_during_fit",
        "validation_pr_auc",
        "validation_roc_auc",
        "validation_log_loss",
        "validation_accuracy_at_0_5",
        "validation_balanced_accuracy_at_0_5",
        "validation_precision_at_0_5",
        "validation_recall_at_0_5",
        "validation_f1_at_0_5",
        "tn",
        "fp",
        "fn",
        "tp",
        "elapsed_seconds",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row[column] for column in columns})


def save_comparison_plot(histories: dict[str, dict[str, list[float]]], path: Path) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(17, 5.5))
    for name, history in histories.items():
        epochs = np.arange(1, len(history["loss"]) + 1)
        axes[0].plot(epochs, history["val_loss"], marker="o", markersize=3, label=name)
        axes[1].plot(epochs, history["val_pr_auc"], marker="o", markersize=3, label=name)
        axes[2].plot(epochs, history["learning_rate"], marker="o", markersize=3, label=name)
    axes[0].set_title("Validation loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Binary cross-entropy")
    axes[1].set_title("Validation PR-AUC")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("PR-AUC")
    axes[2].set_title("Learning-rate behavior")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Learning rate")
    axes[2].set_yscale("log")
    for axis in axes:
        axis.grid(alpha=0.25)
    axes[0].legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split-dir", type=Path, default=EXPECTED_SPLIT)
    parser.add_argument("--confirmation", type=Path, default=EXPECTED_CONFIRMATION)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=PILOT_EPOCHS)
    parser.add_argument("--seed", type=int, default=PILOT_SEED)
    parser.add_argument("--keep-cache", action="store_true")
    args = parser.parse_args()

    split_dir = args.split_dir.resolve()
    confirmation_path = args.confirmation.resolve()
    output_dir = args.output.resolve()
    if split_dir != EXPECTED_SPLIT:
        raise SystemExit(f"Safety refusal: expected split directory {EXPECTED_SPLIT}")
    if confirmation_path != EXPECTED_CONFIRMATION:
        raise SystemExit(f"Safety refusal: expected confirmation file {EXPECTED_CONFIRMATION}")
    if args.epochs != PILOT_EPOCHS:
        raise SystemExit(f"Safety refusal: approved pilot requires exactly {PILOT_EPOCHS} epochs")
    completion_path = output_dir / "pilot_complete.json"
    if completion_path.exists():
        raise SystemExit(f"Pilot is already complete: {completion_path}")

    selection = json.loads(confirmation_path.read_text(encoding="utf-8"))
    if selection.get("selected_source_trial") != 16 or selection.get("test_set_used") is not False:
        raise SystemExit("Confirmed architecture does not match the verified selection")
    if selection.get("preprocessing") != FILTER_NAME:
        raise SystemExit("Confirmed preprocessing does not match the selected pipeline")
    base_hyperparameters = dict(selection["best_hyperparameters"])
    batch_size = int(base_hyperparameters.pop("batch_size"))
    base_hyperparameters.pop("optimizer_name")
    base_hyperparameters.pop("learning_rate")

    output_dir.mkdir(parents=True, exist_ok=True)
    conditions_dir = output_dir / "conditions"
    conditions_dir.mkdir(exist_ok=True)
    cache_dir = output_dir / "feature_cache"
    expected_outputs = [conditions_dir / condition["name"] / "metrics.json" for condition in CONDITIONS]
    needs_training = not all(path.exists() for path in expected_outputs)

    config = FeatureConfig()
    train_path = split_dir / "train_manifest.csv"
    validation_path = split_dir / "validation_manifest.csv"
    # The locked test manifest is intentionally neither constructed nor opened.
    train_rows = read_manifest(train_path)
    validation_rows = read_manifest(validation_path)
    if any(row.get("split") != "train" for row in train_rows):
        raise RuntimeError("Training manifest contains non-training rows")
    if any(row.get("split") != "validation" for row in validation_rows):
        raise RuntimeError("Validation manifest contains non-validation rows")

    x_train_path = cache_dir / "x_train.npy"
    y_train_path = cache_dir / "y_train.npy"
    x_val_path = cache_dir / "x_validation.npy"
    y_val_path = cache_dir / "y_validation.npy"
    if needs_training:
        cache_dir.mkdir(exist_ok=True)
        if not cache_is_valid(x_train_path, y_train_path, len(train_rows), config):
            print("Building shared pilot training cache...", flush=True)
            build_cache(train_rows, config, x_train_path, y_train_path, training=True)
        else:
            print("Reusing valid pilot training cache.", flush=True)
        if not cache_is_valid(x_val_path, y_val_path, len(validation_rows), config):
            print("Building shared deterministic validation cache...", flush=True)
            build_cache(validation_rows, config, x_val_path, y_val_path, training=False)
        else:
            print("Reusing valid pilot validation cache.", flush=True)

    all_metrics: list[dict] = []
    histories: dict[str, dict[str, list[float]]] = {}
    for condition in CONDITIONS:
        name = str(condition["name"])
        condition_dir = conditions_dir / name
        condition_dir.mkdir(exist_ok=True)
        metrics_path = condition_dir / "metrics.json"
        history_path = condition_dir / "history.json"
        model_path = condition_dir / "best_validation_loss_model.keras"
        if metrics_path.exists() and history_path.exists() and model_path.exists():
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            history = json.loads(history_path.read_text(encoding="utf-8"))
            all_metrics.append(metrics)
            histories[name] = history
            print(f"[{name}] reusing completed condition", flush=True)
            continue

        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(args.seed)
        model = build_tunable_cnn(
            input_shape=(config.image_height, config.image_width, 1),
            optimizer_name=str(condition["optimizer_name"]),
            learning_rate=float(condition["learning_rate"]),
            seed=args.seed,
            **base_hyperparameters,
        )
        if model.count_params() != EXPECTED_PARAMETER_COUNT:
            raise RuntimeError(
                f"{name} has {model.count_params():,} parameters; expected {EXPECTED_PARAMETER_COUNT:,}"
            )
        train_sequence = MemmapSequence(x_train_path, y_train_path, batch_size, True, args.seed)
        validation_sequence = MemmapSequence(x_val_path, y_val_path, batch_size, False, args.seed)
        recorder = LearningRateRecorder()
        callbacks: list[tf.keras.callbacks.Callback] = [
            tf.keras.callbacks.TerminateOnNaN(),
            tf.keras.callbacks.ModelCheckpoint(
                model_path,
                monitor="val_loss",
                mode="min",
                save_best_only=True,
                verbose=1,
            ),
        ]
        if bool(condition["scheduler"]):
            callbacks.append(
                tf.keras.callbacks.ReduceLROnPlateau(
                    mode="min",
                    verbose=1,
                    **SCHEDULER_CONFIG,
                )
            )
        callbacks.append(recorder)
        print(
            f"[{name}] starting {args.epochs} complete epochs; "
            f"optimizer={condition['optimizer_name']}, lr={condition['learning_rate']}, "
            f"scheduler={condition['scheduler']}",
            flush=True,
        )
        started = time.perf_counter()
        try:
            history_object = model.fit(
                train_sequence,
                validation_data=validation_sequence,
                epochs=args.epochs,
                callbacks=callbacks,
                verbose=2,
            )
            history = {
                key: [float(value) for value in values]
                for key, values in history_object.history.items()
            }
            history["learning_rate"] = recorder.values
            if len(history["loss"]) != PILOT_EPOCHS:
                raise RuntimeError(f"{name} completed {len(history['loss'])} epochs instead of {PILOT_EPOCHS}")
            best_model = tf.keras.models.load_model(model_path)
            probabilities = best_model.predict(validation_sequence, verbose=0).reshape(-1)
            labels = np.asarray(validation_sequence.y, dtype=np.uint8)
            metrics = metric_values(labels, probabilities)
            metrics.update(
                {
                    "condition": name,
                    "optimizer": condition["optimizer_name"],
                    "scheduler": bool(condition["scheduler"]),
                    "initial_learning_rate": float(condition["learning_rate"]),
                    "final_learning_rate": float(recorder.values[-1]),
                    "epochs_completed": len(history["loss"]),
                    "best_epoch_by_validation_loss": int(np.argmin(history["val_loss"]) + 1),
                    "best_validation_loss_during_fit": float(min(history["val_loss"])),
                    "elapsed_seconds": float(time.perf_counter() - started),
                    "parameter_count": int(model.count_params()),
                    "batch_size": batch_size,
                    "seed": int(args.seed),
                }
            )
            write_json(metrics_path, metrics)
            write_json(history_path, history)
            write_history_csv(condition_dir / "history.csv", history)
            all_metrics.append(metrics)
            histories[name] = history
            print(json.dumps(metrics, indent=2), flush=True)
            del best_model, probabilities, labels
        finally:
            train_sequence.close()
            validation_sequence.close()
            del model, train_sequence, validation_sequence
            tf.keras.backend.clear_session()
            gc.collect()

    ranked = sorted(all_metrics, key=condition_rank_key, reverse=True)
    for rank, row in enumerate(ranked, 1):
        row["rank"] = rank
    write_comparison_csv(output_dir / "pilot_comparison.csv", ranked)
    write_json(output_dir / "pilot_comparison.json", ranked)
    save_comparison_plot(histories, output_dir / "pilot_learning_curves.png")
    recommendation = {
        "recommended_condition": ranked[0]["condition"],
        "selection_rule": "PR-AUC, ROC-AUC, balanced accuracy, F1, then lower log loss",
        "recommended_optimizer": ranked[0]["optimizer"],
        "recommended_scheduler": ranked[0]["scheduler"],
        "recommended_initial_learning_rate": ranked[0]["initial_learning_rate"],
        "observed_best_epoch_by_validation_loss": ranked[0]["best_epoch_by_validation_loss"],
        "scheduler_configuration": SCHEDULER_CONFIG if ranked[0]["scheduler"] else None,
        "test_set_used": False,
        "warning": "Pilot recommendation requires user review before final training.",
    }
    write_json(output_dir / "pilot_recommendation.json", recommendation)
    write_json(
        output_dir / "run_metadata.json",
        {
            "approved_conditions": list(CONDITIONS),
            "epochs_per_condition": PILOT_EPOCHS,
            "early_stopping_used": False,
            "checkpoint_monitor": "validation loss",
            "seed": int(args.seed),
            "training_rows": len(train_rows),
            "validation_rows": len(validation_rows),
            "test_manifest_read": False,
        },
    )
    write_json(
        completion_path,
        {
            "status": "complete",
            "conditions_completed": len(all_metrics),
            "test_set_used": False,
            "next_step": "Review pilot curves and configuration before authorizing final training.",
        },
    )
    for filename in (
        "run_optimizer_scheduler_pilot.py",
        "run_optuna_search.py",
        "optuna_model.py",
        "audio_features.py",
    ):
        shutil.copy2(Path(__file__).with_name(filename), output_dir / filename)
    if cache_dir.exists() and not args.keep_cache:
        shutil.rmtree(cache_dir)
    print(json.dumps({"recommendation": recommendation, "ranked_results": ranked}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
