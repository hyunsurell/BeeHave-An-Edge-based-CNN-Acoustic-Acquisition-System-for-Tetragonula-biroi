#!/usr/bin/env python3
"""Train the confirmed BeeHave CNN while keeping the locked test set sealed."""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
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
FINAL_SEED = 20261007
EXPECTED_PARAMETER_COUNT = 84_497
FINAL_EPOCH_LIMIT = 100
SCHEDULER_CONFIG = {
    "monitor": "val_loss",
    "factor": 0.5,
    "patience": 3,
    "min_delta": 1e-4,
    "min_lr": 1e-6,
    "cooldown": 0,
}


class LearningRateRecorder(tf.keras.callbacks.Callback):
    def __init__(self) -> None:
        super().__init__()
        self.values: list[float] = []

    def on_epoch_end(self, _epoch: int, _logs: dict | None = None) -> None:
        value = tf.keras.backend.get_value(self.model.optimizer.learning_rate)
        self.values.append(float(value))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_history_csv(path: Path, history: dict[str, list[float]]) -> None:
    keys = list(history)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["epoch", *keys])
        for index in range(len(history[keys[0]])):
            writer.writerow([index + 1, *[history[key][index] for key in keys]])


def write_validation_predictions(
    path: Path,
    rows: list[dict[str, str]],
    probabilities: np.ndarray,
) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        fieldnames = ["sample_id", "source_group", "true_label", "bee_probability"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row, probability in zip(rows, probabilities, strict=True):
            writer.writerow(
                {
                    "sample_id": row["sample_id"],
                    "source_group": row.get("source_group", row.get("group_id", "")),
                    "true_label": int(row["supervised_label"]),
                    "bee_probability": f"{float(probability):.10f}",
                }
            )


def save_history_plot(history: dict[str, list[float]], path: Path) -> None:
    epochs = np.arange(1, len(history["loss"]) + 1)
    figure, axes = plt.subplots(1, 3, figsize=(17, 5))
    axes[0].plot(epochs, history["loss"], marker="o", label="Training")
    axes[0].plot(epochs, history["val_loss"], marker="o", label="Validation")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Binary cross-entropy")
    axes[0].set_title("Final-model loss")
    axes[0].grid(alpha=0.25)
    axes[0].legend()
    axes[1].plot(epochs, history["pr_auc"], marker="o", label="Training")
    axes[1].plot(epochs, history["val_pr_auc"], marker="o", label="Validation")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("PR-AUC")
    axes[1].set_title("Final-model PR-AUC")
    axes[1].grid(alpha=0.25)
    axes[1].legend()
    axes[2].plot(epochs, history["learning_rate"], marker="o")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Learning rate")
    axes[2].set_yscale("log")
    axes[2].set_title("RMSprop learning-rate schedule")
    axes[2].grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split-dir", type=Path, default=EXPECTED_SPLIT)
    parser.add_argument("--confirmation", type=Path, default=EXPECTED_CONFIRMATION)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=FINAL_EPOCH_LIMIT)
    parser.add_argument("--seed", type=int, default=FINAL_SEED)
    parser.add_argument("--keep-cache", action="store_true")
    args = parser.parse_args()

    split_dir = args.split_dir.resolve()
    confirmation_path = args.confirmation.resolve()
    output_dir = args.output.resolve()
    if split_dir != EXPECTED_SPLIT:
        raise SystemExit(f"Safety refusal: expected split directory {EXPECTED_SPLIT}")
    if confirmation_path != EXPECTED_CONFIRMATION:
        raise SystemExit(f"Safety refusal: expected confirmation file {EXPECTED_CONFIRMATION}")
    if args.epochs != FINAL_EPOCH_LIMIT:
        raise SystemExit(f"Safety refusal: approved final run requires exactly {FINAL_EPOCH_LIMIT} maximum epochs")
    completion_path = output_dir / "final_training_complete.json"
    if completion_path.exists():
        raise SystemExit(f"Final training is already complete: {completion_path}")

    selection = json.loads(confirmation_path.read_text(encoding="utf-8"))
    if selection.get("selected_source_trial") != 16 or selection.get("test_set_used") is not False:
        raise SystemExit("Confirmed configuration does not match the verified selection")
    if selection.get("preprocessing") != FILTER_NAME:
        raise SystemExit("Confirmed preprocessing does not match the selected pipeline")
    hyperparameters = dict(selection["best_hyperparameters"])
    if hyperparameters.get("optimizer_name") != "rmsprop":
        raise SystemExit("Safety refusal: approved final optimizer is RMSprop")
    if not np.isclose(float(hyperparameters.get("learning_rate")), 0.001185782568514939):
        raise SystemExit("Safety refusal: approved initial learning rate does not match")
    batch_size = int(hyperparameters.pop("batch_size"))

    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = output_dir / "feature_cache"
    cache_dir.mkdir(exist_ok=True)
    config = FeatureConfig()
    train_path = split_dir / "train_manifest.csv"
    validation_path = split_dir / "validation_manifest.csv"
    # Intentionally do not open the locked test-manifest path.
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
    if not cache_is_valid(x_train_path, y_train_path, len(train_rows), config):
        print("Building final-training feature cache...", flush=True)
        build_cache(train_rows, config, x_train_path, y_train_path, training=True)
    else:
        print("Reusing valid final-training feature cache.", flush=True)
    if not cache_is_valid(x_val_path, y_val_path, len(validation_rows), config):
        print("Building deterministic validation feature cache...", flush=True)
        build_cache(validation_rows, config, x_val_path, y_val_path, training=False)
    else:
        print("Reusing valid validation feature cache.", flush=True)

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(args.seed)
    model = build_tunable_cnn(
        input_shape=(config.image_height, config.image_width, 1),
        seed=args.seed,
        **hyperparameters,
    )
    if model.count_params() != EXPECTED_PARAMETER_COUNT:
        raise RuntimeError(
            f"Model has {model.count_params():,} parameters; expected {EXPECTED_PARAMETER_COUNT:,}"
        )
    train_sequence = MemmapSequence(x_train_path, y_train_path, batch_size, True, args.seed)
    validation_sequence = MemmapSequence(x_val_path, y_val_path, batch_size, False, args.seed)
    best_model_path = output_dir / "beehave_cnn_final.keras"
    print(
        f"Starting final training: seed={args.seed}, batch={batch_size}, "
        f"parameters={model.count_params():,}, max_epochs={args.epochs}, "
        "scheduler=ReduceLROnPlateau, early_stopping_patience=10",
        flush=True,
    )
    started = time.perf_counter()
    try:
        learning_rate_recorder = LearningRateRecorder()
        callbacks = [
            tf.keras.callbacks.TerminateOnNaN(),
            tf.keras.callbacks.ModelCheckpoint(
                best_model_path,
                monitor="val_loss",
                mode="min",
                save_best_only=True,
                verbose=1,
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                mode="min",
                verbose=1,
                **SCHEDULER_CONFIG,
            ),
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                mode="min",
                patience=10,
                min_delta=1e-4,
                restore_best_weights=True,
                verbose=1,
            ),
            learning_rate_recorder,
        ]
        history_object = model.fit(
            train_sequence,
            validation_data=validation_sequence,
            epochs=args.epochs,
            callbacks=callbacks,
            verbose=2,
        )
        elapsed = time.perf_counter() - started
        history = {
            key: [float(value) for value in values]
            for key, values in history_object.history.items()
        }
        history["learning_rate"] = learning_rate_recorder.values
        # save again after restore_best_weights to ensure that the final model on disk and the in-memory
        # model are guaranteed to represent the same best validation-loss epoch
        model.save(best_model_path)
        probabilities = model.predict(validation_sequence, verbose=0).reshape(-1)
        labels = np.asarray(validation_sequence.y, dtype=np.uint8)
        metrics = metric_values(labels, probabilities)
        metrics.update(
            {
                "seed": int(args.seed),
                "epochs_completed": len(history["loss"]),
                "best_epoch_by_validation_loss": int(np.argmin(history["val_loss"]) + 1),
                "best_validation_loss_during_fit": float(min(history["val_loss"])),
                "elapsed_seconds": float(elapsed),
                "parameter_count": int(model.count_params()),
                "batch_size": batch_size,
                "initial_learning_rate": 0.001185782568514939,
                "final_learning_rate": float(learning_rate_recorder.values[-1]),
                "learning_rate_scheduler": "ReduceLROnPlateau",
                "threshold": 0.5,
                "threshold_status": "temporary_default_not_tuned",
            }
        )
        write_json(output_dir / "validation_metrics_at_0_5.json", metrics)
        write_json(output_dir / "training_history.json", history)
        write_history_csv(output_dir / "training_history.csv", history)
        save_history_plot(history, output_dir / "training_history.png")
        write_validation_predictions(
            output_dir / "validation_predictions.csv",
            validation_rows,
            probabilities,
        )
        (output_dir / "model_architecture.json").write_text(model.to_json(), encoding="utf-8")
        with (output_dir / "model_summary.txt").open("w", encoding="utf-8") as handle:
            model.summary(print_fn=lambda line: handle.write(line + "\n"))
        metadata = {
            "model_role": "final_candidate_before_threshold_tuning_and_locked_testing",
            "source_trial": 16,
            "hyperparameters": selection["best_hyperparameters"],
            "preprocessing": FILTER_NAME,
            "feature_configuration": config.to_dict(),
            "seed": int(args.seed),
            "training_rows": len(train_rows),
            "validation_rows": len(validation_rows),
            "train_manifest_sha256": sha256(train_path),
            "validation_manifest_sha256": sha256(validation_path),
            "test_manifest_read": False,
            "early_stopping_monitor": "validation binary cross-entropy",
            "early_stopping_patience": 10,
            "early_stopping_min_delta": 1e-4,
            "learning_rate_scheduler": {
                "name": "ReduceLROnPlateau",
                **SCHEDULER_CONFIG,
            },
            "maximum_epochs": args.epochs,
            "validation_metrics_at_temporary_threshold_0_5": metrics,
        }
        write_json(output_dir / "training_metadata.json", metadata)
        write_json(
            completion_path,
            {
                "status": "complete",
                "model": str(best_model_path),
                "validation_predictions": str(output_dir / "validation_predictions.csv"),
                "test_set_used": False,
                "next_step": "Tune and freeze the classification threshold on validation predictions.",
            },
        )
        for filename in ("train_final_model.py", "run_optuna_search.py", "optuna_model.py", "audio_features.py"):
            shutil.copy2(Path(__file__).with_name(filename), output_dir / filename)
        print(json.dumps({"completion": json.loads(completion_path.read_text()), "metrics": metrics}, indent=2), flush=True)
    finally:
        train_sequence.close()
        validation_sequence.close()
        del model, train_sequence, validation_sequence
        tf.keras.backend.clear_session()
        gc.collect()
    if cache_dir.exists() and not args.keep_cache:
        shutil.rmtree(cache_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
