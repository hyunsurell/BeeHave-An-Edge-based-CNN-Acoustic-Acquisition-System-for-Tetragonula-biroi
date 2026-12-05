#!/usr/bin/env python3
"""Run resumable Optuna tuning without accessing BeeHave's locked test set."""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from audio_features import FeatureConfig, ManifestAudioReader, extract_feature, read_manifest
from optuna_model import build_tunable_cnn


SEED = 20261003
FILTER_NAME = "bandpass_80_7600"
EXPECTED_SPLIT = Path(r"E:\BeeHave\dataset\dataset_split_20261003")
EXPECTED_RECOMMENDATION = Path(
    r"E:\BeeHave\results\preprocessing_ablation_20261003\recommended_preprocessing.json"
)
MAX_PARAMETERS = 1_000_000


class MemmapSequence(tf.keras.utils.PyDataset):
    def __init__(self, x_path: Path, y_path: Path, batch_size: int, shuffle: bool, seed: int):
        super().__init__()
        self.x = np.load(x_path, mmap_mode="r")
        self.y = np.load(y_path, mmap_mode="r")
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.rng = np.random.default_rng(seed)
        self.indices = np.arange(len(self.y))
        if shuffle:
            self.rng.shuffle(self.indices)

    def __len__(self) -> int:
        return int(np.ceil(len(self.indices) / self.batch_size))

    def __getitem__(self, index: int):
        chosen = self.indices[index * self.batch_size : (index + 1) * self.batch_size]
        return np.asarray(self.x[chosen], dtype=np.float32), np.asarray(self.y[chosen], dtype=np.float32)

    def on_epoch_end(self) -> None:
        if self.shuffle:
            self.rng.shuffle(self.indices)

    def close(self) -> None:
        for name in ("x", "y"):
            array = getattr(self, name, None)
            mmap = getattr(array, "_mmap", None)
            if mmap is not None:
                mmap.close()
            setattr(self, name, None)


class OptunaPruningCallback(tf.keras.callbacks.Callback):
    def __init__(self, trial: optuna.Trial):
        super().__init__()
        self.trial = trial

    def on_epoch_end(self, epoch: int, logs: dict | None = None) -> None:
        value = None if logs is None else logs.get("val_pr_auc")
        if value is None:
            return
        self.trial.report(float(value), step=epoch)
        if self.trial.should_prune():
            raise optuna.TrialPruned(f"pruned after epoch {epoch + 1}")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_cache(
    rows: list[dict[str, str]],
    config: FeatureConfig,
    x_path: Path,
    y_path: Path,
    *,
    training: bool,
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
                training=training,
                sample_id=row["sample_id"],
            ).astype(np.float16)
            y[index] = int(row["supervised_label"])
            if (index + 1) % 500 == 0 or index + 1 == len(rows):
                scope = "train" if training else "validation"
                print(f"[cache] {scope} {index + 1}/{len(rows)}", flush=True)
    x.flush()
    y.flush()
    del x, y
    partial_x.replace(x_path)
    partial_y.replace(y_path)


def cache_is_valid(x_path: Path, y_path: Path, expected_rows: int, config: FeatureConfig) -> bool:
    if not x_path.exists() or not y_path.exists():
        return False
    try:
        x = np.load(x_path, mmap_mode="r")
        y = np.load(y_path, mmap_mode="r")
        valid = x.shape == (expected_rows, config.image_height, config.image_width, 1) and y.shape == (expected_rows,)
        if getattr(x, "_mmap", None) is not None:
            x._mmap.close()
        if getattr(y, "_mmap", None) is not None:
            y._mmap.close()
        return bool(valid)
    except Exception:
        return False


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def metric_values(labels: np.ndarray, probabilities: np.ndarray) -> dict[str, float | int]:
    predictions = (probabilities >= 0.5).astype(np.uint8)
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    clipped = np.clip(probabilities, 1e-7, 1.0 - 1e-7)
    return {
        "validation_pr_auc": float(average_precision_score(labels, probabilities)),
        "validation_roc_auc": float(roc_auc_score(labels, probabilities)),
        "validation_log_loss": float(log_loss(labels, clipped, labels=[0, 1])),
        "validation_accuracy_at_0_5": float(accuracy_score(labels, predictions)),
        "validation_balanced_accuracy_at_0_5": float(balanced_accuracy_score(labels, predictions)),
        "validation_precision_at_0_5": float(precision_score(labels, predictions, zero_division=0)),
        "validation_recall_at_0_5": float(recall_score(labels, predictions, zero_division=0)),
        "validation_f1_at_0_5": float(f1_score(labels, predictions, zero_division=0)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def completed_rank_key(trial: optuna.trial.FrozenTrial) -> tuple:
    attrs = trial.user_attrs
    return (
        float(attrs["validation_pr_auc"]),
        float(attrs["validation_roc_auc"]),
        float(attrs["validation_balanced_accuracy_at_0_5"]),
        float(attrs["validation_f1_at_0_5"]),
        -float(attrs["validation_log_loss"]),
        -int(attrs["parameter_count"]),
    )


def save_plots(study: optuna.Study, output_dir: Path) -> None:
    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not completed:
        return
    figure, axis = plt.subplots(figsize=(10, 5.5))
    numbers = [t.number for t in completed]
    values = [float(t.user_attrs["validation_pr_auc"]) for t in completed]
    running_best = np.maximum.accumulate(values)
    axis.scatter(numbers, values, label="Completed trial", alpha=0.8)
    axis.plot(numbers, running_best, color="tab:red", label="Best so far")
    axis.set_xlabel("Optuna trial")
    axis.set_ylabel("Validation PR-AUC")
    axis.set_title("BeeHave Optuna optimization history")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_dir / "optimization_history.png", dpi=180)
    plt.close(figure)

    try:
        importance = optuna.importance.get_param_importances(study)
    except Exception as exc:
        write_json(output_dir / "parameter_importance_unavailable.json", {"reason": str(exc)})
        return
    figure, axis = plt.subplots(figsize=(10, 6))
    names = list(reversed(list(importance)))
    scores = [importance[name] for name in names]
    axis.barh(names, scores)
    axis.set_xlabel("Optuna importance")
    axis.set_title("Hyperparameter importance for validation PR-AUC")
    axis.grid(axis="x", alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_dir / "hyperparameter_importance.png", dpi=180)
    plt.close(figure)
    write_json(output_dir / "hyperparameter_importance.json", importance)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split-dir", type=Path, default=EXPECTED_SPLIT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trials", type=int, default=20, help="Target total number of study trials")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--keep-cache", action="store_true")
    args = parser.parse_args()

    split_dir = args.split_dir.resolve()
    output_dir = args.output.resolve()
    if split_dir != EXPECTED_SPLIT:
        raise SystemExit(f"Safety refusal: expected split directory {EXPECTED_SPLIT}")
    if args.trials < 1 or args.epochs < 1:
        raise SystemExit("--trials and --epochs must be positive")
    recommendation = json.loads(EXPECTED_RECOMMENDATION.read_text(encoding="utf-8"))
    if recommendation.get("winner") != FILTER_NAME or recommendation.get("test_set_used") is not False:
        raise SystemExit("Preprocessing recommendation does not match the sealed ablation result")

    output_dir.mkdir(parents=True, exist_ok=True)
    trials_dir = output_dir / "trial_metrics"
    trials_dir.mkdir(exist_ok=True)
    cache_dir = output_dir / "feature_cache"
    cache_dir.mkdir(exist_ok=True)
    config = FeatureConfig()

    train_path = split_dir / "train_manifest.csv"
    validation_path = split_dir / "validation_manifest.csv"
    # Intentionally do not construct, hash, or open the test-manifest path here.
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
        print("Building training feature cache once for all Optuna trials...", flush=True)
        build_cache(train_rows, config, x_train_path, y_train_path, training=True)
    else:
        print("Reusing valid training feature cache.", flush=True)
    if not cache_is_valid(x_val_path, y_val_path, len(validation_rows), config):
        print("Building validation feature cache once for all Optuna trials...", flush=True)
        build_cache(validation_rows, config, x_val_path, y_val_path, training=False)
    else:
        print("Reusing valid validation feature cache.", flush=True)

    run_metadata = {
        "created_unix_time": time.time(),
        "objective": "maximize validation PR-AUC",
        "selection_tie_breakers": [
            "validation ROC-AUC",
            "balanced accuracy at threshold 0.5",
            "F1 at threshold 0.5",
            "lower validation log loss",
            "lower parameter count",
        ],
        "target_total_trials": args.trials,
        "maximum_epochs_per_trial": args.epochs,
        "filter": FILTER_NAME,
        "feature_configuration": config.to_dict(),
        "train_rows": len(train_rows),
        "validation_rows": len(validation_rows),
        "train_manifest_sha256": sha256(train_path),
        "validation_manifest_sha256": sha256(validation_path),
        "test_manifest_read": False,
        "seed": SEED,
        "maximum_model_parameters": MAX_PARAMETERS,
    }
    write_json(output_dir / "run_metadata.json", run_metadata)

    database_path = output_dir / "optuna_study.sqlite3"
    study = optuna.create_study(
        study_name="beehave_cnn_80_7600_v1",
        storage=f"sqlite:///{database_path.as_posix()}",
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=SEED, multivariate=True),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=2, interval_steps=1),
        load_if_exists=True,
    )

    def objective(trial: optuna.Trial) -> float:
        params = {
            "base_filters": trial.suggest_categorical("base_filters", [8, 16, 24]),
            "num_blocks": trial.suggest_int("num_blocks", 2, 4),
            "convs_per_block": trial.suggest_int("convs_per_block", 1, 2),
            "filter_growth": trial.suggest_categorical("filter_growth", [1.5, 2.0]),
            "kernel_size": trial.suggest_categorical("kernel_size", [3, 5]),
            "pooling": trial.suggest_categorical("pooling", ["max", "average"]),
            "spatial_dropout": trial.suggest_float("spatial_dropout", 0.0, 0.20, step=0.05),
            "dense_units": trial.suggest_categorical("dense_units", [32, 64, 128]),
            "dropout": trial.suggest_float("dropout", 0.15, 0.50, step=0.05),
            "l2_strength": trial.suggest_float("l2_strength", 1e-6, 1e-3, log=True),
            "optimizer_name": trial.suggest_categorical("optimizer_name", ["adam", "rmsprop"]),
            "learning_rate": trial.suggest_float("learning_rate", 1e-4, 3e-3, log=True),
        }
        batch_size = trial.suggest_categorical("batch_size", [32, 64, 128])
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(SEED)
        model = build_tunable_cnn(
            input_shape=(config.image_height, config.image_width, 1),
            seed=SEED,
            **params,
        )
        parameter_count = int(model.count_params())
        trial.set_user_attr("parameter_count", parameter_count)
        if parameter_count > MAX_PARAMETERS:
            del model
            tf.keras.backend.clear_session()
            gc.collect()
            raise optuna.TrialPruned(f"model has {parameter_count:,} parameters")

        train_sequence = MemmapSequence(x_train_path, y_train_path, batch_size, True, SEED)
        validation_sequence = MemmapSequence(x_val_path, y_val_path, batch_size, False, SEED)
        started = time.perf_counter()
        try:
            callbacks = [
                tf.keras.callbacks.EarlyStopping(
                    monitor="val_pr_auc",
                    mode="max",
                    patience=2,
                    min_delta=1e-5,
                    restore_best_weights=True,
                    verbose=0,
                ),
                OptunaPruningCallback(trial),
            ]
            history = model.fit(
                train_sequence,
                validation_data=validation_sequence,
                epochs=args.epochs,
                callbacks=callbacks,
                verbose=2,
            )
            probabilities = model.predict(validation_sequence, verbose=0).reshape(-1)
            labels = np.asarray(validation_sequence.y, dtype=np.uint8)
            metrics = metric_values(labels, probabilities)
            metrics.update(
                {
                    "trial_number": trial.number,
                    "epochs_completed": len(history.history["loss"]),
                    "elapsed_seconds": float(time.perf_counter() - started),
                    "parameter_count": parameter_count,
                    "batch_size": batch_size,
                    "parameters": trial.params,
                }
            )
            for key, value in metrics.items():
                if key not in {"parameters", "trial_number"}:
                    trial.set_user_attr(key, value)
            write_json(trials_dir / f"trial_{trial.number:04d}.json", metrics)
            print(json.dumps(metrics, indent=2), flush=True)
            return float(metrics["validation_pr_auc"])
        finally:
            train_sequence.close()
            validation_sequence.close()
            del model, train_sequence, validation_sequence
            tf.keras.backend.clear_session()
            gc.collect()

    remaining = max(0, args.trials - len(study.trials))
    if remaining:
        print(f"Starting {remaining} trial(s); target total is {args.trials}.", flush=True)
        study.optimize(objective, n_trials=remaining, gc_after_trial=True, show_progress_bar=False)
    else:
        print(f"Study already has {len(study.trials)} trials; no new trial required.", flush=True)

    study.trials_dataframe().to_csv(output_dir / "optuna_trials.csv", index=False, encoding="utf-8-sig")
    completed = [
        trial
        for trial in study.trials
        if trial.state == optuna.trial.TrialState.COMPLETE
        and "validation_pr_auc" in trial.user_attrs
    ]
    if not completed:
        raise RuntimeError("No Optuna trial completed")
    ranked = sorted(completed, key=completed_rank_key, reverse=True)
    best = ranked[0]
    best_result = {
        "selected_trial_number": best.number,
        "selection_rule": "PR-AUC, ROC-AUC, balanced accuracy, F1, lower log loss, then lower parameter count",
        "best_hyperparameters": best.params,
        "validation_metrics": {
            key: value
            for key, value in best.user_attrs.items()
            if key.startswith("validation_") or key in {"tn", "fp", "fn", "tp"}
        },
        "parameter_count": best.user_attrs["parameter_count"],
        "preprocessing": FILTER_NAME,
        "test_set_used": False,
        "note": "These settings require final training and separate validation-only threshold tuning before one locked-test evaluation.",
    }
    write_json(output_dir / "best_hyperparameters.json", best_result)
    summary = {
        "total_trials": len(study.trials),
        "completed_trials": sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials),
        "pruned_trials": sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials),
        "failed_trials": sum(t.state == optuna.trial.TrialState.FAIL for t in study.trials),
        "selected_trial_number": best.number,
        "selected_validation_pr_auc": best.user_attrs["validation_pr_auc"],
        "test_set_used": False,
    }
    write_json(output_dir / "search_summary.json", summary)
    save_plots(study, output_dir)
    for filename in ("run_optuna_search.py", "optuna_model.py", "audio_features.py"):
        shutil.copy2(Path(__file__).with_name(filename), output_dir / filename)
    if not args.keep_cache:
        shutil.rmtree(cache_dir)
    print(json.dumps({"summary": summary, "best": best_result}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
