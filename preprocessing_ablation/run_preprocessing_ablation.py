#!/usr/bin/env python3
"""Compare three preprocessing filters using train/validation only."""

from __future__ import annotations

import argparse
import csv
import gc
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
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from audio_features import FILTER_VARIANTS, FeatureConfig, ManifestAudioReader, extract_feature, read_manifest
from model import build_ablation_cnn


SEED = 20261003
VARIANTS = ("no_filter", "bandpass_40_7600", "bandpass_80_7600")


class MemmapSequence(tf.keras.utils.PyDataset):
    def __init__(self, x_path: Path, y_path: Path, batch_size: int, shuffle: bool, seed: int):
        super().__init__()
        self.x = np.load(x_path, mmap_mode="r")
        self.y = np.load(y_path, mmap_mode="r")
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.rng = np.random.default_rng(seed)
        self.indices = np.arange(len(self.y))
        if self.shuffle:
            self.rng.shuffle(self.indices)

    def __len__(self) -> int:
        return int(np.ceil(len(self.y) / self.batch_size))

    def __getitem__(self, index: int):
        chosen = self.indices[index * self.batch_size : (index + 1) * self.batch_size]
        return np.asarray(self.x[chosen], dtype=np.float32), np.asarray(self.y[chosen], dtype=np.float32)

    def on_epoch_end(self) -> None:
        if self.shuffle:
            self.rng.shuffle(self.indices)

    def close(self) -> None:
        """Release NumPy memory maps before Windows cache-file cleanup."""
        for name in ("x", "y"):
            array = getattr(self, name, None)
            mmap = getattr(array, "_mmap", None)
            if mmap is not None:
                mmap.close()
            setattr(self, name, None)


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build_cache(
    rows: list[dict[str, str]],
    variant: str,
    config: FeatureConfig,
    x_path: Path,
    y_path: Path,
    *,
    training: bool,
) -> None:
    x = np.lib.format.open_memmap(
        x_path,
        mode="w+",
        dtype=np.float16,
        shape=(len(rows), config.image_height, config.image_width, 1),
    )
    y = np.lib.format.open_memmap(y_path, mode="w+", dtype=np.uint8, shape=(len(rows),))
    with ManifestAudioReader(config) as reader:
        for index, row in enumerate(rows):
            audio = reader.read(row)
            x[index] = extract_feature(
                audio,
                variant,
                config,
                training=training,
                sample_id=row["sample_id"],
            ).astype(np.float16)
            y[index] = int(row["supervised_label"])
            if (index + 1) % 500 == 0 or index + 1 == len(rows):
                scope = "train" if training else "validation"
                print(f"[{variant}] cached {scope} {index + 1}/{len(rows)}", flush=True)
    x.flush()
    y.flush()
    del x, y


def metric_row(variant: str, probabilities: np.ndarray, labels: np.ndarray, history: dict, elapsed: float) -> dict:
    predictions = (probabilities >= 0.5).astype(np.uint8)
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    return {
        "variant": variant,
        "validation_pr_auc": float(average_precision_score(labels, probabilities)),
        "validation_roc_auc": float(roc_auc_score(labels, probabilities)),
        "validation_accuracy_at_0_5": float(accuracy_score(labels, predictions)),
        "validation_balanced_accuracy_at_0_5": float(balanced_accuracy_score(labels, predictions)),
        "validation_precision_at_0_5": float(precision_score(labels, predictions, zero_division=0)),
        "validation_recall_at_0_5": float(recall_score(labels, predictions, zero_division=0)),
        "validation_f1_at_0_5": float(f1_score(labels, predictions, zero_division=0)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "epochs_completed": len(history["loss"]),
        "best_validation_pr_auc_during_fit": float(max(history["val_pr_auc"])),
        "elapsed_seconds": float(elapsed),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    split_dir = args.split_dir.resolve()
    output_dir = args.output.resolve()
    expected_split = Path(r"E:\BeeHave\dataset\dataset_split_20261003")
    if split_dir != expected_split:
        raise SystemExit(f"Safety refusal: expected split directory {expected_split}")
    if output_dir.exists() and not args.resume:
        raise SystemExit(f"Safety refusal: output already exists: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=args.resume)
    cache_dir = output_dir / "temporary_feature_cache"
    cache_dir.mkdir(exist_ok=args.resume)

    train_path = split_dir / "train_manifest.csv"
    validation_path = split_dir / "validation_manifest.csv"
    if "test" in train_path.name.lower() or "test" in validation_path.name.lower():
        raise RuntimeError("Test manifest must not be used for preprocessing ablation")
    train_rows = read_manifest(train_path)
    validation_rows = read_manifest(validation_path)
    if any(row["split"] != "train" for row in train_rows):
        raise RuntimeError("Training manifest contains non-training rows")
    if any(row["split"] != "validation" for row in validation_rows):
        raise RuntimeError("Validation manifest contains non-validation rows")

    config = FeatureConfig()
    results: list[dict] = []
    histories = {}
    for variant in VARIANTS:
        variant_dir = output_dir / variant
        metrics_path = variant_dir / "validation_metrics.json"
        history_path = variant_dir / "history.json"
        model_path = variant_dir / "ablation_model.keras"
        if args.resume and metrics_path.exists() and history_path.exists() and model_path.exists():
            row = json.loads(metrics_path.read_text(encoding="utf-8"))
            history_data = json.loads(history_path.read_text(encoding="utf-8"))
            results.append(row)
            histories[variant] = history_data
            print(f"[{variant}] reusing completed trial", flush=True)
            continue
        variant_dir.mkdir(exist_ok=args.resume)
        x_train_path = cache_dir / f"{variant}_x_train.npy"
        y_train_path = cache_dir / f"{variant}_y_train.npy"
        x_val_path = cache_dir / f"{variant}_x_validation.npy"
        y_val_path = cache_dir / f"{variant}_y_validation.npy"
        for path in (x_train_path, y_train_path, x_val_path, y_val_path):
            if path.exists():
                path.unlink()
        build_cache(train_rows, variant, config, x_train_path, y_train_path, training=True)
        build_cache(validation_rows, variant, config, x_val_path, y_val_path, training=False)

        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(SEED)
        model = build_ablation_cnn(
            input_shape=(config.image_height, config.image_width, 1),
            seed=SEED,
        )
        train_sequence = MemmapSequence(x_train_path, y_train_path, args.batch_size, True, SEED)
        validation_sequence = MemmapSequence(x_val_path, y_val_path, args.batch_size, False, SEED)
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_pr_auc",
                mode="max",
                patience=2,
                min_delta=1e-4,
                restore_best_weights=True,
                verbose=1,
            )
        ]
        started = time.perf_counter()
        history = model.fit(
            train_sequence,
            validation_data=validation_sequence,
            epochs=args.epochs,
            callbacks=callbacks,
            verbose=2,
        )
        elapsed = time.perf_counter() - started
        probabilities = model.predict(validation_sequence, verbose=0).reshape(-1)
        labels = np.load(y_val_path).astype(np.uint8)
        row = metric_row(variant, probabilities, labels, history.history, elapsed)
        results.append(row)
        histories[variant] = {key: [float(v) for v in values] for key, values in history.history.items()}
        model.save(model_path)
        history_path.write_text(json.dumps(histories[variant], indent=2), encoding="utf-8")
        metrics_path.write_text(json.dumps(row, indent=2), encoding="utf-8")
        print(json.dumps(row, indent=2), flush=True)
        train_sequence.close()
        validation_sequence.close()
        del model, train_sequence, validation_sequence, probabilities, labels
        tf.keras.backend.clear_session()
        gc.collect()
        for path in (x_train_path, y_train_path, x_val_path, y_val_path):
            path.unlink()

    shutil.rmtree(cache_dir)
    ranked = sorted(
        results,
        key=lambda row: (
            row["validation_pr_auc"],
            row["validation_roc_auc"],
            row["validation_balanced_accuracy_at_0_5"],
        ),
        reverse=True,
    )
    for rank, row in enumerate(ranked, 1):
        row["rank"] = rank
    write_csv(output_dir / "preprocessing_ablation_comparison.csv", ranked)

    figure, axis = plt.subplots(figsize=(10, 5.5))
    labels = [row["variant"] for row in ranked]
    x = np.arange(len(labels))
    width = 0.25
    axis.bar(x - width, [row["validation_pr_auc"] for row in ranked], width, label="PR-AUC")
    axis.bar(x, [row["validation_roc_auc"] for row in ranked], width, label="ROC-AUC")
    axis.bar(x + width, [row["validation_balanced_accuracy_at_0_5"] for row in ranked], width, label="Balanced accuracy")
    axis.set_xticks(x, labels, rotation=12)
    axis.set_ylim(0.0, 1.05)
    axis.set_ylabel("Validation metric")
    axis.set_title("Preprocessing ablation (training and validation only)")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_dir / "preprocessing_ablation_comparison.png", dpi=180)
    plt.close(figure)

    winner = ranked[0]
    recommendation = {
        "winner": winner["variant"],
        "selection_basis": "highest validation PR-AUC, then ROC-AUC, then balanced accuracy at 0.5",
        "test_set_used": False,
        "feature_configuration": config.to_dict(),
        "filter_definition": {
            name: {"low_hz": limits[0], "high_hz": limits[1]}
            for name, limits in FILTER_VARIANTS.items()
        },
        "all_results": ranked,
        "warning": "This selects preprocessing only. It is not final hyperparameter or threshold tuning.",
    }
    (output_dir / "recommended_preprocessing.json").write_text(
        json.dumps(recommendation, indent=2), encoding="utf-8"
    )
    shutil.copy2(Path(__file__).resolve(), output_dir / "run_preprocessing_ablation.py")
    shutil.copy2(Path(__file__).with_name("audio_features.py"), output_dir / "audio_features.py")
    shutil.copy2(Path(__file__).with_name("model.py"), output_dir / "model.py")
    print(json.dumps(recommendation, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
