#!/usr/bin/env python3
"""Confirm top Optuna configurations across multiple fixed random seeds."""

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


DEFAULT_SEEDS = (20261003, 20261004, 20261005)
EXPECTED_SEARCH = Path(r"E:\BeeHave\results\optuna_search_20261003")


def trial_rank_key(row: dict) -> tuple:
    return (
        float(row["validation_pr_auc"]),
        float(row["validation_roc_auc"]),
        float(row["validation_balanced_accuracy_at_0_5"]),
        float(row["validation_f1_at_0_5"]),
        -float(row["validation_log_loss"]),
        -int(row["parameter_count"]),
    )


def candidate_rank_key(row: dict) -> tuple:
    return (
        float(row["mean_validation_pr_auc"]),
        float(row["mean_validation_roc_auc"]),
        float(row["mean_validation_balanced_accuracy_at_0_5"]),
        float(row["mean_validation_f1_at_0_5"]),
        -float(row["mean_validation_log_loss"]),
        -int(row["parameter_count"]),
    )


def load_top_candidates(search_dir: Path, count: int) -> list[dict]:
    rows = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in (search_dir / "trial_metrics").glob("trial_*.json")
    ]
    if len(rows) < count:
        raise RuntimeError(f"Only {len(rows)} completed trial metric files were found")
    return sorted(rows, key=trial_rank_key, reverse=True)[:count]


def summarize_candidate(source_trial: int, runs: list[dict]) -> dict:
    metric_names = (
        "validation_pr_auc",
        "validation_roc_auc",
        "validation_log_loss",
        "validation_accuracy_at_0_5",
        "validation_balanced_accuracy_at_0_5",
        "validation_precision_at_0_5",
        "validation_recall_at_0_5",
        "validation_f1_at_0_5",
    )
    summary: dict[str, float | int] = {
        "source_trial": source_trial,
        "seeds_completed": len(runs),
        "parameter_count": int(runs[0]["parameter_count"]),
        "total_fp": int(sum(int(run["fp"]) for run in runs)),
        "total_fn": int(sum(int(run["fn"]) for run in runs)),
        "mean_epochs": float(np.mean([run["epochs_completed"] for run in runs])),
    }
    for name in metric_names:
        values = np.asarray([run[name] for run in runs], dtype=np.float64)
        summary[f"mean_{name}"] = float(np.mean(values))
        summary[f"std_{name}"] = float(np.std(values, ddof=0))
    return summary


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_comparison_plot(rows: list[dict], path: Path) -> None:
    labels = [f"Trial {row['source_trial']}\n{row['parameter_count']:,} params" for row in rows]
    x = np.arange(len(rows))
    figure, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    axes[0].bar(
        x,
        [row["mean_validation_balanced_accuracy_at_0_5"] for row in rows],
        yerr=[row["std_validation_balanced_accuracy_at_0_5"] for row in rows],
        capsize=5,
    )
    axes[0].set_xticks(x, labels)
    axes[0].set_ylim(0.95, 1.001)
    axes[0].set_ylabel("Balanced accuracy")
    axes[0].set_title("Three-seed validation stability")
    axes[0].grid(axis="y", alpha=0.25)
    axes[1].bar(
        x,
        [row["mean_validation_log_loss"] for row in rows],
        yerr=[row["std_validation_log_loss"] for row in rows],
        capsize=5,
        color="tab:orange",
    )
    axes[1].set_xticks(x, labels)
    axes[1].set_ylabel("Log loss (lower is better)")
    axes[1].set_title("Validation probability quality")
    axes[1].grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split-dir", type=Path, default=EXPECTED_SPLIT)
    parser.add_argument("--search-dir", type=Path, default=EXPECTED_SEARCH)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--top-candidates", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--keep-cache", action="store_true")
    args = parser.parse_args()

    split_dir = args.split_dir.resolve()
    search_dir = args.search_dir.resolve()
    output_dir = args.output.resolve()
    if split_dir != EXPECTED_SPLIT:
        raise SystemExit(f"Safety refusal: expected split directory {EXPECTED_SPLIT}")
    if search_dir != EXPECTED_SEARCH:
        raise SystemExit(f"Safety refusal: expected Optuna directory {EXPECTED_SEARCH}")
    search_summary = json.loads((search_dir / "search_summary.json").read_text(encoding="utf-8"))
    if search_summary != {
        "total_trials": 20,
        "completed_trials": 15,
        "pruned_trials": 5,
        "failed_trials": 0,
        "selected_trial_number": 16,
        "selected_validation_pr_auc": 1.0,
        "test_set_used": False,
    }:
        raise SystemExit("Optuna summary differs from the verified completed study")

    candidates = load_top_candidates(search_dir, args.top_candidates)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = output_dir / "feature_cache"
    runs_dir = output_dir / "runs"
    runs_dir.mkdir(exist_ok=True)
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

    expected_outputs = [
        runs_dir / f"trial_{candidate['trial_number']:04d}" / f"seed_{seed}" / filename
        for candidate in candidates
        for seed in args.seeds
        for filename in ("metrics.json", "history.json", "confirmation_model.keras")
    ]
    needs_training = not all(path.exists() for path in expected_outputs)
    x_train_path = cache_dir / "x_train.npy"
    y_train_path = cache_dir / "y_train.npy"
    x_val_path = cache_dir / "x_validation.npy"
    y_val_path = cache_dir / "y_validation.npy"
    if needs_training:
        cache_dir.mkdir(exist_ok=True)
        if not cache_is_valid(x_train_path, y_train_path, len(train_rows), config):
            print("Building shared training cache for confirmation...", flush=True)
            build_cache(train_rows, config, x_train_path, y_train_path, training=True)
        else:
            print("Reusing valid confirmation training cache.", flush=True)
        if not cache_is_valid(x_val_path, y_val_path, len(validation_rows), config):
            print("Building shared validation cache for confirmation...", flush=True)
            build_cache(validation_rows, config, x_val_path, y_val_path, training=False)
        else:
            print("Reusing valid confirmation validation cache.", flush=True)

    all_run_metrics: dict[int, list[dict]] = {}
    for candidate in candidates:
        source_trial = int(candidate["trial_number"])
        candidate_runs: list[dict] = []
        for seed in args.seeds:
            run_dir = runs_dir / f"trial_{source_trial:04d}" / f"seed_{seed}"
            run_dir.mkdir(parents=True, exist_ok=True)
            metrics_path = run_dir / "metrics.json"
            model_path = run_dir / "confirmation_model.keras"
            history_path = run_dir / "history.json"
            if metrics_path.exists() and model_path.exists() and history_path.exists():
                metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
                candidate_runs.append(metrics)
                print(f"[trial {source_trial} seed {seed}] reusing completed run", flush=True)
                continue

            parameters = dict(candidate["parameters"])
            batch_size = int(parameters.pop("batch_size"))
            tf.keras.backend.clear_session()
            tf.keras.utils.set_random_seed(seed)
            model = build_tunable_cnn(
                input_shape=(config.image_height, config.image_width, 1),
                seed=seed,
                **parameters,
            )
            train_sequence = MemmapSequence(x_train_path, y_train_path, batch_size, True, seed)
            validation_sequence = MemmapSequence(x_val_path, y_val_path, batch_size, False, seed)
            print(
                f"[trial {source_trial} seed {seed}] starting; "
                f"batch={batch_size}, parameters={model.count_params():,}",
                flush=True,
            )
            started = time.perf_counter()
            try:
                history = model.fit(
                    train_sequence,
                    validation_data=validation_sequence,
                    epochs=args.epochs,
                    callbacks=[
                        tf.keras.callbacks.EarlyStopping(
                            monitor="val_pr_auc",
                            mode="max",
                            patience=2,
                            min_delta=1e-5,
                            restore_best_weights=True,
                            verbose=1,
                        )
                    ],
                    verbose=2,
                )
                probabilities = model.predict(validation_sequence, verbose=0).reshape(-1)
                labels = np.asarray(validation_sequence.y, dtype=np.uint8)
                metrics = metric_values(labels, probabilities)
                metrics.update(
                    {
                        "source_trial": source_trial,
                        "seed": int(seed),
                        "epochs_completed": len(history.history["loss"]),
                        "elapsed_seconds": float(time.perf_counter() - started),
                        "parameter_count": int(model.count_params()),
                        "batch_size": batch_size,
                        "parameters": candidate["parameters"],
                    }
                )
                model.save(model_path)
                write_json(
                    history_path,
                    {key: [float(value) for value in values] for key, values in history.history.items()},
                )
                write_json(metrics_path, metrics)
                candidate_runs.append(metrics)
                print(json.dumps(metrics, indent=2), flush=True)
            finally:
                train_sequence.close()
                validation_sequence.close()
                del model, train_sequence, validation_sequence
                tf.keras.backend.clear_session()
                gc.collect()
        all_run_metrics[source_trial] = candidate_runs

    summaries = [
        summarize_candidate(int(candidate["trial_number"]), all_run_metrics[int(candidate["trial_number"])])
        for candidate in candidates
    ]
    ranked = sorted(summaries, key=candidate_rank_key, reverse=True)
    for rank, row in enumerate(ranked, 1):
        row["rank"] = rank
    write_csv(output_dir / "confirmation_comparison.csv", ranked)
    write_json(output_dir / "confirmation_comparison.json", ranked)
    save_comparison_plot(ranked, output_dir / "confirmation_comparison.png")

    winner_summary = ranked[0]
    winner_trial = int(winner_summary["source_trial"])
    winner_candidate = next(row for row in candidates if int(row["trial_number"]) == winner_trial)
    selection = {
        "selected_source_trial": winner_trial,
        "selection_rule": "highest three-seed mean PR-AUC, ROC-AUC, balanced accuracy, F1; then lower log loss and parameter count",
        "best_hyperparameters": winner_candidate["parameters"],
        "confirmation_summary": winner_summary,
        "seeds": [int(seed) for seed in args.seeds],
        "preprocessing": FILTER_NAME,
        "test_set_used": False,
        "next_step": "Train a fresh final model, then tune its classification threshold using validation predictions only.",
    }
    write_json(output_dir / "selected_configuration.json", selection)
    write_json(
        output_dir / "run_metadata.json",
        {
            "top_candidate_source_trials": [int(row["trial_number"]) for row in candidates],
            "seeds": [int(seed) for seed in args.seeds],
            "maximum_epochs": args.epochs,
            "train_rows": len(train_rows),
            "validation_rows": len(validation_rows),
            "test_manifest_read": False,
        },
    )
    for filename in (
        "run_hyperparameter_confirmation.py",
        "run_optuna_search.py",
        "optuna_model.py",
        "audio_features.py",
    ):
        shutil.copy2(Path(__file__).with_name(filename), output_dir / filename)
    if cache_dir.exists() and not args.keep_cache:
        shutil.rmtree(cache_dir)
    print(json.dumps(selection, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
