#!/usr/bin/env python
"""Confirm the top three PyTorch Optuna candidates across three seeds."""

from __future__ import annotations

import argparse
import copy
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
    SPLIT_DIR,
    TRAIN_MANIFEST,
    VALIDATION_MANIFEST,
    set_reproducible_seed,
    verify_manifest_hash,
    write_json,
)
from pytorch_model import BeeHaveCNN, ModelConfig, build_optimizer, keras_equivalent_parameter_count
from run_optuna_search import (
    EARLY_STOPPING_MIN_DELTA,
    EARLY_STOPPING_PATIENCE,
    MemmapBatches,
    cache_is_valid,
    evaluate,
    metric_values,
    train_epoch,
)


EXPECTED_SEARCH_DIR = Path(r"E:\BeeHave\results\pytorch_optuna_search_20261004")
EXPECTED_SEEDS = (20261003, 20261004, 20261005)
EXPECTED_TOP_CANDIDATES = 3
EXPECTED_EPOCHS = 10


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


def trial_rank_key(record: dict) -> tuple:
    return (
        float(record["validation_pr_auc"]),
        float(record["validation_roc_auc"]),
        float(record["validation_balanced_accuracy_at_0_5"]),
        float(record["validation_f1_at_0_5"]),
        -float(record["validation_log_loss"]),
        -int(record["parameter_count"]),
    )


def load_top_candidates(search_dir: Path, count: int) -> list[dict]:
    if not (search_dir / "search_complete.json").exists():
        raise RuntimeError("Optuna search is not marked complete")
    records = []
    for path in sorted((search_dir / "trial_metrics").glob("trial_*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        required = {
            "validation_pr_auc",
            "validation_roc_auc",
            "validation_balanced_accuracy_at_0_5",
            "validation_f1_at_0_5",
            "validation_log_loss",
            "parameter_count",
            "parameters",
        }
        if required.issubset(record):
            records.append(record)
    ranked = sorted(records, key=trial_rank_key, reverse=True)
    if len(ranked) < count:
        raise RuntimeError(f"Only {len(ranked)} completed candidates are available")
    return ranked[:count]


def run_one(
    candidate: dict,
    seed: int,
    epochs: int,
    device: torch.device,
    x_train: Path,
    y_train: Path,
    x_validation: Path,
    y_validation: Path,
) -> dict:
    params = dict(candidate["parameters"])
    set_reproducible_seed(seed)
    config = ModelConfig(**params)
    model = BeeHaveCNN(config)
    parameter_count = keras_equivalent_parameter_count(model)
    if parameter_count != int(candidate["parameter_count"]):
        raise RuntimeError(
            f"Trial {candidate['trial_number']} parameter mismatch: "
            f"{parameter_count} != {candidate['parameter_count']}"
        )
    model = model.to(device)
    optimizer = build_optimizer(model, config)
    criterion = nn.BCEWithLogitsLoss()
    train_batches = MemmapBatches(x_train, y_train, config.batch_size, True, seed)
    validation_batches = MemmapBatches(x_validation, y_validation, config.batch_size, False, seed)
    best_pr_auc = -np.inf
    best_state = None
    bad_epochs = 0
    history = []
    started = time.perf_counter()
    try:
        for epoch in range(epochs):
            train_loss = train_epoch(model, train_batches, optimizer, criterion, device)
            val_loss, probabilities, labels = evaluate(model, validation_batches, criterion, device)
            pr_auc = float(average_precision_score(labels, probabilities))
            roc_auc = float(roc_auc_score(labels, probabilities))
            history.append(
                {
                    "epoch": epoch + 1,
                    "train_binary_cross_entropy": train_loss,
                    "validation_binary_cross_entropy": val_loss,
                    "validation_pr_auc": pr_auc,
                    "validation_roc_auc": roc_auc,
                }
            )
            print(
                f"Trial {candidate['trial_number']} seed {seed} epoch {epoch + 1}/{epochs} "
                f"loss={train_loss:.6f} val_loss={val_loss:.6f} "
                f"val_pr_auc={pr_auc:.9f} val_roc_auc={roc_auc:.9f}",
                flush=True,
            )
            if pr_auc > best_pr_auc + EARLY_STOPPING_MIN_DELTA:
                best_pr_auc = pr_auc
                best_state = copy.deepcopy(model.state_dict())
                bad_epochs = 0
            else:
                bad_epochs += 1
                if bad_epochs >= EARLY_STOPPING_PATIENCE:
                    print(
                        f"Trial {candidate['trial_number']} seed {seed} early-stopped "
                        f"after epoch {epoch + 1}",
                        flush=True,
                    )
                    break
        if best_state is None:
            raise RuntimeError("No best state was recorded")
        model.load_state_dict(best_state)
        _, probabilities, labels = evaluate(model, validation_batches, criterion, device)
        metrics = metric_values(labels, probabilities)
        metrics.update(
            {
                "source_trial": int(candidate["trial_number"]),
                "seed": seed,
                "epochs_completed": len(history),
                "elapsed_seconds": float(time.perf_counter() - started),
                "keras_equivalent_parameter_count": parameter_count,
                "trainable_parameter_count": sum(p.numel() for p in model.parameters() if p.requires_grad),
                "batch_size": config.batch_size,
                "parameters": params,
                "history": history,
            }
        )
        return metrics
    finally:
        train_batches.close()
        validation_batches.close()
        del model, optimizer, train_batches, validation_batches, best_state
        gc.collect()
        torch.cuda.empty_cache()


def summarize(candidate: dict, runs: list[dict]) -> dict:
    metric_names = [
        "validation_pr_auc",
        "validation_roc_auc",
        "validation_log_loss",
        "validation_accuracy_at_0_5",
        "validation_balanced_accuracy_at_0_5",
        "validation_precision_at_0_5",
        "validation_recall_at_0_5",
        "validation_f1_at_0_5",
    ]
    result = {
        "source_trial": int(candidate["trial_number"]),
        "seeds_completed": len(runs),
        "keras_equivalent_parameter_count": int(candidate["parameter_count"]),
        "total_fp": int(sum(run["fp"] for run in runs)),
        "total_fn": int(sum(run["fn"] for run in runs)),
        "mean_epochs": float(np.mean([run["epochs_completed"] for run in runs])),
        "mean_elapsed_seconds": float(np.mean([run["elapsed_seconds"] for run in runs])),
    }
    for name in metric_names:
        values = np.asarray([run[name] for run in runs], dtype=np.float64)
        result[f"mean_{name}"] = float(np.mean(values))
        result[f"std_{name}"] = float(np.std(values, ddof=0))
    return result


def summary_rank_key(summary: dict) -> tuple:
    return (
        summary["mean_validation_pr_auc"],
        summary["mean_validation_roc_auc"],
        summary["mean_validation_balanced_accuracy_at_0_5"],
        summary["mean_validation_f1_at_0_5"],
        -summary["mean_validation_log_loss"],
        -summary["keras_equivalent_parameter_count"],
    )


def save_comparison_plot(summaries: list[dict], output: Path) -> None:
    names = [f"Trial {row['source_trial']}" for row in summaries]
    x = np.arange(len(names))
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    for axis, metric, title in [
        (axes[0], "validation_pr_auc", "Validation PR-AUC"),
        (axes[1], "validation_balanced_accuracy_at_0_5", "Balanced accuracy at 0.5"),
        (axes[2], "validation_log_loss", "Validation log loss"),
    ]:
        means = [row[f"mean_{metric}"] for row in summaries]
        stds = [row[f"std_{metric}"] for row in summaries]
        axis.bar(x, means, yerr=stds, capsize=5)
        axis.set_xticks(x, names)
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.25)
    figure.suptitle("PyTorch top-candidate confirmation across three seeds")
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split-dir", type=Path, default=SPLIT_DIR)
    parser.add_argument("--search-dir", type=Path, default=EXPECTED_SEARCH_DIR)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--top-candidates", type=int, default=EXPECTED_TOP_CANDIDATES)
    parser.add_argument("--epochs", type=int, default=EXPECTED_EPOCHS)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(EXPECTED_SEEDS))
    args = parser.parse_args()

    if args.split_dir.resolve() != SPLIT_DIR:
        raise SystemExit(f"Safety refusal: expected split directory {SPLIT_DIR}")
    if args.search_dir.resolve() != EXPECTED_SEARCH_DIR:
        raise SystemExit(f"Safety refusal: expected search directory {EXPECTED_SEARCH_DIR}")
    if args.top_candidates != EXPECTED_TOP_CANDIDATES:
        raise SystemExit("Safety refusal: approved confirmation requires exactly three candidates")
    if args.epochs != EXPECTED_EPOCHS or tuple(args.seeds) != EXPECTED_SEEDS:
        raise SystemExit("Safety refusal: approved confirmation configuration changed")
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
    candidates = load_top_candidates(args.search_dir.resolve(), args.top_candidates)
    derived_trials = [int(candidate["trial_number"]) for candidate in candidates]
    if derived_trials != [0, 6, 19]:
        raise RuntimeError(f"Unexpected top-three ordering: {derived_trials}")

    cache_dir = args.search_dir.resolve() / "feature_cache"
    config = FeatureConfig()
    x_train = cache_dir / "x_train.npy"
    y_train = cache_dir / "y_train.npy"
    x_validation = cache_dir / "x_validation.npy"
    y_validation = cache_dir / "y_validation.npy"
    if not cache_is_valid(x_train, y_train, len(train_rows), config):
        raise RuntimeError("Training feature cache is missing or invalid")
    if not cache_is_valid(x_validation, y_validation, len(validation_rows), config):
        raise RuntimeError("Validation feature cache is missing or invalid")

    output.mkdir(parents=True)
    runs_dir = output / "runs"
    runs_dir.mkdir()
    metadata = {
        "framework": "PyTorch",
        "phase": "top_three_multi_seed_confirmation",
        "source_search": str(args.search_dir.resolve()),
        "candidate_trial_numbers_derived_from_frozen_ranking": derived_trials,
        "seeds": list(EXPECTED_SEEDS),
        "maximum_epochs_per_run": EXPECTED_EPOCHS,
        "early_stopping": {
            "monitor": "validation PR-AUC",
            "patience": EARLY_STOPPING_PATIENCE,
            "min_delta": EARLY_STOPPING_MIN_DELTA,
            "restore_best_weights": True,
        },
        "train_manifest_sha256": train_hash,
        "validation_manifest_sha256": validation_hash,
        "test_manifest_read": False,
        "preprocessing": FILTER_NAME,
        "feature_cache_reused": str(cache_dir),
        "selection_rule": "mean PR-AUC, mean ROC-AUC, mean balanced accuracy, mean F1, lower mean log loss, lower parameter count",
    }
    write_json(output / "run_metadata.json", metadata)

    device = torch.device("cuda:0")
    all_runs = []
    summaries = []
    for candidate in candidates:
        candidate_runs = []
        for seed in EXPECTED_SEEDS:
            print(f"Starting trial {candidate['trial_number']} with seed {seed}", flush=True)
            result = run_one(
                candidate,
                seed,
                EXPECTED_EPOCHS,
                device,
                x_train,
                y_train,
                x_validation,
                y_validation,
            )
            candidate_runs.append(result)
            all_runs.append(result)
            run_path = runs_dir / f"trial_{int(candidate['trial_number']):04d}_seed_{seed}.json"
            write_json(run_path, result)
            print(json.dumps({key: value for key, value in result.items() if key != "history"}, indent=2), flush=True)
        summaries.append(summarize(candidate, candidate_runs))

    ranked = sorted(summaries, key=summary_rank_key, reverse=True)
    for index, row in enumerate(ranked, start=1):
        row["rank"] = index
    winner_summary = ranked[0]
    winner_candidate = next(
        candidate for candidate in candidates
        if int(candidate["trial_number"]) == int(winner_summary["source_trial"])
    )
    selected = {
        "selected_source_trial": int(winner_candidate["trial_number"]),
        "selection_rule": metadata["selection_rule"],
        "best_hyperparameters": winner_candidate["parameters"],
        "confirmation_summary": winner_summary,
        "seeds": list(EXPECTED_SEEDS),
        "preprocessing": FILTER_NAME,
        "framework": "PyTorch",
        "test_set_used": False,
        "next_step": "Run the controlled Adam/RMSprop scheduler pilot after explicit approval.",
    }
    write_json(output / "confirmation_runs.json", all_runs)
    write_json(output / "confirmation_comparison.json", ranked)
    write_json(output / "selected_configuration.json", selected)
    save_comparison_plot(ranked, output / "confirmation_comparison.png")
    for filename in (
        "run_hyperparameter_confirmation.py",
        "run_optuna_search.py",
        "pytorch_model.py",
        "pipeline_common.py",
        "audio_features.py",
        "experiment_protocol.json",
    ):
        shutil.copy2(Path(__file__).with_name(filename), output / filename)
    write_json(
        output / "confirmation_complete.json",
        {
            "status": "complete",
            "runs_completed": len(all_runs),
            "candidate_trials": derived_trials,
            "seeds": list(EXPECTED_SEEDS),
            "selected_source_trial": selected["selected_source_trial"],
            "test_set_used": False,
        },
    )
    print(json.dumps({"ranked_summaries": ranked, "selected": selected}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
