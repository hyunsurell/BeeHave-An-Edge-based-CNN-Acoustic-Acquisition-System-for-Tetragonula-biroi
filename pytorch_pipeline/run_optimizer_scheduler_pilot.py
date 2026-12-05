#!/usr/bin/env python
"""Controlled PyTorch Adam/RMSprop and scheduler pilot."""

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
from run_optuna_search import MemmapBatches, cache_is_valid, evaluate, metric_values, train_epoch


EXPECTED_CONFIRMATION = Path(
    r"E:\BeeHave\results\pytorch_hyperparameter_confirmation_20261004\selected_configuration.json"
)
EXPECTED_SEARCH_DIR = Path(r"E:\BeeHave\results\pytorch_optuna_search_20261004")
PILOT_SEED = 20261006
PILOT_EPOCHS = 20
EXPECTED_PARAMETER_COUNT = 183_683
EXPECTED_RMSPROP_LR = 0.00031600011051975446
EXPECTED_ADAM_LR = 0.0010277075530272055
SCHEDULER_CONFIG = {
    "monitor": "validation_loss_including_l2_regularization",
    "mode": "min",
    "factor": 0.5,
    "patience": 3,
    "min_delta": 1e-4,
    "min_lr": 1e-6,
    "cooldown": 0,
}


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


def derive_best_adam_learning_rate(search_dir: Path) -> tuple[int, float]:
    records = []
    for path in (search_dir / "trial_metrics").glob("trial_*.json"):
        record = json.loads(path.read_text(encoding="utf-8"))
        if record["parameters"]["optimizer_name"] == "adam":
            records.append(record)
    if not records:
        raise RuntimeError("No completed Adam Optuna trial is available")
    winner = sorted(records, key=trial_rank_key, reverse=True)[0]
    return int(winner["trial_number"]), float(winner["parameters"]["learning_rate"])


def learning_rate(optimizer: torch.optim.Optimizer) -> float:
    values = {float(group["lr"]) for group in optimizer.param_groups}
    if len(values) != 1:
        raise RuntimeError(f"Optimizer parameter groups have different learning rates: {values}")
    return values.pop()


def keras_l2_penalty(model: BeeHaveCNN, l2_strength: float) -> torch.Tensor:
    """Keras regularizes hidden Conv/Dense kernels, not BN or output weights."""
    terms = [module.weight.square().sum() for module in model.modules() if isinstance(module, nn.Conv2d)]
    terms.append(model.dense.weight.square().sum())
    return l2_strength * torch.stack(terms).sum()


def run_condition(
    name: str,
    optimizer_name: str,
    initial_lr: float,
    use_scheduler: bool,
    base_parameters: dict,
    device: torch.device,
    cache_paths: tuple[Path, Path, Path, Path],
    condition_dir: Path,
) -> tuple[dict, dict]:
    parameters = dict(base_parameters)
    parameters["optimizer_name"] = optimizer_name
    parameters["learning_rate"] = initial_lr
    config = ModelConfig(**parameters)
    set_reproducible_seed(PILOT_SEED)
    model = BeeHaveCNN(config)
    count = keras_equivalent_parameter_count(model)
    if count != EXPECTED_PARAMETER_COUNT:
        raise RuntimeError(f"{name} has {count:,} parameters; expected {EXPECTED_PARAMETER_COUNT:,}")
    model = model.to(device)
    optimizer = build_optimizer(model, config)
    scheduler = None
    if use_scheduler:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=SCHEDULER_CONFIG["factor"],
            patience=SCHEDULER_CONFIG["patience"],
            threshold=SCHEDULER_CONFIG["min_delta"],
            threshold_mode="abs",
            cooldown=SCHEDULER_CONFIG["cooldown"],
            min_lr=SCHEDULER_CONFIG["min_lr"],
        )
    x_train, y_train, x_validation, y_validation = cache_paths
    train_batches = MemmapBatches(x_train, y_train, config.batch_size, True, PILOT_SEED)
    validation_batches = MemmapBatches(x_validation, y_validation, config.batch_size, False, PILOT_SEED)
    criterion = nn.BCEWithLogitsLoss()
    history = {
        "train_binary_cross_entropy": [],
        "validation_binary_cross_entropy": [],
        "validation_l2_penalty": [],
        "validation_loss_including_l2": [],
        "validation_pr_auc": [],
        "validation_roc_auc": [],
        "learning_rate": [],
    }
    best_loss = np.inf
    best_epoch = None
    best_state = None
    started = time.perf_counter()
    try:
        for epoch in range(PILOT_EPOCHS):
            train_loss = train_epoch(model, train_batches, optimizer, criterion, device)
            val_bce, probabilities, labels = evaluate(model, validation_batches, criterion, device)
            l2_penalty = float(keras_l2_penalty(model, config.l2_strength).detach())
            val_loss = val_bce + l2_penalty
            pr_auc = float(average_precision_score(labels, probabilities))
            roc_auc = float(roc_auc_score(labels, probabilities))
            if val_loss < best_loss:
                best_loss = val_loss
                best_epoch = epoch + 1
                best_state = copy.deepcopy(model.state_dict())
                torch.save(
                    {
                        "state_dict": best_state,
                        "model_config": config.to_dict(),
                        "epoch": best_epoch,
                        "validation_loss_including_l2": best_loss,
                        "framework": "PyTorch",
                    },
                    condition_dir / "best_validation_loss_model.pt",
                )
            if scheduler is not None:
                scheduler.step(val_loss)
            current_lr = learning_rate(optimizer)
            history["train_binary_cross_entropy"].append(train_loss)
            history["validation_binary_cross_entropy"].append(val_bce)
            history["validation_l2_penalty"].append(l2_penalty)
            history["validation_loss_including_l2"].append(val_loss)
            history["validation_pr_auc"].append(pr_auc)
            history["validation_roc_auc"].append(roc_auc)
            history["learning_rate"].append(current_lr)
            print(
                f"[{name}] epoch {epoch + 1}/{PILOT_EPOCHS} "
                f"loss={train_loss:.6f} val_bce={val_bce:.6f} val_loss={val_loss:.6f} "
                f"val_pr_auc={pr_auc:.9f} val_roc_auc={roc_auc:.9f} lr={current_lr:.10g}",
                flush=True,
            )
        if len(history["train_binary_cross_entropy"]) != PILOT_EPOCHS:
            raise RuntimeError(f"{name} did not complete all {PILOT_EPOCHS} epochs")
        if best_state is None or best_epoch is None:
            raise RuntimeError(f"{name} did not create a best checkpoint")
        model.load_state_dict(best_state)
        _, probabilities, labels = evaluate(model, validation_batches, criterion, device)
        metrics = metric_values(labels, probabilities)
        metrics.update(
            {
                "condition": name,
                "optimizer": optimizer_name,
                "scheduler": use_scheduler,
                "initial_learning_rate": initial_lr,
                "final_learning_rate": history["learning_rate"][-1],
                "epochs_completed": PILOT_EPOCHS,
                "best_epoch_by_validation_loss": best_epoch,
                "best_validation_loss_during_fit": best_loss,
                "elapsed_seconds": float(time.perf_counter() - started),
                "keras_equivalent_parameter_count": count,
                "trainable_parameter_count": sum(p.numel() for p in model.parameters() if p.requires_grad),
                "batch_size": config.batch_size,
                "seed": PILOT_SEED,
            }
        )
        return metrics, history
    finally:
        train_batches.close()
        validation_batches.close()
        del model, optimizer, scheduler, train_batches, validation_batches, best_state
        gc.collect()
        torch.cuda.empty_cache()


def rank_key(metrics: dict) -> tuple:
    return (
        metrics["validation_pr_auc"],
        metrics["validation_roc_auc"],
        metrics["validation_balanced_accuracy_at_0_5"],
        metrics["validation_f1_at_0_5"],
        -metrics["validation_log_loss"],
    )


def save_plot(histories: dict[str, dict], output: Path) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(16, 5))
    for name, history in histories.items():
        epochs = np.arange(1, len(history["validation_loss_including_l2"]) + 1)
        axes[0].plot(epochs, history["validation_loss_including_l2"], marker="o", markersize=3, label=name)
        axes[1].plot(epochs, history["validation_pr_auc"], marker="o", markersize=3, label=name)
        axes[2].plot(epochs, history["learning_rate"], marker="o", markersize=3, label=name)
    axes[0].set(title="Validation loss including L2", xlabel="Epoch", ylabel="Loss")
    axes[1].set(title="Validation PR-AUC", xlabel="Epoch", ylabel="PR-AUC")
    axes[2].set(title="Learning rate", xlabel="Epoch", ylabel="Learning rate")
    axes[2].set_yscale("log")
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    figure.suptitle("PyTorch optimizer and learning-rate-scheduler pilot")
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split-dir", type=Path, default=SPLIT_DIR)
    parser.add_argument("--confirmation", type=Path, default=EXPECTED_CONFIRMATION)
    parser.add_argument("--search-dir", type=Path, default=EXPECTED_SEARCH_DIR)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=PILOT_EPOCHS)
    parser.add_argument("--seed", type=int, default=PILOT_SEED)
    args = parser.parse_args()

    if args.split_dir.resolve() != SPLIT_DIR:
        raise SystemExit(f"Safety refusal: expected split directory {SPLIT_DIR}")
    if args.confirmation.resolve() != EXPECTED_CONFIRMATION:
        raise SystemExit(f"Safety refusal: expected confirmation {EXPECTED_CONFIRMATION}")
    if args.search_dir.resolve() != EXPECTED_SEARCH_DIR:
        raise SystemExit(f"Safety refusal: expected search directory {EXPECTED_SEARCH_DIR}")
    if args.epochs != PILOT_EPOCHS or args.seed != PILOT_SEED:
        raise SystemExit("Safety refusal: approved pilot configuration changed")
    if not torch.cuda.is_available():
        raise SystemExit("Safety refusal: CUDA is unavailable")

    output = args.output.resolve()
    if (output / "pilot_complete.json").exists():
        raise SystemExit(f"Safety refusal: completed output already exists: {output}")
    output.mkdir(parents=True, exist_ok=True)
    train_hash = verify_manifest_hash("train")
    validation_hash = verify_manifest_hash("validation")
    train_rows = read_manifest(TRAIN_MANIFEST)
    validation_rows = read_manifest(VALIDATION_MANIFEST)
    validate_rows(train_rows, "train")
    validate_rows(validation_rows, "validation")

    selected = json.loads(args.confirmation.read_text(encoding="utf-8"))
    if selected.get("selected_source_trial") != 0 or selected.get("test_set_used") is not False:
        raise RuntimeError("Confirmed configuration is not the frozen Trial 0 selection")
    base_parameters = dict(selected["best_hyperparameters"])
    rmsprop_lr = float(base_parameters["learning_rate"])
    adam_trial, adam_lr = derive_best_adam_learning_rate(args.search_dir.resolve())
    if not np.isclose(rmsprop_lr, EXPECTED_RMSPROP_LR, rtol=0, atol=1e-15):
        raise RuntimeError(f"Unexpected RMSprop learning rate: {rmsprop_lr}")
    if adam_trial != 3 or not np.isclose(adam_lr, EXPECTED_ADAM_LR, rtol=0, atol=1e-15):
        raise RuntimeError(f"Unexpected best Adam source: trial={adam_trial}, lr={adam_lr}")

    cache_dir = args.search_dir.resolve() / "feature_cache"
    config = FeatureConfig()
    cache_paths = (
        cache_dir / "x_train.npy",
        cache_dir / "y_train.npy",
        cache_dir / "x_validation.npy",
        cache_dir / "y_validation.npy",
    )
    if not cache_is_valid(cache_paths[0], cache_paths[1], len(train_rows), config):
        raise RuntimeError("Training cache is missing or invalid")
    if not cache_is_valid(cache_paths[2], cache_paths[3], len(validation_rows), config):
        raise RuntimeError("Validation cache is missing or invalid")

    conditions = (
        ("rmsprop_fixed", "rmsprop", rmsprop_lr, False),
        ("rmsprop_scheduler", "rmsprop", rmsprop_lr, True),
        ("adam_fixed", "adam", adam_lr, False),
        ("adam_scheduler", "adam", adam_lr, True),
    )
    metadata = {
        "framework": "PyTorch",
        "phase": "optimizer_scheduler_pilot",
        "confirmed_source_trial": 0,
        "fixed_architecture_hyperparameters": {
            key: value for key, value in base_parameters.items()
            if key not in {"optimizer_name", "learning_rate"}
        },
        "conditions": [
            {"name": name, "optimizer": optimizer, "initial_learning_rate": lr, "scheduler": scheduler}
            for name, optimizer, lr, scheduler in conditions
        ],
        "adam_learning_rate_source_trial": adam_trial,
        "scheduler_configuration": SCHEDULER_CONFIG,
        "epochs_per_condition": PILOT_EPOCHS,
        "seed": PILOT_SEED,
        "train_manifest_sha256": train_hash,
        "validation_manifest_sha256": validation_hash,
        "test_manifest_read": False,
        "preprocessing": FILTER_NAME,
        "selection_rule": "PR-AUC, ROC-AUC, balanced accuracy, F1, then lower log loss",
    }
    write_json(output / "run_metadata.json", metadata)

    device = torch.device("cuda:0")
    all_metrics = []
    histories = {}
    for name, optimizer_name, initial_lr, use_scheduler in conditions:
        condition_dir = output / name
        condition_dir.mkdir(exist_ok=True)
        metrics_path = condition_dir / "validation_metrics.json"
        history_path = condition_dir / "history.json"
        checkpoint_path = condition_dir / "best_validation_loss_model.pt"
        if metrics_path.exists() and history_path.exists() and checkpoint_path.exists():
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            history = json.loads(history_path.read_text(encoding="utf-8"))
            print(f"[{name}] reusing completed condition", flush=True)
        else:
            print(
                f"[{name}] starting {PILOT_EPOCHS} complete epochs; "
                f"optimizer={optimizer_name}, lr={initial_lr}, scheduler={use_scheduler}",
                flush=True,
            )
            metrics, history = run_condition(
                name,
                optimizer_name,
                initial_lr,
                use_scheduler,
                base_parameters,
                device,
                cache_paths,
                condition_dir,
            )
            write_json(metrics_path, metrics)
            write_json(history_path, history)
            print(json.dumps(metrics, indent=2), flush=True)
        all_metrics.append(metrics)
        histories[name] = history

    ranked = sorted(all_metrics, key=rank_key, reverse=True)
    for index, row in enumerate(ranked, start=1):
        row["rank"] = index
    winner = ranked[0]
    recommendation = {
        "recommended_condition": winner["condition"],
        "selection_rule": metadata["selection_rule"],
        "recommended_optimizer": winner["optimizer"],
        "recommended_scheduler": winner["scheduler"],
        "recommended_initial_learning_rate": winner["initial_learning_rate"],
        "observed_best_epoch_by_validation_loss": winner["best_epoch_by_validation_loss"],
        "scheduler_configuration": SCHEDULER_CONFIG,
        "framework": "PyTorch",
        "test_set_used": False,
        "warning": "Pilot recommendation requires user review before final training.",
    }
    write_json(output / "pilot_comparison.json", ranked)
    write_json(output / "pilot_recommendation.json", recommendation)
    save_plot(histories, output / "pilot_learning_curves.png")
    for filename in (
        "run_optimizer_scheduler_pilot.py",
        "run_optuna_search.py",
        "pytorch_model.py",
        "pipeline_common.py",
        "audio_features.py",
        "experiment_protocol.json",
    ):
        shutil.copy2(Path(__file__).with_name(filename), output / filename)
    write_json(
        output / "pilot_complete.json",
        {
            "status": "complete",
            "conditions_completed": len(all_metrics),
            "epochs_per_condition": PILOT_EPOCHS,
            "recommended_condition": winner["condition"],
            "test_set_used": False,
        },
    )
    print(json.dumps({"ranked_conditions": ranked, "recommendation": recommendation}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
