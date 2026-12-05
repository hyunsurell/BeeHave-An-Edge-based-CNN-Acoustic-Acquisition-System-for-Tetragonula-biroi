#!/usr/bin/env python
"""Resumable PyTorch Optuna search using train/validation only."""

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
import optuna
import torch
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
from torch import nn

from audio_features import FeatureConfig, ManifestAudioReader, extract_feature, read_manifest
from pipeline_common import (
    EXPECTED_COUNTS,
    FILTER_NAME,
    SEED,
    SPLIT_DIR,
    TRAIN_MANIFEST,
    VALIDATION_MANIFEST,
    set_reproducible_seed,
    sha256_file,
    verify_manifest_hash,
    write_json,
)
from pytorch_model import (
    BeeHaveCNN,
    ModelConfig,
    build_optimizer,
    keras_equivalent_parameter_count,
)


EXPECTED_RECOMMENDATION = Path(
    r"E:\BeeHave\results\preprocessing_ablation_20261003\recommended_preprocessing.json"
)
MAX_PARAMETERS = 1_000_000
EARLY_STOPPING_PATIENCE = 2
EARLY_STOPPING_MIN_DELTA = 1e-5


class MemmapBatches:
    def __init__(self, x_path: Path, y_path: Path, batch_size: int, shuffle: bool, seed: int):
        self.x = np.load(x_path, mmap_mode="r")
        self.y = np.load(y_path, mmap_mode="r")
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.rng = np.random.default_rng(seed)
        self.indices = np.arange(len(self.y))

    def __len__(self) -> int:
        return int(np.ceil(len(self.indices) / self.batch_size))

    def batches(self, device: torch.device):
        if self.shuffle:
            self.rng.shuffle(self.indices)
        for start in range(0, len(self.indices), self.batch_size):
            chosen = self.indices[start : start + self.batch_size]
            # Cache is NHWC float16, identical to Keras. Only layout and dtype change here.
            x_np = np.asarray(self.x[chosen], dtype=np.float32).transpose(0, 3, 1, 2).copy()
            y_np = np.asarray(self.y[chosen], dtype=np.float32).copy()
            yield torch.from_numpy(x_np).to(device), torch.from_numpy(y_np).to(device)

    def close(self) -> None:
        for name in ("x", "y"):
            array = getattr(self, name, None)
            mmap = getattr(array, "_mmap", None)
            if mmap is not None:
                mmap.close()
            setattr(self, name, None)


def validate_rows(rows: list[dict[str, str]], split: str) -> None:
    expected = EXPECTED_COUNTS[split]
    labels = np.asarray([int(row["supervised_label"]) for row in rows], dtype=np.uint8)
    observed = {
        "rows": len(rows),
        "non_bee": int(np.sum(labels == 0)),
        "bee": int(np.sum(labels == 1)),
    }
    if observed != expected:
        raise RuntimeError(f"{split} manifest counts changed: {observed} != {expected}")
    if any(row.get("split") != split for row in rows):
        raise RuntimeError(f"{split} manifest contains unexpected split values")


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
            x[index] = extract_feature(
                reader.read(row),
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
        valid = (
            x.shape == (expected_rows, config.image_height, config.image_width, 1)
            and x.dtype == np.float16
            and y.shape == (expected_rows,)
            and y.dtype == np.uint8
        )
        if getattr(x, "_mmap", None) is not None:
            x._mmap.close()
        if getattr(y, "_mmap", None) is not None:
            y._mmap.close()
        return bool(valid)
    except Exception:
        return False


def train_epoch(
    model: BeeHaveCNN,
    batches: MemmapBatches,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    total_rows = 0
    for inputs, labels in batches.batches(device):
        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        count = len(labels)
        total_loss += float(loss.detach()) * count
        total_rows += count
    return total_loss / total_rows


@torch.inference_mode()
def evaluate(
    model: BeeHaveCNN,
    batches: MemmapBatches,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    total_rows = 0
    probabilities = []
    labels_all = []
    for inputs, labels in batches.batches(device):
        logits = model(inputs)
        loss = criterion(logits, labels)
        count = len(labels)
        total_loss += float(loss) * count
        total_rows += count
        probabilities.append(torch.sigmoid(logits).cpu().numpy())
        labels_all.append(labels.cpu().numpy())
    return total_loss / total_rows, np.concatenate(probabilities), np.concatenate(labels_all).astype(np.uint8)


def metric_values(labels: np.ndarray, probabilities: np.ndarray) -> dict[str, float | int]:
    predictions = (probabilities >= 0.5).astype(np.uint8)
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    clipped = np.clip(np.asarray(probabilities, dtype=np.float64), 1e-7, 1 - 1e-7)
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
    completed = [
        trial for trial in study.trials
        if trial.state == optuna.trial.TrialState.COMPLETE and "validation_pr_auc" in trial.user_attrs
    ]
    if not completed:
        return
    completed.sort(key=lambda trial: trial.number)
    figure, axis = plt.subplots(figsize=(10, 5.5))
    numbers = [trial.number for trial in completed]
    values = [float(trial.user_attrs["validation_pr_auc"]) for trial in completed]
    axis.scatter(numbers, values, label="Completed trial", alpha=0.8)
    axis.plot(numbers, np.maximum.accumulate(values), color="tab:red", label="Best so far")
    axis.set(xlabel="Optuna trial", ylabel="Validation PR-AUC", title="PyTorch Optuna optimization history")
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
    write_json(output_dir / "hyperparameter_importance.json", importance)
    figure, axis = plt.subplots(figsize=(10, 6))
    names = list(reversed(list(importance)))
    axis.barh(names, [importance[name] for name in names])
    axis.set(xlabel="Optuna importance", title="PyTorch hyperparameter importance")
    axis.grid(axis="x", alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_dir / "hyperparameter_importance.png", dpi=180)
    plt.close(figure)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split-dir", type=Path, default=SPLIT_DIR)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--keep-cache", action="store_true")
    args = parser.parse_args()

    if args.split_dir.resolve() != SPLIT_DIR:
        raise SystemExit(f"Safety refusal: expected split directory {SPLIT_DIR}")
    if args.trials != 20 or args.epochs != 10:
        raise SystemExit("Safety refusal: approved Stage 2 requires exactly 20 trials and 10 maximum epochs")
    if not torch.cuda.is_available():
        raise SystemExit("Safety refusal: approved Stage 2 requires the verified CUDA GPU")
    recommendation = json.loads(EXPECTED_RECOMMENDATION.read_text(encoding="utf-8"))
    if recommendation.get("winner") != FILTER_NAME or recommendation.get("test_set_used") is not False:
        raise SystemExit("Frozen preprocessing recommendation is invalid")

    train_hash = verify_manifest_hash("train")
    validation_hash = verify_manifest_hash("validation")
    train_rows = read_manifest(TRAIN_MANIFEST)
    validation_rows = read_manifest(VALIDATION_MANIFEST)
    validate_rows(train_rows, "train")
    validate_rows(validation_rows, "validation")

    output_dir = args.output.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    trials_dir = output_dir / "trial_metrics"
    trials_dir.mkdir(exist_ok=True)
    cache_dir = output_dir / "feature_cache"
    cache_dir.mkdir(exist_ok=True)
    config = FeatureConfig()
    x_train_path = cache_dir / "x_train.npy"
    y_train_path = cache_dir / "y_train.npy"
    x_val_path = cache_dir / "x_validation.npy"
    y_val_path = cache_dir / "y_validation.npy"
    if not cache_is_valid(x_train_path, y_train_path, len(train_rows), config):
        print("Building the training feature cache once for all PyTorch trials...", flush=True)
        build_cache(train_rows, config, x_train_path, y_train_path, training=True)
    else:
        print("Reusing valid training feature cache.", flush=True)
    if not cache_is_valid(x_val_path, y_val_path, len(validation_rows), config):
        print("Building the validation feature cache once for all PyTorch trials...", flush=True)
        build_cache(validation_rows, config, x_val_path, y_val_path, training=False)
    else:
        print("Reusing valid validation feature cache.", flush=True)

    device = torch.device("cuda:0")
    metadata = {
        "framework": "PyTorch",
        "torch_version": torch.__version__,
        "compiled_cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(0),
        "objective": "maximize exact validation average precision (PR-AUC)",
        "selection_tie_breakers": [
            "validation ROC-AUC",
            "balanced accuracy at threshold 0.5",
            "F1 at threshold 0.5",
            "lower validation log loss",
            "lower Keras-equivalent parameter count",
        ],
        "target_total_trials": args.trials,
        "maximum_epochs_per_trial": args.epochs,
        "early_stopping": {
            "monitor": "validation PR-AUC",
            "mode": "max",
            "patience": EARLY_STOPPING_PATIENCE,
            "min_delta": EARLY_STOPPING_MIN_DELTA,
            "restore_best_weights": True,
        },
        "sampler": {"name": "TPESampler", "seed": SEED, "multivariate": True},
        "pruner": {"name": "MedianPruner", "startup_trials": 5, "warmup_steps": 2, "interval_steps": 1},
        "filter": FILTER_NAME,
        "feature_configuration": config.to_dict(),
        "feature_cache": {"layout": "NHWC", "dtype": "float16", "pytorch_layout": "NCHW float32"},
        "train_rows": len(train_rows),
        "validation_rows": len(validation_rows),
        "train_manifest_sha256": train_hash,
        "validation_manifest_sha256": validation_hash,
        "test_manifest_read": False,
        "seed": SEED,
        "maximum_model_parameters": MAX_PARAMETERS,
        "optimizer_parity": {
            "batchnorm_eps": 0.001,
            "pytorch_batchnorm_momentum": 0.01,
            "rmsprop_alpha": 0.9,
            "optimizer_eps": 1e-7,
            "l2_mapping": "weight_decay=2*l2 on hidden Conv/Dense kernels only",
        },
    }
    write_json(output_dir / "run_metadata.json", metadata)

    database_path = output_dir / "optuna_study.sqlite3"
    study = optuna.create_study(
        study_name="beehave_pytorch_cnn_80_7600_v1",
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
            "batch_size": trial.suggest_categorical("batch_size", [32, 64, 128]),
        }
        set_reproducible_seed(SEED)
        model_config = ModelConfig(**params)
        model = BeeHaveCNN(model_config)
        parameter_count = keras_equivalent_parameter_count(model)
        trial.set_user_attr("parameter_count", parameter_count)
        if parameter_count > MAX_PARAMETERS:
            raise optuna.TrialPruned(f"model has {parameter_count:,} parameters")

        model = model.to(device)
        optimizer = build_optimizer(model, model_config)
        criterion = nn.BCEWithLogitsLoss()
        train_batches = MemmapBatches(x_train_path, y_train_path, params["batch_size"], True, SEED)
        validation_batches = MemmapBatches(x_val_path, y_val_path, params["batch_size"], False, SEED)
        started = time.perf_counter()
        best_pr_auc = -np.inf
        best_state = None
        bad_epochs = 0
        history = []
        try:
            for epoch in range(args.epochs):
                train_loss = train_epoch(model, train_batches, optimizer, criterion, device)
                validation_loss, probabilities, labels = evaluate(model, validation_batches, criterion, device)
                validation_pr_auc = float(average_precision_score(labels, probabilities))
                validation_roc_auc = float(roc_auc_score(labels, probabilities))
                history.append(
                    {
                        "epoch": epoch + 1,
                        "train_binary_cross_entropy": train_loss,
                        "validation_binary_cross_entropy": validation_loss,
                        "validation_pr_auc": validation_pr_auc,
                        "validation_roc_auc": validation_roc_auc,
                    }
                )
                print(
                    f"Trial {trial.number} epoch {epoch + 1}/{args.epochs} "
                    f"loss={train_loss:.6f} val_loss={validation_loss:.6f} "
                    f"val_pr_auc={validation_pr_auc:.9f} val_roc_auc={validation_roc_auc:.9f}",
                    flush=True,
                )
                trial.report(validation_pr_auc, step=epoch)
                if trial.should_prune():
                    raise optuna.TrialPruned(f"pruned after epoch {epoch + 1}")
                if validation_pr_auc > best_pr_auc + EARLY_STOPPING_MIN_DELTA:
                    best_pr_auc = validation_pr_auc
                    best_state = copy.deepcopy(model.state_dict())
                    bad_epochs = 0
                else:
                    bad_epochs += 1
                    if bad_epochs >= EARLY_STOPPING_PATIENCE:
                        print(f"Trial {trial.number} early-stopped after epoch {epoch + 1}", flush=True)
                        break

            if best_state is None:
                raise RuntimeError("No best model state was recorded")
            model.load_state_dict(best_state)
            _, probabilities, labels = evaluate(model, validation_batches, criterion, device)
            metrics = metric_values(labels, probabilities)
            metrics.update(
                {
                    "trial_number": trial.number,
                    "epochs_completed": len(history),
                    "elapsed_seconds": float(time.perf_counter() - started),
                    "parameter_count": parameter_count,
                    "trainable_parameter_count": sum(p.numel() for p in model.parameters() if p.requires_grad),
                    "batch_size": params["batch_size"],
                    "parameters": trial.params,
                    "history": history,
                }
            )
            for key, value in metrics.items():
                if key not in {"parameters", "history", "trial_number"}:
                    trial.set_user_attr(key, value)
            write_json(trials_dir / f"trial_{trial.number:04d}.json", metrics)
            print(json.dumps({key: value for key, value in metrics.items() if key != "history"}, indent=2), flush=True)
            return float(metrics["validation_pr_auc"])
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                trial.set_user_attr("prune_reason", "CUDA out of memory")
                raise optuna.TrialPruned("CUDA out of memory") from exc
            raise
        finally:
            train_batches.close()
            validation_batches.close()
            del model, optimizer, train_batches, validation_batches, best_state
            gc.collect()
            torch.cuda.empty_cache()

    remaining = max(0, args.trials - len(study.trials))
    if remaining:
        print(f"Starting {remaining} PyTorch trial(s); target total is {args.trials}.", flush=True)
        study.optimize(objective, n_trials=remaining, gc_after_trial=True, show_progress_bar=False)
    else:
        print(f"Study already contains {len(study.trials)} trials.", flush=True)

    study.trials_dataframe().to_csv(output_dir / "optuna_trials.csv", index=False, encoding="utf-8-sig")
    completed = [
        trial for trial in study.trials
        if trial.state == optuna.trial.TrialState.COMPLETE and "validation_pr_auc" in trial.user_attrs
    ]
    if not completed:
        raise RuntimeError("No PyTorch Optuna trial completed")
    ranked = sorted(completed, key=completed_rank_key, reverse=True)
    best = ranked[0]
    best_result = {
        "selected_trial_number": best.number,
        "selection_rule": "PR-AUC, ROC-AUC, balanced accuracy, F1, lower log loss, then lower parameter count",
        "best_hyperparameters": best.params,
        "validation_metrics": {
            key: value for key, value in best.user_attrs.items()
            if key.startswith("validation_") or key in {"tn", "fp", "fn", "tp"}
        },
        "keras_equivalent_parameter_count": best.user_attrs["parameter_count"],
        "preprocessing": FILTER_NAME,
        "framework": "PyTorch",
        "test_set_used": False,
        "note": "Requires multi-seed confirmation before optimizer pilot or final training.",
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
    for filename in ("run_optuna_search.py", "pytorch_model.py", "pipeline_common.py", "audio_features.py", "experiment_protocol.json"):
        shutil.copy2(Path(__file__).with_name(filename), output_dir / filename)
    if not args.keep_cache:
        shutil.rmtree(cache_dir)
    write_json(output_dir / "search_complete.json", {"status": "complete", **summary})
    print(json.dumps({"summary": summary, "best": best_result}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
