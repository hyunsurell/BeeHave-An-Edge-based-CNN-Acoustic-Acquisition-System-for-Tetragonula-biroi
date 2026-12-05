#!/usr/bin/env python3
"""Validation-only Optuna search for the MFCC + SVM comparator."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import optuna

from config import (
    EXPERIMENT_SEED,
    FEATURE_CACHE_DIR,
    OPTUNA_TRIALS,
    SEARCH_DIR,
    TRAIN_MANIFEST,
    VALIDATION_MANIFEST,
)
from mfcc_features import selected_column_indices
from pipeline_common import (
    classifier_diagnostics,
    decision_metrics,
    labels_from_rows,
    load_cache,
    read_csv,
    sha256,
    uncalibrated_pipeline,
    write_json,
)


def trial_configuration(trial: optuna.Trial) -> dict:
    kernel = trial.suggest_categorical("kernel", ["linear", "rbf"])
    configuration = {
        "n_mfcc": trial.suggest_categorical("n_mfcc", [13, 20, 30, 40]),
        "delta_order": trial.suggest_int("delta_order", 0, 2),
        "statistic_set": trial.suggest_categorical(
            "statistic_set", ["mean_std", "mean_std_percentiles"]
        ),
        "kernel": kernel,
        "C": trial.suggest_float("C", 1e-3, 1e3, log=True),
        "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
    }
    configuration["gamma"] = (
        trial.suggest_float("gamma", 1e-5, 1.0, log=True) if kernel == "rbf" else None
    )
    return configuration


def rank_key(trial: optuna.trial.FrozenTrial) -> tuple:
    attrs = trial.user_attrs
    return (
        float(attrs["validation_pr_auc"]),
        float(attrs["validation_roc_auc"]),
        float(attrs["validation_balanced_accuracy"]),
        float(attrs["validation_f1"]),
        -float(attrs["validation_proxy_log_loss"]),
        -int(attrs["feature_dimension"]),
        -float(attrs["fit_seconds"]),
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=Path, default=FEATURE_CACHE_DIR)
    parser.add_argument("--output", type=Path, default=SEARCH_DIR)
    parser.add_argument("--trials", type=int, default=OPTUNA_TRIALS)
    parser.add_argument("--seed", type=int, default=EXPERIMENT_SEED)
    parser.add_argument("--print-config", action="store_true")
    args = parser.parse_args()
    protocol = {
        "stage": "validation_only_optuna_search",
        "trials": args.trials,
        "seed": args.seed,
        "training_rows": 11_094,
        "validation_rows": 2_255,
        "primary_objective": "validation average precision (PR-AUC)",
        "tie_breakers": [
            "ROC-AUC", "balanced accuracy at decision 0", "F1 at decision 0",
            "lower proxy log loss", "smaller feature dimension", "shorter fitting time",
        ],
        "search_space": {
            "n_mfcc": [13, 20, 30, 40],
            "delta_order": [0, 1, 2],
            "statistic_set": ["mean_std", "mean_std_percentiles"],
            "kernel": ["linear (LinearSVC/LIBLINEAR)", "rbf (SVC/LIBSVM)"],
            "C": "log-uniform [1e-3, 1e3]",
            "gamma_for_rbf": "log-uniform [1e-5, 1]",
            "class_weight": [None, "balanced"],
        },
        "fixed": {
            "feature_scaling": "StandardScaler fit on training only",
            "probability_during_search": False,
            "linear_solver": "LinearSVC, dual=auto, squared_hinge, max_iter=50000; reject non-convergence",
            "rbf_solver": "SVC/LIBSVM, cache_size=4096 MiB",
            "filter": "bandpass_80_7600",
        },
        "test_set_used": False,
    }
    if args.print_config:
        print(json.dumps(protocol, indent=2))
        return 0
    if args.output.resolve() != SEARCH_DIR or args.cache_dir.resolve() != FEATURE_CACHE_DIR:
        raise SystemExit("Safety refusal: non-canonical output or cache path")
    if args.trials != OPTUNA_TRIALS or args.seed != EXPERIMENT_SEED:
        raise SystemExit("Safety refusal: approved search requires 20 trials and the frozen seed")
    if args.output.exists():
        raise SystemExit(f"Safety refusal: search output already exists: {args.output}")
    args.output.mkdir(parents=True)
    write_json(args.output / "search_protocol.json", protocol)

    x_train_bank, y_train, _ = load_cache(args.cache_dir, "train")
    x_validation_bank, y_validation, _ = load_cache(args.cache_dir, "validation")
    # Validate row ordering against the frozen manifests without opening test data.
    train_rows = read_csv(TRAIN_MANIFEST)
    validation_rows = read_csv(VALIDATION_MANIFEST)
    if not np.array_equal(y_train, labels_from_rows(train_rows)):
        raise RuntimeError("Training-cache labels do not match the manifest")
    if not np.array_equal(y_validation, labels_from_rows(validation_rows)):
        raise RuntimeError("Validation-cache labels do not match the manifest")

    trial_dir = args.output / "trial_metrics"
    trial_dir.mkdir()

    def objective(trial: optuna.Trial) -> float:
        configuration = trial_configuration(trial)
        columns = selected_column_indices(
            int(configuration["n_mfcc"]),
            int(configuration["delta_order"]),
            str(configuration["statistic_set"]),
        )
        x_train = np.asarray(x_train_bank[:, columns], dtype=np.float32)
        x_validation = np.asarray(x_validation_bank[:, columns], dtype=np.float32)
        model = uncalibrated_pipeline(configuration)
        started = time.perf_counter()
        model.fit(x_train, y_train)
        fit_seconds = time.perf_counter() - started
        diagnostics = classifier_diagnostics(model)
        if not diagnostics["converged"]:
            trial.set_user_attr("configuration", configuration)
            trial.set_user_attr("fit_seconds", fit_seconds)
            trial.set_user_attr("classifier_diagnostics", diagnostics)
            raise optuna.TrialPruned("SVM solver did not converge within the frozen limit")
        scores = np.asarray(model.decision_function(x_validation), dtype=np.float64)
        metrics = decision_metrics(y_validation, scores)
        trial.set_user_attr("configuration", configuration)
        trial.set_user_attr("feature_dimension", int(len(columns)))
        trial.set_user_attr("classifier_diagnostics", diagnostics)
        trial.set_user_attr("fit_seconds", fit_seconds)
        trial.set_user_attr("validation_pr_auc", metrics["pr_auc_average_precision"])
        trial.set_user_attr("validation_roc_auc", metrics["roc_auc"])
        trial.set_user_attr(
            "validation_balanced_accuracy", metrics["balanced_accuracy_at_decision_zero"]
        )
        trial.set_user_attr("validation_f1", metrics["f1_at_decision_zero"])
        trial.set_user_attr(
            "validation_proxy_log_loss", metrics["proxy_log_loss_expit_decision"]
        )
        write_json(
            trial_dir / f"trial_{trial.number:04d}.json",
            {
                "trial": trial.number,
                "configuration": configuration,
                "feature_dimension": int(len(columns)),
                "classifier_diagnostics": diagnostics,
                "fit_seconds": fit_seconds,
                "validation_metrics": metrics,
                "test_set_used": False,
            },
        )
        return float(metrics["pr_auc_average_precision"])

    study = optuna.create_study(
        study_name="beehave_mfcc_svm_20261006",
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=args.seed),
        storage=f"sqlite:///{(args.output / 'optuna_study.sqlite3').as_posix()}",
    )
    study.optimize(objective, n_trials=args.trials, gc_after_trial=True, show_progress_bar=False)
    completed = [trial for trial in study.trials if trial.state == optuna.trial.TrialState.COMPLETE]
    if not completed:
        raise RuntimeError("No Optuna trials completed")
    ranked = sorted(completed, key=rank_key, reverse=True)
    selected = ranked[0]
    top_candidates = []
    for trial in ranked[:3]:
        top_candidates.append(
            {
                "trial": trial.number,
                "configuration": trial.user_attrs["configuration"],
                "feature_dimension": trial.user_attrs["feature_dimension"],
                "classifier_diagnostics": trial.user_attrs["classifier_diagnostics"],
                "fit_seconds": trial.user_attrs["fit_seconds"],
                "validation_metrics": {
                    "pr_auc_average_precision": trial.user_attrs["validation_pr_auc"],
                    "roc_auc": trial.user_attrs["validation_roc_auc"],
                    "balanced_accuracy_at_decision_zero": trial.user_attrs[
                        "validation_balanced_accuracy"
                    ],
                    "f1_at_decision_zero": trial.user_attrs["validation_f1"],
                    "proxy_log_loss_expit_decision": trial.user_attrs[
                        "validation_proxy_log_loss"
                    ],
                },
            }
        )
    study.trials_dataframe().to_csv(args.output / "optuna_trials.csv", index=False)
    result = {
        "status": "complete",
        "completed_trials": len(completed),
        "selected_trial": selected.number,
        "selected_configuration": selected.user_attrs["configuration"],
        "top_three_candidates_for_grouped_confirmation": top_candidates,
        "selection_rule": protocol["primary_objective"] + "; then " + ", ".join(protocol["tie_breakers"]),
        "train_manifest_sha256": sha256(TRAIN_MANIFEST),
        "validation_manifest_sha256": sha256(VALIDATION_MANIFEST),
        "test_set_used": False,
        "next_stage": "five-fold stratified source-group confirmation of the top three candidates",
    }
    write_json(args.output / "search_complete.json", result)
    print(json.dumps(result, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
