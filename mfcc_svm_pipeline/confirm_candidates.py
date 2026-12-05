#!/usr/bin/env python3
"""Confirm top SVM candidates with leakage-safe grouped cross-validation."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from config import (
    CONFIRMATION_DIR,
    EXPERIMENT_SEED,
    FEATURE_CACHE_DIR,
    GROUPED_CV_FOLDS,
    SEARCH_DIR,
    TRAIN_MANIFEST,
    VALIDATION_MANIFEST,
)
from mfcc_features import selected_column_indices
from pipeline_common import (
    classifier_diagnostics,
    decision_metrics,
    grouped_cv_splits,
    labels_from_rows,
    load_cache,
    read_csv,
    source_groups,
    uncalibrated_pipeline,
    write_json,
)


def confirmation_rank(record: dict) -> tuple:
    cv = record["grouped_cross_validation_metrics"]
    validation = record["full_train_to_validation_metrics"]
    return (
        cv["pr_auc_average_precision"],
        validation["pr_auc_average_precision"],
        cv["roc_auc"],
        validation["roc_auc"],
        cv["balanced_accuracy_at_decision_zero"],
        validation["balanced_accuracy_at_decision_zero"],
        -record["feature_dimension"],
        -record["full_fit_seconds"],
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--search", type=Path, default=SEARCH_DIR / "search_complete.json")
    parser.add_argument("--cache-dir", type=Path, default=FEATURE_CACHE_DIR)
    parser.add_argument("--output", type=Path, default=CONFIRMATION_DIR)
    parser.add_argument("--folds", type=int, default=GROUPED_CV_FOLDS)
    parser.add_argument("--print-config", action="store_true")
    args = parser.parse_args()
    protocol = {
        "stage": "deterministic_top_three_confirmation",
        "purpose": "replace neural-network multi-seed confirmation with grouped CV appropriate for deterministic SVM",
        "candidates": 3,
        "folds": args.folds,
        "folding": "StratifiedGroupKFold; source_group_id never crosses a fold",
        "selection_rule": [
            "grouped-CV PR-AUC", "held-out validation PR-AUC", "grouped-CV ROC-AUC",
            "held-out validation ROC-AUC", "grouped-CV balanced accuracy",
            "held-out validation balanced accuracy", "fewer features", "shorter full-data fit",
        ],
        "test_set_used": False,
    }
    if args.print_config:
        print(json.dumps(protocol, indent=2))
        return 0
    if args.output.resolve() != CONFIRMATION_DIR or args.cache_dir.resolve() != FEATURE_CACHE_DIR:
        raise SystemExit("Safety refusal: non-canonical confirmation path")
    if args.search.resolve() != (SEARCH_DIR / "search_complete.json") or args.folds != GROUPED_CV_FOLDS:
        raise SystemExit("Safety refusal: confirmation inputs differ from the frozen protocol")
    if args.output.exists():
        raise SystemExit(f"Safety refusal: confirmation output already exists: {args.output}")
    search = json.loads(args.search.read_text(encoding="utf-8"))
    if search.get("status") != "complete" or search.get("test_set_used") is not False:
        raise RuntimeError("Optuna search is incomplete or invalid")
    candidates = search["top_three_candidates_for_grouped_confirmation"]
    if len(candidates) != 3:
        raise RuntimeError("Exactly three candidates are required")

    train_rows = read_csv(TRAIN_MANIFEST)
    validation_rows = read_csv(VALIDATION_MANIFEST)
    groups = source_groups(train_rows)
    x_train_bank, y_train, _ = load_cache(args.cache_dir, "train")
    x_validation_bank, y_validation, _ = load_cache(args.cache_dir, "validation")
    if not np.array_equal(y_train, labels_from_rows(train_rows)):
        raise RuntimeError("Training labels do not match the manifest")
    if not np.array_equal(y_validation, labels_from_rows(validation_rows)):
        raise RuntimeError("Validation labels do not match the manifest")
    splits = grouped_cv_splits(y_train, groups, folds=args.folds, seed=EXPERIMENT_SEED)

    args.output.mkdir(parents=True)
    write_json(args.output / "confirmation_protocol.json", protocol)
    records: list[dict] = []
    for candidate in candidates:
        configuration = candidate["configuration"]
        columns = selected_column_indices(
            int(configuration["n_mfcc"]),
            int(configuration["delta_order"]),
            str(configuration["statistic_set"]),
        )
        x_train = np.asarray(x_train_bank[:, columns], dtype=np.float32)
        x_validation = np.asarray(x_validation_bank[:, columns], dtype=np.float32)
        oof_scores = np.full(len(y_train), np.nan, dtype=np.float64)
        fold_records = []
        cv_started = time.perf_counter()
        for fold_number, (fit_indices, holdout_indices) in enumerate(splits, start=1):
            model = uncalibrated_pipeline(configuration)
            fold_started = time.perf_counter()
            model.fit(x_train[fit_indices], y_train[fit_indices])
            fold_scores = np.asarray(model.decision_function(x_train[holdout_indices]), dtype=np.float64)
            oof_scores[holdout_indices] = fold_scores
            fold_records.append(
                {
                    "fold": fold_number,
                    "fit_rows": len(fit_indices),
                    "holdout_rows": len(holdout_indices),
                    "fit_source_groups": int(len(np.unique(groups[fit_indices]))),
                    "holdout_source_groups": int(len(np.unique(groups[holdout_indices]))),
                    "fit_seconds": time.perf_counter() - fold_started,
                    "metrics": decision_metrics(y_train[holdout_indices], fold_scores),
                }
            )
        if not np.all(np.isfinite(oof_scores)):
            raise RuntimeError("Grouped CV did not produce exactly one score per training row")
        cv_metrics = decision_metrics(y_train, oof_scores)

        full_model = uncalibrated_pipeline(configuration)
        full_started = time.perf_counter()
        full_model.fit(x_train, y_train)
        full_fit_seconds = time.perf_counter() - full_started
        diagnostics = classifier_diagnostics(full_model)
        if not diagnostics["converged"]:
            raise RuntimeError(f"Confirmed trial {candidate['trial']} failed to converge")
        validation_scores = np.asarray(full_model.decision_function(x_validation), dtype=np.float64)
        validation_metrics = decision_metrics(y_validation, validation_scores)
        record = {
            "source_optuna_trial": int(candidate["trial"]),
            "configuration": configuration,
            "feature_dimension": int(len(columns)),
            "grouped_cross_validation_metrics": cv_metrics,
            "grouped_cross_validation_seconds": time.perf_counter() - cv_started,
            "folds": fold_records,
            "full_train_to_validation_metrics": validation_metrics,
            "full_fit_seconds": full_fit_seconds,
            "classifier_diagnostics": diagnostics,
            "test_set_used": False,
        }
        records.append(record)
        write_json(args.output / f"trial_{candidate['trial']:04d}_confirmation.json", record)
        print(
            f"Confirmed trial {candidate['trial']}: CV AP={cv_metrics['pr_auc_average_precision']:.9f}, "
            f"validation AP={validation_metrics['pr_auc_average_precision']:.9f}",
            flush=True,
        )

    ranked = sorted(records, key=confirmation_rank, reverse=True)
    selected = ranked[0]
    completion = {
        "status": "complete",
        "selected_source_optuna_trial": selected["source_optuna_trial"],
        "selected_configuration": selected["configuration"],
        "selected_feature_dimension": selected["feature_dimension"],
        "selection_rule": protocol["selection_rule"],
        "ranked_candidates": ranked,
        "test_set_used": False,
        "next_stage": "fit the selected SVM on training only with group-safe sigmoid probability calibration",
    }
    write_json(args.output / "selected_configuration.json", completion)
    print(json.dumps(completion, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
