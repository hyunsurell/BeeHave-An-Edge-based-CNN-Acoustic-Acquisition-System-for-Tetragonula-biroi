#!/usr/bin/env python
"""Stage-1 checks only: no search, training, threshold tuning, or test access."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from audio_features import FeatureConfig, ManifestAudioReader, extract_feature, read_manifest
from pipeline_common import (
    EXPECTED_COUNTS,
    FILTER_NAME,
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
    block_filters,
    build_optimizer,
    keras_equivalent_parameter_count,
    trainable_parameter_count,
)


EXPECTED_TRAINABLE_PARAMETERS = 84_109
EXPECTED_KERAS_EQUIVALENT_PARAMETERS = 84_497


def package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def validate_rows(rows: list[dict[str, str]], split: str) -> dict:
    labels = np.asarray([int(row["supervised_label"]) for row in rows], dtype=np.uint8)
    expected = EXPECTED_COUNTS[split]
    observed = {
        "rows": len(rows),
        "non_bee": int(np.sum(labels == 0)),
        "bee": int(np.sum(labels == 1)),
    }
    if observed != expected:
        raise RuntimeError(f"{split} counts changed: {observed} != {expected}")
    if any(row["split"] != split for row in rows):
        raise RuntimeError(f"{split} manifest contains an unexpected split value")
    return observed


def extract_fixed_examples(config: FeatureConfig) -> tuple[np.ndarray, np.ndarray, list[str]]:
    train_rows = read_manifest(TRAIN_MANIFEST)
    validation_rows = read_manifest(VALIDATION_MANIFEST)
    validate_rows(train_rows, "train")
    validate_rows(validation_rows, "validation")
    chosen = [train_rows[0], train_rows[-1], validation_rows[0], validation_rows[-1]]
    features = []
    labels = []
    ids = []
    with ManifestAudioReader(config) as reader:
        for index, row in enumerate(chosen):
            training = index < 2
            waveform = reader.read(row)
            feature = extract_feature(
                waveform,
                FILTER_NAME,
                config,
                training=training,
                sample_id=row["sample_id"],
            )
            if feature.shape != (128, 128, 1) or feature.dtype != np.float32:
                raise RuntimeError(f"Unexpected feature: {feature.shape} {feature.dtype}")
            if not np.isfinite(feature).all():
                raise RuntimeError("Feature contains NaN or infinity")
            features.append(feature)
            labels.append(int(row["supervised_label"]))
            ids.append(row["sample_id"])
    return np.stack(features), np.asarray(labels, dtype=np.float32), ids


def device_check(device: torch.device, inputs: torch.Tensor, labels: torch.Tensor) -> dict:
    set_reproducible_seed(20261003)
    config = ModelConfig()
    model = BeeHaveCNN(config).to(device)
    optimizer = build_optimizer(model, config)
    criterion = nn.BCEWithLogitsLoss()
    model.train()
    optimizer.zero_grad(set_to_none=True)
    started = time.perf_counter()
    logits = model(inputs.to(device))
    loss = criterion(logits, labels.to(device))
    loss.backward()
    optimizer.step()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    if logits.shape != (len(labels),) or not torch.isfinite(loss):
        raise RuntimeError(f"Invalid {device} smoke-test output")
    return {
        "device": str(device),
        "loss": float(loss.detach().cpu()),
        "logit_shape": list(logits.shape),
        "forward_backward_step_seconds": elapsed,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frozen-audio-features", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise SystemExit(f"Safety refusal: preflight output already exists: {output}")

    train_hash = verify_manifest_hash("train")
    validation_hash = verify_manifest_hash("validation")
    local_audio_features = Path(__file__).with_name("audio_features.py")
    copied_hash = sha256_file(local_audio_features)
    source_hash = sha256_file(args.frozen_audio_features.resolve())
    if copied_hash != source_hash:
        raise RuntimeError("The PyTorch audio_features.py is not byte-identical to the frozen pipeline")

    feature_config = FeatureConfig()
    features_nhwc, labels_np, sample_ids = extract_fixed_examples(feature_config)
    features_nchw = np.transpose(features_nhwc, (0, 3, 1, 2)).copy()
    round_trip = np.transpose(features_nchw, (0, 2, 3, 1))
    max_transpose_error = float(np.max(np.abs(features_nhwc - round_trip)))
    if max_transpose_error != 0.0:
        raise RuntimeError(f"NHWC/NCHW transpose changed values: {max_transpose_error}")

    set_reproducible_seed(20261003)
    model = BeeHaveCNN(ModelConfig())
    trainable = trainable_parameter_count(model)
    equivalent = keras_equivalent_parameter_count(model)
    if trainable != EXPECTED_TRAINABLE_PARAMETERS:
        raise RuntimeError(f"Unexpected trainable parameters: {trainable}")
    if equivalent != EXPECTED_KERAS_EQUIVALENT_PARAMETERS:
        raise RuntimeError(f"Keras-equivalent parameter count mismatch: {equivalent}")

    inputs = torch.from_numpy(features_nchw)
    labels = torch.from_numpy(labels_np)
    device_results = [device_check(torch.device("cpu"), inputs, labels)]
    cuda_available = torch.cuda.is_available()
    if cuda_available:
        device_results.append(device_check(torch.device("cuda:0"), inputs, labels))

    report = {
        "status": "passed",
        "scope": "stage_1_preflight_only_no_training_no_test_manifest_access",
        "python": platform.python_version(),
        "packages": {
            name: package_version(name)
            for name in ["torch", "numpy", "scipy", "librosa", "soundfile", "scikit-learn", "optuna", "pandas", "matplotlib"]
        },
        "torch": {
            "version": torch.__version__,
            "compiled_cuda": torch.version.cuda,
            "cuda_available": cuda_available,
            "gpu_name": torch.cuda.get_device_name(0) if cuda_available else None,
            "gpu_compute_capability": list(torch.cuda.get_device_capability(0)) if cuda_available else None,
        },
        "manifest_verification": {
            "train_sha256": train_hash,
            "validation_sha256": validation_hash,
            "test_manifest_read": False,
        },
        "preprocessing_parity": {
            "frozen_audio_features_sha256": source_hash,
            "copied_audio_features_sha256": copied_hash,
            "byte_identical": True,
            "filter": FILTER_NAME,
            "feature_config": feature_config.to_dict(),
            "checked_sample_ids": sample_ids,
            "feature_shape_nhwc": list(features_nhwc.shape),
            "model_shape_nchw": list(features_nchw.shape),
            "maximum_transpose_round_trip_error": max_transpose_error,
            "minimum_feature_value": float(features_nhwc.min()),
            "maximum_feature_value": float(features_nhwc.max()),
        },
        "model": {
            "configuration": ModelConfig().to_dict(),
            "filters": block_filters(ModelConfig()),
            "trainable_parameters": trainable,
            "keras_equivalent_parameters_including_bn_running_statistics": equivalent,
            "expected_keras_reported_parameters": EXPECTED_KERAS_EQUIVALENT_PARAMETERS,
        },
        "device_smoke_tests": device_results,
        "next_phase_requires_explicit_approval": "Optuna hyperparameter search",
    }
    write_json(output / "preflight_report.json", report)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
