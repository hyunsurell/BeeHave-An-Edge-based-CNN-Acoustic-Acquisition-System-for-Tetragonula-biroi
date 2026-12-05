#!/usr/bin/env python3
"""Fast integrity preflight; performs no model fitting and opens no test rows."""

from __future__ import annotations

import json
import os
import platform

# Must be set before importing librosa or the canonical audio module.
os.environ["NUMBA_CACHE_DIR"] = r"E:\BeeHave\mfcc_svm_pipeline_20261006\.numba_cache"

import joblib
import librosa
import numpy as np
import optuna
import scipy
import sklearn

from audio_features import FeatureConfig
from config import (
    CANONICAL_AUDIO_FEATURES,
    EXPECTED_CANONICAL_AUDIO_FEATURES_SHA256,
    FILTER_NAME,
    PIPELINE_ROOT,
    TRAIN_MANIFEST,
    VALIDATION_MANIFEST,
)
from mfcc_features import MFCCBankConfig, feature_names, waveform_to_mfcc_bank
from pipeline_common import source_groups, sha256, verify_manifest


def main() -> int:
    copied = PIPELINE_ROOT / "audio_features.py"
    canonical_hash = sha256(CANONICAL_AUDIO_FEATURES)
    copied_hash = sha256(copied)
    if canonical_hash != EXPECTED_CANONICAL_AUDIO_FEATURES_SHA256 or copied_hash != canonical_hash:
        raise RuntimeError("Canonical audio preprocessing copy is not byte-identical")
    train_rows = verify_manifest(TRAIN_MANIFEST, "train")
    validation_rows = verify_manifest(VALIDATION_MANIFEST, "validation")
    overlap = set(source_groups(train_rows)) & set(source_groups(validation_rows))
    if overlap:
        raise RuntimeError(f"Train/validation source-group leakage: {len(overlap)} groups")
    audio_config = FeatureConfig()
    bank_config = MFCCBankConfig()
    synthetic = np.zeros(audio_config.target_samples, dtype=np.float32)
    feature = waveform_to_mfcc_bank(synthetic, audio_config, bank_config)
    if feature.shape != (len(feature_names(bank_config)),) or not np.all(np.isfinite(feature)):
        raise RuntimeError("MFCC feature-bank smoke test failed")
    report = {
        "status": "preflight_passed",
        "canonical_audio_features_sha256": canonical_hash,
        "waveform_preprocessing": {
            "sample_rate_hz": audio_config.sample_rate,
            "duration_seconds": audio_config.duration_seconds,
            "mono_conversion": True,
            "dc_removal": True,
            "training_gain_augmentation_db": [audio_config.training_gain_db_min, audio_config.training_gain_db_max],
            "filter": FILTER_NAME,
        },
        "shared_time_frequency_configuration": {
            "n_fft": audio_config.n_fft,
            "hop_length": audio_config.hop_length,
            "window": "hann",
            "n_mels": audio_config.n_mels,
            "fmin_hz": audio_config.fmin,
            "fmax_hz": audio_config.fmax,
            "top_db": audio_config.top_db,
        },
        "mfcc_bank": {**bank_config.to_dict(), "maximum_dimension": len(feature)},
        "train_rows": len(train_rows),
        "validation_rows": len(validation_rows),
        "train_validation_group_overlap": 0,
        "locked_test_opened": False,
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "librosa": librosa.__version__,
            "scikit_learn": sklearn.__version__,
            "optuna": optuna.__version__,
            "joblib": joblib.__version__,
        },
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
