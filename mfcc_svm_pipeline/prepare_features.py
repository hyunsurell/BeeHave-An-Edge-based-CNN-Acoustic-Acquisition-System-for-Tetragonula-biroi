#!/usr/bin/env python3
"""Create deterministic MFCC feature banks without opening the locked test set."""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path

# Must be set before importing librosa or the canonical audio module.
os.environ["NUMBA_CACHE_DIR"] = r"E:\BeeHave\mfcc_svm_pipeline_20261006\.numba_cache"

import librosa
import numpy as np
import scipy
import sklearn

from audio_features import FeatureConfig, ManifestAudioReader
from config import (
    CANONICAL_AUDIO_FEATURES,
    EXPECTED_CANONICAL_AUDIO_FEATURES_SHA256,
    FEATURE_CACHE_DIR,
    FILTER_NAME,
    MAX_MFCC,
    PIPELINE_ROOT,
    TEST_MANIFEST,
    TRAIN_MANIFEST,
    VALIDATION_MANIFEST,
)
from mfcc_features import MFCCBankConfig, extract_mfcc_bank, feature_names
from pipeline_common import cache_paths, labels_from_rows, sha256, verify_manifest, write_json


MANIFESTS = {
    "train": TRAIN_MANIFEST,
    "validation": VALIDATION_MANIFEST,
    "test": TEST_MANIFEST,
}


def verify_canonical_preprocessing_copy() -> None:
    copied = PIPELINE_ROOT / "audio_features.py"
    if sha256(CANONICAL_AUDIO_FEATURES) != EXPECTED_CANONICAL_AUDIO_FEATURES_SHA256:
        raise RuntimeError("The canonical CNN audio_features.py has changed unexpectedly")
    if not copied.exists() or sha256(copied) != EXPECTED_CANONICAL_AUDIO_FEATURES_SHA256:
        raise RuntimeError(
            "The MFCC pipeline must contain a byte-identical copy of canonical audio_features.py"
        )


def build_feature_cache(
    split: str,
    cache_dir: Path,
    *,
    allow_test: bool = False,
) -> dict:
    verify_canonical_preprocessing_copy()
    rows = verify_manifest(MANIFESTS[split], split, allow_test=allow_test)
    x_path, y_path, metadata_path = cache_paths(cache_dir, split)
    if x_path.exists() or y_path.exists() or metadata_path.exists():
        raise RuntimeError(
            f"Refusing to overwrite an existing {split} cache. Remove the incomplete cache manually if needed."
        )
    cache_dir.mkdir(parents=True, exist_ok=True)
    audio_config = FeatureConfig()
    bank_config = MFCCBankConfig()
    width = len(feature_names(bank_config))
    if width != len(feature_names()) or width != 3 * 5 * MAX_MFCC:
        raise RuntimeError("Unexpected MFCC bank width")
    x = np.lib.format.open_memmap(
        x_path,
        mode="w+",
        dtype=np.float32,
        shape=(len(rows), width),
    )
    labels = labels_from_rows(rows)
    started = time.perf_counter()
    training = split == "train"
    try:
        with ManifestAudioReader(audio_config) as reader:
            for index, row in enumerate(rows):
                waveform = reader.read(row)
                x[index] = extract_mfcc_bank(
                    waveform,
                    FILTER_NAME,
                    audio_config,
                    bank_config,
                    training=training,
                    sample_id=row["sample_id"],
                )
                if (index + 1) % 100 == 0 or index + 1 == len(rows):
                    print(f"{split}: {index + 1}/{len(rows)}", flush=True)
        x.flush()
        np.save(y_path, labels)
    except BaseException:
        del x
        for path in (x_path, y_path):
            if path.exists():
                path.unlink()
        raise
    del x
    elapsed = time.perf_counter() - started
    metadata = {
        "status": "complete",
        "split": split,
        "rows": len(rows),
        "class_counts": {"non_bee": int(np.sum(labels == 0)), "bee_present": int(np.sum(labels == 1))},
        "feature_bank_shape": [len(rows), width],
        "feature_bank_dtype": "float32",
        "manifest": str(MANIFESTS[split]),
        "manifest_sha256": sha256(MANIFESTS[split]),
        "feature_bank_sha256": sha256(x_path),
        "labels_sha256": sha256(y_path),
        "canonical_audio_features_sha256": sha256(CANONICAL_AUDIO_FEATURES),
        "filter": FILTER_NAME,
        "training_only_deterministic_gain_augmentation": training,
        "audio_feature_configuration": audio_config.to_dict(),
        "mfcc_bank_configuration": bank_config.to_dict(),
        "feature_order": "stream, statistic, MFCC coefficient",
        "streams": ["static", "delta", "delta2"],
        "statistics": ["mean", "std", "p10", "p50", "p90"],
        "elapsed_seconds": elapsed,
        "test_set_used": split == "test",
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "librosa": librosa.__version__,
            "scikit_learn": sklearn.__version__,
        },
    }
    write_json(metadata_path, metadata)
    return metadata


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=Path, default=FEATURE_CACHE_DIR)
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=("train", "validation"),
        default=("train", "validation"),
        help="The locked test split is deliberately unavailable from this command.",
    )
    parser.add_argument("--print-config", action="store_true")
    args = parser.parse_args()
    proposed = {
        "splits": list(args.splits),
        "cache_dir": str(args.cache_dir),
        "filter": FILTER_NAME,
        "audio_config": FeatureConfig().to_dict(),
        "mfcc_bank_config": MFCCBankConfig().to_dict(),
        "test_set_used": False,
    }
    if args.print_config:
        print(json.dumps(proposed, indent=2))
        return 0
    if args.cache_dir.resolve() != FEATURE_CACHE_DIR:
        raise SystemExit(f"Safety refusal: expected cache directory {FEATURE_CACHE_DIR}")
    for split in args.splits:
        metadata = build_feature_cache(split, args.cache_dir)
        print(json.dumps(metadata, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
