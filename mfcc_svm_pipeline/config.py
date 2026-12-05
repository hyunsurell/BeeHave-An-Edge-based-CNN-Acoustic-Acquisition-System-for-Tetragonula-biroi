"""Frozen paths and constants for the BeeHave MFCC + SVM experiment."""

from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(r"E:\BeeHave")
PIPELINE_ROOT = PROJECT_ROOT / "mfcc_svm_pipeline_20261006"
SPLIT_DIR = PROJECT_ROOT / "dataset" / "dataset_split_20261003"
RESULTS_ROOT = PROJECT_ROOT / "results"

TRAIN_MANIFEST = SPLIT_DIR / "train_manifest.csv"
VALIDATION_MANIFEST = SPLIT_DIR / "validation_manifest.csv"
TEST_MANIFEST = SPLIT_DIR / "test_manifest.csv"
CANONICAL_AUDIO_FEATURES = PROJECT_ROOT / "cnn_pipeline_20261003" / "audio_features.py"

FEATURE_CACHE_DIR = RESULTS_ROOT / "mfcc_svm_feature_cache_20261006"
SEARCH_DIR = RESULTS_ROOT / "mfcc_svm_optuna_search_20261006"
CONFIRMATION_DIR = RESULTS_ROOT / "mfcc_svm_confirmation_20261006"
FINAL_MODEL_DIR = RESULTS_ROOT / "mfcc_svm_final_training_20261006"
THRESHOLD_DIR = RESULTS_ROOT / "mfcc_svm_threshold_tuning_20261006"
TEST_RESULTS_DIR = RESULTS_ROOT / "mfcc_svm_locked_test_20261006"
COMPARISON_DIR = RESULTS_ROOT / "logmel_cnn_vs_librosa_mfcc_sklearn_libsvm_20261006"

TENSORFLOW_TEST_DIR = RESULTS_ROOT / "locked_test_evaluation_20261004"
PYTORCH_TEST_DIR = RESULTS_ROOT / "pytorch_locked_test_evaluation_20261004"

FILTER_NAME = "bandpass_80_7600"
CLASS_MAPPING = {"non_bee": 0, "bee_present": 1}

EXPECTED_ROWS = {"train": 11_094, "validation": 2_255, "test": 2_225}
EXPECTED_CLASS_COUNTS = {
    "train": {0: 5_190, 1: 5_904},
    "validation": {0: 1_055, 1: 1_200},
    "test": {0: 1_042, 1: 1_183},
}
EXPECTED_MANIFEST_SHA256 = {
    "train": "87590249eba9e8a906e6416c38b74207e2dc8a97fb0e4cef75b1acff910d55f5",
    "validation": "900f1a7114192b67daf0206c9640c28d7d5da36013a02cb1c62709d2a63c3841",
    "test": "9ef2faf2ff622a95eee3967356dd3927b8565bc71160b490840dd5f323b410cc",
}
EXPECTED_CANONICAL_AUDIO_FEATURES_SHA256 = (
    "1364cd146982f05a93c962d5fffccc3bc3f817e910a27b4833aea43282216172"
)

EXPERIMENT_SEED = 20_261_006
OPTUNA_TRIALS = 20
GROUPED_CV_FOLDS = 5
THRESHOLD_BOOTSTRAPS = 2_000
COMPARISON_BOOTSTRAPS = 10_000

MAX_MFCC = 40
STREAMS = ("static", "delta", "delta2")
STATISTICS = ("mean", "std", "p10", "p50", "p90")
STATISTIC_SETS = {
    "mean_std": ("mean", "std"),
    "mean_std_percentiles": STATISTICS,
}
