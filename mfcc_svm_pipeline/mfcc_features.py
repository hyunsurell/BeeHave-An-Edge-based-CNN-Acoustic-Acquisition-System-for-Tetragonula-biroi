"""MFCC feature extraction built on BeeHave's frozen waveform preprocessing."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass

# Numba otherwise tries to create cache probes inside the virtual-environment
# package directory on this Windows installation, where file creation stalls.
# Set this before importing librosa; it changes only compiled-code caching.
os.environ["NUMBA_CACHE_DIR"] = r"E:\BeeHave\mfcc_svm_pipeline_20261006\.numba_cache"

import librosa
import numpy as np

from audio_features import FeatureConfig, preprocess_waveform
from config import MAX_MFCC, STATISTIC_SETS, STATISTICS, STREAMS


@dataclass(frozen=True)
class MFCCBankConfig:
    max_mfcc: int = MAX_MFCC
    delta_width: int = 9
    dct_type: int = 2
    dct_norm: str = "ortho"
    lifter: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def waveform_to_mfcc_bank(
    waveform: np.ndarray,
    audio_config: FeatureConfig,
    bank_config: MFCCBankConfig,
) -> np.ndarray:
    """Return all MFCC/delta/statistic combinations as one reproducible vector.

    The STFT, Hann window, mel bank, frequency bounds, power, and dB conversion
    match the frozen Log-Mel CNN front end. The CNN-specific image resize and
    image standardization are intentionally replaced by MFCC DCT and temporal
    statistics, because that difference defines the comparator.
    """
    mel_power = librosa.feature.melspectrogram(
        y=np.asarray(waveform, dtype=np.float32),
        sr=audio_config.sample_rate,
        n_fft=audio_config.n_fft,
        hop_length=audio_config.hop_length,
        n_mels=audio_config.n_mels,
        fmin=audio_config.fmin,
        fmax=audio_config.fmax,
        power=2.0,
        center=True,
        window="hann",
    )
    mel_db = librosa.power_to_db(
        mel_power,
        ref=np.max,
        top_db=audio_config.top_db,
    )
    static = librosa.feature.mfcc(
        S=mel_db,
        n_mfcc=bank_config.max_mfcc,
        dct_type=bank_config.dct_type,
        norm=bank_config.dct_norm,
        lifter=bank_config.lifter,
    ).astype(np.float32, copy=False)
    streams = {
        "static": static,
        "delta": librosa.feature.delta(
            static, order=1, width=bank_config.delta_width, mode="interp"
        ).astype(np.float32, copy=False),
        "delta2": librosa.feature.delta(
            static, order=2, width=bank_config.delta_width, mode="interp"
        ).astype(np.float32, copy=False),
    }
    vectors: list[np.ndarray] = []
    for stream_name in STREAMS:
        matrix = streams[stream_name]
        summaries = {
            "mean": np.mean(matrix, axis=1),
            "std": np.std(matrix, axis=1),
            "p10": np.percentile(matrix, 10, axis=1),
            "p50": np.percentile(matrix, 50, axis=1),
            "p90": np.percentile(matrix, 90, axis=1),
        }
        vectors.extend(np.asarray(summaries[name], dtype=np.float32) for name in STATISTICS)
    bank = np.concatenate(vectors).astype(np.float32, copy=False)
    expected = len(STREAMS) * len(STATISTICS) * bank_config.max_mfcc
    if bank.shape != (expected,) or not np.all(np.isfinite(bank)):
        raise RuntimeError(f"Invalid MFCC feature bank: shape={bank.shape}, expected={(expected,)}")
    return bank


def extract_mfcc_bank(
    audio: np.ndarray,
    filter_name: str,
    audio_config: FeatureConfig,
    bank_config: MFCCBankConfig,
    *,
    training: bool,
    sample_id: str,
) -> np.ndarray:
    waveform = preprocess_waveform(
        audio,
        filter_name,
        audio_config,
        training=training,
        sample_id=sample_id,
    )
    return waveform_to_mfcc_bank(waveform, audio_config, bank_config)


def feature_names(bank_config: MFCCBankConfig | None = None) -> list[str]:
    config = bank_config or MFCCBankConfig()
    return [
        f"{stream}_{stat}_mfcc_{coefficient:02d}"
        for stream in STREAMS
        for stat in STATISTICS
        for coefficient in range(config.max_mfcc)
    ]


def selected_column_indices(
    n_mfcc: int,
    delta_order: int,
    statistic_set: str,
    bank_config: MFCCBankConfig | None = None,
) -> np.ndarray:
    config = bank_config or MFCCBankConfig()
    if n_mfcc < 1 or n_mfcc > config.max_mfcc:
        raise ValueError(f"n_mfcc must be within [1, {config.max_mfcc}]")
    if delta_order not in (0, 1, 2):
        raise ValueError("delta_order must be 0, 1, or 2")
    if statistic_set not in STATISTIC_SETS:
        raise ValueError(f"Unknown statistic set: {statistic_set}")
    chosen_streams = set(STREAMS[: delta_order + 1])
    chosen_statistics = set(STATISTIC_SETS[statistic_set])
    indices: list[int] = []
    offset = 0
    for stream in STREAMS:
        for statistic in STATISTICS:
            if stream in chosen_streams and statistic in chosen_statistics:
                indices.extend(range(offset, offset + n_mfcc))
            offset += config.max_mfcc
    return np.asarray(indices, dtype=np.int64)


def selected_feature_names(n_mfcc: int, delta_order: int, statistic_set: str) -> list[str]:
    names = feature_names()
    return [names[index] for index in selected_column_indices(n_mfcc, delta_order, statistic_set)]
