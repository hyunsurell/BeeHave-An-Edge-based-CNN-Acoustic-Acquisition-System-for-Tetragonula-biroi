"""Shared BeeHave audio preprocessing for training, validation, and deployment."""

from __future__ import annotations

import csv
import hashlib
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from scipy import ndimage
from scipy.signal import butter, resample_poly, sosfiltfilt


@dataclass(frozen=True)
class FeatureConfig:
    sample_rate: int = 16_000
    duration_seconds: float = 3.0
    n_fft: int = 1024
    hop_length: int = 512
    n_mels: int = 128
    fmin: float = 20.0
    fmax: float = 7600.0
    image_height: int = 128
    image_width: int = 128
    top_db: float = 80.0
    standardization_clip: float = 4.0
    filter_order: int = 4
    training_gain_db_min: float = -12.0
    training_gain_db_max: float = 12.0
    seed: int = 20261003

    @property
    def target_samples(self) -> int:
        return int(round(self.sample_rate * self.duration_seconds))

    def to_dict(self) -> dict:
        return asdict(self)


FILTER_VARIANTS = {
    "no_filter": (None, None),
    "bandpass_40_7600": (40.0, 7600.0),
    "bandpass_80_7600": (80.0, 7600.0),
}


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


class ManifestAudioReader:
    """Reads physical non-bee clips and virtual bee windows from one manifest."""

    def __init__(self, config: FeatureConfig):
        self.config = config
        self._path: Path | None = None
        self._handle: sf.SoundFile | None = None

    def close(self) -> None:
        if self._handle is not None:
            self._handle.close()
        self._path = None
        self._handle = None

    def __enter__(self) -> "ManifestAudioReader":
        return self

    def __exit__(self, *_args) -> None:
        self.close()

    def _resample_and_fix_length(self, audio: np.ndarray, source_sr: int) -> np.ndarray:
        audio = np.asarray(audio, dtype=np.float32)
        if audio.ndim == 2:
            audio = np.mean(audio, axis=1, dtype=np.float32)
        if source_sr != self.config.sample_rate:
            divisor = math.gcd(int(source_sr), self.config.sample_rate)
            audio = resample_poly(
                audio,
                self.config.sample_rate // divisor,
                int(source_sr) // divisor,
            ).astype(np.float32, copy=False)
        target = self.config.target_samples
        if len(audio) < target:
            audio = np.pad(audio, (0, target - len(audio)))
        return np.nan_to_num(audio[:target]).astype(np.float32, copy=False)

    def read(self, row: dict[str, str]) -> np.ndarray:
        segment_path = row["segment_audio_path"].strip()
        if segment_path:
            audio, sample_rate = sf.read(segment_path, dtype="float32", always_2d=True)
            return self._resample_and_fix_length(audio, int(sample_rate))

        source_path = Path(row["source_audio_path"])
        if self._path != source_path:
            self.close()
            self._path = source_path
            self._handle = sf.SoundFile(str(source_path), mode="r")
        assert self._handle is not None
        source_sr = int(self._handle.samplerate)
        start_frame = int(round(float(row["start_seconds"]) * source_sr))
        frame_count = int(round(self.config.duration_seconds * source_sr))
        self._handle.seek(start_frame)
        audio = self._handle.read(frame_count, dtype="float32", always_2d=True)
        return self._resample_and_fix_length(audio, source_sr)


def deterministic_gain_db(sample_id: str, config: FeatureConfig) -> float:
    digest = hashlib.sha256(f"{config.seed}|gain|{sample_id}".encode("utf-8")).digest()
    unit = int.from_bytes(digest[:8], "big") / 2**64
    return config.training_gain_db_min + unit * (
        config.training_gain_db_max - config.training_gain_db_min
    )


def preprocess_waveform(
    audio: np.ndarray,
    filter_name: str,
    config: FeatureConfig,
    *,
    training: bool,
    sample_id: str,
) -> np.ndarray:
    if filter_name not in FILTER_VARIANTS:
        raise ValueError(f"Unknown filter variant: {filter_name}")
    waveform = np.asarray(audio, dtype=np.float32).copy()
    waveform -= float(np.mean(waveform))

    if training:
        gain = 10.0 ** (deterministic_gain_db(sample_id, config) / 20.0)
        waveform = np.clip(waveform * gain, -1.0, 1.0)

    low_hz, high_hz = FILTER_VARIANTS[filter_name]
    if low_hz is not None and high_hz is not None:
        sos = butter(
            config.filter_order,
            [low_hz, high_hz],
            btype="bandpass",
            fs=config.sample_rate,
            output="sos",
        )
        waveform = sosfiltfilt(sos, waveform).astype(np.float32, copy=False)
    return waveform


def waveform_to_log_mel(audio: np.ndarray, config: FeatureConfig) -> np.ndarray:
    mel = librosa.feature.melspectrogram(
        y=np.asarray(audio, dtype=np.float32),
        sr=config.sample_rate,
        n_fft=config.n_fft,
        hop_length=config.hop_length,
        n_mels=config.n_mels,
        fmin=config.fmin,
        fmax=config.fmax,
        power=2.0,
        center=True,
        window="hann",
    )
    mel_db = librosa.power_to_db(mel, ref=np.max, top_db=config.top_db)

    # Per-example standardization prevents microphone gain from becoming a
    # shortcut. It is deterministic and therefore identical for validation,
    # final testing, and Raspberry Pi inference.
    mean = float(np.mean(mel_db))
    std = float(np.std(mel_db))
    if std < 1e-6:
        standardized = np.zeros_like(mel_db, dtype=np.float32)
    else:
        standardized = ((mel_db - mean) / std).astype(np.float32)
    standardized = np.clip(
        standardized,
        -config.standardization_clip,
        config.standardization_clip,
    ) / config.standardization_clip

    zoom = (
        config.image_height / standardized.shape[0],
        config.image_width / standardized.shape[1],
    )
    resized = ndimage.zoom(standardized, zoom=zoom, order=1, mode="nearest", prefilter=False)
    resized = resized[: config.image_height, : config.image_width]
    if resized.shape != (config.image_height, config.image_width):
        padded = np.zeros((config.image_height, config.image_width), dtype=np.float32)
        padded[: resized.shape[0], : resized.shape[1]] = resized
        resized = padded
    return resized[..., np.newaxis].astype(np.float32)


def extract_feature(
    audio: np.ndarray,
    filter_name: str,
    config: FeatureConfig,
    *,
    training: bool,
    sample_id: str,
) -> np.ndarray:
    waveform = preprocess_waveform(
        audio,
        filter_name,
        config,
        training=training,
        sample_id=sample_id,
    )
    return waveform_to_log_mel(waveform, config)

