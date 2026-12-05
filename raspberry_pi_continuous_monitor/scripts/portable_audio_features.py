"""Lightweight NumPy/SciPy implementation of the frozen BeeHave preprocessing."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.signal import butter, get_window, resample_poly, sosfiltfilt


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

    @property
    def target_samples(self) -> int:
        return int(round(self.sample_rate * self.duration_seconds))


CONFIG = FeatureConfig()
BANDPASS_SOS = butter(
    CONFIG.filter_order,
    [80.0, 7600.0],
    btype="bandpass",
    fs=CONFIG.sample_rate,
    output="sos",
)
HANN_WINDOW = get_window("hann", CONFIG.n_fft, fftbins=True).astype(np.float32)


def hz_to_mel(frequencies: np.ndarray) -> np.ndarray:
    frequencies = np.asarray(frequencies, dtype=np.float64)
    f_sp = 200.0 / 3.0
    mels = frequencies / f_sp
    minimum_log_hz = 1000.0
    minimum_log_mel = minimum_log_hz / f_sp
    log_step = np.log(6.4) / 27.0
    logarithmic = frequencies >= minimum_log_hz
    mels[logarithmic] = minimum_log_mel + np.log(frequencies[logarithmic] / minimum_log_hz) / log_step
    return mels


def mel_to_hz(mels: np.ndarray) -> np.ndarray:
    mels = np.asarray(mels, dtype=np.float64)
    f_sp = 200.0 / 3.0
    frequencies = f_sp * mels
    minimum_log_hz = 1000.0
    minimum_log_mel = minimum_log_hz / f_sp
    log_step = np.log(6.4) / 27.0
    logarithmic = mels >= minimum_log_mel
    frequencies[logarithmic] = minimum_log_hz * np.exp(log_step * (mels[logarithmic] - minimum_log_mel))
    return frequencies


def make_mel_filter(config: FeatureConfig = CONFIG) -> np.ndarray:
    mel_points = np.linspace(
        hz_to_mel(np.asarray([config.fmin]))[0],
        hz_to_mel(np.asarray([config.fmax]))[0],
        config.n_mels + 2,
    )
    mel_frequencies = mel_to_hz(mel_points)
    fft_frequencies = np.fft.rfftfreq(config.n_fft, d=1.0 / config.sample_rate)
    differences = mel_frequencies[:, None] - fft_frequencies[None, :]
    lower = -differences[:-2] / (mel_frequencies[1:-1] - mel_frequencies[:-2])[:, None]
    upper = differences[2:] / (mel_frequencies[2:] - mel_frequencies[1:-1])[:, None]
    weights = np.maximum(0.0, np.minimum(lower, upper))
    weights *= (2.0 / (mel_frequencies[2:] - mel_frequencies[:-2]))[:, None]
    return weights.astype(np.float32)


MEL_FILTER = make_mel_filter()


def resample_and_fix_length(audio: np.ndarray, source_rate: int, config: FeatureConfig = CONFIG) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 2:
        audio = np.mean(audio, axis=1, dtype=np.float32)
    if int(source_rate) != config.sample_rate:
        divisor = math.gcd(int(source_rate), config.sample_rate)
        audio = resample_poly(audio, config.sample_rate // divisor, int(source_rate) // divisor).astype(np.float32)
    if len(audio) < config.target_samples:
        audio = np.pad(audio, (0, config.target_samples - len(audio)))
    return np.nan_to_num(audio[: config.target_samples]).astype(np.float32, copy=False)

def extract_feature(audio: np.ndarray, config: FeatureConfig = CONFIG) -> np.ndarray:
    waveform = np.asarray(audio, dtype=np.float32).reshape(-1).copy()
    if waveform.size != config.target_samples:
        raise ValueError(f"Expected {config.target_samples} samples, received {waveform.size}")
    waveform -= float(np.mean(waveform))
    waveform = sosfiltfilt(BANDPASS_SOS, waveform).astype(np.float32, copy=False)
    padded = np.pad(waveform, (config.n_fft // 2, config.n_fft // 2), mode="constant")
    frames = np.lib.stride_tricks.sliding_window_view(padded, config.n_fft)[:: config.hop_length]
    spectrum = np.fft.rfft(frames * HANN_WINDOW[None, :], axis=1)
    power = np.square(np.abs(spectrum)).T.astype(np.float32)
    mel = MEL_FILTER @ power
    amin = 1e-10
    mel_db = 10.0 * np.log10(np.maximum(amin, mel))
    mel_db -= 10.0 * np.log10(max(amin, float(np.max(mel))))
    mel_db = np.maximum(mel_db, float(np.max(mel_db)) - config.top_db)
    mean = float(np.mean(mel_db))
    std = float(np.std(mel_db))
    standardized = np.zeros_like(mel_db, dtype=np.float32) if std < 1e-6 else ((mel_db - mean) / std).astype(np.float32)
    standardized = np.clip(standardized, -config.standardization_clip, config.standardization_clip) / config.standardization_clip
    zoom = (config.image_height / standardized.shape[0], config.image_width / standardized.shape[1])
    resized = ndimage.zoom(standardized, zoom=zoom, order=1, mode="nearest", prefilter=False)
    resized = resized[: config.image_height, : config.image_width]
    if resized.shape != (config.image_height, config.image_width):
        padded_image = np.zeros((config.image_height, config.image_width), dtype=np.float32)
        padded_image[: resized.shape[0], : resized.shape[1]] = resized
        resized = padded_image
    return resized[..., np.newaxis].astype(np.float32)
