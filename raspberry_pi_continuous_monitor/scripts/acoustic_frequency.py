"""Lightweight acoustic frequency measurements for BeeHave deployment.

The estimated fundamental frequency is an acoustic estimate, not a direct
measurement of an insect's wing motion.  It is quality-gated and should only
be interpreted alongside the classifier result and recording conditions.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.signal import find_peaks, sosfiltfilt, welch

from portable_audio_features import BANDPASS_SOS, CONFIG


@dataclass(frozen=True)
class FrequencyConfig:
    estimated_fundamental_min_hz: float = 100.0
    estimated_fundamental_max_hz: float = 350.0
    dominant_min_hz: float = 80.0
    dominant_max_hz: float = 2_000.0
    frame_samples: int = 4_096
    hop_samples: int = 1_024
    minimum_periodicity: float = 0.30
    minimum_valid_frame_fraction: float = 0.40
    maximum_f0_iqr_hz: float = 35.0

    def to_dict(self) -> dict:
        return asdict(self)


DEFAULT_FREQUENCY_CONFIG = FrequencyConfig()


@dataclass(frozen=True)
class FrequencyResult:
    estimated_fundamental_frequency_hz: float | None
    estimated_fundamental_confidence: float | None
    estimated_fundamental_iqr_hz: float | None
    estimated_fundamental_valid_frames: int
    estimated_fundamental_total_frames: int
    estimated_fundamental_valid_fraction: float
    estimated_fundamental_status: str
    dominant_frequency_hz: float | None
    dominant_power_fraction: float | None

    @property
    def estimated_fundamental_valid(self) -> bool:
        return self.estimated_fundamental_status == "valid"

    def csv_values(self) -> dict[str, str | int | bool]:
        def value(number: float | None, digits: int = 6) -> str:
            return "" if number is None else f"{number:.{digits}f}"

        return {
            "estimated_fundamental_frequency_hz": value(
                self.estimated_fundamental_frequency_hz
            ),
            "estimated_fundamental_confidence": value(
                self.estimated_fundamental_confidence
            ),
            "estimated_fundamental_iqr_hz": value(
                self.estimated_fundamental_iqr_hz
            ),
            "estimated_fundamental_valid_frames": self.estimated_fundamental_valid_frames,
            "estimated_fundamental_total_frames": self.estimated_fundamental_total_frames,
            "estimated_fundamental_valid_fraction": value(
                self.estimated_fundamental_valid_fraction
            ),
            "estimated_fundamental_valid": self.estimated_fundamental_valid,
            "estimated_fundamental_status": self.estimated_fundamental_status,
            "dominant_frequency_hz": value(self.dominant_frequency_hz),
            "dominant_power_fraction": value(self.dominant_power_fraction),
        }


def _parabolic_peak(values: np.ndarray, index: int) -> float:
    if index <= 0 or index >= len(values) - 1:
        return float(index)
    left, center, right = (float(values[index - 1]), float(values[index]), float(values[index + 1]))
    denominator = left - 2.0 * center + right
    if abs(denominator) < 1e-12:
        return float(index)
    return float(index) + 0.5 * (left - right) / denominator


def _frame_f0(
    frame: np.ndarray,
    sample_rate: int,
    config: FrequencyConfig,
) -> tuple[float, float] | None:
    frame = np.asarray(frame, dtype=np.float64)
    frame -= np.mean(frame)
    rms = float(np.sqrt(np.mean(frame * frame)))
    if not np.isfinite(rms) or rms < 1e-6:
        return None
    frame *= np.hanning(len(frame))
    fft_size = 1 << int(np.ceil(np.log2(2 * len(frame) - 1)))
    spectrum = np.fft.rfft(frame, n=fft_size)
    autocorrelation = np.fft.irfft(spectrum * np.conjugate(spectrum), n=fft_size)[: len(frame)]
    if autocorrelation[0] <= 1e-15:
        return None
    autocorrelation /= autocorrelation[0]

    minimum_lag = max(1, int(np.floor(sample_rate / config.estimated_fundamental_max_hz)))
    maximum_lag = min(
        len(autocorrelation) - 2,
        int(np.ceil(sample_rate / config.estimated_fundamental_min_hz)),
    )
    if maximum_lag <= minimum_lag:
        return None
    section = autocorrelation[minimum_lag : maximum_lag + 1]
    peaks, _ = find_peaks(section, prominence=0.02)
    if peaks.size == 0:
        peak_index = int(np.argmax(section))
    else:
        peak_index = int(peaks[np.argmax(section[peaks])])
    lag_index = minimum_lag + peak_index
    periodicity = float(autocorrelation[lag_index])
    if not np.isfinite(periodicity) or periodicity < config.minimum_periodicity:
        return None
    refined_lag = _parabolic_peak(autocorrelation, lag_index)
    if refined_lag <= 0:
        return None
    estimate = float(sample_rate / refined_lag)
    if not (
        config.estimated_fundamental_min_hz
        <= estimate
        <= config.estimated_fundamental_max_hz
    ):
        return None
    return estimate, periodicity


def _dominant_frequency(
    waveform: np.ndarray,
    sample_rate: int,
    config: FrequencyConfig,
) -> tuple[float | None, float | None]:
    nperseg = min(8_192, len(waveform))
    if nperseg < 256:
        return None, None
    frequencies, density = welch(
        waveform,
        fs=sample_rate,
        window="hann",
        nperseg=nperseg,
        noverlap=nperseg // 2,
        detrend=False,
        scaling="spectrum",
    )
    mask = (
        (frequencies >= config.dominant_min_hz)
        & (frequencies <= config.dominant_max_hz)
    )
    local_density = density[mask]
    local_frequency = frequencies[mask]
    if local_density.size == 0 or not np.any(local_density > 0):
        return None, None
    index = int(np.argmax(local_density))
    total = float(np.sum(local_density))
    fraction = None if total <= 0 else float(local_density[index] / total)
    return float(local_frequency[index]), fraction


def analyze_frequencies(
    model_rate_waveform: np.ndarray,
    config: FrequencyConfig = DEFAULT_FREQUENCY_CONFIG,
) -> FrequencyResult:
    """Estimate acoustic F0 and dominant frequency from a 3-second window."""
    waveform = np.asarray(model_rate_waveform, dtype=np.float32).reshape(-1).copy()
    if waveform.size != CONFIG.target_samples:
        raise ValueError(
            f"Expected {CONFIG.target_samples} samples, received {waveform.size}"
        )
    waveform = np.nan_to_num(waveform)
    waveform -= float(np.mean(waveform))
    filtered = sosfiltfilt(BANDPASS_SOS, waveform).astype(np.float32, copy=False)
    dominant_hz, dominant_fraction = _dominant_frequency(
        filtered, CONFIG.sample_rate, config
    )

    estimates: list[float] = []
    confidences: list[float] = []
    total_frames = 0
    stop = len(filtered) - config.frame_samples + 1
    for start in range(0, max(0, stop), config.hop_samples):
        total_frames += 1
        result = _frame_f0(
            filtered[start : start + config.frame_samples],
            CONFIG.sample_rate,
            config,
        )
        if result is not None:
            estimate, confidence = result
            estimates.append(estimate)
            confidences.append(confidence)

    valid_frames = len(estimates)
    valid_fraction = valid_frames / total_frames if total_frames else 0.0
    if not estimates:
        return FrequencyResult(
            None, None, None, 0, total_frames, valid_fraction,
            "no_periodic_frames", dominant_hz, dominant_fraction,
        )

    values = np.asarray(estimates, dtype=np.float64)
    confidence_values = np.asarray(confidences, dtype=np.float64)
    estimate = float(np.median(values))
    confidence = float(np.median(confidence_values))
    q25, q75 = np.percentile(values, [25, 75])
    iqr = float(q75 - q25)
    status = "valid"
    if valid_fraction < config.minimum_valid_frame_fraction:
        status = "insufficient_valid_frames"
    elif iqr > config.maximum_f0_iqr_hz:
        status = "unstable_estimate"
    return FrequencyResult(
        estimate,
        confidence,
        iqr,
        valid_frames,
        total_frames,
        valid_fraction,
        status,
        dominant_hz,
        dominant_fraction,
    )

