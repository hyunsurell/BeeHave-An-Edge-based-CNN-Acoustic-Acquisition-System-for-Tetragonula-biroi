#!/usr/bin/env python3

"""
BeeHave 8-Hour Multimodal Bioacoustic Acquisition System
=========================================================

Hardware:
    Raspberry Pi 4 Model B
    ICS-43434 I2S MEMS microphone
    BME280 temperature / humidity sensor

PURPOSE
-------
1. Continuously preserve raw 48-kHz WAV audio.
2. Measure environmental temperature and humidity every second.
3. Monitor Raspberry Pi CPU temperature every second.
4. Analyze acoustic information every second.
5. Estimate:
       - RMS amplitude
       - Peak amplitude
       - Clipping
       - Dominant frequency
       - Estimated fundamental frequency f0
       - H2 / H3 harmonic frequencies
       - Harmonic consistency
       - Spectral centroid
       - Spectral bandwidth
6. Preserve every 1-second observation in CSV.
7. Display and save research-friendly 3-second groups.
8. Calculate 3-second summary statistics.
9. At session end:
       - Spearman: Temperature vs Estimated f0
       - Spearman: Humidity vs Estimated f0
       - Multiple linear regression:
             f0 ~ Temperature + Humidity

IMPORTANT SCIENTIFIC NOTE
-------------------------
The estimated f0 is deliberately called:

    estimated_fundamental_frequency_hz

It MUST NOT automatically be described as the true biological
wingbeat frequency of Tetragonula biroi until validated using
controlled/reference recordings.

A strong spectral peak is NOT automatically a wingbeat frequency.

The program therefore looks for harmonic consistency rather than
simply calling the strongest FFT peak the wingbeat frequency.

RMS and Peak are normalized DIGITAL amplitudes.
They are NOT Hz and are NOT calibrated dB SPL.
"""

import csv
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
import wave
from datetime import datetime

import numpy as np


# ============================================================
# OPTIONAL BME280 IMPORTS
# ============================================================

try:
    import smbus2
    import bme280
except ImportError:
    smbus2 = None
    bme280 = None


# ============================================================
# RECORDING CONFIGURATION
# ============================================================

NUMBER_OF_RECORDINGS = 8

# One WAV file per hour
RECORDING_DURATION = 60 * 60

# Environmental/acoustic monitoring every 1 second
ACQUISITION_INTERVAL = 1

# Research-friendly console/log grouping
GROUP_DURATION_SECONDS = 3

# Audio
SAMPLE_RATE = 48000
CHANNELS = 2
SAMPLE_WIDTH = 4
FORMAT = "S32_LE"

# Storage
BASE_DIR = "/home/beehave-host/BeeHaveData"


# ============================================================
# BME280 CONFIGURATION
# ============================================================

BME280_BUS = 1
BME280_ADDRESSES = (0x76, 0x77)


# ============================================================
# CPU TEMPERATURE
# ============================================================

WARM_TEMP = 70.0
WARNING_TEMP = 75.0
STOP_TEMP = 80.0


# ============================================================
# BASIC AUDIO QUALITY
# ============================================================

SILENCE_RMS_THRESHOLD = 1e-6

CLIPPING_LEVEL = 0.99
CLIPPING_RATIO_WARNING = 0.001


# ============================================================
# FREQUENCY ANALYSIS
# ============================================================

# IMPORTANT:
# These are broad SEARCH limits, not claimed T. biroi wingbeat limits.
#
# They prevent very-low-frequency DC/handling noise and extremely
# high-frequency components from being interpreted as f0.
#
# Refine these only AFTER controlled T. biroi validation.

F0_SEARCH_MIN_HZ = 80.0
F0_SEARCH_MAX_HZ = 500.0

# Dominant frequency is searched across a wider bioacoustic band.
DOMINANT_SEARCH_MIN_HZ = 50.0
DOMINANT_SEARCH_MAX_HZ = 4000.0

# Spectral calculations
SPECTRAL_MAX_HZ = 8000.0

# STFT-like short-frame analysis inside each 1-second block.
#
# 8192 samples at 48 kHz:
# ~170.7 ms/frame
#
# Frequency-bin spacing:
# 48000 / 8192 = 5.859375 Hz
#
# Zero padding improves peak interpolation/display resolution,
# but DOES NOT create new physical information.

FFT_FRAME_SIZE = 8192
FFT_SIZE = 16384
FFT_HOP_SIZE = 4096

# Harmonic search tolerance.
HARMONIC_TOLERANCE_HZ = 20.0

# An estimated f0 needs enough harmonic support.
MIN_HARMONIC_SCORE = 0.15

# Require enough short frames to agree before assigning
# medium/high confidence.
MIN_VALID_F0_FRAMES = 2


# ============================================================
# GLOBAL STATE
# ============================================================

current_arecord_process = None
emergency_stop = False


# ============================================================
# SMALL UTILITY FUNCTIONS
# ============================================================

def safe_float(value):
    try:
        if value is None:
            return None

        value = float(value)

        if not np.isfinite(value):
            return None

        return value

    except Exception:
        return None


def fmt(value, digits=2, suffix=""):
    value = safe_float(value)

    if value is None:
        return "NA"

    return f"{value:.{digits}f}{suffix}"


def mean_or_none(values):
    cleaned = [
        float(v)
        for v in values
        if safe_float(v) is not None
    ]

    if not cleaned:
        return None

    return float(np.mean(cleaned))


def median_or_none(values):
    cleaned = [
        float(v)
        for v in values
        if safe_float(v) is not None
    ]

    if not cleaned:
        return None

    return float(np.median(cleaned))


def std_or_none(values):
    cleaned = [
        float(v)
        for v in values
        if safe_float(v) is not None
    ]

    if not cleaned:
        return None

    if len(cleaned) == 1:
        return 0.0

    return float(np.std(cleaned, ddof=1))


def min_or_none(values):
    cleaned = [
        float(v)
        for v in values
        if safe_float(v) is not None
    ]

    if not cleaned:
        return None

    return float(np.min(cleaned))


def max_or_none(values):
    cleaned = [
        float(v)
        for v in values
        if safe_float(v) is not None
    ]

    if not cleaned:
        return None

    return float(np.max(cleaned))


# ============================================================
# MICROPHONE DETECTION
# ============================================================

def find_microphone():

    try:
        result = subprocess.run(
            ["arecord", "-l"],
            capture_output=True,
            text=True,
            timeout=10
        )

    except Exception as error:
        print(
            f"ERROR running arecord -l: {error}",
            flush=True
        )
        return None

    print(
        "ALSA capture devices:",
        flush=True
    )

    print(
        result.stdout,
        flush=True
    )

    # Primary detection
    for line in result.stdout.splitlines():

        normalized = (
            line.upper()
            .replace("-", "")
            .replace("_", "")
        )

        if "ICS43434" in normalized:

            match = re.search(
                r"card\s+(\d+):.*device\s+(\d+):",
                line,
                re.IGNORECASE
            )

            if match:
                return (
                    f"hw:{match.group(1)},"
                    f"{match.group(2)}"
                )

    # Secondary detection
    for line in result.stdout.splitlines():

        if "ics4343" in line.lower():

            match = re.search(
                r"card\s+(\d+):.*device\s+(\d+):",
                line,
                re.IGNORECASE
            )

            if match:
                return (
                    f"hw:{match.group(1)},"
                    f"{match.group(2)}"
                )

    return None


def wait_for_microphone():

    print(
        "Waiting for ICS-43434 microphone...",
        flush=True
    )

    for attempt in range(30):

        device = find_microphone()

        if device is not None:

            print(
                f"ICS-43434 detected: {device}",
                flush=True
            )

            return device

        print(
            f"Microphone not ready "
            f"({attempt + 1}/30). Retrying...",
            flush=True
        )

        time.sleep(2)

    return None


# ============================================================
# BME280
# ============================================================

def initialize_bme280():

    if smbus2 is None or bme280 is None:

        print(
            "ERROR: Install smbus2 and RPi.bme280.",
            flush=True
        )

        return None, None, None

    try:
        bus = smbus2.SMBus(BME280_BUS)

    except Exception as error:

        print(
            f"ERROR opening I2C bus: {error}",
            flush=True
        )

        return None, None, None

    for address in BME280_ADDRESSES:

        try:
            chip_id = bus.read_byte_data(
                address,
                0xD0
            )

            if chip_id == 0x60:

                calibration = (
                    bme280.load_calibration_params(
                        bus,
                        address
                    )
                )

                print(
                    f"BME280 detected at "
                    f"0x{address:02X}",
                    flush=True
                )

                return (
                    bus,
                    address,
                    calibration
                )

        except Exception:
            pass

    try:
        bus.close()
    except Exception:
        pass

    print(
        "ERROR: BME280 not detected "
        "at 0x76 or 0x77.",
        flush=True
    )

    return None, None, None


def read_bme280(
    bus,
    address,
    calibration
):

    try:
        measurement = bme280.sample(
            bus,
            address,
            calibration
        )

        temperature = float(
            measurement.temperature
        )

        humidity = float(
            measurement.humidity
        )

        # Basic physical validity checks
        if not (-40.0 <= temperature <= 85.0):
            temperature = None

        if not (0.0 <= humidity <= 100.0):
            humidity = None

        return temperature, humidity

    except Exception as error:

        print(
            f"BME280 read error: {error}",
            flush=True
        )

        return None, None


# ============================================================
# CPU MONITORING
# ============================================================

def get_cpu_temperature():

    try:
        result = subprocess.run(
            [
                "vcgencmd",
                "measure_temp"
            ],
            capture_output=True,
            text=True,
            timeout=5
        )

        match = re.search(
            r"temp=([\d.]+)",
            result.stdout
        )

        if match:
            return float(match.group(1))

    except Exception:
        pass

    # Linux thermal fallback
    try:

        with open(
            "/sys/class/thermal/thermal_zone0/temp",
            "r",
            encoding="utf-8"
        ) as file:

            return float(
                file.read().strip()
            ) / 1000.0

    except Exception:
        return None


def get_cpu_status(cpu_temperature):

    if cpu_temperature is None:
        return "UNKNOWN"

    if cpu_temperature >= STOP_TEMP:
        return "EMERGENCY"

    if cpu_temperature >= WARNING_TEMP:
        return "WARNING"

    if cpu_temperature >= WARM_TEMP:
        return "WARM"

    return "NORMAL"


def get_throttled_status():

    try:
        result = subprocess.run(
            [
                "vcgencmd",
                "get_throttled"
            ],
            capture_output=True,
            text=True,
            timeout=5
        )

        return result.stdout.strip()

    except Exception:
        return "UNKNOWN"


# ============================================================
# AUDIO CONVERSION
# ============================================================

def convert_raw_audio(raw_bytes):

    expected_bytes = (
        SAMPLE_RATE
        * CHANNELS
        * SAMPLE_WIDTH
    )

    if len(raw_bytes) != expected_bytes:
        return None, None

    try:

        samples = np.frombuffer(
            raw_bytes,
            dtype="<i4"
        )

        samples = samples.reshape(
            -1,
            CHANNELS
        )

        normalized = (
            samples.astype(np.float64)
            / 2147483648.0
        )

        channel_rms = np.sqrt(
            np.mean(
                np.square(normalized),
                axis=0
            )
        )

        active_index = int(
            np.argmax(channel_rms)
        )

        active_channel = active_index + 1

        active_audio = normalized[
            :,
            active_index
        ]

        return active_audio, active_channel

    except Exception:
        return None, None


# ============================================================
# BASIC AUDIO ANALYSIS
# ============================================================

def analyze_audio_quality(active_audio):

    if active_audio is None:
        return {
            "rms": None,
            "peak": None,
            "clipping_ratio": None,
            "audio_flag": "AUDIO_ERROR"
        }

    rms = float(
        np.sqrt(
            np.mean(
                np.square(active_audio)
            )
        )
    )

    peak = float(
        np.max(
            np.abs(active_audio)
        )
    )

    clipping_ratio = float(
        np.mean(
            np.abs(active_audio)
            >= CLIPPING_LEVEL
        )
    )

    if rms < SILENCE_RMS_THRESHOLD:

        audio_flag = "AUDIO_SILENT"

    elif clipping_ratio >= CLIPPING_RATIO_WARNING:

        audio_flag = "AUDIO_CLIPPING"

    else:

        audio_flag = "OK"

    return {
        "rms": rms,
        "peak": peak,
        "clipping_ratio": clipping_ratio,
        "audio_flag": audio_flag
    }


# ============================================================
# PARABOLIC PEAK INTERPOLATION
# ============================================================

def interpolate_peak(
    frequencies,
    magnitude,
    index
):

    if (
        index <= 0
        or index >= len(magnitude) - 1
    ):
        return float(frequencies[index])

    y0 = magnitude[index - 1]
    y1 = magnitude[index]
    y2 = magnitude[index + 1]

    denominator = (
        y0
        - 2.0 * y1
        + y2
    )

    if abs(denominator) < 1e-20:
        return float(frequencies[index])

    delta = (
        0.5
        * (y0 - y2)
        / denominator
    )

    bin_width = (
        frequencies[1]
        - frequencies[0]
    )

    return float(
        frequencies[index]
        + delta * bin_width
    )


# ============================================================
# FIND LOCAL SPECTRAL PEAKS
# ============================================================

def find_local_peaks(
    frequencies,
    magnitude,
    minimum_hz,
    maximum_hz
):

    mask = (
        (frequencies >= minimum_hz)
        &
        (frequencies <= maximum_hz)
    )

    indices = np.where(mask)[0]

    peaks = []

    for index in indices:

        if (
            index <= 0
            or index >= len(magnitude) - 1
        ):
            continue

        if (
            magnitude[index]
            > magnitude[index - 1]
            and
            magnitude[index]
            >= magnitude[index + 1]
        ):

            frequency = interpolate_peak(
                frequencies,
                magnitude,
                index
            )

            peaks.append(
                (
                    frequency,
                    float(magnitude[index]),
                    index
                )
            )

    peaks.sort(
        key=lambda item: item[1],
        reverse=True
    )

    return peaks


# ============================================================
# FIND ENERGY NEAR EXPECTED HARMONIC
# ============================================================

def harmonic_peak_near(
    frequencies,
    magnitude,
    expected_frequency
):

    low = (
        expected_frequency
        - HARMONIC_TOLERANCE_HZ
    )

    high = (
        expected_frequency
        + HARMONIC_TOLERANCE_HZ
    )

    mask = (
        (frequencies >= low)
        &
        (frequencies <= high)
    )

    indices = np.where(mask)[0]

    if len(indices) == 0:
        return None, 0.0

    local = magnitude[indices]

    local_position = int(
        np.argmax(local)
    )

    index = indices[local_position]

    frequency = interpolate_peak(
        frequencies,
        magnitude,
        index
    )

    amplitude = float(
        magnitude[index]
    )

    return frequency, amplitude


# ============================================================
# ESTIMATED FUNDAMENTAL DETECTOR
# ============================================================

def estimate_estimated_f0(
    frequencies,
    magnitude
):

    peaks = find_local_peaks(
        frequencies,
        magnitude,
        F0_SEARCH_MIN_HZ,
        F0_SEARCH_MAX_HZ
    )

    if not peaks:

        return {
            "f0": None,
            "h2": None,
            "h3": None,
            "harmonic_score": 0.0
        }

    # Limit CPU workload to strongest estimated peaks.
    candidates = peaks[:20]

    max_spectral_amplitude = float(
        np.max(magnitude)
    )

    if max_spectral_amplitude <= 0:
        return {
            "f0": None,
            "h2": None,
            "h3": None,
            "harmonic_score": 0.0
        }

    best = None

    for (
        estimated_frequency,
        estimated_amplitude,
        estimated_index
    ) in candidates:

        h2_frequency, h2_amplitude = (
            harmonic_peak_near(
                frequencies,
                magnitude,
                estimated_frequency * 2.0
            )
        )

        h3_frequency, h3_amplitude = (
            harmonic_peak_near(
                frequencies,
                magnitude,
                estimated_frequency * 3.0
            )
        )

        fundamental_strength = (
            estimated_amplitude
            / max_spectral_amplitude
        )

        h2_strength = (
            h2_amplitude
            / max_spectral_amplitude
        )

        h3_strength = (
            h3_amplitude
            / max_spectral_amplitude
        )

        # Weighted harmonic score.
        #
        # Fundamental receives highest weight.
        # H2/H3 support the periodic interpretation.
        harmonic_score = (
            0.50 * fundamental_strength
            +
            0.30 * h2_strength
            +
            0.20 * h3_strength
        )

        # Additional consistency bonus when harmonic frequencies
        # are close to integer multiples.

        consistency_bonus = 0.0

        if h2_frequency is not None:

            h2_error = abs(
                h2_frequency
                - 2.0 * estimated_frequency
            )

            consistency_bonus += max(
                0.0,
                1.0
                - h2_error
                / HARMONIC_TOLERANCE_HZ
            ) * 0.10

        if h3_frequency is not None:

            h3_error = abs(
                h3_frequency
                - 3.0 * candidate_frequency
            )

            consistency_bonus += max(
                0.0,
                1.0
                - h3_error
                / HARMONIC_TOLERANCE_HZ
            ) * 0.10

        total_score = (
            harmonic_score
            + consistency_bonus
        )

        if (
            best is None
            or total_score > best["score"]
        ):

            best = {
                "f0": candidate_frequency,
                "h2": h2_frequency,
                "h3": h3_frequency,
                "score": total_score
            }

    if best is None:
        return {
            "f0": None,
            "h2": None,
            "h3": None,
            "harmonic_score": 0.0
        }

    if best["score"] < MIN_HARMONIC_SCORE:

        return {
            "f0": None,
            "h2": None,
            "h3": None,
            "harmonic_score": best["score"]
        }

    return {
        "f0": best["f0"],
        "h2": best["h2"],
        "h3": best["h3"],
        "harmonic_score": best["score"]
    }


# ============================================================
# SPECTRAL ANALYSIS OF ONE SECOND
# ============================================================

def analyze_frequency(active_audio):

    empty_result = {
        "estimated_f0_hz": None,
        "f0_mean_hz": None,
        "f0_sd_hz": None,
        "f0_min_hz": None,
        "f0_max_hz": None,
        "dominant_frequency_hz": None,
        "h2_hz": None,
        "h3_hz": None,
        "harmonic_score": None,
        "harmonic_confidence": "NONE",
        "spectral_centroid_hz": None,
        "spectral_bandwidth_hz": None,
        "valid_f0_frames": 0,
        "total_spectral_frames": 0
    }

    if active_audio is None:
        return empty_result

    if len(active_audio) < FFT_FRAME_SIZE:
        return empty_result

    # Remove DC offset
    audio = (
        active_audio
        - np.mean(active_audio)
    )

    # Ignore near-silent blocks
    block_rms = float(
        np.sqrt(
            np.mean(
                np.square(audio)
            )
        )
    )

    if block_rms < SILENCE_RMS_THRESHOLD:
        return empty_result

    window = np.hanning(
        FFT_FRAME_SIZE
    )

    frequencies = np.fft.rfftfreq(
        FFT_SIZE,
        d=1.0 / SAMPLE_RATE
    )

    f0_values = []
    h2_values = []
    h3_values = []
    harmonic_scores = []

    spectra = []

    total_frames = 0

    for start in range(
        0,
        len(audio) - FFT_FRAME_SIZE + 1,
        FFT_HOP_SIZE
    ):

        frame = audio[
            start:
            start + FFT_FRAME_SIZE
        ]

        frame = (
            frame
            - np.mean(frame)
        )

        frame = frame * window

        spectrum = np.abs(
            np.fft.rfft(
                frame,
                n=FFT_SIZE
            )
        )

        spectra.append(spectrum)

        total_frames += 1

        fundamental = estimate_candidate_f0(
            frequencies,
            spectrum
        )

        if fundamental["f0"] is not None:

            f0_values.append(
                fundamental["f0"]
            )

            harmonic_scores.append(
                fundamental["harmonic_score"]
            )

            if fundamental["h2"] is not None:
                h2_values.append(
                    fundamental["h2"]
                )

            if fundamental["h3"] is not None:
                h3_values.append(
                    fundamental["h3"]
                )

    if not spectra:
        return empty_result

    average_spectrum = np.mean(
        np.asarray(spectra),
        axis=0
    )

    # ========================================================
    # DOMINANT FREQUENCY
    # ========================================================

    dominant_mask = (
        (frequencies >= DOMINANT_SEARCH_MIN_HZ)
        &
        (frequencies <= DOMINANT_SEARCH_MAX_HZ)
    )

    dominant_indices = np.where(
        dominant_mask
    )[0]

    dominant_frequency = None

    if len(dominant_indices) > 0:

        local_index = int(
            np.argmax(
                average_spectrum[
                    dominant_indices
                ]
            )
        )

        dominant_index = (
            dominant_indices[local_index]
        )

        dominant_frequency = interpolate_peak(
            frequencies,
            average_spectrum,
            dominant_index
        )

    # ========================================================
    # SPECTRAL CENTROID + BANDWIDTH
    # ========================================================

    spectral_mask = (
        (frequencies >= DOMINANT_SEARCH_MIN_HZ)
        &
        (frequencies <= SPECTRAL_MAX_HZ)
    )

    spectral_frequencies = (
        frequencies[spectral_mask]
    )

    spectral_magnitude = (
        average_spectrum[spectral_mask]
    )

    total_magnitude = float(
        np.sum(spectral_magnitude)
    )

    centroid = None
    bandwidth = None

    if total_magnitude > 0:

        centroid = float(
            np.sum(
                spectral_frequencies
                * spectral_magnitude
            )
            / total_magnitude
        )

        bandwidth = float(
            np.sqrt(
                np.sum(
                    (
                        (
                            spectral_frequencies
                            - centroid
                        ) ** 2
                    )
                    * spectral_magnitude
                )
                / total_magnitude
            )
        )

    # ========================================================
    # ROBUST f0 SUMMARY
    # ========================================================

    estimated_f0 = median_or_none(
        f0_values
    )

    f0_mean = mean_or_none(
        f0_values
    )

    f0_sd = std_or_none(
        f0_values
    )

    f0_min = min_or_none(
        f0_values
    )

    f0_max = max_or_none(
        f0_values
    )

    h2 = median_or_none(
        h2_values
    )

    h3 = median_or_none(
        h3_values
    )

    harmonic_score = median_or_none(
        harmonic_scores
    )

    valid_frames = len(
        f0_values
    )

    # ========================================================
    # CONFIDENCE
    # ========================================================

    if estimated_f0 is None:

        confidence = "NONE"

    else:

        valid_fraction = (
            valid_frames
            / total_frames
            if total_frames > 0
            else 0.0
        )

        if (
            valid_fraction >= 0.70
            and
            harmonic_score is not None
            and harmonic_score >= 0.45
            and
            h2 is not None
        ):

            confidence = "HIGH"

        elif (
            valid_frames >= MIN_VALID_F0_FRAMES
            and
            harmonic_score is not None
            and harmonic_score >= 0.25
        ):

            confidence = "MEDIUM"

        else:

            confidence = "LOW"

    return {
        "estimated_f0_hz":
            estimated_f0,

        "f0_mean_hz":
            f0_mean,

        "f0_sd_hz":
            f0_sd,

        "f0_min_hz":
            f0_min,

        "f0_max_hz":
            f0_max,

        "dominant_frequency_hz":
            dominant_frequency,

        "h2_hz":
            h2,

        "h3_hz":
            h3,

        "harmonic_score":
            harmonic_score,

        "harmonic_confidence":
            confidence,

        "spectral_centroid_hz":
            centroid,

        "spectral_bandwidth_hz":
            bandwidth,

        "valid_f0_frames":
            valid_frames,

        "total_spectral_frames":
            total_frames
    }


# ============================================================
# DATA QUALITY
# ============================================================

def generate_quality_flag(
    audio_flag,
    environmental_temperature,
    humidity,
    frequency_result
):

    flags = []

    if audio_flag != "OK":
        flags.append(audio_flag)

    if (
        environmental_temperature is None
        or humidity is None
    ):
        flags.append("BME280_ERROR")

    confidence = frequency_result[
        "harmonic_confidence"
    ]

    if confidence == "NONE":
        flags.append("NO_F0_ESTIMATE")

    elif confidence == "LOW":
        flags.append("LOW_F0_CONFIDENCE")

    if not flags:
        return "OK"

    return "|".join(flags)


# ============================================================
# RANK DATA FOR SPEARMAN
# ============================================================

def rank_data(values):

    values = np.asarray(
        values,
        dtype=float
    )

    order = np.argsort(
        values,
        kind="mergesort"
    )

    ranks = np.empty(
        len(values),
        dtype=float
    )

    i = 0

    while i < len(values):

        j = i

        while (
            j + 1 < len(values)
            and
            values[order[j + 1]]
            == values[order[i]]
        ):
            j += 1

        # Average rank for ties.
        average_rank = (
            (i + 1)
            + (j + 1)
        ) / 2.0

        for k in range(
            i,
            j + 1
        ):
            ranks[order[k]] = (
                average_rank
            )

        i = j + 1

    return ranks


# ============================================================
# SPEARMAN CORRELATION
# ============================================================

def spearman_correlation(
    x,
    y
):

    pairs = [
        (float(a), float(b))
        for a, b in zip(x, y)
        if (
            safe_float(a) is not None
            and
            safe_float(b) is not None
        )
    ]

    if len(pairs) < 3:
        return None

    x_values = np.asarray(
        [p[0] for p in pairs],
        dtype=float
    )

    y_values = np.asarray(
        [p[1] for p in pairs],
        dtype=float
    )

    x_rank = rank_data(
        x_values
    )

    y_rank = rank_data(
        y_values
    )

    if (
        np.std(x_rank) == 0
        or
        np.std(y_rank) == 0
    ):
        return None

    coefficient = float(
        np.corrcoef(
            x_rank,
            y_rank
        )[0, 1]
    )

    return {
        "n": len(pairs),
        "rho": coefficient
    }


# ============================================================
# MULTIPLE LINEAR REGRESSION
# ============================================================

def multiple_linear_regression(
    temperature,
    humidity,
    f0
):

    rows = []

    for t, h, frequency in zip(
        temperature,
        humidity,
        f0
    ):

        if (
            safe_float(t) is None
            or
            safe_float(h) is None
            or
            safe_float(frequency) is None
        ):
            continue

        rows.append(
            (
                float(t),
                float(h),
                float(frequency)
            )
        )

    if len(rows) < 10:
        return None

    temperature_values = np.asarray(
        [r[0] for r in rows],
        dtype=float
    )

    humidity_values = np.asarray(
        [r[1] for r in rows],
        dtype=float
    )

    y = np.asarray(
        [r[2] for r in rows],
        dtype=float
    )

    # Design matrix:
    #
    # f0 = intercept
    #      + beta_temp * temperature
    #      + beta_rh * humidity

    X = np.column_stack(
        (
            np.ones(len(rows)),
            temperature_values,
            humidity_values
        )
    )

    try:

        beta, residuals, rank, singular_values = (
            np.linalg.lstsq(
                X,
                y,
                rcond=None
            )
        )

    except Exception:
        return None

    predictions = X @ beta

    errors = (
        y
        - predictions
    )

    ss_res = float(
        np.sum(
            errors ** 2
        )
    )

    ss_total = float(
        np.sum(
            (
                y
                - np.mean(y)
            ) ** 2
        )
    )

    if ss_total > 0:

        r_squared = (
            1.0
            - ss_res
            / ss_total
        )

    else:

        r_squared = None

    rmse = float(
        np.sqrt(
            np.mean(
                errors ** 2
            )
        )
    )

    return {
        "n":
            len(rows),

        "intercept_hz":
            float(beta[0]),

        "temperature_coefficient_hz_per_c":
            float(beta[1]),

        "humidity_coefficient_hz_per_percent":
            float(beta[2]),

        "r_squared":
            r_squared,

        "rmse_hz":
            rmse
    }


# ============================================================
# THREE-SECOND GROUP SUMMARY
# ============================================================

def summarize_group(
    group_id,
    rows
):

    temperatures = [
        row["temperature"]
        for row in rows
    ]

    humidities = [
        row["humidity"]
        for row in rows
    ]

    cpu_temperatures = [
        row["cpu_temperature"]
        for row in rows
    ]

    f0_values = [
        row["estimated_f0_hz"]
        for row in rows
    ]

    dominant_values = [
        row["dominant_frequency_hz"]
        for row in rows
    ]

    h2_values = [
        row["h2_hz"]
        for row in rows
    ]

    h3_values = [
        row["h3_hz"]
        for row in rows
    ]

    rms_values = [
        row["rms"]
        for row in rows
    ]

    confidence_values = [
        row["harmonic_confidence"]
        for row in rows
    ]

    confidence_order = {
        "NONE": 0,
        "LOW": 1,
        "MEDIUM": 2,
        "HIGH": 3
    }

    valid_confidences = [
        c
        for c in confidence_values
        if c in confidence_order
    ]

    if valid_confidences:

        group_confidence = min(
            valid_confidences,
            key=lambda c:
                confidence_order[c]
        )

    else:

        group_confidence = "NONE"

    return {
        "group_id":
            group_id,

        "group_start_timestamp":
            rows[0]["timestamp"],

        "group_end_timestamp":
            rows[-1]["timestamp"],

        "number_of_seconds":
            len(rows),

        "temperature_mean_c":
            mean_or_none(
                temperatures
            ),

        "temperature_min_c":
            min_or_none(
                temperatures
            ),

        "temperature_max_c":
            max_or_none(
                temperatures
            ),

        "humidity_mean_percent":
            mean_or_none(
                humidities
            ),

        "humidity_min_percent":
            min_or_none(
                humidities
            ),

        "humidity_max_percent":
            max_or_none(
                humidities
            ),

        "cpu_temperature_mean_c":
            mean_or_none(
                cpu_temperatures
            ),

        "estimated_f0_median_hz":
            median_or_none(
                f0_values
            ),

        "estimated_f0_mean_hz":
            mean_or_none(
                f0_values
            ),

        "estimated_f0_sd_hz":
            std_or_none(
                f0_values
            ),

        "estimated_f0_min_hz":
            min_or_none(
                f0_values
            ),

        "estimated_f0_max_hz":
            max_or_none(
                f0_values
            ),

        "dominant_frequency_median_hz":
            median_or_none(
                dominant_values
            ),

        "h2_median_hz":
            median_or_none(
                h2_values
            ),

        "h3_median_hz":
            median_or_none(
                h3_values
            ),

        "rms_mean":
            mean_or_none(
                rms_values
            ),

        "harmonic_confidence":
            group_confidence
    }


# ============================================================
# PRINT THREE-SECOND GROUP
# ============================================================

def print_group(
    group_id,
    rows,
    summary
):

    print(
        "",
        flush=True
    )

    print(
        "=" * 110,
        flush=True
    )

    print(
        f"[GROUP {group_id:06d}] "
        f"{summary['group_start_timestamp']} "
        f"-> "
        f"{summary['group_end_timestamp']}",
        flush=True
    )

    print(
        "-" * 110,
        flush=True
    )

    print(
        "Sec | Temp C | RH %  | CPU C | "
        "Estimated f0 | Dominant | H2       | H3       | "
        "RMS      | Confidence | Quality",
        flush=True
    )

    print(
        "-" * 110,
        flush=True
    )

    for row in rows:

        print(
            f"{row['second_in_group']:>3} | "
            f"{fmt(row['temperature'], 2):>6} | "
            f"{fmt(row['humidity'], 2):>5} | "
            f"{fmt(row['cpu_temperature'], 1):>5} | "
            f"{fmt(row['estimated_f0_hz'], 1, ' Hz'):>12} | "
            f"{fmt(row['dominant_frequency_hz'], 1, ' Hz'):>8} | "
            f"{fmt(row['h2_hz'], 1, ' Hz'):>8} | "
            f"{fmt(row['h3_hz'], 1, ' Hz'):>8} | "
            f"{fmt(row['rms'], 6):>8} | "
            f"{row['harmonic_confidence']:^10} | "
            f"{row['quality_flag']}",
            flush=True
        )

    print(
        "-" * 110,
        flush=True
    )

    print(
        "3-SECOND SUMMARY | "
        f"Temp mean="
        f"{fmt(summary['temperature_mean_c'], 2, ' C')} | "
        f"RH mean="
        f"{fmt(summary['humidity_mean_percent'], 2, '%')} | "
        f"Estimated f0 median="
        f"{fmt(summary['estimated_f0_median_hz'], 2, ' Hz')} | "
        f"Estimated f0 range="
        f"{fmt(summary['estimated_f0_min_hz'], 2)}"
        f"-"
        f"{fmt(summary['estimated_f0_max_hz'], 2, ' Hz')} | "
        f"Estimated f0 SD="
        f"{fmt(summary['estimated_f0_sd_hz'], 2, ' Hz')} | "
        f"Dominant median="
        f"{fmt(summary['dominant_frequency_median_hz'], 2, ' Hz')} | "
        f"Harmonic confidence="
        f"{summary['harmonic_confidence']}",
        flush=True
    )

    print(
        "=" * 110,
        flush=True
    )


# ============================================================
# WRITE GROUP CSV
# ============================================================

def write_group_csv(
    writer,
    csv_file,
    summary
):

    writer.writerow({
        key: (
            ""
            if value is None
            else (
                f"{value:.6f}"
                if isinstance(
                    value,
                    (float, np.floating)
                )
                else value
            )
        )
        for key, value
        in summary.items()
    })

    csv_file.flush()


# ============================================================
# READ EXACT AUDIO BLOCK
# ============================================================

def read_exact_audio_block(
    stream,
    number_of_bytes
):

    block = bytearray()

    while len(block) < number_of_bytes:

        chunk = stream.read(
            number_of_bytes
            - len(block)
        )

        if not chunk:
            break

        block.extend(chunk)

    return bytes(block)


# ============================================================
# SAVE FINAL STATISTICAL ANALYSIS
# ============================================================

def perform_final_statistics(
    analysis_rows,
    output_json
):

    # Use only MEDIUM/HIGH estimated-frequency observations
    # for the primary statistical summary.
    #
    # LOW-confidence observations remain preserved in raw CSV.

    valid_rows = [
        row
        for row in analysis_rows
        if (
            row["estimated_f0_hz"]
            is not None
            and
            row["temperature"]
            is not None
            and
            row["humidity"]
            is not None
            and
            row["harmonic_confidence"]
            in ("MEDIUM", "HIGH")
        )
    ]

    temperatures = [
        row["temperature"]
        for row in valid_rows
    ]

    humidities = [
        row["humidity"]
        for row in valid_rows
    ]

    f0_values = [
        row["estimated_f0_hz"]
        for row in valid_rows
    ]

    temp_spearman = (
        spearman_correlation(
            temperatures,
            f0_values
        )
    )

    humidity_spearman = (
        spearman_correlation(
            humidities,
            f0_values
        )
    )

    regression = (
        multiple_linear_regression(
            temperatures,
            humidities,
            f0_values
        )
    )

    results = {

        "scientific_warning": (
            "These statistics use estimated acoustic fundamental "
            "frequency estimates. They must not be interpreted as "
            "confirmed biological Tetragonula biroi wingbeat "
            "frequencies until the acoustic metric has been "
            "experimentally validated."
        ),

        "statistical_warning": (
            "Per-second observations are temporally repeated "
            "measurements and are not necessarily statistically "
            "independent. These results are exploratory. Final "
            "inferential analysis should account for recording "
            "session/day/colony structure, potentially using a "
            "mixed-effects model."
        ),

        "number_of_valid_frequency_observations":
            len(valid_rows),

        "estimated_f0_descriptive_statistics": {

            "mean_hz":
                mean_or_none(
                    f0_values
                ),

            "median_hz":
                median_or_none(
                    f0_values
                ),

            "sd_hz":
                std_or_none(
                    f0_values
                ),

            "minimum_hz":
                min_or_none(
                    f0_values
                ),

            "maximum_hz":
                max_or_none(
                    f0_values
                )
        },

        "temperature_vs_estimated_f0_spearman":
            temp_spearman,

        "humidity_vs_estimated_f0_spearman":
            humidity_spearman,

        "multiple_linear_regression_f0_on_temperature_and_humidity":
            regression
    }

    with open(
        output_json,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=2
        )

    print(
        "",
        flush=True
    )

    print(
        "=" * 80,
        flush=True
    )

    print(
        "EXPLORATORY ENVIRONMENTAL-FREQUENCY ANALYSIS",
        flush=True
    )

    print(
        "=" * 80,
        flush=True
    )

    print(
        f"Valid MEDIUM/HIGH-confidence observations: "
        f"{len(valid_rows)}",
        flush=True
    )

    if temp_spearman is not None:

        print(
            f"Spearman: Temperature vs estimated f0 | "
            f"rho={temp_spearman['rho']:.4f} | "
            f"n={temp_spearman['n']}",
            flush=True
        )

    else:

        print(
            "Spearman Temperature vs f0: "
            "INSUFFICIENT DATA",
            flush=True
        )

    if humidity_spearman is not None:

        print(
            f"Spearman: Humidity vs estimated f0 | "
            f"rho={humidity_spearman['rho']:.4f} | "
            f"n={humidity_spearman['n']}",
            flush=True
        )

    else:

        print(
            "Spearman Humidity vs f0: "
            "INSUFFICIENT DATA",
            flush=True
        )

    if regression is not None:

        print(
            "",
            flush=True
        )

        print(
            "Multiple linear regression:",
            flush=True
        )

        print(
            "estimated_f0 = intercept "
            "+ beta_temperature(Temp) "
            "+ beta_humidity(RH)",
            flush=True
        )

        print(
            f"Intercept: "
            f"{regression['intercept_hz']:.4f} Hz",
            flush=True
        )

        print(
            f"Temperature coefficient: "
            f"{regression['temperature_coefficient_hz_per_c']:.4f} "
            f"Hz/C",
            flush=True
        )

        print(
            f"Humidity coefficient: "
            f"{regression['humidity_coefficient_hz_per_percent']:.4f} "
            f"Hz/%RH",
            flush=True
        )

        if regression["r_squared"] is not None:

            print(
                f"R-squared: "
                f"{regression['r_squared']:.4f}",
                flush=True
            )

        print(
            f"RMSE: "
            f"{regression['rmse_hz']:.4f} Hz",
            flush=True
        )

    else:

        print(
            "Regression: INSUFFICIENT DATA",
            flush=True
        )

    print(
        "",
        flush=True
    )

    print(
        "IMPORTANT: These are exploratory repeated measurements.",
        flush=True
    )

    print(
        "Do not treat every second as an independent biological replicate.",
        flush=True
    )

    print(
        "=" * 80,
        flush=True
    )

    return results


# ============================================================
# METADATA
# ============================================================

def write_metadata(
    metadata_file,
    session_id,
    session_start,
    microphone,
    bme_address,
    status,
    session_end=None,
    completed_recordings=0,
    total_samples=0,
    total_groups=0
):

    metadata = {

        "project":
            "BeeHave",

        "session_id":
            session_id,

        "status":
            status,

        "session_start":
            session_start,

        "session_end":
            session_end,

        "hardware": {

            "computer":
                "Raspberry Pi 4 Model B",

            "microphone":
                "ICS-43434",

            "microphone_alsa_device":
                microphone,

            "environment_sensor":
                "BME280",

            "bme280_i2c_bus":
                BME280_BUS,

            "bme280_i2c_address": (
                f"0x{bme_address:02X}"
                if bme_address is not None
                else None
            ),

            "cooling_fan":
                "disconnected"
        },

        "audio": {

            "sample_rate_hz":
                SAMPLE_RATE,

            "channels":
                CHANNELS,

            "format":
                FORMAT,

            "sample_width_bytes":
                SAMPLE_WIDTH,

            "recording_duration_seconds":
                RECORDING_DURATION,

            "number_of_recordings":
                NUMBER_OF_RECORDINGS,

            "planned_total_hours": (
                NUMBER_OF_RECORDINGS
                * RECORDING_DURATION
                / 3600
            )
        },

        "acquisition": {

            "environment_interval_seconds":
                ACQUISITION_INTERVAL,

            "logging_group_seconds":
                GROUP_DURATION_SECONDS,

            "raw_audio_preserved":
                True,

            "cpu_temperature":
                True,

            "environment_temperature":
                True,

            "relative_humidity":
                True
        },

        "spectral_analysis": {

            "method":
                "windowed FFT / STFT-style short-frame analysis",

            "fft_frame_size_samples":
                FFT_FRAME_SIZE,

            "fft_size":
                FFT_SIZE,

            "fft_hop_size_samples":
                FFT_HOP_SIZE,

            "estimated_f0_search_min_hz":
                F0_SEARCH_MIN_HZ,

            "estimated_f0_search_max_hz":
                F0_SEARCH_MAX_HZ,

            "dominant_frequency_search_min_hz":
                DOMINANT_SEARCH_MIN_HZ,

            "dominant_frequency_search_max_hz":
                DOMINANT_SEARCH_MAX_HZ,

            "spectral_max_hz":
                SPECTRAL_MAX_HZ,

            "harmonic_tolerance_hz":
                HARMONIC_TOLERANCE_HZ,

            "warning": (
                "Estimated fundamental frequency is not automatically "
                "equivalent to confirmed biological wingbeat frequency."
            )
        },

        "cpu_temperature_limits_c": {

            "normal_below":
                WARM_TEMP,

            "warm_from":
                WARM_TEMP,

            "warning_from":
                WARNING_TEMP,

            "emergency_stop_from":
                STOP_TEMP
        },

        "results": {

            "completed_recordings":
                completed_recordings,

            "total_one_second_samples":
                total_samples,

            "total_three_second_groups":
                total_groups
        },

        "software": {

            "script":
                os.path.basename(
                    __file__
                ),

            "python_version":
                sys.version.split()[0],

            "numpy_version":
                np.__version__
        }
    }

    with open(
        metadata_file,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=2
        )


# ============================================================
# RECORD ONE HOUR
# ============================================================

def record_one_hour(
    device,
    output_file,
    recording_number,
    second_writer,
    second_csv,
    group_writer,
    group_csv,
    bme_bus,
    bme_address,
    bme_calibration,
    session_start_monotonic,
    sample_id,
    group_id,
    analysis_rows
):

    global current_arecord_process
    global emergency_stop

    bytes_per_second = (
        SAMPLE_RATE
        * CHANNELS
        * SAMPLE_WIDTH
    )

    command = [
        "arecord",
        "-D", device,
        "-t", "raw",
        "-f", FORMAT,
        "-r", str(SAMPLE_RATE),
        "-c", str(CHANNELS),
        "-d", str(RECORDING_DURATION),
        "-"
    ]

    print(
        f"Starting WAV: {output_file}",
        flush=True
    )

    current_arecord_process = (
        subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=None,
            bufsize=0
        )
    )

    recording_start_monotonic = (
        time.monotonic()
    )

    group_buffer = []

    with wave.open(
        output_file,
        "wb"
    ) as wav_file:

        wav_file.setnchannels(
            CHANNELS
        )

        wav_file.setsampwidth(
            SAMPLE_WIDTH
        )

        wav_file.setframerate(
            SAMPLE_RATE
        )

        for second_in_recording in range(
            1,
            RECORDING_DURATION + 1
        ):

            if emergency_stop:
                break

            # ====================================================
            # AUDIO
            # ====================================================

            raw_audio = read_exact_audio_block(
                current_arecord_process.stdout,
                bytes_per_second
            )

            if len(raw_audio) == 0:

                print(
                    "ERROR: No microphone audio received.",
                    flush=True
                )

                break

            wav_file.writeframesraw(
                raw_audio
            )

            if len(raw_audio) != bytes_per_second:

                print(
                    "WARNING: Incomplete one-second audio block.",
                    flush=True
                )

                break

            # ====================================================
            # ACTIVE MICROPHONE CHANNEL
            # ====================================================

            active_audio, active_channel = (
                convert_raw_audio(
                    raw_audio
                )
            )

            # ====================================================
            # BASIC AUDIO
            # ====================================================

            audio_quality = (
                analyze_audio_quality(
                    active_audio
                )
            )

            rms = audio_quality["rms"]
            peak = audio_quality["peak"]

            clipping_ratio = (
                audio_quality[
                    "clipping_ratio"
                ]
            )

            audio_flag = (
                audio_quality[
                    "audio_flag"
                ]
            )

            # ====================================================
            # FREQUENCY ANALYSIS
            # ====================================================

            frequency = (
                analyze_frequency(
                    active_audio
                )
            )

            # ====================================================
            # BME280
            # ====================================================

            environmental_temperature, humidity = (
                read_bme280(
                    bme_bus,
                    bme_address,
                    bme_calibration
                )
            )

            # ====================================================
            # CPU
            # ====================================================

            cpu_temperature = (
                get_cpu_temperature()
            )

            cpu_status = (
                get_cpu_status(
                    cpu_temperature
                )
            )

            if (
                cpu_temperature is not None
                and
                cpu_temperature >= STOP_TEMP
            ):
                emergency_stop = True

            # ====================================================
            # QUALITY
            # ====================================================

            quality_flag = (
                generate_quality_flag(
                    audio_flag,
                    environmental_temperature,
                    humidity,
                    frequency
                )
            )

            # ====================================================
            # TIME / SYNCHRONIZATION
            # ====================================================

            sample_id += 1

            timestamp = (
                datetime.now()
                .astimezone()
                .isoformat(
                    timespec="milliseconds"
                )
            )

            elapsed_seconds = (
                time.monotonic()
                - session_start_monotonic
            )

            recording_elapsed_seconds = (
                time.monotonic()
                - recording_start_monotonic
            )

            second_in_group = (
                (
                    second_in_recording - 1
                )
                % GROUP_DURATION_SECONDS
            ) + 1

            current_group_id = (
                group_id + 1
            )

            # ====================================================
            # SAVE 1-SECOND CSV
            # ====================================================

            second_writer.writerow({

                "sample_id":
                    sample_id,

                "group_id":
                    current_group_id,

                "second_in_group":
                    second_in_group,

                "timestamp":
                    timestamp,

                "elapsed_seconds":
                    f"{elapsed_seconds:.3f}",

                "recording_part":
                    recording_number,

                "second_in_recording":
                    second_in_recording,

                "recording_elapsed_seconds":
                    f"{recording_elapsed_seconds:.3f}",

                "cpu_temperature_c":
                    fmt(
                        cpu_temperature,
                        3
                    ),

                "cpu_status":
                    cpu_status,

                "bme280_temperature_c":
                    fmt(
                        environmental_temperature,
                        4
                    ),

                "bme280_humidity_percent":
                    fmt(
                        humidity,
                        4
                    ),

                "audio_rms_amplitude":
                    fmt(
                        rms,
                        9
                    ),

                "audio_peak_amplitude":
                    fmt(
                        peak,
                        9
                    ),

                "audio_clipping_ratio":
                    fmt(
                        clipping_ratio,
                        9
                    ),

                "audio_active_channel":
                    (
                        active_channel
                        if active_channel is not None
                        else ""
                    ),

                "estimated_fundamental_frequency_hz":
                    fmt(
                        frequency[
                            "estimated_f0_hz"
                        ],
                        6
                    ),

                "estimated_f0_mean_hz":
                    fmt(
                        frequency[
                            "f0_mean_hz"
                        ],
                        6
                    ),

                "estimated_f0_sd_hz":
                    fmt(
                        frequency[
                            "f0_sd_hz"
                        ],
                        6
                    ),

                "estimated_f0_min_hz":
                    fmt(
                        frequency[
                            "f0_min_hz"
                        ],
                        6
                    ),

                "estimated_f0_max_hz":
                    fmt(
                        frequency[
                            "f0_max_hz"
                        ],
                        6
                    ),

                "dominant_frequency_hz":
                    fmt(
                        frequency[
                            "dominant_frequency_hz"
                        ],
                        6
                    ),

                "harmonic_2_hz":
                    fmt(
                        frequency[
                            "h2_hz"
                        ],
                        6
                    ),

                "harmonic_3_hz":
                    fmt(
                        frequency[
                            "h3_hz"
                        ],
                        6
                    ),

                "harmonic_score":
                    fmt(
                        frequency[
                            "harmonic_score"
                        ],
                        6
                    ),

                "harmonic_confidence":
                    frequency[
                        "harmonic_confidence"
                    ],

                "spectral_centroid_hz":
                    fmt(
                        frequency[
                            "spectral_centroid_hz"
                        ],
                        6
                    ),

                "spectral_bandwidth_hz":
                    fmt(
                        frequency[
                            "spectral_bandwidth_hz"
                        ],
                        6
                    ),

                "valid_f0_frames":
                    frequency[
                        "valid_f0_frames"
                    ],

                "total_spectral_frames":
                    frequency[
                        "total_spectral_frames"
                    ],

                "quality_flag":
                    quality_flag
            })

            second_csv.flush()

            # ====================================================
            # INTERNAL RESEARCH ROW
            # ====================================================

            row = {

                "sample_id":
                    sample_id,

                "group_id":
                    current_group_id,

                "second_in_group":
                    second_in_group,

                "timestamp":
                    timestamp,

                "temperature":
                    environmental_temperature,

                "humidity":
                    humidity,

                "cpu_temperature":
                    cpu_temperature,

                "rms":
                    rms,

                "peak":
                    peak,

                "estimated_f0_hz":
                    frequency[
                        "estimated_f0_hz"
                    ],

                "dominant_frequency_hz":
                    frequency[
                        "dominant_frequency_hz"
                    ],

                "h2_hz":
                    frequency[
                        "h2_hz"
                    ],

                "h3_hz":
                    frequency[
                        "h3_hz"
                    ],

                "harmonic_score":
                    frequency[
                        "harmonic_score"
                    ],

                "harmonic_confidence":
                    frequency[
                        "harmonic_confidence"
                    ],

                "spectral_centroid_hz":
                    frequency[
                        "spectral_centroid_hz"
                    ],

                "spectral_bandwidth_hz":
                    frequency[
                        "spectral_bandwidth_hz"
                    ],

                "quality_flag":
                    quality_flag
            }

            analysis_rows.append(
                row
            )

            group_buffer.append(
                row
            )

            # ====================================================
            # THREE-SECOND GROUP
            # ====================================================

            if (
                len(group_buffer)
                == GROUP_DURATION_SECONDS
            ):

                group_id += 1

                summary = summarize_group(
                    group_id,
                    group_buffer
                )

                print_group(
                    group_id,
                    group_buffer,
                    summary
                )

                write_group_csv(
                    group_writer,
                    group_csv,
                    summary
                )

                group_buffer = []

            # ====================================================
            # CPU WARNINGS
            # ====================================================

            if cpu_status == "WARM":

                print(
                    f"NOTICE: CPU WARM "
                    f"({cpu_temperature:.1f} C)",
                    flush=True
                )

            elif cpu_status == "WARNING":

                print(
                    "!" * 70,
                    flush=True
                )

                print(
                    f"WARNING: CPU temperature "
                    f"{cpu_temperature:.1f} C",
                    flush=True
                )

                print(
                    "!" * 70,
                    flush=True
                )

            elif cpu_status == "EMERGENCY":

                print(
                    "!" * 70,
                    flush=True
                )

                print(
                    f"EMERGENCY: CPU reached "
                    f"{cpu_temperature:.1f} C",
                    flush=True
                )

                print(
                    "Stopping acquisition for safety.",
                    flush=True
                )

                print(
                    "!" * 70,
                    flush=True
                )

                break

        # Save partial group if recording stops before 3 seconds.
        if group_buffer:

            group_id += 1

            summary = summarize_group(
                group_id,
                group_buffer
            )

            print_group(
                group_id,
                group_buffer,
                summary
            )

            write_group_csv(
                group_writer,
                group_csv,
                summary
            )

    # ========================================================
    # STOP ARECORD
    # ========================================================

    return_code = -1

    if current_arecord_process is not None:

        if current_arecord_process.poll() is None:

            try:
                current_arecord_process.terminate()
            except Exception:
                pass

        try:
            return_code = (
                current_arecord_process.wait(
                    timeout=5
                )
            )

        except subprocess.TimeoutExpired:

            current_arecord_process.kill()

            return_code = (
                current_arecord_process.wait()
            )

        current_arecord_process = None

    return (
        return_code,
        sample_id,
        group_id
    )


# ============================================================
# MAIN
# ============================================================

def main():

    global emergency_stop

    print(
        "=" * 80,
        flush=True
    )

    print(
        "BEEHAVE 8-HOUR MULTIMODAL BIOACOUSTIC ACQUISITION",
        flush=True
    )

    print(
        "T. biroi Environmental + Estimated Frequency Analysis",
        flush=True
    )

    print(
        "=" * 80,
        flush=True
    )

    print(
        "IMPORTANT: f0 values are ESTIMATED acoustic fundamental "
        "frequencies until biologically validated.",
        flush=True
    )

    # ========================================================
    # MICROPHONE
    # ========================================================

    microphone = wait_for_microphone()

    if microphone is None:

        print(
            "ERROR: ICS-43434 not detected.",
            flush=True
        )

        sys.exit(1)

    # ========================================================
    # BME280
    # ========================================================

    (
        bme_bus,
        bme_address,
        bme_calibration
    ) = initialize_bme280()

    if bme_bus is None:

        print(
            "ERROR: BME280 required.",
            flush=True
        )

        sys.exit(1)

    # ========================================================
    # INITIAL CPU
    # ========================================================

    starting_cpu = (
        get_cpu_temperature()
    )

    starting_cpu_status = (
        get_cpu_status(
            starting_cpu
        )
    )

    print(
        f"Starting CPU: "
        f"{fmt(starting_cpu, 1, ' C')} "
        f"[{starting_cpu_status}]",
        flush=True
    )

    if (
        starting_cpu is not None
        and
        starting_cpu >= STOP_TEMP
    ):

        print(
            "CPU too hot. Recording cancelled.",
            flush=True
        )

        bme_bus.close()
        sys.exit(1)

    # ========================================================
    # SESSION
    # ========================================================

    session_timestamp = (
        datetime.now()
        .strftime(
            "%Y%m%d_%H%M%S"
        )
    )

    session_id = (
        f"session_{session_timestamp}"
    )

    session_dir = os.path.join(
        BASE_DIR,
        session_id
    )

    os.makedirs(
        session_dir,
        exist_ok=True
    )

    # ========================================================
    # OUTPUT FILES
    # ========================================================

    acquisition_csv_path = os.path.join(
        session_dir,
        "acquisition_1s.csv"
    )

    groups_csv_path = os.path.join(
        session_dir,
        "acoustic_environment_groups_3s.csv"
    )

    statistics_json_path = os.path.join(
        session_dir,
        "environment_frequency_analysis.json"
    )

    metadata_file = os.path.join(
        session_dir,
        "deployment_metadata.json"
    )

    session_start_iso = (
        datetime.now()
        .astimezone()
        .isoformat()
    )

    session_start_monotonic = (
        time.monotonic()
    )

    # ========================================================
    # METADATA
    # ========================================================

    write_metadata(
        metadata_file,
        session_id,
        session_start_iso,
        microphone,
        bme_address,
        status="RUNNING"
    )

    # ========================================================
    # CONFIGURATION DISPLAY
    # ========================================================

    print(
        "",
        flush=True
    )

    print(
        f"Session directory : {session_dir}",
        flush=True
    )

    print(
        f"Audio             : "
        f"{SAMPLE_RATE} Hz / "
        f"{FORMAT} / "
        f"{CHANNELS} channels",
        flush=True
    )

    print(
        f"Acquisition       : every "
        f"{ACQUISITION_INTERVAL} second",
        flush=True
    )

    print(
        f"Console grouping  : every "
        f"{GROUP_DURATION_SECONDS} seconds",
        flush=True
    )

    print(
        f"Estimated f0 scan : "
        f"{F0_SEARCH_MIN_HZ:.0f}-"
        f"{F0_SEARCH_MAX_HZ:.0f} Hz",
        flush=True
    )

    print(
        "",
        flush=True
    )

    # ========================================================
    # 1-SECOND CSV COLUMNS
    # ========================================================

    second_fieldnames = [

        "sample_id",
        "group_id",
        "second_in_group",

        "timestamp",
        "elapsed_seconds",

        "recording_part",
        "second_in_recording",
        "recording_elapsed_seconds",

        "cpu_temperature_c",
        "cpu_status",

        "bme280_temperature_c",
        "bme280_humidity_percent",

        "audio_rms_amplitude",
        "audio_peak_amplitude",
        "audio_clipping_ratio",
        "audio_active_channel",

        "estimated_fundamental_frequency_hz",
        "estimated_f0_mean_hz",
        "estimated_f0_sd_hz",
        "estimated_f0_min_hz",
        "estimated_f0_max_hz",

        "dominant_frequency_hz",

        "harmonic_2_hz",
        "harmonic_3_hz",
        "harmonic_score",
        "harmonic_confidence",

        "spectral_centroid_hz",
        "spectral_bandwidth_hz",

        "valid_f0_frames",
        "total_spectral_frames",

        "quality_flag"
    ]

    # ========================================================
    # 3-SECOND GROUP CSV
    # ========================================================

    group_fieldnames = [

        "group_id",

        "group_start_timestamp",
        "group_end_timestamp",

        "number_of_seconds",

        "temperature_mean_c",
        "temperature_min_c",
        "temperature_max_c",

        "humidity_mean_percent",
        "humidity_min_percent",
        "humidity_max_percent",

        "cpu_temperature_mean_c",

        "estimated_f0_median_hz",
        "estimated_f0_mean_hz",
        "estimated_f0_sd_hz",
        "estimated_f0_min_hz",
        "estimated_f0_max_hz",

        "dominant_frequency_median_hz",

        "h2_median_hz",
        "h3_median_hz",

        "rms_mean",

        "harmonic_confidence"
    ]

    completed_recordings = 0
    sample_id = 0
    group_id = 0

    analysis_rows = []

    # ========================================================
    # OPEN CSV FILES
    # ========================================================

    try:

        with open(
            acquisition_csv_path,
            "w",
            newline="",
            encoding="utf-8"
        ) as second_csv, open(
            groups_csv_path,
            "w",
            newline="",
            encoding="utf-8"
        ) as group_csv:

            second_writer = csv.DictWriter(
                second_csv,
                fieldnames=second_fieldnames
            )

            group_writer = csv.DictWriter(
                group_csv,
                fieldnames=group_fieldnames
            )

            second_writer.writeheader()
            group_writer.writeheader()

            second_csv.flush()
            group_csv.flush()

            # =================================================
            # RECORDING LOOP
            # =================================================

            for recording_number in range(
                1,
                NUMBER_OF_RECORDINGS + 1
            ):

                if emergency_stop:
                    break

                print(
                    "",
                    flush=True
                )

                print(
                    "=" * 80,
                    flush=True
                )

                print(
                    f"RECORDING "
                    f"{recording_number:02d}/"
                    f"{NUMBER_OF_RECORDINGS:02d}",
                    flush=True
                )

                print(
                    "=" * 80,
                    flush=True
                )

                cpu_before = (
                    get_cpu_temperature()
                )

                cpu_before_status = (
                    get_cpu_status(
                        cpu_before
                    )
                )

                print(
                    f"CPU before recording: "
                    f"{fmt(cpu_before, 1, ' C')} "
                    f"[{cpu_before_status}]",
                    flush=True
                )

                if (
                    cpu_before is not None
                    and
                    cpu_before >= STOP_TEMP
                ):

                    emergency_stop = True
                    break

                recording_timestamp = (
                    datetime.now()
                    .strftime(
                        "%Y%m%d_%H%M%S"
                    )
                )

                filename = (
                    f"audio_"
                    f"{session_timestamp}"
                    f"_part"
                    f"{recording_number:02d}_"
                    f"{recording_timestamp}"
                    f".wav"
                )

                output_file = os.path.join(
                    session_dir,
                    filename
                )

                (
                    return_code,
                    sample_id,
                    group_id
                ) = record_one_hour(

                    microphone,
                    output_file,
                    recording_number,

                    second_writer,
                    second_csv,

                    group_writer,
                    group_csv,

                    bme_bus,
                    bme_address,
                    bme_calibration,

                    session_start_monotonic,

                    sample_id,
                    group_id,

                    analysis_rows
                )

                if emergency_stop:
                    break

                # arecord may receive SIGTERM after our intended
                # recording duration because this script owns the
                # stream and closes it itself. Only report unusual
                # failures if no WAV exists.

                if not os.path.exists(
                    output_file
                ):

                    print(
                        "ERROR: WAV was not created.",
                        flush=True
                    )

                    break

                file_size = os.path.getsize(
                    output_file
                )

                completed_recordings += 1

                print(
                    "",
                    flush=True
                )

                print(
                    f"Recording {recording_number:02d} complete.",
                    flush=True
                )

                print(
                    f"WAV size: "
                    f"{file_size:,} bytes",
                    flush=True
                )

                cpu_after = (
                    get_cpu_temperature()
                )

                print(
                    f"CPU after recording: "
                    f"{fmt(cpu_after, 1, ' C')} "
                    f"[{get_cpu_status(cpu_after)}]",
                    flush=True
                )

    finally:

        try:
            bme_bus.close()
        except Exception:
            pass

    # ========================================================
    # FINAL STATISTICAL ANALYSIS
    # ========================================================

    perform_final_statistics(
        analysis_rows,
        statistics_json_path
    )

    # ========================================================
    # FINAL STATUS
    # ========================================================

    elapsed = (
        time.monotonic()
        - session_start_monotonic
    )

    session_end_iso = (
        datetime.now()
        .astimezone()
        .isoformat()
    )

    if emergency_stop:

        final_status = (
            "EMERGENCY_STOP"
        )

    elif (
        completed_recordings
        == NUMBER_OF_RECORDINGS
    ):

        final_status = (
            "COMPLETE"
        )

    else:

        final_status = (
            "INCOMPLETE"
        )

    write_metadata(
        metadata_file,
        session_id,
        session_start_iso,
        microphone,
        bme_address,
        status=final_status,
        session_end=session_end_iso,
        completed_recordings=completed_recordings,
        total_samples=sample_id,
        total_groups=group_id
    )

    # ========================================================
    # FINAL REPORT
    # ========================================================

    print(
        "",
        flush=True
    )

    print(
        "=" * 80,
        flush=True
    )

    print(
        "BEEHAVE SESSION FINISHED",
        flush=True
    )

    print(
        "=" * 80,
        flush=True
    )

    print(
        f"Status              : "
        f"{final_status}",
        flush=True
    )

    print(
        f"Completed recordings: "
        f"{completed_recordings}/"
        f"{NUMBER_OF_RECORDINGS}",
        flush=True
    )

    print(
        f"1-second samples    : "
        f"{sample_id}",
        flush=True
    )

    print(
        f"3-second groups     : "
        f"{group_id}",
        flush=True
    )

    print(
        f"Elapsed             : "
        f"{elapsed / 3600:.2f} hours",
        flush=True
    )

    final_cpu = (
        get_cpu_temperature()
    )

    print(
        f"Final CPU           : "
        f"{fmt(final_cpu, 1, ' C')} "
        f"[{get_cpu_status(final_cpu)}]",
        flush=True
    )

    print(
        f"Throttling          : "
        f"{get_throttled_status()}",
        flush=True
    )

    print(
        "",
        flush=True
    )

    print(
        "OUTPUT FILES",
        flush=True
    )

    print(
        "-" * 80,
        flush=True
    )

    print(
        f"Raw 1-second data:\n"
        f"{acquisition_csv_path}",
        flush=True
    )

    print(
        "",
        flush=True
    )

    print(
        f"3-second grouped data:\n"
        f"{groups_csv_path}",
        flush=True
    )

    print(
        "",
        flush=True
    )

    print(
        f"Environmental-frequency statistics:\n"
        f"{statistics_json_path}",
        flush=True
    )

    print(
        "",
        flush=True
    )

    print(
        f"Metadata:\n"
        f"{metadata_file}",
        flush=True
    )

    print(
        "",
        flush=True
    )

    print(
        f"Session directory:\n"
        f"{session_dir}",
        flush=True
    )

    print(
        "=" * 80,
        flush=True
    )


# ============================================================
# PROGRAM ENTRY
# ============================================================

if __name__ == "__main__":

    try:

        main()

    except KeyboardInterrupt:

        print(
            "\nBeeHave recording stopped manually.",
            flush=True
        )

        emergency_stop = True

        if current_arecord_process is not None:

            try:
                current_arecord_process.terminate()
            except Exception:
                pass

        sys.exit(130)
