#!/usr/bin/env python3
"""Continuous BeeHave acoustic classification, environment logging, and correlation.

Class mapping: non_bee=0, bee=1. Inference uses non-overlapping 3-second
windows and the frozen BeeHave preprocessing in portable_audio_features.py.
The process runs until SIGINT/SIGTERM unless --max-duration-hours is supplied.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import queue
import signal
import shutil
import sys
import time
import wave
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import psutil

from acoustic_frequency import DEFAULT_FREQUENCY_CONFIG, FrequencyConfig, analyze_frequencies
from portable_audio_features import CONFIG, extract_feature, resample_and_fix_length
from spearman_correlation import CorrelationConfig, SpearmanAggregator
from visitation_analytics import VisitationAnalytics, VisitationConfig


APP_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = APP_DIR / "models" / "beehave_tensorflow_float32.tflite"
EXPECTED_MODEL_SHA256 = "592525669d9d876cbd9fe852da1bb5182a0f19bc0f61d01ea08cb1c30b5ebf22"
EXPECTED_PREPROCESSING_SHA256 = "cb423458320206e4360bbe5539ffbd9d4dbb5129fc43d6958b33e4ec71416c78"
DEFAULT_THRESHOLD = 0.5075232992
WINDOW_SECONDS = 3.0
CLASS_MAPPING = {"non_bee": 0, "bee": 1}

CLASSIFICATION_FIELDS = [
    "session_id", "hive_id", "window_index", "window_start_utc", "window_end_utc",
    "elapsed_seconds", "bee_probability", "threshold", "predicted_label",
    "predicted_class", "audio_valid", "audio_warning", "rms_dbfs",
    "peak_amplitude", "clipped_fraction",
    "estimated_fundamental_frequency_hz", "estimated_fundamental_confidence",
    "estimated_fundamental_iqr_hz", "estimated_fundamental_valid_frames",
    "estimated_fundamental_total_frames", "estimated_fundamental_valid_fraction",
    "estimated_fundamental_valid", "estimated_fundamental_status",
    "dominant_frequency_hz", "dominant_power_fraction",
    "correlation_eligible", "correlation_exclusion_reason",
    "spearman_aggregation_bin_start_utc", "temperature_c", "humidity_pct",
    "pressure_hpa", "sensor_status", "cpu_temperature_c", "cpu_percent",
    "cpu_frequency_mhz", "process_rss_mib", "ram_total_mib", "ram_used_mib",
    "ram_available_mib", "ram_usage_percent", "swap_total_mib", "swap_used_mib",
    "swap_usage_percent", "ram_status", "ram_status_reason",
    "latest_storage_status", "latest_storage_usage_percent",
    "latest_storage_free_gib", "storage_last_checked_utc",
    "preprocessing_ms", "inference_ms", "frequency_analysis_ms", "window_work_ms",
    "deadline_missed", "dropped_audio_blocks", "audio_status_events",
    "recording_status", "recording_file_relative_path", "model_sha256",
    "preprocessing_sha256",
    "visitation_period_start_local", "current_hour_bee_positive_segments",
    "current_hour_total_segments", "current_hour_visitation_frequency",
    "current_day_bee_positive_segments", "current_day_total_segments",
    "current_day_visitation_frequency", "provisional_peak_period_start_local",
    "provisional_peak_visitation_frequency",
]

STORAGE_FIELDS = [
    "timestamp_utc", "monitored_path", "mount_point", "device",
    "storage_total_gib", "storage_used_gib", "storage_free_gib",
    "storage_usage_percent", "warning_usage_percent", "critical_usage_percent",
    "warning_free_gib", "critical_free_gib", "storage_status", "status_reason",
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def epoch_iso(value: float) -> str:
    return datetime.fromtimestamp(value, timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--audio-device", default=None,
                        help="input index or unique case-insensitive name substring")
    parser.add_argument("--list-audio-devices", action="store_true")
    parser.add_argument("--capture-rate", type=int, default=16_000)
    parser.add_argument("--input-channels", type=int, default=1)
    parser.add_argument("--audio-channel", type=int, default=0)
    parser.add_argument("--block-seconds", type=float, default=0.25)
    parser.add_argument("--startup-delay-seconds", type=float, default=0.0)
    parser.add_argument(
        "--max-duration-hours", type=float, default=0.0,
        help="0 runs continuously until stopped; positive values are for controlled tests",
    )
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--hive-id", default="prototype_hive_01")
    parser.add_argument("--bme280-address", type=lambda value: int(value, 0), default=0x76)
    parser.add_argument("--disable-bme280", action="store_true")
    parser.add_argument("--allow-missing-bme280", action="store_true")
    parser.add_argument("--min-rms-dbfs", type=float, default=-70.0)
    parser.add_argument("--max-clipped-fraction", type=float, default=0.01)
    parser.add_argument(
        "--record-audio", action=argparse.BooleanOptionalAction, default=True,
        help="continuously record microphone audio; use --no-record-audio to disable",
    )
    parser.add_argument("--recording-chunk-minutes", type=float, default=60.0)
    parser.add_argument("--minimum-disk-free-mib", type=float, default=2_048.0)
    parser.add_argument("--storage-check-minutes", type=float, default=60.0)
    parser.add_argument("--storage-warning-usage-percent", type=float, default=85.0)
    parser.add_argument("--storage-critical-usage-percent", type=float, default=95.0)
    parser.add_argument("--storage-warning-free-gib", type=float, default=5.0)
    parser.add_argument("--storage-critical-free-gib", type=float, default=2.0)
    parser.add_argument("--ram-warning-usage-percent", type=float, default=85.0)
    parser.add_argument("--ram-critical-usage-percent", type=float, default=95.0)
    parser.add_argument("--f0-min-hz", type=float,
                        default=DEFAULT_FREQUENCY_CONFIG.estimated_fundamental_min_hz)
    parser.add_argument("--f0-max-hz", type=float,
                        default=DEFAULT_FREQUENCY_CONFIG.estimated_fundamental_max_hz)
    parser.add_argument("--f0-min-periodicity", type=float,
                        default=DEFAULT_FREQUENCY_CONFIG.minimum_periodicity)
    parser.add_argument("--correlation-bin-minutes", type=float, default=5.0)
    parser.add_argument("--correlation-min-windows-per-bin", type=int, default=5)
    parser.add_argument("--correlation-min-bins", type=int, default=10)
    parser.add_argument("--correlation-window-hours", type=float, default=24.0)
    parser.add_argument("--visitation-period-minutes", type=int, default=60)
    parser.add_argument("--visitation-timezone", default="Asia/Manila")
    parser.add_argument(
        "--visitation-data-dir", type=Path, default=APP_DIR / "data" / "visitation",
        help="persistent analytics directory shared across service restarts",
    )
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="must not already exist; default: runs/<UTC timestamp>")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.capture_rate < 8_000:
        parser.error("--capture-rate must be at least 8000")
    if args.input_channels < 1 or not 0 <= args.audio_channel < args.input_channels:
        parser.error("--audio-channel must be within --input-channels")
    if not 0 < args.block_seconds <= WINDOW_SECONDS:
        parser.error("--block-seconds must be in (0, 3]")
    if args.startup_delay_seconds < 0 or args.max_duration_hours < 0:
        parser.error("startup delay and maximum duration cannot be negative")
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be in [0, 1]")
    if args.recording_chunk_minutes <= 0 or args.minimum_disk_free_mib < 0:
        parser.error("recording chunk duration must be positive and disk limit non-negative")
    if args.storage_check_minutes <= 0:
        parser.error("--storage-check-minutes must be positive")
    if not 0 < args.storage_warning_usage_percent < args.storage_critical_usage_percent <= 100:
        parser.error("storage usage thresholds must satisfy 0 < warning < critical <= 100")
    if not 0 <= args.storage_critical_free_gib <= args.storage_warning_free_gib:
        parser.error("storage free-space thresholds must satisfy 0 <= critical <= warning")
    if not 0 < args.ram_warning_usage_percent < args.ram_critical_usage_percent <= 100:
        parser.error("RAM thresholds must satisfy 0 < warning < critical <= 100")
    if not 20 <= args.f0_min_hz < args.f0_max_hz <= args.capture_rate / 2:
        parser.error("invalid estimated fundamental-frequency bounds")
    if not 0 < args.f0_min_periodicity <= 1:
        parser.error("--f0-min-periodicity must be in (0, 1]")
    if args.correlation_bin_minutes <= 0:
        parser.error("--correlation-bin-minutes must be positive")
    if args.correlation_min_windows_per_bin < 1 or args.correlation_min_bins < 3:
        parser.error("correlation minimums are too small")
    if args.correlation_window_hours < args.correlation_bin_minutes / 60:
        parser.error("correlation window must contain at least one aggregation bin")
    if args.visitation_period_minutes < 1 or 60 % args.visitation_period_minutes != 0:
        parser.error("--visitation-period-minutes must be a positive divisor of 60")
    if args.threads < 1:
        parser.error("--threads must be positive")
    return args


def import_sounddevice():
    try:
        import sounddevice as sd
    except ImportError as exc:
        raise RuntimeError("sounddevice is not installed; run scripts/setup_pi.sh") from exc
    return sd


def resolve_audio_device(sd, value: str | None) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except ValueError:
        matches = [
            index for index, item in enumerate(sd.query_devices())
            if value.lower() in item["name"].lower()
            and int(item["max_input_channels"]) > 0
        ]
        if len(matches) != 1:
            raise ValueError(
                f"Audio device {value!r} matched {len(matches)} inputs; "
                "use --list-audio-devices and supply an index"
            )
        return matches[0]


class TFLiteRunner:
    def __init__(self, model_path: Path, threads: int):
        preprocessing_path = Path(__file__).resolve().with_name("portable_audio_features.py")
        preprocessing_hash = sha256(preprocessing_path)
        if preprocessing_hash != EXPECTED_PREPROCESSING_SHA256:
            raise RuntimeError(
                "Frozen preprocessing hash mismatch: expected "
                f"{EXPECTED_PREPROCESSING_SHA256}, received {preprocessing_hash}"
            )
        model_path = model_path.resolve()
        if not model_path.is_file():
            raise FileNotFoundError(model_path)
        actual_hash = sha256(model_path)
        if actual_hash != EXPECTED_MODEL_SHA256:
            raise RuntimeError(
                f"Model hash mismatch: expected {EXPECTED_MODEL_SHA256}, received {actual_hash}"
            )
        try:
            from ai_edge_litert.interpreter import Interpreter
            self.runtime = "ai_edge_litert"
        except ImportError:
            try:
                from tflite_runtime.interpreter import Interpreter
                self.runtime = "tflite_runtime"
            except ImportError:
                try:
                    import tensorflow as tf
                    Interpreter = tf.lite.Interpreter
                    self.runtime = "tensorflow"
                except ImportError as exc:
                    raise RuntimeError("No TFLite/LiteRT interpreter is installed") from exc
        self.path = model_path
        self.sha256 = actual_hash
        self.preprocessing_sha256 = preprocessing_hash
        self.interpreter = Interpreter(model_path=str(model_path), num_threads=threads)
        self.interpreter.allocate_tensors()
        self.input = self.interpreter.get_input_details()[0]
        self.output = self.interpreter.get_output_details()[0]
        if tuple(self.input["shape"]) != (1, 128, 128, 1):
            raise RuntimeError(f"Unexpected model input shape: {self.input['shape']}")
        if self.input["dtype"] != np.float32 or self.output["dtype"] != np.float32:
            raise RuntimeError("Deployment requires the verified float32 TFLite model")

    def predict(self, feature: np.ndarray) -> float:
        self.interpreter.set_tensor(
            self.input["index"], feature[np.newaxis].astype(np.float32, copy=False)
        )
        self.interpreter.invoke()
        value = float(self.interpreter.get_tensor(self.output["index"]).reshape(-1)[0])
        if not np.isfinite(value) or not 0 <= value <= 1:
            raise RuntimeError(f"Invalid model output: {value}")
        return value


class BME280Reader:
    def __init__(self, address: int, disabled: bool, allow_missing: bool):
        self.sensor = None
        self.i2c = None
        self.status = "disabled" if disabled else "not_initialized"
        if disabled:
            return
        try:
            import board
            from adafruit_bme280 import basic as adafruit_bme280
            self.i2c = board.I2C()
            self.sensor = adafruit_bme280.Adafruit_BME280_I2C(self.i2c, address=address)
            _ = self.sensor.temperature
            self.status = "ok"
        except Exception as exc:
            self.status = f"initialization_error:{type(exc).__name__}"
            message = f"BME280 failed at 0x{address:02X}: {exc}"
            if not allow_missing:
                raise RuntimeError(message) from exc
            print(f"WARNING: {message}", file=sys.stderr, flush=True)

    def read(self) -> dict[str, str]:
        blank = {
            "temperature_c": "", "humidity_pct": "", "pressure_hpa": "",
            "sensor_status": self.status,
        }
        if self.sensor is None:
            return blank
        try:
            values = (
                float(self.sensor.temperature),
                float(self.sensor.relative_humidity),
                float(self.sensor.pressure),
            )
            if not all(np.isfinite(values)):
                raise ValueError("non-finite sensor value")
            return {
                "temperature_c": f"{values[0]:.3f}",
                "humidity_pct": f"{values[1]:.3f}",
                "pressure_hpa": f"{values[2]:.3f}",
                "sensor_status": "ok",
            }
        except Exception as exc:
            blank["sensor_status"] = f"read_error:{type(exc).__name__}"
            return blank

    def close(self) -> None:
        if self.i2c is not None and hasattr(self.i2c, "deinit"):
            self.i2c.deinit()


class RotatingWavRecorder:
    def __init__(self, root: Path, sample_rate: int, chunk_minutes: float,
                 minimum_disk_free_mib: float, enabled: bool) -> None:
        self.root = root
        self.sample_rate = sample_rate
        self.chunk_samples = max(1, int(round(sample_rate * chunk_minutes * 60)))
        self.minimum_disk_free_mib = minimum_disk_free_mib
        self.enabled = enabled
        self.status = "enabled" if enabled else "disabled"
        self.handle: wave.Wave_write | None = None
        self.samples_in_file = 0
        self.relative_path = ""
        self.file_index = 0
        self.next_disk_check = 0.0
        if enabled:
            root.mkdir(parents=True, exist_ok=True)

    def _open(self) -> None:
        free_mib = shutil.disk_usage(self.root).free / 2**20
        if free_mib < self.minimum_disk_free_mib:
            self.status = "disabled_low_disk"
            self.enabled = False
            return
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        name = f"audio_{stamp}_part{self.file_index:05d}.wav"
        path = self.root / name
        self.handle = wave.open(str(path), "wb")
        self.handle.setnchannels(1)
        self.handle.setsampwidth(2)
        self.handle.setframerate(self.sample_rate)
        self.samples_in_file = 0
        self.relative_path = f"audio/{name}"
        self.file_index += 1
        self.status = "recording"

    def write(self, audio: np.ndarray) -> None:
        if not self.enabled:
            return
        now = time.monotonic()
        if now >= self.next_disk_check:
            self.next_disk_check = now + 60.0
            if shutil.disk_usage(self.root).free / 2**20 < self.minimum_disk_free_mib:
                if self.handle is not None:
                    self.handle.close()
                    self.handle = None
                self.status = "disabled_low_disk"
                self.enabled = False
                return
        pcm = np.round(np.clip(np.nan_to_num(audio), -1.0, 1.0) * 32767.0).astype("<i2")
        offset = 0
        while offset < len(pcm) and self.enabled:
            if self.handle is None:
                self._open()
                if self.handle is None:
                    return
            remaining = self.chunk_samples - self.samples_in_file
            count = min(remaining, len(pcm) - offset)
            self.handle.writeframesraw(pcm[offset : offset + count].tobytes())
            self.samples_in_file += count
            offset += count
            if self.samples_in_file >= self.chunk_samples:
                self.handle.close()
                self.handle = None

    def close(self) -> None:
        if self.handle is not None:
            self.handle.close()
            self.handle = None
        if self.enabled:
            self.status = "closed"


class StorageMonitor:
    """Poll the deployment filesystem at a low rate and persist every result."""

    def __init__(
        self,
        monitored_path: Path,
        output_path: Path,
        interval_minutes: float,
        warning_usage_percent: float,
        critical_usage_percent: float,
        warning_free_gib: float,
        critical_free_gib: float,
    ) -> None:
        self.monitored_path = monitored_path.resolve()
        self.output_path = output_path
        self.interval_seconds = interval_minutes * 60.0
        self.warning_usage_percent = warning_usage_percent
        self.critical_usage_percent = critical_usage_percent
        self.warning_free_gib = warning_free_gib
        self.critical_free_gib = critical_free_gib
        self.next_check_epoch = 0.0
        self.latest: dict[str, object] | None = None
        self.check_count = 0
        self.warning_count = 0
        self.critical_count = 0
        self.minimum_free_gib: float | None = None
        self.maximum_usage_percent: float | None = None
        self.worst_status = "unknown"
        self.handle = output_path.open("w", encoding="utf-8", newline="")
        self.writer = csv.DictWriter(self.handle, fieldnames=STORAGE_FIELDS)
        self.writer.writeheader()
        self.handle.flush()

    def _mount_information(self) -> tuple[str, str]:
        target = str(self.monitored_path)
        matches = []
        for partition in psutil.disk_partitions(all=True):
            mount = str(Path(partition.mountpoint))
            try:
                if os.path.commonpath([target, mount]) == mount:
                    matches.append(partition)
            except (OSError, ValueError):
                continue
        if not matches:
            return "", ""
        winner = max(matches, key=lambda item: len(str(item.mountpoint)))
        return str(winner.mountpoint), str(winner.device)

    def maybe_check(self, timestamp_epoch: float, *, force: bool = False) -> dict[str, object]:
        if not force and self.latest is not None and timestamp_epoch < self.next_check_epoch:
            return self.latest
        usage = shutil.disk_usage(self.monitored_path)
        gib = float(2**30)
        total = usage.total / gib
        used = usage.used / gib
        free = usage.free / gib
        percent = 100.0 * usage.used / usage.total if usage.total else 0.0
        reasons = []
        if percent >= self.critical_usage_percent:
            reasons.append("usage_at_or_above_critical_threshold")
        if free <= self.critical_free_gib:
            reasons.append("free_space_at_or_below_critical_threshold")
        if reasons:
            status = "critical"
        else:
            if percent >= self.warning_usage_percent:
                reasons.append("usage_at_or_above_warning_threshold")
            if free <= self.warning_free_gib:
                reasons.append("free_space_at_or_below_warning_threshold")
            status = "warning" if reasons else "ok"
        mount_point, device = self._mount_information()
        row: dict[str, object] = {
            "timestamp_utc": epoch_iso(timestamp_epoch),
            "monitored_path": str(self.monitored_path),
            "mount_point": mount_point,
            "device": device,
            "storage_total_gib": f"{total:.6f}",
            "storage_used_gib": f"{used:.6f}",
            "storage_free_gib": f"{free:.6f}",
            "storage_usage_percent": f"{percent:.6f}",
            "warning_usage_percent": f"{self.warning_usage_percent:.3f}",
            "critical_usage_percent": f"{self.critical_usage_percent:.3f}",
            "warning_free_gib": f"{self.warning_free_gib:.3f}",
            "critical_free_gib": f"{self.critical_free_gib:.3f}",
            "storage_status": status,
            "status_reason": ";".join(reasons),
        }
        self.writer.writerow(row)
        self.handle.flush()
        self.latest = row
        self.next_check_epoch = timestamp_epoch + self.interval_seconds
        self.check_count += 1
        self.warning_count += int(status == "warning")
        self.critical_count += int(status == "critical")
        self.minimum_free_gib = free if self.minimum_free_gib is None else min(self.minimum_free_gib, free)
        self.maximum_usage_percent = (
            percent if self.maximum_usage_percent is None
            else max(self.maximum_usage_percent, percent)
        )
        rank = {"unknown": -1, "ok": 0, "warning": 1, "critical": 2}
        if rank[status] > rank[self.worst_status]:
            self.worst_status = status
        message = (
            f"STORAGE {status.upper()}: used={percent:.1f}% "
            f"free={free:.2f} GiB total={total:.2f} GiB"
        )
        print(message, file=sys.stderr if status != "ok" else sys.stdout, flush=True)
        return row

    def classification_values(self) -> dict[str, object]:
        if self.latest is None:
            return {
                "latest_storage_status": "unknown",
                "latest_storage_usage_percent": "",
                "latest_storage_free_gib": "",
                "storage_last_checked_utc": "",
            }
        return {
            "latest_storage_status": self.latest["storage_status"],
            "latest_storage_usage_percent": self.latest["storage_usage_percent"],
            "latest_storage_free_gib": self.latest["storage_free_gib"],
            "storage_last_checked_utc": self.latest["timestamp_utc"],
        }

    def summary(self) -> dict[str, object]:
        return {
            "checks": self.check_count,
            "warning_checks": self.warning_count,
            "critical_checks": self.critical_count,
            "worst_status": self.worst_status,
            "minimum_free_gib": self.minimum_free_gib,
            "maximum_usage_percent": self.maximum_usage_percent,
            "latest": self.latest,
        }

    def close(self) -> None:
        self.handle.close()


def cpu_temperature_c() -> float | None:
    try:
        return float(Path("/sys/class/thermal/thermal_zone0/temp").read_text().strip()) / 1000
    except (OSError, ValueError):
        return None


def system_health(process: psutil.Process, ram_warning: float,
                  ram_critical: float) -> dict[str, str]:
    frequency = psutil.cpu_freq()
    temperature = cpu_temperature_c()
    memory = psutil.virtual_memory()
    swap = psutil.swap_memory()
    if memory.percent >= ram_critical:
        ram_status = "critical"
        ram_reason = "usage_at_or_above_critical_threshold"
    elif memory.percent >= ram_warning:
        ram_status = "warning"
        ram_reason = "usage_at_or_above_warning_threshold"
    else:
        ram_status = "ok"
        ram_reason = ""
    return {
        "cpu_temperature_c": "" if temperature is None else f"{temperature:.3f}",
        "cpu_percent": f"{psutil.cpu_percent(interval=None):.3f}",
        "cpu_frequency_mhz": "" if frequency is None else f"{frequency.current:.3f}",
        "process_rss_mib": f"{process.memory_info().rss / 2**20:.3f}",
        "ram_total_mib": f"{memory.total / 2**20:.3f}",
        "ram_used_mib": f"{memory.used / 2**20:.3f}",
        "ram_available_mib": f"{memory.available / 2**20:.3f}",
        "ram_usage_percent": f"{memory.percent:.3f}",
        "swap_total_mib": f"{swap.total / 2**20:.3f}",
        "swap_used_mib": f"{swap.used / 2**20:.3f}",
        "swap_usage_percent": f"{swap.percent:.3f}",
        "ram_status": ram_status,
        "ram_status_reason": ram_reason,
    }


def audio_quality(audio: np.ndarray, min_rms_dbfs: float,
                  max_clipped_fraction: float) -> tuple[bool, str, float, float, float]:
    peak = float(np.max(np.abs(audio)))
    rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))
    rms_dbfs = 20 * math.log10(max(rms, 1e-12))
    clipped = float(np.mean(np.abs(audio) >= 0.999))
    messages = []
    if rms_dbfs < min_rms_dbfs:
        messages.append("too_quiet")
    if clipped > max_clipped_fraction:
        messages.append("clipping")
    if not np.isfinite(audio).all():
        messages.append("non_finite")
    return not messages, ";".join(messages), rms_dbfs, peak, clipped


def environment_metadata() -> dict:
    versions = {"numpy": np.__version__, "psutil": psutil.__version__}
    try:
        import scipy
        versions["scipy"] = scipy.__version__
    except ImportError:
        pass
    try:
        import sounddevice
        versions["sounddevice"] = sounddevice.__version__
    except ImportError:
        pass
    return {
        "platform": platform.platform(), "machine": platform.machine(),
        "python": sys.version, "logical_cpu_count": psutil.cpu_count(logical=True),
        "physical_cpu_count": psutil.cpu_count(logical=False), "versions": versions,
    }


def correlation_config(args: argparse.Namespace) -> CorrelationConfig:
    aggregation_seconds = int(round(args.correlation_bin_minutes * 60))
    maximum_bins = max(1, int(round(args.correlation_window_hours * 3600 / aggregation_seconds)))
    return CorrelationConfig(
        aggregation_seconds=aggregation_seconds,
        minimum_eligible_windows_per_bin=args.correlation_min_windows_per_bin,
        minimum_bins_for_correlation=args.correlation_min_bins,
        maximum_rolling_bins=maximum_bins,
    )


def frequency_config(args: argparse.Namespace) -> FrequencyConfig:
    return FrequencyConfig(
        estimated_fundamental_min_hz=args.f0_min_hz,
        estimated_fundamental_max_hz=args.f0_max_hz,
        dominant_min_hz=DEFAULT_FREQUENCY_CONFIG.dominant_min_hz,
        dominant_max_hz=DEFAULT_FREQUENCY_CONFIG.dominant_max_hz,
        frame_samples=DEFAULT_FREQUENCY_CONFIG.frame_samples,
        hop_samples=DEFAULT_FREQUENCY_CONFIG.hop_samples,
        minimum_periodicity=args.f0_min_periodicity,
        minimum_valid_frame_fraction=DEFAULT_FREQUENCY_CONFIG.minimum_valid_frame_fraction,
        maximum_f0_iqr_hz=DEFAULT_FREQUENCY_CONFIG.maximum_f0_iqr_hz,
    )


def visitation_config(args: argparse.Namespace) -> VisitationConfig:
    return VisitationConfig(
        timezone_name=args.visitation_timezone,
        period_minutes=args.visitation_period_minutes,
        segment_seconds=WINDOW_SECONDS,
    )


def optional_finite_float(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def write_metadata(path: Path, args: argparse.Namespace, runner: TFLiteRunner,
                   device: int | None, session_id: str, f0_config: FrequencyConfig,
                   corr_config: CorrelationConfig,
                   visit_config: VisitationConfig) -> None:
    payload = {
        "purpose": "continuous BeeHave IoT monitoring and time-aggregated Spearman correlation",
        "created_utc": utc_now(), "session_id": session_id, "hive_id": args.hive_id,
        "class_mapping": CLASS_MAPPING,
        "model": {
            "path": str(runner.path), "sha256": runner.sha256,
            "runtime": runner.runtime, "threshold": args.threshold,
            "threads": args.threads, "input_shape": [128, 128, 1],
            "selection_status": (
                "current verified deployable model; native-resolution experiment was still in progress "
                "when this package was prepared"
            ),
        },
        "capture": {
            "audio_device": device, "capture_rate_hz": args.capture_rate,
            "input_channels": args.input_channels,
            "selected_channel_zero_based": args.audio_channel,
            "window_seconds": WINDOW_SECONDS, "non_overlapping": True,
            "continuous_until_signal": args.max_duration_hours == 0,
            "optional_max_duration_hours": args.max_duration_hours,
            "record_audio": args.record_audio,
            "recording_chunk_minutes": args.recording_chunk_minutes,
            "minimum_disk_free_mib": args.minimum_disk_free_mib,
        },
        "device_monitoring": {
            "cpu_and_ram_interval_seconds": WINDOW_SECONDS,
            "storage_interval_minutes": args.storage_check_minutes,
            "storage_warning_usage_percent": args.storage_warning_usage_percent,
            "storage_critical_usage_percent": args.storage_critical_usage_percent,
            "storage_warning_free_gib": args.storage_warning_free_gib,
            "storage_critical_free_gib": args.storage_critical_free_gib,
            "storage_output": "storage_monitoring.csv",
            "ram_warning_usage_percent": args.ram_warning_usage_percent,
            "ram_critical_usage_percent": args.ram_critical_usage_percent,
        },
        "sensor": {"bme280_enabled": not args.disable_bme280,
                   "address": f"0x{args.bme280_address:02X}"},
        "preprocessing": {
            "source_sha256": runner.preprocessing_sha256,
            "sample_rate_hz": CONFIG.sample_rate,
            "window_seconds": CONFIG.duration_seconds,
            "bandpass_hz": [80, 7600], "filter_order": CONFIG.filter_order,
            "n_fft": CONFIG.n_fft, "hop_length": CONFIG.hop_length,
            "n_mels": CONFIG.n_mels, "fmin_hz": CONFIG.fmin,
            "fmax_hz": CONFIG.fmax, "top_db": CONFIG.top_db,
            "per_example_standardization": True,
            "standardization_clip": CONFIG.standardization_clip,
            "image_shape": [CONFIG.image_height, CONFIG.image_width, 1],
        },
        "frequency_analysis": {
            **f0_config.to_dict(),
            "terminology": "estimated fundamental frequency",
            "interpretation": (
                "Acoustic periodicity estimate; not a direct wing-motion measurement and not "
                "automatically attributable to Tetragonula biroi without classifier/context checks."
            ),
        },
        "spearman_correlation": {
            **corr_config.to_dict(),
            "eligible_rows": (
                "predicted bee, valid audio, valid estimated fundamental frequency, and valid BME280 reading"
            ),
            "aggregation": "median within non-overlapping time bins before correlation",
            "outputs": [
                "estimated fundamental frequency vs temperature",
                "estimated fundamental frequency vs relative humidity",
                "visitation frequency vs temperature",
                "visitation frequency vs relative humidity",
            ],
            "interpretation_limit": (
                "Spearman rho measures monotonic association, not causation. Repeated rolling "
                "p-values and serially correlated time-series observations require cautious interpretation."
            ),
        },
        "visitation_analytics": {
            **visit_config.to_dict(),
            "definition": (
                "bee-positive three-second segments divided by all recorded "
                "three-second segments in the period"
            ),
            "outputs": [
                "hourly visitation frequency", "daily visitation frequency",
                "daily peak visitation period", "valid estimated-fundamental-frequency summary",
            ],
            "persistent_data_dir": str(args.visitation_data_dir.resolve()),
            "interpretation_limit": (
                "Acoustic detection ratio; not a count of individual bees or unique visits."
            ),
        },
        "environment": environment_metadata(),
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


@dataclass
class Counters:
    completed_windows: int = 0
    predicted_bee_windows: int = 0
    predicted_non_bee_windows: int = 0
    audio_invalid_windows: int = 0
    f0_valid_windows: int = 0
    correlation_eligible_windows: int = 0
    deadline_missed_windows: int = 0
    sensor_non_ok_windows: int = 0


def self_test(args: argparse.Namespace) -> None:
    runner = TFLiteRunner(args.model, args.threads)
    f0_config = frequency_config(args)
    time_axis = np.arange(CONFIG.target_samples, dtype=np.float32) / CONFIG.sample_rate
    waveform = (
        0.04 * np.sin(2 * np.pi * 180.0 * time_axis)
        + 0.02 * np.sin(2 * np.pi * 360.0 * time_axis)
    ).astype(np.float32)
    feature = extract_feature(waveform)
    score = runner.predict(feature)
    frequency = analyze_frequencies(waveform, f0_config)
    estimate = frequency.estimated_fundamental_frequency_hz
    if estimate is None or abs(estimate - 180.0) > 5.0:
        raise RuntimeError(f"Estimated-fundamental-frequency self-test failed: {estimate}")
    print(json.dumps({
        "status": "self_test_passed", "model_sha256": runner.sha256,
        "preprocessing_sha256": runner.preprocessing_sha256,
        "runtime": runner.runtime, "feature_shape": list(feature.shape),
        "feature_dtype": str(feature.dtype), "score": score,
        "frequency_result": frequency.csv_values(),
    }, indent=2))


def correlation_eligibility(predicted_label: int, audio_valid: bool,
                            frequency_valid: bool,
                            sensor_values: dict[str, str]) -> tuple[bool, str]:
    reasons = []
    if predicted_label != 1:
        reasons.append("not_predicted_bee")
    if not audio_valid:
        reasons.append("invalid_audio")
    if not frequency_valid:
        reasons.append("invalid_estimated_fundamental_frequency")
    if sensor_values.get("sensor_status") != "ok":
        reasons.append("invalid_sensor")
    for field in ("temperature_c", "humidity_pct"):
        try:
            if not np.isfinite(float(sensor_values[field])):
                reasons.append(f"invalid_{field}")
        except (KeyError, TypeError, ValueError):
            reasons.append(f"invalid_{field}")
    return not reasons, ";".join(reasons)


def monitor(args: argparse.Namespace) -> int:
    sd = import_sounddevice()
    device = resolve_audio_device(sd, args.audio_device)
    runner = TFLiteRunner(args.model, args.threads)
    sensor = BME280Reader(args.bme280_address, args.disable_bme280, args.allow_missing_bme280)
    f0_config = frequency_config(args)
    corr_config = correlation_config(args)
    visit_config = visitation_config(args)
    session_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = args.output_dir.resolve() if args.output_dir else (APP_DIR / "runs" / session_id).resolve()
    if output.exists():
        raise RuntimeError(f"Safety refusal: output directory already exists: {output}")
    output.mkdir(parents=True)
    log_path = output / "classifications.csv"
    correlation_path = output / "spearman_correlations.csv"
    storage_path = output / "storage_monitoring.csv"
    metadata_path = output / "run_metadata.json"
    summary_path = output / "run_summary.json"
    write_metadata(
        metadata_path, args, runner, device, session_id,
        f0_config, corr_config, visit_config,
    )

    runner.predict(extract_feature(np.zeros(CONFIG.target_samples, dtype=np.float32)))
    analyze_frequencies(np.zeros(CONFIG.target_samples, dtype=np.float32), f0_config)

    window_capture_samples = int(round(args.capture_rate * WINDOW_SECONDS))
    blocksize = max(1, int(round(args.capture_rate * args.block_seconds)))
    blocks: queue.Queue[np.ndarray] = queue.Queue(maxsize=256)
    dropped_audio_blocks = 0
    audio_status_events = 0
    stop_requested = False

    def stop_handler(_signum=None, _frame=None):
        nonlocal stop_requested
        stop_requested = True

    def callback(indata, _frames, _time_info, status):
        nonlocal dropped_audio_blocks, audio_status_events
        if status:
            audio_status_events += 1
            print(f"AUDIO STATUS: {status}", file=sys.stderr, flush=True)
        try:
            blocks.put_nowait(indata[:, args.audio_channel].copy())
        except queue.Full:
            dropped_audio_blocks += 1

    signal.signal(signal.SIGINT, stop_handler)
    signal.signal(signal.SIGTERM, stop_handler)
    process = psutil.Process(os.getpid())
    psutil.cpu_percent(interval=None)
    recorder = RotatingWavRecorder(
        output / "audio", args.capture_rate, args.recording_chunk_minutes,
        args.minimum_disk_free_mib, args.record_audio,
    )
    correlations = SpearmanAggregator(correlation_path, corr_config)
    visitation = VisitationAnalytics(
        args.visitation_data_dir.resolve(), args.hive_id, visit_config
    )
    storage = StorageMonitor(
        output, storage_path, args.storage_check_minutes,
        args.storage_warning_usage_percent, args.storage_critical_usage_percent,
        args.storage_warning_free_gib, args.storage_critical_free_gib,
    )
    storage.maybe_check(time.time(), force=True)
    counters = Counters()
    reason = "signal_or_service_stop"
    started_utc = ""
    started_epoch = 0.0
    started_monotonic = 0.0
    buffer = np.empty(0, dtype=np.float32)
    last_ram_status = "unknown"
    worst_ram_status = "unknown"
    maximum_ram_usage_percent = 0.0
    minimum_ram_available_mib: float | None = None
    max_windows = None
    if args.max_duration_hours > 0:
        max_windows = max(1, int(round(args.max_duration_hours * 3600 / WINDOW_SECONDS)))

    print(f"Output: {output}", flush=True)
    print(f"Model: {runner.path} ({runner.runtime}, SHA-256 verified)", flush=True)
    print(f"Device: {device!r}; rate={args.capture_rate}; channel={args.audio_channel}", flush=True)
    print(f"BME280: 0x{args.bme280_address:02X}; status={sensor.status}", flush=True)
    print(
        f"Threshold={args.threshold}; duration="
        f"{'continuous' if max_windows is None else str(args.max_duration_hours) + ' h'}; "
        f"record_audio={args.record_audio}", flush=True,
    )
    print(
        f"Visitation analytics: {args.visitation_period_minutes}-minute periods; "
        f"timezone={args.visitation_timezone}; data={args.visitation_data_dir.resolve()}",
        flush=True,
    )
    if args.startup_delay_seconds:
        print(f"Capture begins in {args.startup_delay_seconds:.1f} seconds.", flush=True)
        time.sleep(args.startup_delay_seconds)
    started_utc = utc_now()
    started_epoch = time.time()
    started_monotonic = time.monotonic()
    print("CONTINUOUS CAPTURE STARTED", flush=True)

    try:
        with log_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=CLASSIFICATION_FIELDS)
            writer.writeheader()
            handle.flush()
            with sd.InputStream(
                device=device, samplerate=args.capture_rate,
                channels=args.input_channels, dtype="float32",
                blocksize=blocksize, callback=callback,
            ):
                while not stop_requested:
                    if max_windows is not None and counters.completed_windows >= max_windows:
                        reason = "configured_max_duration_reached"
                        break
                    try:
                        chunk = blocks.get(timeout=2.0)
                    except queue.Empty:
                        continue
                    recorder.write(chunk)
                    buffer = np.concatenate((buffer, chunk))
                    while len(buffer) >= window_capture_samples:
                        if stop_requested:
                            break
                        captured = buffer[:window_capture_samples].copy()
                        buffer = buffer[window_capture_samples:]
                        index = counters.completed_windows
                        work_started = time.perf_counter_ns()
                        model_audio = resample_and_fix_length(captured, args.capture_rate, CONFIG)
                        audio_valid, warning, rms, peak, clipped = audio_quality(
                            model_audio, args.min_rms_dbfs, args.max_clipped_fraction
                        )
                        preprocessing_started = time.perf_counter_ns()
                        feature = extract_feature(model_audio, CONFIG)
                        preprocessing_ms = (time.perf_counter_ns() - preprocessing_started) / 1e6
                        inference_started = time.perf_counter_ns()
                        score = runner.predict(feature)
                        inference_ms = (time.perf_counter_ns() - inference_started) / 1e6
                        predicted_label = int(score >= args.threshold)
                        predicted_class = "bee" if predicted_label else "non_bee"
                        frequency_started = time.perf_counter_ns()
                        frequency = analyze_frequencies(model_audio, f0_config)
                        frequency_ms = (time.perf_counter_ns() - frequency_started) / 1e6
                        sensor_values = sensor.read()
                        health = system_health(
                            process,
                            args.ram_warning_usage_percent,
                            args.ram_critical_usage_percent,
                        )
                        current_ram_status = health["ram_status"]
                        ram_rank = {"unknown": -1, "ok": 0, "warning": 1, "critical": 2}
                        if current_ram_status != last_ram_status:
                            print(
                                f"RAM {current_ram_status.upper()}: "
                                f"used={health['ram_usage_percent']}% "
                                f"available={health['ram_available_mib']} MiB",
                                file=sys.stderr if current_ram_status != "ok" else sys.stdout,
                                flush=True,
                            )
                            last_ram_status = current_ram_status
                        if ram_rank[current_ram_status] > ram_rank[worst_ram_status]:
                            worst_ram_status = current_ram_status
                        maximum_ram_usage_percent = max(
                            maximum_ram_usage_percent, float(health["ram_usage_percent"])
                        )
                        available_ram = float(health["ram_available_mib"])
                        minimum_ram_available_mib = (
                            available_ram if minimum_ram_available_mib is None
                            else min(minimum_ram_available_mib, available_ram)
                        )
                        eligible, exclusion = correlation_eligibility(
                            predicted_label, audio_valid,
                            frequency.estimated_fundamental_valid, sensor_values,
                        )

                        window_start_epoch = started_epoch + index * WINDOW_SECONDS
                        window_end_epoch = window_start_epoch + WINDOW_SECONDS
                        storage.maybe_check(window_end_epoch)
                        temperature_value = optional_finite_float(
                            sensor_values.get("temperature_c")
                        )
                        humidity_value = optional_finite_float(
                            sensor_values.get("humidity_pct")
                        )
                        valid_f0_value = (
                            float(frequency.estimated_fundamental_frequency_hz)
                            if predicted_label == 1 and audio_valid
                            and frequency.estimated_fundamental_valid else None
                        )
                        correlations.observe(
                            timestamp=window_end_epoch,
                            predicted_label=predicted_label,
                            temperature_c=temperature_value,
                            humidity_pct=humidity_value,
                            estimated_fundamental_frequency_hz=(
                                valid_f0_value if eligible else None
                            ),
                        )
                        bin_start_epoch = correlations.current_start or int(window_end_epoch)
                        visitation.record(
                            session_id=session_id,
                            window_index=index,
                            window_end_epoch=window_end_epoch,
                            predicted_label=predicted_label,
                            bee_probability=score,
                            threshold=args.threshold,
                            valid_f0_hz=valid_f0_value,
                            temperature_c=temperature_value,
                            humidity_pct=humidity_value,
                            model_sha256=runner.sha256,
                        )

                        work_ms = (time.perf_counter_ns() - work_started) / 1e6
                        deadline_missed = work_ms >= WINDOW_SECONDS * 1000
                        row: dict[str, object] = {
                            "session_id": session_id, "hive_id": args.hive_id,
                            "window_index": index,
                            "window_start_utc": epoch_iso(window_start_epoch),
                            "window_end_utc": epoch_iso(window_end_epoch),
                            "elapsed_seconds": f"{time.monotonic() - started_monotonic:.6f}",
                            "bee_probability": f"{score:.10f}",
                            "threshold": f"{args.threshold:.10f}",
                            "predicted_label": predicted_label,
                            "predicted_class": predicted_class,
                            "audio_valid": audio_valid, "audio_warning": warning,
                            "rms_dbfs": f"{rms:.6f}", "peak_amplitude": f"{peak:.8f}",
                            "clipped_fraction": f"{clipped:.10f}",
                            **frequency.csv_values(),
                            "correlation_eligible": eligible,
                            "correlation_exclusion_reason": exclusion,
                            "spearman_aggregation_bin_start_utc": epoch_iso(bin_start_epoch),
                            **sensor_values, **health, **storage.classification_values(),
                            "preprocessing_ms": f"{preprocessing_ms:.6f}",
                            "inference_ms": f"{inference_ms:.6f}",
                            "frequency_analysis_ms": f"{frequency_ms:.6f}",
                            "window_work_ms": f"{work_ms:.6f}",
                            "deadline_missed": deadline_missed,
                            "dropped_audio_blocks": dropped_audio_blocks,
                            "audio_status_events": audio_status_events,
                            "recording_status": recorder.status,
                            "recording_file_relative_path": recorder.relative_path,
                            "model_sha256": runner.sha256,
                            "preprocessing_sha256": runner.preprocessing_sha256,
                            **visitation.classification_values(),
                        }
                        writer.writerow(row)
                        handle.flush()

                        counters.completed_windows += 1
                        if predicted_label:
                            counters.predicted_bee_windows += 1
                        else:
                            counters.predicted_non_bee_windows += 1
                        counters.audio_invalid_windows += int(not audio_valid)
                        counters.f0_valid_windows += int(frequency.estimated_fundamental_valid)
                        counters.correlation_eligible_windows += int(eligible)
                        counters.deadline_missed_windows += int(deadline_missed)
                        counters.sensor_non_ok_windows += int(sensor_values["sensor_status"] != "ok")
                        f0_display = (
                            "NA" if frequency.estimated_fundamental_frequency_hz is None
                            else f"{frequency.estimated_fundamental_frequency_hz:.1f}Hz"
                        )
                        hourly_vf = visitation.latest.get("current_hour", {}).get(
                            "visitation_frequency_percent"
                        )
                        hourly_vf_display = (
                            "NA" if hourly_vf is None else f"{hourly_vf:.1f}%"
                        )
                        print(
                            f"{index + 1:08d} {predicted_class:7s} score={score:.6f} "
                            f"F0est={f0_display}({frequency.estimated_fundamental_status}) "
                            f"T={sensor_values['temperature_c'] or 'NA'}C "
                            f"RH={sensor_values['humidity_pct'] or 'NA'}% "
                            f"CPU={health['cpu_temperature_c'] or 'NA'}C "
                            f"HVF={hourly_vf_display} "
                            f"work={work_ms:.1f}ms", flush=True,
                        )
    except KeyboardInterrupt:
        reason = "keyboard_interrupt"
    except Exception:
        reason = "runtime_exception"
        raise
    finally:
        recorder.close()
        correlations.close(finalize_partial=True)
        visitation.close()
        storage.close()
        sensor.close()
        summary = {
            "status": "complete" if reason != "runtime_exception" else "failed",
            "stopped_reason": reason,
            "started_utc": started_utc,
            "finished_utc": utc_now(),
            "continuous_mode": args.max_duration_hours == 0,
            **asdict(counters),
            "dropped_audio_blocks": dropped_audio_blocks,
            "audio_status_events": audio_status_events,
            "recording_final_status": recorder.status,
            "latest_spearman_result": correlations.latest,
            "latest_visitation_metrics": visitation.latest,
            "storage_monitoring": storage.summary(),
            "ram_monitoring": {
                "worst_status": worst_ram_status,
                "maximum_usage_percent": maximum_ram_usage_percent,
                "minimum_available_mib": minimum_ram_available_mib,
                "warning_usage_percent": args.ram_warning_usage_percent,
                "critical_usage_percent": args.ram_critical_usage_percent,
            },
            "model_sha256": runner.sha256,
            "threshold": args.threshold,
            "interpretation_limit": (
                "Classifications have no field ground truth. Estimated fundamental frequency is "
                "an acoustic estimate. Spearman association does not establish causation."
            ),
        }
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2), flush=True)
        print(f"Results: {output}", flush=True)
    return 1 if reason == "runtime_exception" else 0


def main() -> int:
    args = parse_args()
    if args.self_test:
        self_test(args)
        return 0
    if args.list_audio_devices:
        print(import_sounddevice().query_devices())
        return 0
    return monitor(args)


if __name__ == "__main__":
    raise SystemExit(main())
