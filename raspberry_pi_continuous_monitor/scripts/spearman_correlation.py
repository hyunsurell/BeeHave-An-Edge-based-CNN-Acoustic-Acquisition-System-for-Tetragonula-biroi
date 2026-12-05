"""Time-aggregated Spearman correlation for BeeHave deployment logs."""

from __future__ import annotations

import csv
import math
import warnings
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import ConstantInputWarning, spearmanr


CORRELATION_FIELDS = [
    "completed_bin_start_utc",
    "completed_bin_end_utc",
    "total_three_second_windows",
    "bee_positive_three_second_windows",
    "visitation_frequency",
    "environment_valid_windows",
    "eligible_three_second_windows",
    "bin_valid",
    "bin_status",
    "median_estimated_fundamental_frequency_hz",
    "median_temperature_c",
    "median_humidity_pct",
    "rolling_valid_bins",
    "rolling_window_hours",
    "temperature_spearman_rho",
    "temperature_p_value",
    "humidity_spearman_rho",
    "humidity_p_value",
    "correlation_status",
    "rolling_valid_visitation_bins",
    "visitation_temperature_spearman_rho",
    "visitation_temperature_p_value",
    "visitation_humidity_spearman_rho",
    "visitation_humidity_p_value",
    "visitation_correlation_status",
]


@dataclass(frozen=True)
class CorrelationConfig:
    aggregation_seconds: int = 300
    minimum_eligible_windows_per_bin: int = 5
    minimum_bins_for_correlation: int = 10
    maximum_rolling_bins: int = 288

    def to_dict(self) -> dict:
        return asdict(self)


DEFAULT_CORRELATION_CONFIG = CorrelationConfig()


def _iso(epoch_seconds: float) -> str:
    return datetime.fromtimestamp(epoch_seconds, timezone.utc).isoformat()


def _formatted(value: float | None) -> str:
    return "" if value is None or not math.isfinite(value) else f"{value:.10g}"


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> tuple[float | None, float | None, str]:
    if x.size < 2 or y.size != x.size:
        return None, None, "insufficient_pairs"
    if np.unique(x).size < 2:
        return None, None, "constant_environmental_variable"
    if np.unique(y).size < 2:
        return None, None, "constant_response_variable"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConstantInputWarning)
        result = spearmanr(x, y, nan_policy="omit")
    rho = float(result.statistic)
    p_value = float(result.pvalue)
    if not np.isfinite(rho) or not np.isfinite(p_value):
        return None, None, "non_finite_result"
    return rho, p_value, "ok"


class SpearmanAggregator:
    """Aggregate eligible detections, then calculate rolling Spearman results."""

    def __init__(
        self,
        output_path: Path,
        config: CorrelationConfig = DEFAULT_CORRELATION_CONFIG,
    ) -> None:
        self.output_path = output_path
        self.config = config
        self.valid_bins: deque[dict[str, float]] = deque(
            maxlen=config.maximum_rolling_bins
        )
        self.valid_visitation_bins: deque[dict[str, float]] = deque(
            maxlen=config.maximum_rolling_bins
        )
        self.current_start: int | None = None
        self.frequencies: list[float] = []
        self.temperatures: list[float] = []
        self.humidities: list[float] = []
        self.total_windows = 0
        self.bee_positive_windows = 0
        self.environment_temperatures: list[float] = []
        self.environment_humidities: list[float] = []
        self.latest: dict[str, str | int | bool] | None = None
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = self.output_path.open("w", encoding="utf-8", newline="")
        self.writer = csv.DictWriter(self.handle, fieldnames=CORRELATION_FIELDS)
        self.writer.writeheader()
        self.handle.flush()

    def add(
        self,
        timestamp: float,
        estimated_fundamental_frequency_hz: float,
        temperature_c: float,
        humidity_pct: float,
    ) -> list[dict]:
        return self.observe(
            timestamp=timestamp,
            predicted_label=1,
            temperature_c=temperature_c,
            humidity_pct=humidity_pct,
            estimated_fundamental_frequency_hz=estimated_fundamental_frequency_hz,
        )

    def observe(
        self,
        timestamp: float,
        predicted_label: int,
        temperature_c: float | None,
        humidity_pct: float | None,
        estimated_fundamental_frequency_hz: float | None = None,
    ) -> list[dict]:
        """Add one classified segment to both correlation streams.

        Visitation-frequency correlation uses every classification. Frequency
        correlation uses only rows for which the caller supplies a valid F0.
        """
        emitted = self._roll_to(timestamp)
        self.total_windows += 1
        self.bee_positive_windows += int(predicted_label == 1)
        environmental_values_valid = (
            temperature_c is not None and humidity_pct is not None
            and math.isfinite(float(temperature_c))
            and math.isfinite(float(humidity_pct))
        )
        if environmental_values_valid:
            temperature = float(temperature_c)
            humidity = float(humidity_pct)
            self.environment_temperatures.append(temperature)
            self.environment_humidities.append(humidity)
            if (
                estimated_fundamental_frequency_hz is not None
                and math.isfinite(float(estimated_fundamental_frequency_hz))
            ):
                self.frequencies.append(float(estimated_fundamental_frequency_hz))
                self.temperatures.append(temperature)
                self.humidities.append(humidity)
        return emitted

    def _initialize_bin(self, timestamp: float) -> None:
        if self.current_start is None:
            interval = self.config.aggregation_seconds
            self.current_start = int(timestamp // interval) * interval

    def _clear_current(self) -> None:
        self.frequencies.clear()
        self.temperatures.clear()
        self.humidities.clear()
        self.total_windows = 0
        self.bee_positive_windows = 0
        self.environment_temperatures.clear()
        self.environment_humidities.clear()

    def _roll_to(self, timestamp: float) -> list[dict]:
        self._initialize_bin(timestamp)
        assert self.current_start is not None
        emitted: list[dict] = []
        while timestamp >= self.current_start + self.config.aggregation_seconds:
            emitted.append(self._finalize_current(complete=True))
            self.current_start += self.config.aggregation_seconds
            self._clear_current()
        return emitted

    def advance(self, timestamp: float) -> list[dict]:
        """Close elapsed empty/invalid bins even when no eligible row arrives."""
        return self._roll_to(timestamp)

    def _finalize_current(self, *, complete: bool) -> dict:
        assert self.current_start is not None
        count = len(self.frequencies)
        valid = complete and count >= self.config.minimum_eligible_windows_per_bin
        med_f0 = float(np.median(self.frequencies)) if valid else None
        med_temp = float(np.median(self.temperatures)) if valid else None
        med_humidity = float(np.median(self.humidities)) if valid else None
        if valid:
            self.valid_bins.append(
                {"f0": med_f0, "temperature": med_temp, "humidity": med_humidity}
            )
        environment_count = len(self.environment_temperatures)
        visitation_valid = (
            complete and self.total_windows > 0
            and environment_count >= self.config.minimum_eligible_windows_per_bin
        )
        visitation_frequency = (
            self.bee_positive_windows / self.total_windows
            if self.total_windows else None
        )
        visitation_temperature = (
            float(np.median(self.environment_temperatures))
            if visitation_valid else None
        )
        visitation_humidity = (
            float(np.median(self.environment_humidities))
            if visitation_valid else None
        )
        if visitation_valid:
            self.valid_visitation_bins.append({
                "visitation": float(visitation_frequency),
                "temperature": float(visitation_temperature),
                "humidity": float(visitation_humidity),
            })
        arrays = {
            key: np.asarray([item[key] for item in self.valid_bins], dtype=np.float64)
            for key in ("f0", "temperature", "humidity")
        }
        if len(self.valid_bins) >= self.config.minimum_bins_for_correlation:
            temp_rho, temp_p, temp_status = _safe_spearman(
                arrays["temperature"], arrays["f0"]
            )
            humidity_rho, humidity_p, humidity_status = _safe_spearman(
                arrays["humidity"], arrays["f0"]
            )
            statuses = {temp_status, humidity_status}
            correlation_status = "ok" if statuses == {"ok"} else ";".join(sorted(statuses))
        else:
            temp_rho = temp_p = humidity_rho = humidity_p = None
            correlation_status = "insufficient_valid_bins"
        visitation_arrays = {
            key: np.asarray(
                [item[key] for item in self.valid_visitation_bins], dtype=np.float64
            )
            for key in ("visitation", "temperature", "humidity")
        }
        if len(self.valid_visitation_bins) >= self.config.minimum_bins_for_correlation:
            vf_temp_rho, vf_temp_p, vf_temp_status = _safe_spearman(
                visitation_arrays["temperature"], visitation_arrays["visitation"]
            )
            vf_humidity_rho, vf_humidity_p, vf_humidity_status = _safe_spearman(
                visitation_arrays["humidity"], visitation_arrays["visitation"]
            )
            vf_statuses = {vf_temp_status, vf_humidity_status}
            visitation_correlation_status = (
                "ok" if vf_statuses == {"ok"} else ";".join(sorted(vf_statuses))
            )
        else:
            vf_temp_rho = vf_temp_p = vf_humidity_rho = vf_humidity_p = None
            visitation_correlation_status = "insufficient_valid_bins"
        row = {
            "completed_bin_start_utc": _iso(self.current_start),
            "completed_bin_end_utc": _iso(
                self.current_start + self.config.aggregation_seconds
            ),
            "total_three_second_windows": self.total_windows,
            "bee_positive_three_second_windows": self.bee_positive_windows,
            "visitation_frequency": _formatted(visitation_frequency),
            "environment_valid_windows": environment_count,
            "eligible_three_second_windows": count,
            "bin_valid": valid,
            "bin_status": (
                "valid" if valid else
                ("partial" if not complete else "insufficient_eligible_windows")
            ),
            "median_estimated_fundamental_frequency_hz": _formatted(med_f0),
            "median_temperature_c": _formatted(med_temp),
            "median_humidity_pct": _formatted(med_humidity),
            "rolling_valid_bins": len(self.valid_bins),
            "rolling_window_hours": _formatted(
                len(self.valid_bins) * self.config.aggregation_seconds / 3600.0
            ),
            "temperature_spearman_rho": _formatted(temp_rho),
            "temperature_p_value": _formatted(temp_p),
            "humidity_spearman_rho": _formatted(humidity_rho),
            "humidity_p_value": _formatted(humidity_p),
            "correlation_status": correlation_status,
            "rolling_valid_visitation_bins": len(self.valid_visitation_bins),
            "visitation_temperature_spearman_rho": _formatted(vf_temp_rho),
            "visitation_temperature_p_value": _formatted(vf_temp_p),
            "visitation_humidity_spearman_rho": _formatted(vf_humidity_rho),
            "visitation_humidity_p_value": _formatted(vf_humidity_p),
            "visitation_correlation_status": visitation_correlation_status,
        }
        self.writer.writerow(row)
        self.handle.flush()
        self.latest = row
        return row

    def close(self, *, finalize_partial: bool = True) -> None:
        if finalize_partial and self.current_start is not None:
            self._finalize_current(complete=False)
        self.handle.close()
