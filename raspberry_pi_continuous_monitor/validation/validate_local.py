#!/usr/bin/env python3
"""Non-hardware validation for the BeeHave continuous deployment package."""

from __future__ import annotations

import csv
import hashlib
import json
import py_compile
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import psutil


PACKAGE = Path(__file__).resolve().parents[1]
SCRIPTS = PACKAGE / "scripts"
VALIDATION = PACKAGE / "validation"
EXPECTED_MODEL_SHA256 = "592525669d9d876cbd9fe852da1bb5182a0f19bc0f61d01ea08cb1c30b5ebf22"
EXPECTED_PREPROCESSING_SHA256 = "cb423458320206e4360bbe5539ffbd9d4dbb5129fc43d6958b33e4ec71416c78"

sys.path.insert(0, str(SCRIPTS))

from acoustic_frequency import FrequencyConfig, analyze_frequencies  # noqa: E402
from beehave_continuous_monitor import (  # noqa: E402
    CLASSIFICATION_FIELDS,
    STORAGE_FIELDS,
    StorageMonitor,
    TFLiteRunner,
    system_health,
)
from portable_audio_features import CONFIG, extract_feature  # noqa: E402
from spearman_correlation import CorrelationConfig, SpearmanAggregator  # noqa: E402
from visitation_analytics import VisitationAnalytics, VisitationConfig  # noqa: E402


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def validate_syntax() -> dict:
    paths = sorted(SCRIPTS.glob("*.py"))
    with tempfile.TemporaryDirectory(prefix="beehave_pycache_") as temporary:
        for path in paths:
            cfile = Path(temporary) / f"{path.stem}.pyc"
            py_compile.compile(str(path), cfile=str(cfile), doraise=True)
    return {"status": "passed", "files": [path.name for path in paths]}


def validate_hashes() -> dict:
    model = PACKAGE / "models" / "beehave_tensorflow_float32.tflite"
    preprocessing = SCRIPTS / "portable_audio_features.py"
    model_hash = sha256(model)
    preprocessing_hash = sha256(preprocessing)
    require(model_hash == EXPECTED_MODEL_SHA256, "model SHA-256 mismatch")
    require(
        preprocessing_hash == EXPECTED_PREPROCESSING_SHA256,
        "preprocessing SHA-256 mismatch",
    )
    return {
        "status": "passed",
        "model_sha256": model_hash,
        "preprocessing_sha256": preprocessing_hash,
    }


def harmonic_waveform(frequency: float) -> np.ndarray:
    time_axis = np.arange(CONFIG.target_samples, dtype=np.float32) / CONFIG.sample_rate
    return (
        0.04 * np.sin(2 * np.pi * frequency * time_axis)
        + 0.02 * np.sin(2 * np.pi * 2 * frequency * time_axis)
        + 0.005 * np.sin(2 * np.pi * 3 * frequency * time_axis)
    ).astype(np.float32)


def validate_frequency_estimator() -> dict:
    config = FrequencyConfig()
    rows = []
    for expected in (150.0, 180.0, 223.0, 300.0):
        result = analyze_frequencies(harmonic_waveform(expected), config)
        observed = result.estimated_fundamental_frequency_hz
        require(result.estimated_fundamental_valid, f"{expected} Hz estimate was rejected")
        require(observed is not None, f"{expected} Hz estimate is missing")
        require(abs(observed - expected) <= 5.0, f"{expected} Hz estimated as {observed}")
        rows.append({
            "expected_hz": expected,
            "estimated_hz": observed,
            "absolute_error_hz": abs(observed - expected),
            "confidence": result.estimated_fundamental_confidence,
            "status": result.estimated_fundamental_status,
        })
    silence = analyze_frequencies(np.zeros(CONFIG.target_samples, dtype=np.float32), config)
    require(not silence.estimated_fundamental_valid, "silence incorrectly produced a valid estimate")
    return {"status": "passed", "tones": rows, "silence_status": silence.estimated_fundamental_status}


def validate_preprocessing_and_model() -> dict:
    waveform = harmonic_waveform(180.0)
    feature = extract_feature(waveform)
    require(feature.shape == (128, 128, 1), f"unexpected feature shape {feature.shape}")
    require(feature.dtype == np.float32, f"unexpected feature dtype {feature.dtype}")
    require(np.isfinite(feature).all(), "preprocessing returned non-finite values")
    runner = TFLiteRunner(
        PACKAGE / "models" / "beehave_tensorflow_float32.tflite",
        threads=1,
    )
    score = runner.predict(feature)
    require(0.0 <= score <= 1.0, f"invalid model score {score}")
    return {
        "status": "passed",
        "feature_shape": list(feature.shape),
        "feature_dtype": str(feature.dtype),
        "feature_minimum": float(feature.min()),
        "feature_maximum": float(feature.max()),
        "runtime": runner.runtime,
        "synthetic_score": score,
    }


def validate_spearman() -> dict:
    with tempfile.TemporaryDirectory(prefix="beehave_spearman_") as temporary:
        path = Path(temporary) / "spearman.csv"
        config = CorrelationConfig(
            aggregation_seconds=60,
            minimum_eligible_windows_per_bin=1,
            minimum_bins_for_correlation=3,
            maximum_rolling_bins=20,
        )
        aggregator = SpearmanAggregator(path, config)
        base = 2_000_000_000.0
        for index in range(12):
            aggregator.observe(
                timestamp=base + index * 60,
                predicted_label=int(index >= 6),
                estimated_fundamental_frequency_hz=150.0 + index * 2.0,
                temperature_c=20.0 + index,
                humidity_pct=80.0 - index,
            )
        aggregator.advance(base + 12 * 60)
        latest = dict(aggregator.latest or {})
        aggregator.close(finalize_partial=False)
        require(latest.get("correlation_status") == "ok", f"Spearman status: {latest}")
        temperature_rho = float(latest["temperature_spearman_rho"])
        humidity_rho = float(latest["humidity_spearman_rho"])
        require(abs(temperature_rho - 1.0) < 1e-12, f"temperature rho={temperature_rho}")
        require(abs(humidity_rho + 1.0) < 1e-12, f"humidity rho={humidity_rho}")
        require(int(latest["rolling_valid_bins"]) == 12, "unexpected rolling-bin count")
        require(
            latest.get("visitation_correlation_status") == "ok",
            f"visitation Spearman status: {latest}",
        )
        require(
            float(latest["visitation_temperature_spearman_rho"]) > 0,
            "visitation-temperature rho should be positive",
        )
        require(
            float(latest["visitation_humidity_spearman_rho"]) < 0,
            "visitation-humidity rho should be negative",
        )
        return {"status": "passed", "latest": latest}


def validate_visitation_analytics() -> dict:
    with tempfile.TemporaryDirectory(prefix="beehave_visitation_") as temporary:
        root = Path(temporary)
        config = VisitationConfig(
            timezone_name="Asia/Manila", period_minutes=1, segment_seconds=3.0
        )
        base = (
            datetime.now(timezone.utc).replace(second=0, microsecond=0).timestamp() - 120
        )
        tracker = VisitationAnalytics(root, "validation_hive", config)
        window_index = 0

        def add_period(start: float, bee_count: int, total: int, f0_base: float) -> None:
            nonlocal window_index
            for offset in range(total):
                predicted = int(offset < bee_count)
                tracker.record(
                    session_id="validation_session",
                    window_index=window_index,
                    window_end_epoch=start + (offset + 1) * 3,
                    predicted_label=predicted,
                    bee_probability=0.9 if predicted else 0.1,
                    threshold=0.5,
                    valid_f0_hz=(f0_base + offset if predicted else None),
                    temperature_c=30.0 + offset / 100,
                    humidity_pct=70.0 - offset / 100,
                    model_sha256="validation_model",
                )
                window_index += 1

        add_period(base, bee_count=16, total=20, f0_base=170.0)
        add_period(base + 60, bee_count=4, total=20, f0_base=190.0)
        tracker.record(
            session_id="validation_session", window_index=window_index,
            window_end_epoch=base + 123, predicted_label=1,
            bee_probability=0.9, threshold=0.5, valid_f0_hz=180.0,
            temperature_c=30.0, humidity_pct=70.0,
            model_sha256="validation_model",
        )
        window_index += 1
        latest_before_restart = dict(tracker.latest)
        tracker.close()

        with (root / "hourly_visitation_frequency.csv").open(
            "r", encoding="utf-8", newline=""
        ) as handle:
            hourly = list(csv.DictReader(handle))
        require(len(hourly) == 2, f"expected 2 completed periods, got {len(hourly)}")
        require(abs(float(hourly[0]["visitation_frequency"]) - 0.8) < 1e-12,
                "first-period VF is incorrect")
        require(abs(float(hourly[1]["visitation_frequency"]) - 0.2) < 1e-12,
                "second-period VF is incorrect")
        peak = latest_before_restart["peak_visitation_period"]
        require(abs(float(peak["peak_visitation_frequency"]) - 0.8) < 1e-12,
                "provisional PVP is incorrect")
        require(peak["peak_period_start_local"] == hourly[0]["period_start_local"],
                "PVP period is incorrect")
        require(int(hourly[0]["valid_estimated_fundamental_count"]) == 16,
                "valid-F0 count is incorrect")

        restored = VisitationAnalytics(root, "validation_hive", config)
        current_total = restored.latest["current_hour"]["total_segments"]
        require(current_total == 1, f"restart recovery failed: {current_total}")
        restored.close()

        required_fields = {
            "current_hour_visitation_frequency", "current_day_visitation_frequency",
            "provisional_peak_visitation_frequency",
        }
        require(required_fields <= set(CLASSIFICATION_FIELDS),
                "visitation fields missing from classification schema")
        return {
            "status": "passed",
            "completed_periods": len(hourly),
            "first_period_visitation_frequency": float(hourly[0]["visitation_frequency"]),
            "second_period_visitation_frequency": float(hourly[1]["visitation_frequency"]),
            "provisional_peak": peak,
            "restart_recovered_current_period_segments": current_total,
        }


def storage_case(root: Path, name: str, warning: float, critical: float) -> dict:
    output = root / f"{name}.csv"
    monitor = StorageMonitor(
        monitored_path=root,
        output_path=output,
        interval_minutes=60.0,
        warning_usage_percent=warning,
        critical_usage_percent=critical,
        warning_free_gib=0.0,
        critical_free_gib=0.0,
    )
    start = 2_000_000_000.0
    row = dict(monitor.maybe_check(start, force=True))
    monitor.maybe_check(start + 3_599.0)
    monitor.maybe_check(start + 3_600.0)
    monitor.close()
    with output.open("r", encoding="utf-8", newline="") as handle:
        persisted = list(csv.DictReader(handle))
    require(
        len(persisted) == 2,
        f"{name} storage interval failed: expected startup and one-hour rows, got {len(persisted)}",
    )
    require(
        persisted[0]["timestamp_utc"] != persisted[1]["timestamp_utc"],
        f"{name} hourly storage timestamps did not advance",
    )
    return row


def validate_storage_and_ram() -> dict:
    required_ram_fields = {
        "process_rss_mib", "ram_total_mib", "ram_used_mib", "ram_available_mib",
        "ram_usage_percent", "swap_total_mib", "swap_used_mib",
        "swap_usage_percent", "ram_status", "ram_status_reason",
    }
    health = system_health(psutil.Process(), ram_warning=85.0, ram_critical=95.0)
    require(required_ram_fields <= health.keys(), "RAM monitoring fields are incomplete")
    require(health["ram_status"] in {"ok", "warning", "critical"}, "invalid RAM status")
    require(float(health["ram_total_mib"]) > 0, "invalid total RAM")
    require(float(health["ram_available_mib"]) >= 0, "invalid available RAM")
    with tempfile.TemporaryDirectory(prefix="beehave_storage_") as temporary:
        root = Path(temporary)
        ok = storage_case(root, "ok", warning=100.0, critical=101.0)
        warning = storage_case(root, "warning", warning=0.0, critical=101.0)
        critical = storage_case(root, "critical", warning=0.0, critical=0.0)
        require(ok["storage_status"] == "ok", f"simulated OK state failed: {ok}")
        require(warning["storage_status"] == "warning", f"warning state failed: {warning}")
        require(critical["storage_status"] == "critical", f"critical state failed: {critical}")
    require(set(STORAGE_FIELDS) >= set(ok), "storage schema and output do not match")
    require("ram_usage_percent" in CLASSIFICATION_FIELDS, "RAM fields missing from classification schema")
    require("latest_storage_status" in CLASSIFICATION_FIELDS, "cached storage state missing")
    return {
        "status": "passed",
        "ram_snapshot": health,
        "storage_states": {
            "ok": ok,
            "warning": warning,
            "critical": critical,
        },
    }


def main() -> int:
    VALIDATION.mkdir(parents=True, exist_ok=True)
    checks = {
        "syntax": validate_syntax(),
        "artifact_hashes": validate_hashes(),
        "frequency_estimator": validate_frequency_estimator(),
        "preprocessing_and_model": validate_preprocessing_and_model(),
        "spearman": validate_spearman(),
        "visitation_analytics": validate_visitation_analytics(),
        "storage_and_ram": validate_storage_and_ram(),
    }
    report = {
        "status": "passed",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "desktop non-hardware validation",
        "raspberry_pi_accessed": False,
        "microphone_accessed": False,
        "bme280_accessed": False,
        "locked_test_dataset_accessed": False,
        "checks": checks,
        "remaining_required_validation": [
            "Raspberry Pi dependency and self-test",
            "ICS43434 live capture and channel verification",
            "BME280 live readings",
            "short continuous run with accelerated storage interval",
            "one-hour WAV rotation and disk-threshold behavior on the deployment filesystem",
            "systemd stop/restart and graceful file finalization",
            "field calibration of estimated fundamental-frequency quality thresholds",
        ],
    }
    report_path = VALIDATION / "local_validation_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
