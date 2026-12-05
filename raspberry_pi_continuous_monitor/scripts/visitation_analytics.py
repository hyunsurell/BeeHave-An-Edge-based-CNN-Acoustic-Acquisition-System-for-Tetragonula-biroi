"""Persistent visitation-frequency analytics for BeeHave deployment.

The quantities in this module are operational acoustic-detection metrics.  They
must not be interpreted as counts of individual bees or unique visits.
"""

from __future__ import annotations

import csv
import json
import math
import sqlite3
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import numpy as np


HOURLY_FIELDS = [
    "hive_id", "local_date", "period_start_local", "period_end_local",
    "period_start_utc", "period_end_utc", "total_segments",
    "bee_positive_segments", "non_bee_segments", "visitation_frequency",
    "visitation_frequency_percent", "valid_estimated_fundamental_count",
    "median_estimated_fundamental_frequency_hz",
    "q1_estimated_fundamental_frequency_hz",
    "q3_estimated_fundamental_frequency_hz",
    "iqr_estimated_fundamental_frequency_hz",
    "minimum_estimated_fundamental_frequency_hz",
    "maximum_estimated_fundamental_frequency_hz",
    "median_temperature_c", "median_humidity_pct", "status", "updated_utc",
]

DAILY_FIELDS = [
    "hive_id", "local_date", "day_start_local", "day_end_local",
    "total_segments", "bee_positive_segments", "non_bee_segments",
    "daily_visitation_frequency", "daily_visitation_frequency_percent",
    "valid_estimated_fundamental_count",
    "median_estimated_fundamental_frequency_hz",
    "q1_estimated_fundamental_frequency_hz",
    "q3_estimated_fundamental_frequency_hz",
    "iqr_estimated_fundamental_frequency_hz",
    "minimum_estimated_fundamental_frequency_hz",
    "maximum_estimated_fundamental_frequency_hz",
    "median_temperature_c", "median_humidity_pct", "status", "updated_utc",
]

PEAK_FIELDS = [
    "hive_id", "local_date", "peak_period_start_local", "peak_period_end_local",
    "peak_visitation_frequency", "peak_visitation_frequency_percent",
    "peak_bee_positive_segments", "peak_total_segments",
    "completed_hourly_periods", "tied_peak_period_count",
    "tied_peak_periods_local", "status", "updated_utc",
]


def _utc_iso(epoch_seconds: float) -> str:
    return datetime.fromtimestamp(epoch_seconds, timezone.utc).isoformat()


def _number(value: float | None, digits: int = 10) -> str:
    if value is None or not math.isfinite(value):
        return ""
    return f"{value:.{digits}g}"


def _atomic_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def _timezone(name: str):
    try:
        return ZoneInfo(name)
    except ZoneInfoNotFoundError:
        if name == "Asia/Manila":
            return timezone(timedelta(hours=8), name="Asia/Manila")
        raise


@dataclass(frozen=True)
class VisitationConfig:
    timezone_name: str = "Asia/Manila"
    period_minutes: int = 60
    segment_seconds: float = 3.0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class _Accumulator:
    total_segments: int = 0
    bee_positive_segments: int = 0
    frequencies: list[float] = field(default_factory=list)
    temperatures: list[float] = field(default_factory=list)
    humidities: list[float] = field(default_factory=list)

    def add(
        self,
        predicted_label: int,
        valid_f0_hz: float | None,
        temperature_c: float | None,
        humidity_pct: float | None,
    ) -> None:
        self.total_segments += 1
        self.bee_positive_segments += int(predicted_label == 1)
        if valid_f0_hz is not None and math.isfinite(valid_f0_hz):
            self.frequencies.append(float(valid_f0_hz))
        if temperature_c is not None and math.isfinite(temperature_c):
            self.temperatures.append(float(temperature_c))
        if humidity_pct is not None and math.isfinite(humidity_pct):
            self.humidities.append(float(humidity_pct))


def _summary(accumulator: _Accumulator) -> dict[str, float | int | None]:
    total = accumulator.total_segments
    bee = accumulator.bee_positive_segments
    frequency = bee / total if total else None
    f0 = np.asarray(accumulator.frequencies, dtype=np.float64)
    temperatures = np.asarray(accumulator.temperatures, dtype=np.float64)
    humidities = np.asarray(accumulator.humidities, dtype=np.float64)
    if f0.size:
        q1, median, q3 = np.percentile(f0, [25, 50, 75])
        minimum, maximum = float(np.min(f0)), float(np.max(f0))
    else:
        q1 = median = q3 = minimum = maximum = None
    return {
        "total_segments": total,
        "bee_positive_segments": bee,
        "non_bee_segments": total - bee,
        "visitation_frequency": frequency,
        "visitation_frequency_percent": None if frequency is None else frequency * 100.0,
        "valid_estimated_fundamental_count": int(f0.size),
        "median_estimated_fundamental_frequency_hz": None if median is None else float(median),
        "q1_estimated_fundamental_frequency_hz": None if q1 is None else float(q1),
        "q3_estimated_fundamental_frequency_hz": None if q3 is None else float(q3),
        "iqr_estimated_fundamental_frequency_hz": (
            None if q1 is None or q3 is None else float(q3 - q1)
        ),
        "minimum_estimated_fundamental_frequency_hz": minimum,
        "maximum_estimated_fundamental_frequency_hz": maximum,
        "median_temperature_c": (
            None if not temperatures.size else float(np.median(temperatures))
        ),
        "median_humidity_pct": (
            None if not humidities.size else float(np.median(humidities))
        ),
    }


class VisitationAnalytics:
    """Persist segments and derive hourly, daily, and peak visitation metrics."""

    def __init__(
        self,
        data_dir: Path,
        hive_id: str,
        config: VisitationConfig = VisitationConfig(),
    ) -> None:
        if config.period_minutes <= 0 or 1440 % config.period_minutes != 0:
            raise ValueError("period_minutes must be a positive divisor of 1440")
        self.data_dir = data_dir
        self.hive_id = hive_id
        self.config = config
        self.tz = _timezone(config.timezone_name)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.database_path = self.data_dir / "visitation_metrics.sqlite3"
        self.hourly_path = self.data_dir / "hourly_visitation_frequency.csv"
        self.daily_path = self.data_dir / "daily_visitation_frequency.csv"
        self.peak_path = self.data_dir / "daily_peak_visitation_period.csv"
        self.latest_path = self.data_dir / "latest_visitation_status.json"
        self.database = sqlite3.connect(self.database_path)
        self.database.execute("PRAGMA journal_mode=WAL")
        self.database.execute("PRAGMA synchronous=NORMAL")
        self._create_schema()
        self.current_period_start: datetime | None = None
        self.current_date: str | None = None
        self.period_accumulator = _Accumulator()
        self.day_accumulator = _Accumulator()
        self.latest: dict = {}
        self._recover(datetime.now(timezone.utc).timestamp())

    def _create_schema(self) -> None:
        self.database.executescript(
            """
            CREATE TABLE IF NOT EXISTS segments (
                session_id TEXT NOT NULL,
                window_index INTEGER NOT NULL,
                hive_id TEXT NOT NULL,
                window_end_epoch REAL NOT NULL,
                window_end_utc TEXT NOT NULL,
                window_end_local TEXT NOT NULL,
                local_date TEXT NOT NULL,
                period_start_local TEXT NOT NULL,
                predicted_label INTEGER NOT NULL,
                bee_probability REAL NOT NULL,
                threshold REAL NOT NULL,
                valid_f0_hz REAL,
                temperature_c REAL,
                humidity_pct REAL,
                model_sha256 TEXT NOT NULL,
                PRIMARY KEY (session_id, window_index)
            );
            CREATE INDEX IF NOT EXISTS idx_segments_hive_date
                ON segments(hive_id, local_date);
            CREATE INDEX IF NOT EXISTS idx_segments_hive_period
                ON segments(hive_id, period_start_local);
            CREATE TABLE IF NOT EXISTS hourly_metrics (
                hive_id TEXT NOT NULL,
                period_start_local TEXT NOT NULL,
                row_json TEXT NOT NULL,
                PRIMARY KEY (hive_id, period_start_local)
            );
            CREATE TABLE IF NOT EXISTS daily_metrics (
                hive_id TEXT NOT NULL,
                local_date TEXT NOT NULL,
                daily_row_json TEXT NOT NULL,
                peak_row_json TEXT NOT NULL,
                PRIMARY KEY (hive_id, local_date)
            );
            """
        )
        self.database.commit()

    def _period_start(self, timestamp: float) -> datetime:
        local = datetime.fromtimestamp(timestamp, self.tz)
        minute = (local.minute // self.config.period_minutes) * self.config.period_minutes
        return local.replace(minute=minute, second=0, microsecond=0)

    def _accumulator_from_rows(self, rows) -> _Accumulator:
        accumulator = _Accumulator()
        for predicted_label, valid_f0, temperature_c, humidity_pct in rows:
            accumulator.add(predicted_label, valid_f0, temperature_c, humidity_pct)
        return accumulator

    def _load_period(self, start_local: datetime) -> _Accumulator:
        rows = self.database.execute(
            """SELECT predicted_label, valid_f0_hz, temperature_c, humidity_pct
               FROM segments WHERE hive_id=? AND period_start_local=?
               ORDER BY window_end_epoch""",
            (self.hive_id, start_local.isoformat()),
        )
        return self._accumulator_from_rows(rows)

    def _load_day(self, local_date: str) -> _Accumulator:
        rows = self.database.execute(
            """SELECT predicted_label, valid_f0_hz, temperature_c, humidity_pct
               FROM segments WHERE hive_id=? AND local_date=?
               ORDER BY window_end_epoch""",
            (self.hive_id, local_date),
        )
        return self._accumulator_from_rows(rows)

    def _recover(self, now_timestamp: float) -> None:
        now_period = self._period_start(now_timestamp)
        today = datetime.fromtimestamp(now_timestamp, self.tz).date().isoformat()
        distinct_periods = self.database.execute(
            """SELECT DISTINCT period_start_local FROM segments
               WHERE hive_id=? ORDER BY period_start_local""",
            (self.hive_id,),
        ).fetchall()
        for (period_text,) in distinct_periods:
            period = datetime.fromisoformat(period_text)
            if period + timedelta(minutes=self.config.period_minutes) <= now_period:
                self._finalize_period(period, self._load_period(period))
        distinct_dates = self.database.execute(
            """SELECT DISTINCT local_date FROM segments
               WHERE hive_id=? AND local_date<? ORDER BY local_date""",
            (self.hive_id, today),
        ).fetchall()
        for (local_date,) in distinct_dates:
            self._finalize_day(local_date, self._load_day(local_date))
        self.current_period_start = now_period
        self.current_date = today
        self.period_accumulator = self._load_period(now_period)
        self.day_accumulator = self._load_day(today)
        self._rewrite_outputs()
        self._publish_latest()

    def _hourly_row(self, start: datetime, accumulator: _Accumulator) -> dict[str, str]:
        end = start + timedelta(minutes=self.config.period_minutes)
        values = _summary(accumulator)
        row = {
            "hive_id": self.hive_id,
            "local_date": start.date().isoformat(),
            "period_start_local": start.isoformat(),
            "period_end_local": end.isoformat(),
            "period_start_utc": start.astimezone(timezone.utc).isoformat(),
            "period_end_utc": end.astimezone(timezone.utc).isoformat(),
            "status": "complete",
            "updated_utc": datetime.now(timezone.utc).isoformat(),
        }
        for key, value in values.items():
            row[key] = str(value) if isinstance(value, int) else _number(value)
        return row

    def _finalize_period(self, start: datetime, accumulator: _Accumulator) -> None:
        if accumulator.total_segments == 0:
            return
        row = self._hourly_row(start, accumulator)
        self.database.execute(
            """INSERT OR REPLACE INTO hourly_metrics
               (hive_id, period_start_local, row_json) VALUES (?, ?, ?)""",
            (self.hive_id, start.isoformat(), json.dumps(row)),
        )
        self.database.commit()

    def _completed_hourly_rows(self, local_date: str) -> list[dict]:
        rows = self.database.execute(
            """SELECT row_json FROM hourly_metrics
               WHERE hive_id=? ORDER BY period_start_local""",
            (self.hive_id,),
        )
        return [
            json.loads(row_json) for (row_json,) in rows
            if json.loads(row_json)["local_date"] == local_date
        ]

    def _peak_row(self, local_date: str, *, status: str) -> dict[str, str]:
        rows = self._completed_hourly_rows(local_date)
        updated = datetime.now(timezone.utc).isoformat()
        if not rows:
            return {
                "hive_id": self.hive_id, "local_date": local_date,
                "peak_period_start_local": "", "peak_period_end_local": "",
                "peak_visitation_frequency": "",
                "peak_visitation_frequency_percent": "",
                "peak_bee_positive_segments": "", "peak_total_segments": "",
                "completed_hourly_periods": "0", "tied_peak_period_count": "0",
                "tied_peak_periods_local": "", "status": "pending",
                "updated_utc": updated,
            }
        maximum = max(float(row["visitation_frequency"]) for row in rows)
        tied = [
            row for row in rows
            if math.isclose(float(row["visitation_frequency"]), maximum, abs_tol=1e-12)
        ]
        primary = tied[0]
        periods = "|".join(
            f"{row['period_start_local']}/{row['period_end_local']}" for row in tied
        )
        return {
            "hive_id": self.hive_id, "local_date": local_date,
            "peak_period_start_local": primary["period_start_local"],
            "peak_period_end_local": primary["period_end_local"],
            "peak_visitation_frequency": _number(maximum),
            "peak_visitation_frequency_percent": _number(maximum * 100.0),
            "peak_bee_positive_segments": primary["bee_positive_segments"],
            "peak_total_segments": primary["total_segments"],
            "completed_hourly_periods": str(len(rows)),
            "tied_peak_period_count": str(len(tied)),
            "tied_peak_periods_local": periods,
            "status": status, "updated_utc": updated,
        }

    def _daily_row(self, local_date: str, accumulator: _Accumulator, *, status: str) -> dict[str, str]:
        start = datetime.fromisoformat(local_date).replace(tzinfo=self.tz)
        values = _summary(accumulator)
        row = {
            "hive_id": self.hive_id, "local_date": local_date,
            "day_start_local": start.isoformat(),
            "day_end_local": (start + timedelta(days=1)).isoformat(),
            "status": status, "updated_utc": datetime.now(timezone.utc).isoformat(),
        }
        for key, value in values.items():
            output_key = (
                "daily_visitation_frequency" if key == "visitation_frequency" else
                "daily_visitation_frequency_percent" if key == "visitation_frequency_percent" else key
            )
            row[output_key] = str(value) if isinstance(value, int) else _number(value)
        return row

    def _finalize_day(self, local_date: str, accumulator: _Accumulator) -> None:
        if accumulator.total_segments == 0:
            return
        daily = self._daily_row(local_date, accumulator, status="final")
        peak = self._peak_row(local_date, status="final")
        self.database.execute(
            """INSERT OR REPLACE INTO daily_metrics
               (hive_id, local_date, daily_row_json, peak_row_json)
               VALUES (?, ?, ?, ?)""",
            (self.hive_id, local_date, json.dumps(daily), json.dumps(peak)),
        )
        self.database.commit()

    def _rewrite_csv(self, path: Path, fields: list[str], rows: list[dict]) -> None:
        temporary = path.with_suffix(path.suffix + ".tmp")
        with temporary.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path)

    def _rewrite_outputs(self) -> None:
        hourly = [
            json.loads(value) for (value,) in self.database.execute(
                """SELECT row_json FROM hourly_metrics WHERE hive_id=?
                   ORDER BY period_start_local""", (self.hive_id,)
            )
        ]
        daily_rows = self.database.execute(
            """SELECT daily_row_json, peak_row_json FROM daily_metrics
               WHERE hive_id=? ORDER BY local_date""", (self.hive_id,)
        )
        daily, peaks = [], []
        for daily_json, peak_json in daily_rows:
            daily.append(json.loads(daily_json))
            peaks.append(json.loads(peak_json))
        self._rewrite_csv(self.hourly_path, HOURLY_FIELDS, hourly)
        self._rewrite_csv(self.daily_path, DAILY_FIELDS, daily)
        self._rewrite_csv(self.peak_path, PEAK_FIELDS, peaks)

    @staticmethod
    def _optional_number(value) -> float | None:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        return number if math.isfinite(number) else None

    def record(
        self,
        *,
        session_id: str,
        window_index: int,
        window_end_epoch: float,
        predicted_label: int,
        bee_probability: float,
        threshold: float,
        valid_f0_hz: float | None,
        temperature_c: float | str | None,
        humidity_pct: float | str | None,
        model_sha256: str,
    ) -> dict:
        # Assign a window ending exactly on a clock boundary to the period in
        # which its audio was captured (for example, 08:59:57-09:00:00 belongs
        # to the 08:00-09:00 period).
        bucket_timestamp = window_end_epoch - 1e-6
        start = self._period_start(bucket_timestamp)
        local = datetime.fromtimestamp(window_end_epoch, self.tz)
        bucket_local = datetime.fromtimestamp(bucket_timestamp, self.tz)
        local_date = bucket_local.date().isoformat()
        temperature = self._optional_number(temperature_c)
        humidity = self._optional_number(humidity_pct)
        f0 = self._optional_number(valid_f0_hz)

        if self.current_period_start is not None and start != self.current_period_start:
            self._finalize_period(self.current_period_start, self.period_accumulator)
            self.period_accumulator = self._load_period(start)
            self.current_period_start = start
            self._rewrite_outputs()
        if self.current_date is not None and local_date != self.current_date:
            self._finalize_day(self.current_date, self.day_accumulator)
            self.day_accumulator = self._load_day(local_date)
            self.current_date = local_date
            self._rewrite_outputs()

        self.database.execute(
            """INSERT OR IGNORE INTO segments
               (session_id, window_index, hive_id, window_end_epoch,
                window_end_utc, window_end_local, local_date, period_start_local,
                predicted_label, bee_probability, threshold, valid_f0_hz,
                temperature_c, humidity_pct, model_sha256)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                session_id, window_index, self.hive_id, window_end_epoch,
                _utc_iso(window_end_epoch), local.isoformat(), local_date,
                start.isoformat(), int(predicted_label), float(bee_probability),
                float(threshold), f0, temperature, humidity, model_sha256,
            ),
        )
        inserted = self.database.execute("SELECT changes()").fetchone()[0] == 1
        self.database.commit()
        if inserted:
            self.period_accumulator.add(predicted_label, f0, temperature, humidity)
            self.day_accumulator.add(predicted_label, f0, temperature, humidity)
        return self._publish_latest()

    def _publish_latest(self) -> dict:
        period = _summary(self.period_accumulator)
        day = _summary(self.day_accumulator)
        date = self.current_date or datetime.now(self.tz).date().isoformat()
        peak = self._peak_row(date, status="provisional")
        period_start = self.current_period_start or self._period_start(
            datetime.now(timezone.utc).timestamp()
        )
        payload = {
            "schema_version": 1,
            "metric_definition": (
                "Visitation frequency is the number of bee-positive three-second "
                "segments divided by the total number of recorded segments in the period."
            ),
            "interpretation_limit": (
                "Acoustic detection ratio; not a count of individual bees or unique visits."
            ),
            "hive_id": self.hive_id,
            "timezone": self.config.timezone_name,
            "period_minutes": self.config.period_minutes,
            "updated_utc": datetime.now(timezone.utc).isoformat(),
            "current_hour": {
                "period_start_local": period_start.isoformat(),
                "period_end_local": (
                    period_start + timedelta(minutes=self.config.period_minutes)
                ).isoformat(),
                **period,
                "status": "in_progress",
            },
            "current_day": {
                "local_date": date, **day, "status": "in_progress",
            },
            "peak_visitation_period": peak,
        }
        _atomic_json(self.latest_path, payload)
        self.latest = payload
        return payload

    def classification_values(self) -> dict[str, str]:
        current_hour = self.latest.get("current_hour", {})
        current_day = self.latest.get("current_day", {})
        peak = self.latest.get("peak_visitation_period", {})
        return {
            "visitation_period_start_local": current_hour.get("period_start_local", ""),
            "current_hour_bee_positive_segments": str(
                current_hour.get("bee_positive_segments", "")
            ),
            "current_hour_total_segments": str(current_hour.get("total_segments", "")),
            "current_hour_visitation_frequency": _number(
                current_hour.get("visitation_frequency")
            ),
            "current_day_bee_positive_segments": str(
                current_day.get("bee_positive_segments", "")
            ),
            "current_day_total_segments": str(current_day.get("total_segments", "")),
            "current_day_visitation_frequency": _number(
                current_day.get("visitation_frequency")
            ),
            "provisional_peak_period_start_local": peak.get("peak_period_start_local", ""),
            "provisional_peak_visitation_frequency": peak.get(
                "peak_visitation_frequency", ""
            ),
        }

    def close(self) -> None:
        self._publish_latest()
        self._rewrite_outputs()
        self.database.close()
