#!/usr/bin/env bash
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$APP_DIR"

exec .venv/bin/python scripts/beehave_continuous_monitor.py \
  --audio-device "${BEEHAVE_AUDIO_DEVICE:-0}" \
  --input-channels "${BEEHAVE_INPUT_CHANNELS:-1}" \
  --audio-channel "${BEEHAVE_AUDIO_CHANNEL:-0}" \
  --bme280-address "${BEEHAVE_BME280_ADDRESS:-0x76}" \
  --hive-id "${BEEHAVE_HIVE_ID:-prototype_hive_01}" \
  --recording-chunk-minutes "${BEEHAVE_RECORDING_CHUNK_MINUTES:-60}" \
  --minimum-disk-free-mib "${BEEHAVE_MINIMUM_DISK_FREE_MIB:-2048}" \
  --storage-check-minutes "${BEEHAVE_STORAGE_CHECK_MINUTES:-60}" \
  --storage-warning-usage-percent "${BEEHAVE_STORAGE_WARNING_USAGE_PERCENT:-85}" \
  --storage-critical-usage-percent "${BEEHAVE_STORAGE_CRITICAL_USAGE_PERCENT:-95}" \
  --storage-warning-free-gib "${BEEHAVE_STORAGE_WARNING_FREE_GIB:-5}" \
  --storage-critical-free-gib "${BEEHAVE_STORAGE_CRITICAL_FREE_GIB:-2}" \
  --ram-warning-usage-percent "${BEEHAVE_RAM_WARNING_USAGE_PERCENT:-85}" \
  --ram-critical-usage-percent "${BEEHAVE_RAM_CRITICAL_USAGE_PERCENT:-95}" \
  --correlation-bin-minutes "${BEEHAVE_CORRELATION_BIN_MINUTES:-5}" \
  --correlation-min-bins "${BEEHAVE_CORRELATION_MIN_BINS:-10}" \
  --correlation-window-hours "${BEEHAVE_CORRELATION_WINDOW_HOURS:-24}" \
  --visitation-period-minutes "${BEEHAVE_VISITATION_PERIOD_MINUTES:-60}" \
  --visitation-timezone "${BEEHAVE_VISITATION_TIMEZONE:-Asia/Manila}" \
  --visitation-data-dir "${BEEHAVE_VISITATION_DATA_DIR:-$APP_DIR/data/visitation}"
