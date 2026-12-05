# BeeHave Continuous Raspberry Pi Deployment

This package implements continuous acoustic recording, non-overlapping 3-second
classification, BME280 sensing, Raspberry Pi health logging, acoustic-frequency
estimation, visitation analytics, and time-aggregated Spearman correlation. It runs until it receives
`Ctrl+C`, `SIGTERM`, or an optional positive `--max-duration-hours` limit.

## Current deployment model

The included model is the current fully verified deployment candidate:

- TensorFlow/Keras CNN exported as float32 TFLite;
- LiteRT/XNNPACK runtime on Raspberry Pi;
- 84,497 parameters;
- threshold `0.5075232992`;
- class `0 = non_bee`, class `1 = bee`;
- SHA-256 verification is mandatory at startup.

The corrected fair Raspberry Pi benchmark showed that, for the independently
tuned deployment candidates, TFLite used about 16.84 MiB incremental runtime and
model memory and averaged about 44.91 ms inference, whereas the Python
ExecuTorch candidate used about 334.17 MiB and averaged about 99.59 ms. Both had
complete class agreement on the controlled validation subset. Therefore TFLite
is the better current Raspberry Pi 4 deployment choice. The native 128x94
experiment is still in progress; its winner cannot replace this model until it
has completed final training, threshold tuning, locked-test evaluation, export,
desktop equivalence checks, and Pi verification.

## Frozen inference preprocessing

Every captured 3-second window follows the same verified inference path:

1. select one microphone channel;
2. resample to 16 kHz when necessary;
3. pad/truncate to 48,000 samples;
4. remove the waveform mean;
5. fourth-order zero-phase Butterworth bandpass, 80-7,600 Hz;
6. Hann-windowed STFT (`n_fft=1024`, `hop_length=512`);
7. 128-band mel power, 20-7,600 Hz;
8. relative decibels with an 80-dB range;
9. per-example standardization, clipping to +/-4 standard deviations, divide by 4;
10. bilinear-equivalent resize to 128x128x1;
11. float32 TFLite inference.

No training-only random gain augmentation is applied during deployment.

## Estimated fundamental frequency

The log field is named `estimated_fundamental_frequency_hz`, not “candidate
fundamental frequency.” It is calculated from the same 16-kHz, DC-removed,
80-7,600 Hz filtered waveform using frame-wise normalized autocorrelation.
Defaults are 100-350 Hz, minimum periodicity 0.30, at least 40% valid frames, and
at most 35 Hz interquartile spread. The window estimate is the median of valid
frame estimates. These limits are configurable and must be calibrated with
field recordings before making biological claims.

`dominant_frequency_hz` is separately calculated from the largest Welch
spectrum component between 80 and 2,000 Hz. It may be a harmonic or an
interferer, so it is not interchangeable with estimated fundamental frequency.

## Spearman correlation design

`classifications.csv` stores every 3-second result. A row is eligible for
correlation only if it is classified as bee, passes audio-quality checks, has a
valid estimated fundamental frequency, and has valid temperature and humidity.

Eligible rows are reduced to 5-minute medians. `spearman_correlations.csv` then
reports rolling Spearman rho and two-sided p-values for:

- estimated fundamental frequency versus temperature;
- estimated fundamental frequency versus relative humidity;
- visitation frequency versus temperature;
- visitation frequency versus relative humidity.

At least 10 valid 5-minute bins are required, and at most 288 bins (24 hours)
are retained in the rolling calculation. This aggregation reduces the severe
pseudoreplication that would result from treating slowly changing BME280 values
every 3 seconds as independent observations. It does not fully remove time-series
autocorrelation. Spearman rho measures monotonic association, not causation, and
repeated rolling p-values must be interpreted cautiously.

## Visitation analytics

Visitation Frequency is operationally defined as the number of bee-positive
3-second segments divided by all recorded 3-second segments in the period. It
is an acoustic-detection ratio, not a count of individual bees or unique visits.
The default period is one clock hour in the `Asia/Manila` time zone.

Persistent analytics survive service restarts and are stored under
`data/visitation/`. The system produces completed hourly Visitation Frequency,
current and finalized daily Visitation Frequency, and the completed hourly
period with the maximum daily Visitation Frequency (Peak Visitation Period).
Exact ties are retained. The current day's peak is provisional; a past day's
result is final.

Valid estimated-fundamental-frequency summaries use only bee-positive windows
that pass audio-quality and frequency-validity checks. Hourly and daily output
includes the count, median, first and third quartiles, IQR, minimum, and maximum.
Temperature and humidity medians are retained with the same periods.

Persistent outputs are:

- `hourly_visitation_frequency.csv`;
- `daily_visitation_frequency.csv`;
- `daily_peak_visitation_period.csv`;
- `latest_visitation_status.json`, intended as the compact web/mobile handoff;
- `visitation_metrics.sqlite3`, the restart-safe source record.

## Output files

Each start creates `runs/<UTC timestamp>/` containing:

- `classifications.csv`: 3-second predictions, acoustic measures, BME280 data,
  CPU temperature/load, complete RAM/swap data, quality flags, and timings;
- `storage_monitoring.csv`: storage capacity, used/free space, utilization,
  thresholds, and storage status at startup and once per hour;
- `spearman_correlations.csv`: aggregated bins and rolling correlations;
- `run_metadata.json`: exact model, threshold, preprocessing, frequency, and
  correlation configuration;
- `run_summary.json`: written at shutdown;
- `audio/*.wav`: continuous mono PCM16 recordings rotated every 60 minutes.

The persistent `data/visitation/` directory is separate from individual run
directories so hourly and daily calculations continue across service restarts.

Audio recording stops automatically if free space is below 2,048 MiB. Files are
never deleted automatically. Plan external storage and retention before long
deployments: 16-kHz mono PCM16 audio is approximately 115 MB per hour or 2.76 GB
per day.

## Edge-device resource monitoring

CPU temperature, total system CPU utilization, CPU frequency, process RSS,
total/used/available RAM, RAM utilization, total/used swap, and swap utilization
are recorded with every 3-second inference. This makes it possible to observe
the additional memory pressure introduced later by feature extraction, CNN
inference, backend services, and web/mobile communication processes. Each row
also reports RAM status: warning begins at 85% utilization and critical begins
at 95% by default. These thresholds are configurable in `beehave.env`.

Storage is deliberately polled at startup and every 60 minutes rather than every
3 seconds. Each `storage_monitoring.csv` row reports the monitored path, mounted
device, total capacity, used capacity, free capacity, percentage utilization,
configured thresholds, status, and status reason. The defaults are:

- warning: at least 85% used or at most 5 GiB free;
- critical: at least 95% used or at most 2 GiB free.

The most recent storage status is copied into each classification row without
performing another disk query. Warnings are printed to the service journal, and
the final run summary records the worst observed state, minimum free space, and
maximum utilization. The thresholds and hourly interval can be changed in
`beehave.env`.

## Raspberry Pi installation

The Pi does not need to be connected while this package is prepared. It is
required for transfer, dependency installation, microphone/BME280 checks,
self-test, a short controlled live run, and systemd activation.

From Windows PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File `
  "E:\BeeHave\raspberry_pi_continuous_monitor_20261008\transfer_to_pi.ps1" `
  -PiAddress "192.168.1.121" -PiUser "beehave-host"
```

On the Pi:

```bash
cd ~/raspberry_pi_continuous_monitor_20261008
chmod +x scripts/*.sh
./scripts/setup_pi.sh
sudo reboot
```

After reboot:

```bash
cd ~/raspberry_pi_continuous_monitor_20261008
source .venv/bin/activate
sudo i2cdetect -y 1
python scripts/beehave_continuous_monitor.py --self-test --bme280-address 0x76
python scripts/beehave_continuous_monitor.py --list-audio-devices
```

Run a short controlled hardware validation before continuous operation:

```bash
python scripts/beehave_continuous_monitor.py \
  --audio-device 0 --input-channels 1 --audio-channel 0 \
  --bme280-address 0x76 --max-duration-hours 0.05 \
  --hive-id prototype_hive_01
```

Continuous foreground run (no duration limit):

```bash
./scripts/run_continuous.sh
```

Review `beehave.env` before installing the service. Installation enables but
does not start the service:

```bash
./scripts/install_systemd_service.sh
sudo systemctl start beehave-continuous
journalctl -u beehave-continuous -f
```

Stop safely with:

```bash
sudo systemctl stop beehave-continuous
```
