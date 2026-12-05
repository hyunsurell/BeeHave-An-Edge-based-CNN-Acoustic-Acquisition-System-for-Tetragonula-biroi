#!/usr/bin/env bash
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$APP_DIR"

echo "Installing Raspberry Pi OS dependencies..."
sudo apt update
sudo apt install -y \
  python3-venv python3-pip python3-dev \
  libopenblas0 libportaudio2 portaudio19-dev libsndfile1 \
  i2c-tools swig

if command -v raspi-config >/dev/null 2>&1; then
  sudo raspi-config nonint do_i2c 0
fi

python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip setuptools wheel
.venv/bin/python -m pip install -r scripts/requirements-pi.txt

echo "Setup complete. Reboot if I2C was newly enabled: sudo reboot"
echo "Then run:"
echo "  source .venv/bin/activate"
echo "  python scripts/beehave_continuous_monitor.py --self-test --disable-bme280"
echo "  python scripts/beehave_continuous_monitor.py --list-audio-devices"

