#!/usr/bin/env bash
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SERVICE_NAME="beehave-continuous"
SERVICE_FILE="/etc/systemd/system/${SERVICE_NAME}.service"
RUN_USER="${SUDO_USER:-$USER}"

if [[ ! -x "$APP_DIR/.venv/bin/python" ]]; then
  echo "Missing $APP_DIR/.venv. Run scripts/setup_pi.sh first." >&2
  exit 1
fi

temporary="$(mktemp)"
trap 'rm -f "$temporary"' EXIT
sed \
  -e "s|@@APP_DIR@@|$APP_DIR|g" \
  -e "s|@@RUN_USER@@|$RUN_USER|g" \
  "$APP_DIR/systemd/beehave-continuous.service.template" > "$temporary"

sudo install -m 0644 "$temporary" "$SERVICE_FILE"
sudo systemctl daemon-reload
sudo systemctl enable "$SERVICE_NAME"

echo "Installed and enabled $SERVICE_NAME. It has not been started automatically."
echo "Review $APP_DIR/beehave.env, then start with:"
echo "  sudo systemctl start $SERVICE_NAME"
echo "Monitor with:"
echo "  journalctl -u $SERVICE_NAME -f"

