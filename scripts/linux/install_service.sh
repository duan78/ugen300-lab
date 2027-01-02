#!/usr/bin/env bash
# install_service.sh - Install/remove UGen300 udev, polkit, and systemd user service on Linux (P3).
#
# Fixes a documented pitfall in the repo:
#   - scripts/linux/99-hailo-ugen300.rules is a UDEV rule   -> /etc/udev/rules.d/
#   - scripts/linux/50-ugen300.rules       is a POLKIT rule -> /etc/polkit-1/rules.d/
#
# Secrets: never written into the systemd unit. If ~/.config/ugen300/server.env exists
# (e.g. UGEN_API_KEY=... chmod 600), systemd loads it via EnvironmentFile=-...
#
# Usage:
#   bash scripts/linux/install_service.sh --dry-run
#   bash scripts/linux/install_service.sh [--repo-root PATH] [--no-start]
#   bash scripts/linux/install_service.sh --uninstall [--dry-run]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
DRY_RUN=0
UNINSTALL=0
NO_START=0
UNIT_NAME="ugen300-server.service"

while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --uninstall) UNINSTALL=1; shift ;;
    --no-start) NO_START=1; shift ;;
    --repo-root) REPO_ROOT="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,15p' "$0"
      exit 0
      ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

UDEV_SRC="$REPO_ROOT/scripts/linux/99-hailo-ugen300.rules"
POLKIT_SRC="$REPO_ROOT/scripts/linux/50-ugen300.rules"
UNIT_SRC="$REPO_ROOT/scripts/linux/ugen300-server.service"

UDEV_DST="/etc/udev/rules.d/99-hailo-ugen300.rules"
POLKIT_DST="/etc/polkit-1/rules.d/50-ugen300.rules"
SYSTEMD_USER_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
UNIT_DST="$SYSTEMD_USER_DIR/$UNIT_NAME"

run_cmd() {
  if [ "$DRY_RUN" -eq 1 ]; then
    echo "[dry-run] $*"
  else
    echo "[install] $*"
    "$@"
  fi
}

if [ "$UNINSTALL" -eq 1 ]; then
  run_cmd systemctl --user disable --now "$UNIT_NAME" || true
  run_cmd rm -f "$UNIT_DST"
  run_cmd systemctl --user daemon-reload
  run_cmd sudo rm -f "$UDEV_DST" "$POLKIT_DST"
  run_cmd sudo udevadm control --reload-rules
  echo "[ugen300] Uninstall complete."
  exit 0
fi

for f in "$UDEV_SRC" "$POLKIT_SRC" "$UNIT_SRC" "$REPO_ROOT/scripts/linux/preflight.sh" "$REPO_ROOT/scripts/linux/watchdog.sh"; do
  if [ ! -f "$f" ]; then
    echo "[ugen300] Missing required file: $f" >&2
    exit 1
  fi
done

if [ ! -x "$REPO_ROOT/.venv/bin/python" ]; then
  echo "[ugen300] Warning: $REPO_ROOT/.venv/bin/python not found (see docs/UBUNTU.md)" >&2
fi

# Escape path for sed replacement if repo differs from %h/ugen300-lab
render_unit() {
  local target_dir="$1"
  sed \
    -e "s|%h/ugen300-lab|$target_dir|g" \
    -e "/^Environment=HAILO_REQUEST_TIMEOUT_SECONDS=/a EnvironmentFile=-%h/.config/ugen300/server.env" \
    "$UNIT_SRC"
}

echo "== 1. udev + polkit rules (requires sudo) =="
run_cmd sudo install -m 644 "$UDEV_SRC" "$UDEV_DST"
run_cmd sudo install -D -m 644 "$POLKIT_SRC" "$POLKIT_DST"
run_cmd sudo udevadm control --reload-rules
run_cmd sudo udevadm trigger

echo "== 2. systemd user unit ($UNIT_DST) =="
if [ "$DRY_RUN" -eq 1 ]; then
  echo "[dry-run] mkdir -p $SYSTEMD_USER_DIR"
  echo "[dry-run] write rendered unit -> $UNIT_DST:"
  render_unit "$REPO_ROOT" | sed 's/^/    /'
  echo "[dry-run] systemctl --user daemon-reload"
  echo "[dry-run] systemctl --user enable$([ "$NO_START" -eq 0 ] && echo ' --now') $UNIT_NAME"
else
  mkdir -p "$SYSTEMD_USER_DIR"
  render_unit "$REPO_ROOT" > "$UNIT_DST"
  systemctl --user daemon-reload
  if [ "$NO_START" -eq 0 ]; then
    systemctl --user enable --now "$UNIT_NAME"
  else
    systemctl --user enable "$UNIT_NAME"
  fi
  echo "[ugen300] Installed $UNIT_DST"
fi

echo "== 3. preflight check =="
if [ "$DRY_RUN" -eq 1 ]; then
  echo "[dry-run] (cd $REPO_ROOT && bash scripts/linux/preflight.sh)"
else
  (cd "$REPO_ROOT" && bash scripts/linux/preflight.sh) || true
fi
