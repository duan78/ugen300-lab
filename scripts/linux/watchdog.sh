#!/usr/bin/env bash
# watchdog.sh — Linux health watchdog for UGen300 USB (0b05:1d6f / 0b05:17ab).
# Checks USB presence (libusb userspace; does NOT look for PCIe /dev/hailo*).
set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
LOCK_FILE="$REPO_ROOT/bench/.LOCK"
INTERVAL="${UGEN_WATCHDOG_INTERVAL:-30}"

rebind_usb() {
  local drv="/sys/bus/usb/drivers/hailo10h_usb"
  [ -d "$drv" ] || return 0
  for iface_path in "$drv"/*:*; do
    [ -e "$iface_path" ] || continue
    local dev_dir="$(dirname "$iface_path")"
    local v="$(cat "$dev_dir/idVendor" 2>/dev/null || true)"
    local p="$(cat "$dev_dir/idProduct" 2>/dev/null || true)"
    if [ "$v" = "0b05" ] && { [ "$p" = "1d6f" ] || [ "$p" = "17ab" ]; }; then
      local iface_id="$(basename "$iface_path")"
      echo "[watchdog] Rebinding $iface_id ($v:$p)"
      echo "$iface_id" > "$drv/unbind" 2>/dev/null || true
      sleep 1
      echo "$iface_id" > "$drv/bind" 2>/dev/null || true
    fi
  done
}

while true; do
  if [ -e "$LOCK_FILE" ] && command -v flock >/dev/null 2>&1 && ! flock -n "$LOCK_FILE" true 2>/dev/null; then
    echo "[watchdog] busy (lock held), skipping"
  elif lsusb 2>/dev/null | grep -qE '0b05:(1d6f|17ab)'; then
    if command -v hailortcli >/dev/null 2>&1 && ! hailortcli scan >/dev/null 2>&1; then
      echo "[watchdog] USB present but hailortcli scan failed — rebinding"
      rebind_usb
      "$SCRIPT_DIR/recover_ugen300.sh" --non-interactive || true
    fi
  else
    echo "[watchdog] UGen300 (0b05:1d6f/17ab) absent"
  fi
  sleep "$INTERVAL"
done
