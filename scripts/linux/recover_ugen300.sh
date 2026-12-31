#!/usr/bin/env bash
# recover_ugen300.sh — software USB reset for hung UGen300 (strictly 0b05:1d6f / 0b05:17ab).
set -euo pipefail

dev_line="$(lsusb 2>/dev/null | grep -E '0b05:(1d6f|17ab)' | head -n 1 || true)"
if [ -z "$dev_line" ]; then
  echo "[recover] UGen300 (0b05:1d6f/17ab) not found on USB" >&2
  exit 1
fi

bus="$(echo "$dev_line" | awk '{print $2}')"
dev="$(echo "$dev_line" | awk '{print $4}' | tr -d ':')"
echo "[recover] Resetting /dev/bus/usb/${bus}/${dev} ($dev_line)"
usbreset "/dev/bus/usb/${bus}/${dev}"
sleep 4

if command -v hailortcli >/dev/null 2>&1 && hailortcli scan 2>/dev/null | grep -q "Device:"; then
  echo "[recover] OK"
  exit 0
fi

if command -v hailo_usb_loader >/dev/null 2>&1; then
  echo "[recover] Scan still failing; trying hailo_usb_loader fw-update..."
  pkexec hailo_usb_loader fw-update || true
fi
exit 0
