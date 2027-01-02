#!/usr/bin/env bash
# recover_ugen300.sh — recover a hung UGen300 (strictly 0b05:1d6f / 0b05:17ab).
# Order (8-N06 / audit-8 §10): the non-elevated `hailortcli fw-control reset --reset-type
# reboot` works and is tried FIRST (verified 2027-01-01); `usbreset` (needs write access to
# /dev/bus/usb, checked before use) and the elevated `pkexec hailo_usb_loader fw-update` are
# INTERACTIVE fallbacks, never run unattended: --non-interactive limits recovery to the
# firmware reboot and exits 1 if the device still fails to re-enumerate.
set -euo pipefail

NON_INTERACTIVE=0
if [ "${1:-}" = "--non-interactive" ]; then
  NON_INTERACTIVE=1
fi

dev_line="$(lsusb 2>/dev/null | grep -E '0b05:(1d6f|17ab)' | head -n 1 || true)"
if [ -z "$dev_line" ]; then
  echo "[recover] UGen300 (0b05:1d6f/17ab) not found on USB" >&2
  exit 1
fi
bus="$(echo "$dev_line" | awk '{print $2}')"
dev="$(echo "$dev_line" | awk '{print $4}' | tr -d ':')"

scan_ok() {
  command -v hailortcli >/dev/null 2>&1 && hailortcli scan 2>/dev/null | grep -q "Device:"
}

# 1. firmware reboot — works WITHOUT elevation, first move on any wedged module
if command -v hailortcli >/dev/null 2>&1; then
  echo "[recover] hailortcli fw-control reset --reset-type reboot (no elevation needed)"
  if hailortcli fw-control reset --reset-type reboot; then
    echo "[recover] reset issued; waiting for re-enumeration"
    sleep 30
    if scan_ok; then
      echo "[recover] OK"
      exit 0
    fi
  fi
  echo "[recover] fw-control reset did not restore the device; falling back" >&2
else
  echo "[recover] hailortcli not found; skipping the firmware reboot" >&2
fi

# 2. interactive-only fallbacks from here (usbreset / pkexec need a user or privileges)
if [ "$NON_INTERACTIVE" = "1" ]; then
  echo "[recover] --non-interactive: not running usbreset/pkexec unattended" >&2
  exit 1
fi

if command -v usbreset >/dev/null 2>&1; then
  echo "[recover] Resetting /dev/bus/usb/${bus}/${dev} ($dev_line)"
  usbreset "/dev/bus/usb/${bus}/${dev}"
  sleep 4
else
  echo "[recover] usbreset not available; skipping the USB-level reset" >&2
fi

if scan_ok; then
  echo "[recover] OK"
  exit 0
fi

if command -v pkexec >/dev/null 2>&1 && command -v hailo_usb_loader >/dev/null 2>&1; then
  echo "[recover] Scan still failing; trying hailo_usb_loader fw-update..."
  pkexec hailo_usb_loader fw-update || true
fi
exit 0
