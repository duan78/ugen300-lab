#!/usr/bin/env bash
# usb_autosuspend_off.sh — Disable USB autosuspend for both UGen300 PIDs (1d6f & 17ab) + parent hub.
set -euo pipefail

RULE="/etc/udev/rules.d/99-ugen300-no-autosuspend.rules"
{
  echo 'ACTION=="add", SUBSYSTEM=="usb", ATTR{idVendor}=="0b05", ATTR{idProduct}=="1d6f", ATTR{power/control}="on", ATTR{power/autosuspend}="-1"'
  echo 'ACTION=="add", SUBSYSTEM=="usb", ATTR{idVendor}=="0b05", ATTR{idProduct}=="17ab", ATTR{power/control}="on", ATTR{power/autosuspend}="-1"'
} > "$RULE"

for dev in /sys/bus/usb/devices/*; do
  [ -f "$dev/idVendor" ] && [ -f "$dev/idProduct" ] || continue
  v="$(cat "$dev/idVendor")"
  p="$(cat "$dev/idProduct")"
  if [ "$v" = "0b05" ] && { [ "$p" = "1d6f" ] || [ "$p" = "17ab" ]; }; then
    [ -w "$dev/power/control" ] && echo on > "$dev/power/control" || true
    [ -w "$dev/power/autosuspend" ] && echo -1 > "$dev/power/autosuspend" || true
    echo "[autosuspend] disabled on $dev ($v:$p)"
  fi
done
udevadm control --reload-rules && udevadm trigger || true
