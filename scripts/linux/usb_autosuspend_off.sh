#!/usr/bin/env bash
# usb_autosuspend_off.sh — désactive l'autosuspend USB pour le dongle UGen300 (Hailo-10H).
# Équivalent Linux du fix « alimentation / suspension sélective » de Windows.
# Usage : sudo ./usb_autosuspend_off.sh
set -euo pipefail

VID=0b05
PIDS="1d6f 17ab"

for pid in $PIDS; do
  for dev in /sys/bus/usb/devices/*; do
    [ -f "$dev/idVendor" ] || continue
    v=$(cat "$dev/idVendor" 2>/dev/null || true)
    p=$(cat "$dev/idProduct" 2>/dev/null || true)
    if [ "$v" = "$VID" ] && [ "$p" = "$pid" ]; then
      echo "$dev (${VID}:${pid})"
      echo on > "$dev/power/control" 2>/dev/null || true
      echo -1 > "$dev/power/autosuspend" 2>/dev/null || true
      # Persistance via règle udev
      rule=/etc/udev/rules.d/99-ugen300-no-autosuspend.rules
      printf 'ACTION=="add", SUBSYSTEM=="usb", ATTR{idVendor}=="%s", ATTR{idProduct}=="%s", ATTR{power/control}="on", ATTR{power/autosuspend}="-1"\n' "$VID" "$pid" > "$rule"
      echo "règle écrite: $rule"
    fi
  done
done
udevadm control --reload-rules 2>/dev/null || true
echo "OK"
