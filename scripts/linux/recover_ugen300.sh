#!/usr/bin/env bash
# recover_ugen300.sh — tentative de récupération d'un UGen300 « wedged » SANS rebrancher :
# reset USB logiciel (USBDEVFS_RESET via usbreset) puis recharge du firmware si besoin.
# Usage : sudo ./recover_ugen300.sh
set -uxo pipefail
DEV=""
for d in /sys/bus/usb/devices/*; do
  [ -f "$d/idVendor" ] || continue
  v=$(cat "$d/idVendor" 2>/dev/null || true)
  p=$(cat "$d/idProduct" 2>/dev/null || true)
  if [ "$v" = "0b05" ]; then DEV="$d"; fi
done
if [ -z "$DEV" ]; then
  echo "UGen300 absent du bus USB : rebrancher physiquement le dongle, puis :"
  echo "  pkexec hailo_usb_loader fw-update"
  exit 1
fi
bus=$(cat "$DEV/busnum"); dev=$(cat "$DEV/devnum")
path="/dev/bus/usb/$(printf '%03d' "$bus")/$(printf '%03d' "$dev")"
echo "reset de $DEV via $path"
usbreset "$path" || true
sleep 3
lsusb | grep 0b05 || true
hailortcli scan || true
# si le device est en mode loader et ne répond plus, recharger le firmware :
# pkexec hailo_usb_loader fw-update   (peut demander un rebranchement physique)
echo RECOVER_DONE
