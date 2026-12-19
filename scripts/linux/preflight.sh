#!/usr/bin/env bash
# preflight.sh — health check du dongle UGen300 (Hailo-10H USB) sous Linux.
# Équivalent Linux de bench/preflight.py (qui contient des sondes Windows powershell).
# Usage : ./preflight.sh   (0 = OK, 1 = KO)
set -u
fail=0
say() { printf '%-24s %s\n' "$1" "$2"; }

# 1. Le dongle est-il vu en USB ? (loader 0b05:1d6f ou runtime)
if lsusb 2>/dev/null | grep -q '0b05'; then
  say "usb" "OK ($(lsusb | grep '0b05' | head -1))"
else
  say "usb" "KO (0b05 absent — rebrancher le dongle ?)"; fail=1
fi

# 2. hailortcli voit-il le device ?
if command -v hailortcli >/dev/null 2>&1 && hailortcli scan 2>/dev/null | grep -q "Device:"; then
  say "hailortcli scan" "OK ($(hailortcli scan 2>/dev/null | grep Device: | head -1))"
else
  say "hailortcli scan" "KO"; fail=1
fi

# 3. Firmware
if command -v hailortcli >/dev/null 2>&1; then
  id=$(hailortcli fw-control identify 2>/dev/null)
  case "$id" in
    *incompatible*) say "firmware" "KO (incompatible -> pkexec hailo_usb_loader fw-update + rebrancher)"; fail=1 ;;
    *"Firmware Version"*) say "firmware" "OK ($(echo "$id" | grep -m1 'Firmware Version'))" ;;
    *) say "firmware" "KO ($id)"; fail=1 ;;
  esac
fi

# 4. Bindings Python (venv du projet)
if [ -x .venv/bin/python ] && .venv/bin/python -c "from hailo_platform import VDevice" 2>/dev/null; then
  say "python hailo_platform" "OK"
else
  say "python hailo_platform" "KO (.venv/bin/python sans hailo_platform ?)"; fail=1
fi

# 5. Modèles présents ?
n=$(find models -name '*.hef' 2>/dev/null | wc -l)
say "models/*.hef" "$n fichier(s)"

if [ "$fail" -eq 0 ]; then echo "PREFLIGHT OK"; else echo "PREFLIGHT KO"; fi
exit "$fail"
