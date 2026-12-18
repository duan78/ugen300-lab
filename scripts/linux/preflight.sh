#!/usr/bin/env bash
# preflight.sh — health check ~5 s du dongle UGen300 (équivalent Linux de bench/preflight.py).
# Vérifie : présence USB, noeud /dev/hailo*, hailortcli, roue Python hailort.
# Usage : ./preflight.sh   (code de sortie 0 = OK, 1 = KO)
set -u
fail=0
say() { printf '%-28s %s\n' "$1" "$2"; }

# 1. Le dongle est-il vu en USB ?
if lsusb 2>/dev/null | grep -qi '0b05:1d6f\|0b05:17ab\|UGen300\|Hailo'; then
  say "usb" "OK ($(lsusb | grep -i '0b05' | head -1))"
else
  say "usb" "KO (0b05:1d6f/17ab absent)"; fail=1
fi

# 2. Noeud char device
if ls /dev/hailo* >/dev/null 2>&1; then
  say "/dev/hailo*" "OK ($(ls /dev/hailo* | tr '\n' ' '))"
else
  say "/dev/hailo*" "KO (pilote hailo10h non chargé ?)"; fail=1
fi

# 3. hailortcli
if command -v hailortcli >/dev/null 2>&1; then
  say "hailortcli" "OK ($(hailortcli --version 2>/dev/null | head -1 || echo présent))"
else
  say "hailortcli" "KO (non installé)"; fail=1
fi

# 4. Roue Python hailort
if python3 -c "import hailort" 2>/dev/null; then
  say "python hailort" "OK ($(python3 -c 'import hailort; print(getattr(hailort,"__version__","?"))'))"
else
  say "python hailort" "KO (pip install hailort ?)"; fail=1
fi

if [ "$fail" -eq 0 ]; then echo "PREFLIGHT OK"; else echo "PREFLIGHT KO"; fi
exit "$fail"
