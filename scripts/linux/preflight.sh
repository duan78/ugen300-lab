#!/usr/bin/env bash
# preflight.sh — health check for ASUS UGen300 (Hailo-10H USB 0b05:1d6f / 0b05:17ab) on Linux.
set -u
fail=0
say() { printf '%-24s %s\n' "$1" "$2"; }

# 1. Strict VID:PID check (do not match unrelated ASUS devices)
usb_line="$(lsusb 2>/dev/null | grep -E '0b05:(1d6f|17ab)' | head -n 1 || true)"
if [ -n "$usb_line" ]; then
  say "usb" "OK ($usb_line)"
else
  say "usb" "KO (0b05:1d6f/17ab absent — replug dongle?)"; fail=1
fi

# 2. hailortcli scan
if command -v hailortcli >/dev/null 2>&1 && hailortcli scan 2>/dev/null | grep -q "Device:"; then
  say "hailortcli scan" "OK ($(hailortcli scan 2>/dev/null | grep -m1 'Device:'))"
else
  say "hailortcli scan" "KO"; fail=1
fi

# 3. Firmware
if command -v hailortcli >/dev/null 2>&1; then
  id="$(hailortcli fw-control identify 2>/dev/null || true)"
  case "$id" in
    *incompatible*) say "firmware" "KO (incompatible -> hailo_usb_loader fw-update + replug)"; fail=1 ;;
    *"Firmware Version"*) say "firmware" "OK ($(echo "$id" | grep -m1 'Firmware Version'))" ;;
    *) say "firmware" "KO ($id)"; fail=1 ;;
  esac
fi

# 4. Python binding
if [ -x .venv/bin/python ] && .venv/bin/python -c "from hailo_platform import VDevice" 2>/dev/null; then
  say "python hailo_platform" "OK"
else
  say "python hailo_platform" "KO (.venv/bin/python missing hailo_platform)"; fail=1
fi

# 5. HEF models count
n="$(find models -name '*.hef' 2>/dev/null | wc -l)"
say "models/*.hef" "$n file(s)"

if [ "$fail" -eq 0 ]; then echo "PREFLIGHT OK"; else echo "PREFLIGHT KO"; fi
exit "$fail"
