#!/bin/bash
# Waits for a running hailo_usb_loader in WSL to finish, then identifies the module.
for i in $(seq 1 24); do pgrep -f 'hailo_usb_loader' >/dev/null || break; sleep 5; done
echo "loader still running: $(pgrep -f hailo_usb_loader | wc -l)"
sleep 30
lsusb | grep -i -E '0b05'
echo "--- identify"
for i in 1 2 3 4 5 6; do
  out=$(hailortcli fw-control identify 2>&1 | grep -a -E 'Firmware Version|Architecture|warning|error' | head -3)
  echo "try $i: $out"
  echo "$out" | grep -q 'Firmware Version' && break
  sleep 10
done
journalctl -t hailo-usb --no-pager 2>/dev/null | tail -4
