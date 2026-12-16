#!/usr/bin/env bash
# recover_and_bench.sh - full recovery then bench, driven by the user's replug.
# 1. wait for the module to be unplugged (this frees the zombie process holding it)
# 2. wait for it to be plugged back in, give it time to boot
# 3. reflash the firmware, verify, then run the full benchmark
LOG=/c/Users/Arnaud/Desktop/ugen300/recover.log
exec > "$LOG" 2>&1
set -x
PS_ARRIVAL='if ($d = Get-PnpDevice -PresentOnly | Where-Object { $_.InstanceId -match "VID_0B05&PID_1D6F" } | Select-Object -First 1) { (Get-PnpDeviceProperty -InstanceId $d.InstanceId -KeyName DEVPKEY_Device_LastArrivalDate).Data.ToString("o") } else { "GONE" }'
LAST=$(powershell -NoProfile -Command "$PS_ARRIVAL")
echo "baseline arrival: $LAST"
# 1. wait for unplug
while true; do
  S=$(powershell -NoProfile -Command "$PS_ARRIVAL")
  [ "$S" = "GONE" ] && break
  sleep 2
done
echo "unplugged at $(date +%T)"
sleep 8
powershell -NoProfile -Command "Get-Process python -ErrorAction SilentlyContinue | Format-Table Id,StartTime"
# 2. wait for replug
while true; do
  S=$(powershell -NoProfile -Command "$PS_ARRIVAL")
  [ "$S" != "GONE" ] && [ "$S" != "$LAST" ] && break
  sleep 2
done
echo "replugged: $S at $(date +%T)"
sleep 40
powershell -NoProfile -Command "Get-Process python -ErrorAction SilentlyContinue | Measure-Object | ForEach-Object { 'python restants: ' + \$_.Count }"
export PATH="/c/Program Files/HailoRT/bin:$PATH"
# 3. reflash
hailo_usb_loader fw-update
echo "flash exit: $?"
sleep 10
hailortcli fw-control identify
if hailortcli fw-control identify 2>&1 | grep -q "Firmware Version"; then
  echo "=== IDENTIFY OK - launching bench"
  cd /c/Users/Arnaud/Desktop/ugen300/bench
  ../.venv/Scripts/python run_all.py > run_full.log 2>&1
  echo "bench exit: $?"
else
  echo "=== IDENTIFY STILL FAILING - stopping, no bench"
fi
