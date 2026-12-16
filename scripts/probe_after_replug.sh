#!/usr/bin/env bash
# Waits for a physical replug of the module, then runs the paced probe (one power cycle = one experiment).
cd /c/Users/Arnaud/Desktop/ugen300
ARR='$(d = Get-PnpDevice -PresentOnly | Where-Object { $_.InstanceId -match "VID_0B05&PID_1D6F" } | Select-Object -First 1; if ($d) { (Get-PnpDeviceProperty -InstanceId $d.InstanceId -KeyName DEVPKEY_Device_LastArrivalDate).Data.ToString("o") } else { "GONE" })'
base=$(powershell.exe -NoProfile -Command "$ARR" | tr -d '\r')
echo "baseline $base - waiting for replug $(date +%T)"
while true; do
  now=$(powershell.exe -NoProfile -Command "$ARR" | tr -d '\r')
  [ "$now" != "$base" ] && [ "$now" != "GONE" ] && break
  sleep 3
done
echo "replug detected $now - resting 60 s"
sleep 60
cd bench
export PATH="/c/Program Files/HailoRT/bin:$PATH"
../.venv/Scripts/python probe.py --n 60 --sleep 0.25 "$@" 2>&1 | grep -av "HailoRT\] \[error\]" | tail -20
