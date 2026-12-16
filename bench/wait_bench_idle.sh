#!/usr/bin/env bash
# wait_bench_idle.sh - blocks while another bench (run_all.py) is still using the module.
while [ "$(powershell.exe -NoProfile -Command "@(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -like '*run_all.py*' }).Count" 2>/dev/null | tr -d '\r ')" != "0" ]; do sleep 5; done
