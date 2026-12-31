"""
wait_and_run.py - waits for the UGen300 to be unplugged and plugged back in, then runs a command.

The module can stop answering after a HailoRT session is closed, and only a replug brings it
back; it then needs ~30 s to boot. This script watches the Windows arrival date of the device
(sending nothing to it) and starts the command once a new arrival is at least --settle old.

Usage: python wait_and_run.py [--settle 35] -- <command...>
"""
import argparse
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PS = ("$d = Get-PnpDevice -PresentOnly | Where-Object { $_.InstanceId -match 'VID_0B05&PID_1D6F' } | "
      "Select-Object -First 1; if ($d) { (Get-PnpDeviceProperty -InstanceId $d.InstanceId "
      "-KeyName DEVPKEY_Device_LastArrivalDate).Data.ToString('o') }")


def arrival():
    out = subprocess.run(["powershell", "-NoProfile", "-Command", PS], capture_output=True, text=True).stdout.strip()
    return datetime.fromisoformat(out) if out else None


ap = argparse.ArgumentParser()
ap.add_argument("--settle", type=float, default=35, help="seconds to wait after the new arrival")
ap.add_argument("command", nargs=argparse.REMAINDER)
a = ap.parse_args()
cmd = a.command[1:] if a.command and a.command[0] == "--" else a.command
if not cmd:
    sys.exit("no command given")

first = arrival()
print(f"device arrival: {first} - unplug and replug the module", flush=True)
while True:
    now = arrival()
    if now and (first is None or now > first):
        break
    time.sleep(1)
print(f"new arrival: {now} - waiting {a.settle}s for boot", flush=True)
time.sleep(a.settle)
print("running:", " ".join(cmd), flush=True)
cwd = str(ROOT / "bench")
# CreateProcess cannot resolve relative executables: absolutize against the cwd.
cmd[0] = os.path.abspath(os.path.join(cwd, cmd[0]))
sys.exit(subprocess.call(cmd, cwd=cwd))
