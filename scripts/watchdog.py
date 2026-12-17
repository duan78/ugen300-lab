"""watchdog.py - UGen300 health watchdog (AMELIORATIONS §1).

Every --interval seconds (default 60), if the module is idle (bench/.LOCK free), runs the
preflight probe (one squeezenet inference in a child process). On failure it restarts the
USB device with `pnputil /restart-device` (scripts/restart_device.ps1) and logs the event
to notes/logs/watchdog.log. Never touches the module while another process holds the lock.

Usage: python scripts/watchdog.py [--interval 60] [--once]
"""
from __future__ import annotations

import argparse
import datetime as dt
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOG = ROOT / "notes" / "logs" / "watchdog.log"
sys.path.insert(0, str(ROOT / "bench"))
from preflight import PROBE, check_lock  # noqa: E402


def log(msg: str) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    line = f"{dt.datetime.now().isoformat(timespec='seconds')} {msg}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def probe() -> tuple[bool, str]:
    try:
        r = subprocess.run([sys.executable, "-c", PROBE], capture_output=True, text=True, timeout=90, cwd=str(ROOT))
    except subprocess.TimeoutExpired:
        return False, "timeout"
    ok = "PROBE_OK" in r.stdout
    return ok, (r.stdout.strip().splitlines() or [""])[-1] if ok else (r.stdout + r.stderr)[-200:].replace("\n", " ")


def restart() -> str:
    r = subprocess.run(["powershell", "-ExecutionPolicy", "Bypass", "-File", str(ROOT / "scripts" / "restart_device.ps1")],
                       capture_output=True, text=True, timeout=60)
    return r.stdout.strip().replace("\n", " ")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", type=float, default=60.0)
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    while True:
        free, det = check_lock()
        if not free:
            log("skip: module busy (lock held)")
        else:
            ok, det = probe()
            if ok:
                log(f"OK {det}")
            else:
                log(f"FAIL {det} -> restart: {restart()}")
                time.sleep(6)
                ok2, det2 = probe()
                log(f"after restart: {'OK' if ok2 else 'FAIL'} {det2}")
        if a.once:
            break
        time.sleep(a.interval)


if __name__ == "__main__":
    main()
