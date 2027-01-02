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
import os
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
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    try:
        r = subprocess.run([sys.executable, "-P", "-c", PROBE], capture_output=True, text=True,
                           timeout=90, cwd=str(ROOT), env=env)
    except subprocess.TimeoutExpired:
        return False, "timeout"
    ok = "PROBE_OK" in r.stdout
    return ok, (r.stdout.strip().splitlines() or [""])[-1] if ok else (r.stdout + r.stderr)[-200:].replace("\n", " ")


def restart() -> str:
    # Step 1: non-elevated firmware reset (works on Windows & Linux without UAC/sudo)
    try:
        fw = subprocess.run(
            ["hailortcli", "fw-control", "reset", "--reset-type", "reboot"],
            capture_output=True, text=True, timeout=60,
        )
        if fw.returncode == 0:
            time.sleep(8)
            return f"fw-reset ok: {(fw.stdout + fw.stderr).strip().replace(chr(10), ' ')}"
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        pass

    # Step 2: OS-specific USB reset fallback
    if os.name != "nt":
        sh = ROOT / "scripts" / "linux" / "recover_ugen300.sh"
        if not sh.exists():
            return f"skip ({sh.name} missing)"
        try:
            r = subprocess.run(["bash", str(sh)], capture_output=True, text=True, timeout=120)
            return (r.stdout + r.stderr).strip().replace("\n", " ")
        except (FileNotFoundError, subprocess.TimeoutExpired, OSError) as e:
            return f"linux reset failed: {e}"
    try:
        r = subprocess.run(["powershell", "-ExecutionPolicy", "Bypass", "-File", str(ROOT / "scripts" / "restart_device.ps1")],
                           capture_output=True, text=True, timeout=60)
        return r.stdout.strip().replace("\n", " ")
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError) as e:
        return f"win reset failed: {e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", type=float, default=60.0)
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    while True:
        try:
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
        except Exception as e:  # noqa: BLE001 — keep watchdog alive across transient failures
            log(f"ERROR in watchdog loop: {type(e).__name__}: {e}")
        if a.once:
            break
        time.sleep(a.interval)


if __name__ == "__main__":
    main()
