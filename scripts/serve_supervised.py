"""serve_supervised.py - 4.3 (REMAINING_WORKSTREAMS): auto-restart wrapper for the UGen300
HTTP server. Runs `python -m ugen300.server` as a child and respawns it with backoff when it
dies; on repeated early deaths it triggers the USB device restart (same path as
scripts/watchdog.py: scripts/restart_device.ps1, needs elevation once) before respawning.

This wrapper needs NO elevation and NO service install: run it instead of the server
(`python scripts/serve_supervised.py --model Llama3.2-1B-Instruct --port 8470 ...` — every
unknown flag is forwarded to `ugen300.server`). A scheduled-task/SYSTEM install stays
optional and is NOT required for the resilience to work.

Usage:
  python scripts/serve_supervised.py --model Llama3.2-1B-Instruct [server args...]
  python scripts/serve_supervised.py --help-supervisor   # this help, without forwarding
"""
from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EARLY_DEATH_S = 60.0     # a child that dies faster than this counts as "not healthy"
BACKOFF_MAX_S = 60.0     # respawn backoff cap
USB_RESTART_AFTER = 3    # consecutive early deaths before triggering the USB restart


def log(msg: str) -> None:
    print(f"[supervisor {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _kill_process_tree(proc: subprocess.Popen) -> None:
    """Terminate the server child and any worker/STT subprocesses cleanly."""
    if proc.poll() is not None:
        return
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                capture_output=True, text=True, timeout=15,
            )
        else:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except Exception:  # noqa: BLE001
        try:
            proc.kill()
        except Exception:  # noqa: BLE001
            pass


def usb_restart() -> str:
    # Step 1: non-elevated firmware reset works on BOTH Windows and Linux!
    try:
        fw = subprocess.run(
            ["hailortcli", "fw-control", "reset", "--reset-type", "reboot"],
            capture_output=True, text=True, timeout=60,
        )
        if fw.returncode == 0:
            time.sleep(8)
            return f"fw-reset ok: {(fw.stdout + fw.stderr).strip()[-160:]}"
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        pass

    # Step 2: OS-specific USB bus/driver reset fallback
    if os.name != "nt":
        sh = ROOT / "scripts" / "linux" / "recover_ugen300.sh"
        if not sh.exists():
            return f"skip ({sh.name} missing)"
        try:
            r = subprocess.run(["bash", str(sh)], capture_output=True, text=True, timeout=120)
            return (r.stdout + r.stderr).strip()[-200:] or "done"
        except (FileNotFoundError, subprocess.TimeoutExpired, OSError) as e:
            return f"linux reset failed: {e}"
    ps1 = ROOT / "scripts" / "restart_device.ps1"
    if not ps1.exists():
        return f"skip ({ps1.name} missing)"
    try:
        r = subprocess.run(["powershell", "-ExecutionPolicy", "Bypass", "-File", str(ps1)],
                           capture_output=True, text=True, timeout=120)
        return (r.stdout + r.stderr).strip()[-200:] or "done"
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError) as e:
        return f"win reset failed: {e}"


def main() -> None:
    argv = sys.argv[1:]
    if "--help-supervisor" in argv:
        print(__doc__)
        return
    # R3: -P + explicit PYTHONPATH — the server child must not let the CWD shadow stdlib imports
    server_argv = [sys.executable, "-P", "-m", "ugen300.server"] + argv
    child_env = dict(os.environ)
    child_env["PYTHONPATH"] = str(ROOT) + (os.pathsep + child_env["PYTHONPATH"]
                                           if child_env.get("PYTHONPATH") else "")
    popen_kw = {}
    if os.name != "nt":
        popen_kw["start_new_session"] = True

    deaths = 0
    backoff = 2.0
    stop_flag = [False]
    active_proc: list[subprocess.Popen | None] = [None]

    def _on_sigterm(_signum, _frame):
        stop_flag[0] = True
        p = active_proc[0]
        if p is not None:
            log("SIGTERM — terminating server process tree")
            _kill_process_tree(p)

    try:
        signal.signal(signal.SIGTERM, _on_sigterm)
    except (ValueError, OSError):
        pass

    while not stop_flag[0]:
        log(f"starting server: {' '.join(server_argv[3:])}")
        t0 = time.perf_counter()
        proc = subprocess.Popen(server_argv, env=child_env, **popen_kw)
        active_proc[0] = proc
        try:
            rc = proc.wait()
        except KeyboardInterrupt:
            log("KeyboardInterrupt — terminating server process tree")
            _kill_process_tree(proc)
            return
        if stop_flag[0]:
            return
        dt = time.perf_counter() - t0
        log(f"server exited rc={rc} after {dt:.0f}s")
        if dt < EARLY_DEATH_S:
            deaths += 1
            if deaths % USB_RESTART_AFTER == 0:
                log(f"{deaths} consecutive early deaths -> USB device restart: {usb_restart()}")
                time.sleep(5)
        else:
            deaths = 0  # a healthy run resets the early-death counter and backoff
            backoff = 2.0
        time.sleep(min(backoff, BACKOFF_MAX_S))
        backoff = min(backoff * 2, BACKOFF_MAX_S)


if __name__ == "__main__":
    main()
