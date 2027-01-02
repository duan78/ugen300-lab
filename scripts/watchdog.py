"""watchdog.py - UGen300 health watchdog (AMELIORATIONS §1, hardened 8-D06/8-C07).

Every --interval seconds (default 60), if the module is idle (bench/.LOCK free) and no
other process holds the USB-restart lock, runs the preflight probe (one squeezenet
inference in a child process). On failure it restarts the USB device with
`pnputil /restart-device` (scripts/windows/restart_device.ps1) and logs the event to
notes/logs/watchdog.log. Never touches the module while another process holds the lock.

8-D06 additions:
  - --health-url (+ --api-key / UGEN_API_KEY): when a ugen300 server answers /health 200
    the module is being served — probe and USB restart are skipped entirely (a reset
    under a live server is exactly the TOCTOU this closes).
  - the inter-process restart lock (bench/.RESTART_LOCK, msvcrt/fcntl) is held across
    probe()+restart() so this watchdog and scripts/serve_supervised.py can never reset
    the USB at the same time.
  - exponential backoff between failed restarts, --max-restarts give-up, --interval > 0
    validation, probe() OSError guard, restart() reports returncode/stderr.

Usage: python scripts/watchdog.py [--interval 60] [--health-url URL] [--api-key K] [--once]
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOG = ROOT / "notes" / "logs" / "watchdog.log"
RESTART_LOCK = ROOT / "bench" / ".RESTART_LOCK"   # shared with scripts/serve_supervised.py
sys.path.insert(0, str(ROOT / "bench"))
from preflight import PROBE, check_lock  # noqa: E402


def log(msg: str) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    line = f"{dt.datetime.now().isoformat(timespec='seconds')} {msg}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def _positive_float(v: str) -> float:
    f = float(v)
    if f <= 0:
        raise argparse.ArgumentTypeError("must be > 0")
    return f


def backoff_delay(fails: int, cap: float = 30.0) -> float:
    """Exponential backoff after failed restarts: 1, 2, 4 ... capped seconds."""
    return min(float(2 ** max(0, fails - 1)), cap)


class RestartLock:
    """Inter-process USB-restart lock (bench/.RESTART_LOCK). Non-blocking acquire, so a
    watchdog and a supervisor meeting on the same wedge never double-reset the module."""

    def __init__(self, path: Path = RESTART_LOCK) -> None:
        self.path = Path(path)
        self._fh = None

    def acquire(self) -> bool:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._fh = open(self.path, "a+")
        except OSError:
            self._fh = None
            return False
        try:
            if os.name == "nt":
                import msvcrt
                self._fh.seek(0)
                msvcrt.locking(self._fh.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self._fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except OSError:
            self._fh.close()
            self._fh = None
            return False

    def release(self) -> None:
        fh, self._fh = self._fh, None
        if fh is None:
            return
        try:
            if os.name == "nt":
                import msvcrt
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        finally:
            fh.close()

    def __enter__(self) -> "RestartLock":
        return self

    def __exit__(self, *exc) -> bool:
        self.release()
        return False


def check_health(url: str, api_key: str | None = None, timeout_s: float = 5.0) -> tuple[bool, str]:
    """GET <url>/health; healthy only on HTTP 200 (worker alive). Never raises."""
    req = urllib.request.Request(url.rstrip("/") + "/health",
                                 headers={"Authorization": f"Bearer {api_key}"} if api_key else {})
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return resp.status == 200, f"health {resp.status}"
    except urllib.error.HTTPError as e:
        return False, f"health HTTP {e.code}"
    except Exception as e:  # noqa: BLE001 — URLError, socket.timeout, refused: server down
        return False, f"{type(e).__name__}: {e}"


def probe() -> tuple[bool, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    try:
        r = subprocess.run([sys.executable, "-P", "-c", PROBE], capture_output=True, text=True,
                           errors="replace", timeout=90, cwd=str(ROOT), env=env)
    except subprocess.TimeoutExpired:
        return False, "timeout"
    except OSError as e:  # 8-D06: a spawn failure must not kill the watchdog loop
        return False, f"oserror: {e}"
    ok = "PROBE_OK" in r.stdout
    return ok, (r.stdout.strip().splitlines() or [""])[-1] if ok else (r.stdout + r.stderr)[-200:].replace("\n", " ")


def restart() -> str:
    # Step 1: non-elevated firmware reset (works on Windows & Linux without UAC/sudo)
    try:
        fw = subprocess.run(
            ["hailortcli", "fw-control", "reset", "--reset-type", "reboot"],
            capture_output=True, text=True, errors="replace", timeout=60,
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
            r = subprocess.run(["bash", str(sh)], capture_output=True, text=True,
                               errors="replace", timeout=120)
            if r.returncode != 0:  # 8-D06: name the failure instead of pretending it worked
                return f"reset rc={r.returncode}: {(r.stdout + r.stderr).strip()[-160:]}"
            return (r.stdout + r.stderr).strip().replace("\n", " ")
        except (FileNotFoundError, subprocess.TimeoutExpired, OSError) as e:
            return f"linux reset failed: {e}"
    # 8-D06: prefer the scripts/windows variant — it matches BOTH USB product IDs
    ps1 = ROOT / "scripts" / "windows" / "restart_device.ps1"
    if not ps1.exists():
        ps1 = ROOT / "scripts" / "restart_device.ps1"
    try:
        r = subprocess.run(["powershell", "-ExecutionPolicy", "Bypass", "-File", str(ps1)],
                           capture_output=True, text=True, errors="replace", timeout=60)
        if r.returncode != 0:
            return f"reset rc={r.returncode}: {(r.stdout + r.stderr).strip()[-160:]}"
        return r.stdout.strip().replace("\n", " ")
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError) as e:
        return f"win reset failed: {e}"


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="UGen300 health watchdog")
    ap.add_argument("--interval", type=_positive_float, default=60.0, help="seconds between checks (> 0)")
    ap.add_argument("--health-url", help="ugen300 server base URL; while its /health answers 200, "
                                         "probe and USB restart are skipped")
    ap.add_argument("--api-key", help="Bearer key for --health-url (env fallback: UGEN_API_KEY)")
    ap.add_argument("--max-restarts", type=int, default=0, help="give up after N failed restarts (0 = unlimited)")
    ap.add_argument("--max-backoff", type=float, default=30.0, help="backoff cap in seconds (default 30)")
    ap.add_argument("--once", action="store_true")
    return ap


def main():
    ap = build_parser()
    a = ap.parse_args()
    api_key = a.api_key or os.environ.get("UGEN_API_KEY") or None
    fails = 0  # consecutive failed restarts -> exponential backoff, --max-restarts
    while True:
        try:
            served = False
            if a.health_url:
                ok, det = check_health(a.health_url, api_key)
                if ok:
                    log(f"OK (server) {det} — skipping probe/restart")
                    served = True
                    fails = 0
                else:
                    log(f"health check failed ({det}); falling back to the module probe")
            if not served:
                lock = RestartLock(RESTART_LOCK)
                if not lock.acquire():
                    log("skip: USB restart already in progress elsewhere (restart lock held)")
                else:
                    # 8-D06: the lock is HELD across probe()+restart() — no TOCTOU
                    try:
                        free, det = check_lock()
                        if not free:
                            log("skip: module busy (lock held)")
                        else:
                            ok, det = probe()
                            if ok:
                                log(f"OK {det}")
                                fails = 0
                            else:
                                fails += 1
                                log(f"FAIL {det} -> restart (#{fails}): {restart()}")
                                time.sleep(6)
                                ok2, det2 = probe()
                                log(f"after restart: {'OK' if ok2 else 'FAIL'} {det2}")
                                if ok2:
                                    fails = 0
                                elif 0 < a.max_restarts <= fails:
                                    log(f"--max-restarts {a.max_restarts} reached — giving up")
                                    return
                    finally:
                        lock.release()
        except Exception as e:  # noqa: BLE001 — keep watchdog alive across transient failures
            log(f"ERROR in watchdog loop: {type(e).__name__}: {e}")
        if a.once:
            break
        time.sleep(backoff_delay(fails, a.max_backoff) if fails else a.interval)


if __name__ == "__main__":
    main()
