"""serve_supervised.py - 4.3 (REMAINING_WORKSTREAMS): auto-restart wrapper for the UGen300
HTTP server. Runs `python -m ugen300.server` as a child and respawns it with exponential
backoff when it dies; on repeated early deaths it triggers the USB device restart (same
path as scripts/watchdog.py: scripts/windows/restart_device.ps1, needs elevation once)
before respawning.

8-D06 / 8-C07 hardening:
  - Windows: the child lives in a Job Object (JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE), so a
    launcher crash, a bare TerminateProcess or a logoff can no longer orphan the server
    and its NPU workers; the child is spawned with CREATE_NEW_PROCESS_GROUP so Ctrl+C
    reaches only this launcher.
  - /health is polled every --health-interval s; after --health-failures consecutive
    failures the server is considered wedged and restarted. --no-probe-chat disables the
    optional 4-token chat probe (on by default whenever the child has an API key or no
    auth) — the only detector of a wedged supervisor lock where /health still answers 200.
  - --api-key is extracted from the forwarded argv and passed to the child through the
    UGEN_API_KEY environment variable; the key is never printed (redacted as ***).
  - before every spawn the TCP port is probed; if it is already bound we exit with code 2
    (a port/config problem never justifies a USB reset); child rc==2 (argparse/config)
    never resets USB either and stops after 3 rapid failures.

This wrapper needs NO elevation and NO service install: run it instead of the server
(`python scripts/serve_supervised.py --model Llama3.2-1B-Instruct --port 8470 ...` — every
unknown flag is forwarded to `ugen300.server`). A scheduled-task/SYSTEM install stays
optional and is NOT required for the resilience to work.

Usage:
  python scripts/serve_supervised.py --model Llama3.2-1B-Instruct [server args...]
  python scripts/serve_supervised.py --help-supervisor   # this help, without forwarding

Supervisor-only flags (never forwarded): --health-interval --health-failures
--probe-chat/--no-probe-chat --probe-timeout --max-backoff --max-restarts
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EARLY_DEATH_S = 60.0          # a child that dies faster than this counts as "not healthy"
USB_RESTART_AFTER = 3         # consecutive early deaths before triggering the USB restart
CONFIG_FAIL_RC = 2            # child exit code for argparse/config errors: never reset USB
MAX_CONFIG_FAILS = 3          # rapid rc==2 failures before giving up
RESTART_LOCK = ROOT / "bench" / ".RESTART_LOCK"   # shared with scripts/watchdog.py
_JOBS: list[int] = []         # keep Job Object handles open: closing one kills the child


def log(msg: str) -> None:
    print(f"[supervisor {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def extract_api_key(argv: list[str]) -> tuple[str | None, list[str]]:
    """Pull `--api-key <v>` / `--api-key=<v>` out of the forwarded argv: the key travels
    to the child as UGEN_API_KEY (env), never as a command line any user can read."""
    key: str | None = None
    out: list[str] = []
    skip_next = False
    for tok in argv:
        if skip_next:
            key, skip_next = tok, False
            continue
        if tok == "--api-key":
            skip_next = True
            continue
        if tok.startswith("--api-key="):
            key = tok.split("=", 1)[1]
            continue
        out.append(tok)
    return key, out


def redact(text: str, secret: str | None) -> str:
    """Never let an API key reach the logs: mask the value after any --api-key flag and
    any literal occurrence of the UGEN_API_KEY value in the logged text."""
    masked = re.sub(r"(--api-key[= ])\S+", r"\1***", text)
    if secret:
        masked = masked.replace(secret, "***")
    return masked


def redact_argv(argv: list[str], secret: str | None) -> str:
    return redact(" ".join(str(a) for a in argv), secret)


def backoff_for(attempt: int, cap: float) -> float:
    """Exponential respawn delay: 1, 2, 4 ... capped at `cap` seconds."""
    return min(float(2 ** max(0, attempt - 1)), cap)


def port_in_use(port: int, host: str = "127.0.0.1", timeout_s: float = 1.0) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(timeout_s)
        return s.connect_ex((host, port)) == 0


def _arg_value(argv: list[str], flag: str) -> str | None:
    for i, tok in enumerate(argv):
        if tok == flag and i + 1 < len(argv):
            return argv[i + 1]
        if tok.startswith(flag + "="):
            return tok.split("=", 1)[1]
    return None


def _http_probe(url: str, method: str = "GET", body: dict | None = None,
                api_key: str | None = None, timeout_s: float = 5.0) -> tuple[int | None, str]:
    """One strictly bounded HTTP request — urllib with timeout so the supervisor can
    never wedge on a stuck server."""
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return resp.status, resp.read().decode("utf-8", "replace")[:200]
    except urllib.error.HTTPError as e:
        return e.code, f"HTTP {e.code}"
    except Exception as e:  # noqa: BLE001 — URLError, socket.timeout, ConnectionError...
        return None, f"{type(e).__name__}: {e}"


def chat_healthy(url: str, api_key: str | None, timeout_s: float) -> bool:
    """4-token chat — the only probe that sees a wedged supervisor lock (/health keeps
    answering 200 while the worker holds it). Bounded, so it cannot wedge the launcher."""
    status, _ = _http_probe(url + "/v1/chat/completions", "POST",
                            {"max_tokens": 4, "messages": [{"role": "user", "content": "ping"}]},
                            api_key=api_key, timeout_s=timeout_s)
    return status == 200


def endpoint_healthy(url: str, api_key: str | None, probe_chat: bool,
                     probe_timeout_s: float) -> tuple[bool, str]:
    status, det = _http_probe(url + "/health", timeout_s=min(5.0, max(0.5, probe_timeout_s)))
    if status != 200:
        return False, f"/health: {det}"
    if probe_chat and not chat_healthy(url, api_key, max(0.5, probe_timeout_s)):
        return False, "/health ok but the 4-token chat probe timed out (wedged lock?)"
    return True, "ok"


def health_monitor(proc: subprocess.Popen, url: str, api_key: str | None, interval: float,
                   max_failures: int, probe_chat: bool, probe_timeout_s: float,
                   wedged: threading.Event, stop_evt: threading.Event) -> None:
    """Poll /health (+ optional chat probe); declare the server wedged after
    `max_failures` consecutive failures. Failures only count after the first success so
    the normal startup time never triggers a wedge restart (a child that dies during
    startup is handled by the process-exit path instead)."""
    seen_ok = False
    fails = 0
    while not stop_evt.wait(max(0.2, interval)):
        if proc.poll() is not None:
            return
        ok, det = endpoint_healthy(url, api_key, probe_chat, probe_timeout_s)
        if ok:
            seen_ok, fails = True, 0
        elif seen_ok:
            fails += 1
            if fails >= max(1, max_failures):
                log(f"health probe failed {fails}x in a row ({det}) -> server wedged")
                wedged.set()
                return


def _attach_job(proc: subprocess.Popen) -> None:
    """8-D06: put the child in a KILL_ON_JOB_CLOSE Job Object — the whole tree (server +
    NPU/STT workers) dies with this launcher even on a crash or a bare TerminateProcess."""
    if os.name != "nt":
        return
    import ctypes
    from ctypes import wintypes

    class IO_COUNTERS(ctypes.Structure):
        _fields_ = [(n, ctypes.c_ulonglong) for n in (
            "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
            "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

    class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_longlong),
            ("PerJobUserTimeLimit", ctypes.c_longlong),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),          # ULONG_PTR
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
            ("IoInfo", IO_COUNTERS),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    JobObjectExtendedLimitInformation = 9
    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
    k32 = ctypes.windll.kernel32
    k32.CreateJobObjectW.restype = wintypes.HANDLE
    k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    hjob = k32.CreateJobObjectW(None, None)
    if not hjob:
        log("CreateJobObjectW failed — orphan protection disabled")
        return
    info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
    info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not k32.SetInformationJobObject(hjob, JobObjectExtendedLimitInformation,
                                       ctypes.byref(info), ctypes.sizeof(info)):
        log("SetInformationJobObject failed — orphan protection disabled")
        return
    if not k32.AssignProcessToJobObject(hjob, wintypes.HANDLE(proc._handle)):
        log("AssignProcessToJobObject failed — orphan protection disabled")
        return
    _JOBS.append(hjob)  # handle intentionally never closed: close == kill the child tree


def _kill_process_tree(proc: subprocess.Popen) -> None:
    """Terminate the server child and any worker/STT subprocesses cleanly."""
    if proc.poll() is not None:
        return
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                capture_output=True, text=True, errors="replace", timeout=15,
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


def _acquire_restart_lock():
    """8-D06: coordinate with scripts/watchdog.py — only one process may reset the USB.
    Returns an open lock file handle (keep it while resetting) or None if held elsewhere."""
    try:
        RESTART_LOCK.parent.mkdir(parents=True, exist_ok=True)
        fh = open(RESTART_LOCK, "a+")
    except OSError:
        return None
    try:
        if os.name == "nt":
            import msvcrt
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return fh
    except OSError:
        fh.close()
        return None


def _release_restart_lock(fh) -> None:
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


def usb_restart() -> str:
    lock = _acquire_restart_lock()
    if lock is None:
        return f"skipped: USB restart already in progress elsewhere ({RESTART_LOCK.name} held)"
    try:
        return _usb_restart_locked()
    finally:
        _release_restart_lock(lock)


def _usb_restart_locked() -> str:
    # Step 1: non-elevated firmware reset works on BOTH Windows and Linux!
    try:
        fw = subprocess.run(
            ["hailortcli", "fw-control", "reset", "--reset-type", "reboot"],
            capture_output=True, text=True, errors="replace", timeout=60,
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
            r = subprocess.run(["bash", str(sh)], capture_output=True, text=True,
                               errors="replace", timeout=120)
            return (r.stdout + r.stderr).strip()[-200:] or "done"
        except (FileNotFoundError, subprocess.TimeoutExpired, OSError) as e:
            return f"linux reset failed: {e}"
    # 8-D06: prefer the scripts/windows variant — it matches BOTH USB product IDs
    ps1 = ROOT / "scripts" / "windows" / "restart_device.ps1"
    if not ps1.exists():
        ps1 = ROOT / "scripts" / "restart_device.ps1"
    if not ps1.exists():
        return f"skip ({ps1.name} missing)"
    try:
        r = subprocess.run(["powershell", "-ExecutionPolicy", "Bypass", "-File", str(ps1)],
                           capture_output=True, text=True, errors="replace", timeout=120)
        return (r.stdout + r.stderr).strip()[-200:] or "done"
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError) as e:
        return f"win reset failed: {e}"


def parse_supervisor_args(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--health-interval", type=float, default=5.0,
                    help="seconds between /health polls (default 5)")
    ap.add_argument("--health-failures", type=int, default=3,
                    help="consecutive failed polls before the server counts as wedged (default 3)")
    probe = ap.add_mutually_exclusive_group()
    probe.add_argument("--probe-chat", dest="probe_chat", action="store_true", default=None,
                       help="probe a 4-token chat with --probe-timeout (default: on)")
    probe.add_argument("--no-probe-chat", dest="probe_chat", action="store_false",
                       help="disable the chat probe (health-only monitoring)")
    ap.add_argument("--probe-timeout", type=float, default=20.0,
                    help="chat probe timeout in seconds (default 20)")
    ap.add_argument("--max-backoff", type=float, default=30.0,
                    help="respawn backoff cap in seconds (default 30)")
    ap.add_argument("--max-restarts", type=int, default=0,
                    help="give up after N consecutive early-death restarts (0 = unlimited)")
    return ap.parse_known_args(argv)


def main() -> None:
    argv = sys.argv[1:]
    if "--help-supervisor" in argv:
        print(__doc__)
        return
    opts, forwarded = parse_supervisor_args(argv)
    api_key, forwarded = extract_api_key(forwarded)   # never forwarded on the child argv
    port = int(_arg_value(forwarded, "--port") or 8470)
    host = _arg_value(forwarded, "--host") or "127.0.0.1"
    if host in ("0.0.0.0", "::", ""):
        host = "127.0.0.1"
    base = f"http://{host}:{port}"
    probe_chat = True if opts.probe_chat is None else opts.probe_chat  # on with key or no auth

    # R3: -P + explicit PYTHONPATH — the server child must not let the CWD shadow stdlib imports
    server_argv = [sys.executable, "-P", "-m", "ugen300.server"] + forwarded
    child_env = dict(os.environ)
    child_env["PYTHONPATH"] = str(ROOT) + (os.pathsep + child_env["PYTHONPATH"]
                                           if child_env.get("PYTHONPATH") else "")
    if api_key:
        child_env["UGEN_API_KEY"] = api_key
    popen_kw = {}
    if os.name == "nt":
        # 8-D06: Ctrl+C must reach only this launcher, never the server child
        popen_kw["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        popen_kw["start_new_session"] = True

    deaths = 0            # consecutive early deaths -> USB restart every USB_RESTART_AFTER
    restarts = 0          # consecutive early-death restarts -> --max-restarts
    cfg_fails = 0         # consecutive rc==2 exits: config/arg errors, never a USB reset
    backoff_n = 1
    stop_evt = threading.Event()

    def _on_sigterm(_signum, _frame) -> None:
        # 8-D06: async-signal-safe — only set a flag; the kill happens in the main loop
        stop_evt.set()

    try:
        signal.signal(signal.SIGTERM, _on_sigterm)
    except (ValueError, OSError):
        pass

    while not stop_evt.is_set():
        # 8-C07: probe the port BEFORE spawning — never reset USB for a port conflict
        if port_in_use(port, host):
            log(f"port {port}/{host} is already bound -> not starting a second server")
            sys.exit(2)
        log(f"starting server: {redact_argv(forwarded, api_key)}")
        t0 = time.perf_counter()
        proc = subprocess.Popen(server_argv, env=child_env, **popen_kw)
        _attach_job(proc)
        wedged = threading.Event()
        mon_stop = threading.Event()
        threading.Thread(
            target=health_monitor,
            args=(proc, base, api_key, opts.health_interval, opts.health_failures,
                  probe_chat, opts.probe_timeout, wedged, mon_stop),
            daemon=True,
        ).start()
        rc: int | None = None
        wedged_killed = False
        try:
            while True:
                try:
                    rc = proc.wait(timeout=0.5)
                    break
                except subprocess.TimeoutExpired:
                    pass
                if wedged.is_set():
                    log("terminating wedged server process tree")
                    _kill_process_tree(proc)
                    try:
                        proc.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                    rc = proc.returncode
                    wedged_killed = True
                    break
                if stop_evt.is_set():
                    log("stop requested — terminating server process tree")
                    _kill_process_tree(proc)
                    return
        except KeyboardInterrupt:
            log("KeyboardInterrupt — terminating server process tree")
            _kill_process_tree(proc)
            return
        finally:
            mon_stop.set()
        dt = time.perf_counter() - t0
        log(f"server exited rc={rc} after {dt:.0f}s")
        if stop_evt.is_set():
            return
        if rc == CONFIG_FAIL_RC and not wedged_killed:
            # argparse / --config errors: the problem is on our side, no USB reset
            cfg_fails += 1
            if cfg_fails >= MAX_CONFIG_FAILS:
                log(f"{cfg_fails} rapid config/arg failures -> giving up (no USB reset)")
                sys.exit(CONFIG_FAIL_RC)
            if stop_evt.wait(1.0):
                return
            continue
        if wedged_killed:
            # a wedge is never a USB problem: respawn, and give up only at --max-restarts
            restarts += 1
            deaths = cfg_fails = 0
            backoff_n = 1
            if opts.max_restarts > 0 and restarts >= opts.max_restarts:
                log(f"{restarts} consecutive restarts -> --max-restarts reached, giving up")
                sys.exit(1)
        elif dt >= EARLY_DEATH_S:
            deaths = restarts = cfg_fails = 0  # a healthy run resets everything
            backoff_n = 1
        else:
            deaths += 1
            restarts += 1
            if deaths % USB_RESTART_AFTER == 0:
                log(f"{deaths} consecutive early deaths -> USB device restart: {usb_restart()}")
                if stop_evt.wait(5.0):
                    return
            if opts.max_restarts > 0 and restarts >= opts.max_restarts:
                log(f"{restarts} consecutive restarts -> --max-restarts reached, giving up")
                sys.exit(1)
        if stop_evt.wait(backoff_for(backoff_n, opts.max_backoff)):
            return
        backoff_n += 1


if __name__ == "__main__":
    main()
