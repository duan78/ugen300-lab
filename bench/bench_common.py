"""
bench_common.py - shared helpers for the UGen300 benchmark suite.

The device is opened once per process and never released explicitly: on Windows the
HailoRT destructors can fail on USB and drop the device (see the ASUS demos), so every
benchmark ends with exit_now(), which skips Python teardown.
"""
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
RESULTS = ROOT / "bench" / "results"
AUDIO = ROOT / "bench" / "audio"

# Must be set before the VDevice is created; large models take a while in configure().
os.environ.setdefault("HAILO_REQUEST_TIMEOUT_SECONDS", "120")

from hailo_platform import VDevice  # noqa: E402

_KEEP = []
_VDEVICE = None
_LOCK_FH = None
LOCK_PATH = ROOT / "bench" / ".LOCK"


def acquire_device_lock(timeout_s=None):
    """Exclusive inter-process lock on the module (bench/.LOCK).

    Only one host process may drive the UGen300 at a time (a second process makes the
    first one fail with HAILO_TIMEOUT / COMMUNICATION_CLOSED). The OS releases the lock
    when the process dies, including on os._exit(). Disable with UGEN_NO_LOCK=1.
    """
    global _LOCK_FH
    if _LOCK_FH is not None or os.environ.get("UGEN_NO_LOCK") == "1":
        return
    if timeout_s is None:
        timeout_s = float(os.environ.get("UGEN_LOCK_TIMEOUT", "900"))
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    fh = open(LOCK_PATH, "a+")
    t0 = time.time()
    warned = False
    while True:
        try:
            if os.name == "nt":
                import msvcrt
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except OSError:
            if time.time() - t0 > timeout_s:
                raise RuntimeError(f"UGen300 busy: lock {LOCK_PATH} held by another process")
            if not warned:
                print(f"[lock] module busy, waiting for {LOCK_PATH} ...", flush=True)
                warned = True
            time.sleep(2.0)
    _LOCK_FH = fh
    _KEEP.append(fh)


def get_vdevice(retries=30, delay=3.0):
    """Process-wide VDevice singleton (retries while the device re-enumerates)."""
    global _VDEVICE
    if _VDEVICE is None:
        acquire_device_lock()
        from hailo_platform import VDevice
        from hailo_platform.pyhailort import _pyhailort
        # The ASUS demos' sessions all ran with ROUND_ROBIN scheduling (their
        # hailort.log); with the NONE default the sessions die at open on this
        # device, so always pass the default params (scheduling_algorithm=1).
        params = _pyhailort.VDeviceParams.default()
        last = None
        for i in range(retries):
            try:
                _VDEVICE = VDevice(params)
                _KEEP.append(_VDEVICE)
                break
            except Exception as e:  # noqa: BLE001
                last = e
                print(f"[vdevice] not ready ({i + 1}/{retries}): {e}", flush=True)
                time.sleep(delay)
        if _VDEVICE is None:
            raise last
    return _VDEVICE


def keep(*objs):
    _KEEP.extend(objs)


# Set by fail(): lets exit_now() return 1 without every script tracking its own rc.
_FAILED = False


def exit_now(code=None):
    """Terminate the process immediately (no HailoRT destructor teardown).

    Called without an explicit code, exits 1 if any fail() happened in this process,
    else 0 — so `finally: bc.exit_now()` never masks a failed run.
    """
    if code is None:
        code = 1 if _FAILED else 0
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    except Exception:  # noqa: BLE001
        pass
    os._exit(code)


def summarize(values):
    """Mean / median / p95 / min / max of a list of floats."""
    if not values:
        return {}
    s = sorted(values)
    k = max(0, min(len(s) - 1, round(0.95 * (len(s) - 1))))
    return {
        "n": len(s),
        "mean": statistics.fmean(s),
        "median": statistics.median(s),
        "p95": s[k],
        "min": s[0],
        "max": s[-1],
    }


def save(name, rows):
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / f"{name}.json"
    out.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[saved] {out}", flush=True)


def fail(name, model, error):
    """Record a failed benchmark instead of aborting the whole suite.

    If `name` is a bare category prefix ("vision", "llm", "vlm", "stt"), append the
    model stem so concurrent/sequential failures never overwrite each other.
    Marks the process failed: a later exit_now() without code returns 1.
    """
    global _FAILED
    _FAILED = True
    stem = Path(model).stem
    out_name = name if stem in name else f"{name}_{stem}"
    save(out_name, [{"model": stem, "status": "error", "error": str(error)[:500]}])


# --- shared measurement conventions (the single source of truth for every bench script) ---

def normalize_text(text):
    """Canonical WER normalisation: NFKD-fold accents, lowercase, keep alphanumerics + ' - .

    Used by every STT bench so WERs are comparable across scripts (the old per-script
    NFD-strip/apostrophe-deleting variants produced four different WER scales).
    """
    import unicodedata
    text = "".join(c for c in unicodedata.normalize("NFKD", (text or "").lower()) if not unicodedata.combining(c))
    return " ".join("".join(c for c in text if c.isalnum() or c in " '-").split())


def wer(ref, hyp):
    """Word error rate on normalize_text()-ed words (Levenshtein / reference length)."""
    r, h = normalize_text(ref).split(), normalize_text(hyp).split()
    d = np.arange(len(h) + 1)
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(prev + (r[i - 1] != h[j - 1]), d[j] + 1, d[j - 1] + 1)
            prev, d[j] = d[j], cur
    return d[len(h)] / max(1, len(r))


def decode_tok_s(n_chunks, t_first, t_end, end_status=None):
    """Decode tokens/s with the shared convention: the prefill chunk is excluded
    ((n-1) / decode_time). When the generation was cut by max_tokens, HailoRT appends
    one recovery chunk (e.g. <|eot_id|>) — pass end_status to subtract it as well."""
    if t_first is None or t_end <= t_first:
        return 0.0
    n = n_chunks
    if end_status == "MAX_TOKENS_REACHED":
        n -= 1
    return round((n - 1) / (t_end - t_first), 2) if n > 1 else 0.0


def telemetry(vdevice=None):
    """Return live SoC telemetry (RAM, NNC/CPU util, temps, clock) or {} if unavailable."""
    vd = vdevice or _VDEVICE
    if vd is None:
        return {}
    out = {}
    try:
        devs = vd.get_physical_devices()
        if not devs:
            return out
        keep(devs)
        ctrl = devs[0].control
        keep(ctrl)
        try:
            st = ctrl.query_performance_stats(100)
            out["ram_used_mb"] = round(st.ram_size_used / 1024.0, 1)
            out["ram_total_mb"] = round(st.ram_size_total / 1024.0, 1)
            out["nnc_util_pct"] = round(float(st.nnc_utilization), 1)
            out["cpu_util_pct"] = round(float(st.cpu_utilization), 1)
        except Exception:  # noqa: BLE001
            pass
        try:
            t = ctrl.get_chip_temperature()
            out["temp_ts0_c"] = round(float(t.ts0_temperature), 1)
            out["temp_ts1_c"] = round(float(t.ts1_temperature), 1)
        except Exception:  # noqa: BLE001
            pass
        try:
            from hailo_platform.pyhailort import _pyhailort
            out["nnc_mhz"] = int(ctrl.get_current_clock_frequency(_pyhailort.ClockDomain.NNC))
        except Exception:  # noqa: BLE001
            pass
    except Exception:  # noqa: BLE001
        pass
    return out


def host_info():
    info = {"python": sys.version.split()[0], "os": f"{platform.system()} {platform.release()} {platform.version()}"}
    try:
        if os.name == "nt":
            ps = ("Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name; "
                  "[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB); "
                  "(Get-CimInstance Win32_ComputerSystem).Model")
            out = subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                                 capture_output=True, text=True, timeout=30).stdout.split("\n")
            info["cpu"] = out[0].strip()
            info["ram_gb"] = out[1].strip()
            info["machine"] = out[2].strip()
        else:
            cpu = platform.processor() or ""
            if Path("/proc/cpuinfo").exists():
                for line in Path("/proc/cpuinfo").read_text(errors="ignore").splitlines():
                    if line.startswith("model name"):
                        cpu = line.split(":", 1)[1].strip()
                        break
            info["cpu"] = cpu
            if Path("/proc/meminfo").exists():
                for line in Path("/proc/meminfo").read_text(errors="ignore").splitlines():
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        info["ram_gb"] = str(round(kb / (1024 * 1024)))
                        break
            info["machine"] = platform.node()
    except Exception as e:  # noqa: BLE001
        info["error"] = str(e)
    # No hailortcli here: its clean session close wedges the module.
    info["module"] = "non interrogé (hailortcli volontairement non utilisé)"
    try:
        import hailo_platform
        info["hailort_python"] = getattr(hailo_platform, "__version__", "?")
    except Exception:  # noqa: BLE001
        pass
    return info
