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

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
RESULTS = ROOT / "bench" / "results"
AUDIO = ROOT / "bench" / "audio"

# Must be set before the VDevice is created; large models take a while in configure().
os.environ.setdefault("HAILO_REQUEST_TIMEOUT_SECONDS", "120")

from hailo_platform import VDevice  # noqa: E402

_KEEP = []
_VDEVICE = None


def get_vdevice(retries=30, delay=3.0):
    """Process-wide VDevice singleton (retries while the device re-enumerates)."""
    global _VDEVICE
    if _VDEVICE is None:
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


def exit_now(code=0):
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
    """Record a failed benchmark instead of aborting the whole suite."""
    save(name, [{"model": Path(model).stem, "status": "error", "error": str(error)[:500]}])


def host_info():
    info = {"python": sys.version.split()[0], "os": f"{platform.system()} {platform.release()} {platform.version()}"}
    try:
        ps = ("Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name; "
              "[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB); "
              "(Get-CimInstance Win32_ComputerSystem).Model")
        out = subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                             capture_output=True, text=True, timeout=30).stdout.split("\n")
        info["cpu"] = out[0].strip()
        info["ram_gb"] = out[1].strip()
        info["machine"] = out[2].strip()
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
