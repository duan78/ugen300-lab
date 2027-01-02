"""preflight.py - 5-second health check before any UGen300 benchmark (AMELIORATIONS §0/§1).

Checks (no device session is opened unless --probe):
  a) USB 3 Link Power Management + USB selective suspend = 0 (AC and DC) via powercfg
  b) hailo_usb_service present / running
  c) module present on USB (VID_0B05 PID_1D6F) and its PnP status
  d) bench/.LOCK free (no other process drives the module)
  e) HailoRT bin dir on PATH, hailo_platform importable + version
  f) host-minimal budget: free host RAM >= 2 GB, logical CPU count reported
  g) --probe: open the VDevice and run one tiny inference (squeezenet_v1.1, ~2 ms)

Usage: python bench/preflight.py [--probe] [--json]
Exit code 0 = all mandatory checks OK, 1 = at least one FAIL.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

USB_SUBGROUP = "2a737441-1930-4402-8d77-b2bebba308a3"
USB_SELECTIVE_SUSPEND = "48e6b7a6-50f5-4782-a5d4-53bb8f07e226"
USB3_LINK_PM = "d4e98f31-5ffe-4ce1-be31-1b38b384c009"


def ps(cmd: str, timeout=20) -> str:
    try:
        return subprocess.run(["powershell", "-NoProfile", "-Command", cmd], capture_output=True,
                              text=True, timeout=timeout).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"ERR {e}"


def powercfg_values(setting: str) -> dict:
    # /qh also shows hidden settings (USB 3 Link Power Management is hidden by default).
    # powercfg writes in the OEM code page (CP850 here): decode it explicitly, otherwise a UTF-8
    # default (PYTHONUTF8=1, Python 3.15+ on Windows) turns the NBSP before ':' into U+FFFD, the
    # regex below silently misses and the check reports a false FAIL.
    out = subprocess.run(["powercfg", "/qh", "SCHEME_CURRENT", USB_SUBGROUP, setting],
                         capture_output=True, text=True, timeout=15, errors="replace",
                         encoding="oem" if os.name == "nt" else None).stdout
    sep = r"[\s\ufffd]*"
    ac = re.search(r"(?:AC Power Setting Index|courant alternatif)" + sep + r":" + sep + r"0x([0-9a-fA-F]+)", out)
    dc = re.search(r"(?:DC Power Setting Index|courant continu)" + sep + r":" + sep + r"0x([0-9a-fA-F]+)", out)
    if ac and dc:
        return {"ac": int(ac.group(1), 16), "dc": int(dc.group(1), 16), "parsed": True}
    # 2.5 locale-proof fallback: the only 0x... tokens in /qh output are the two
    # "current AC/DC index" lines (possible values print as plain decimal), in AC-then-DC order.
    toks = re.findall(r"0x([0-9a-fA-F]+)", out)
    if len(toks) == 2:
        return {"ac": int(toks[0], 16), "dc": int(toks[1], 16), "parsed": True}
    return {"ac": None, "dc": None, "parsed": False}


def check_lock() -> tuple[bool, str]:
    lock = ROOT / "bench" / ".LOCK"
    if not lock.exists():
        return True, "absent (libre)"
    fh = None
    try:
        fh = open(lock, "a+")
        if os.name == "nt":
            import msvcrt
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        return True, "libre"
    except OSError:
        return False, "TENU par un autre processus"
    finally:
        if fh is not None:  # 8-D06: the "held" path leaked the handle before
            fh.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true", help="open the module and run one tiny inference")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()

    checks = []

    def add(name, ok, detail, mandatory=True):
        checks.append({"check": name, "ok": bool(ok), "mandatory": mandatory, "detail": detail})

    # a) power management (2.5: unparseable powercfg output is a WARN, not a false FAIL —
    #    the probe below is the authoritative device check)
    try:
        lpm = powercfg_values(USB3_LINK_PM)
        sus = powercfg_values(USB_SELECTIVE_SUSPEND)
        lpm_ok = lpm.get("parsed") and lpm["ac"] == 0 and lpm["dc"] in (0, None)
        add("USB3 Link Power Management = 0", lpm_ok,
            lpm if lpm.get("parsed") else f"sortie powercfg non analysable {lpm} (WARN si la sonde passe)",
            mandatory=bool(lpm.get("parsed")))
        sus_ok = sus.get("parsed") and sus["ac"] == 0 and sus["dc"] in (0, None)
        add("USB selective suspend = 0", sus_ok,
            sus if sus.get("parsed") else f"sortie powercfg non analysable {sus}", mandatory=False)
    except Exception as e:  # noqa: BLE001
        add("powercfg", False, str(e))

    # b) service
    svc = ps("$s = Get-Service -Name 'hailo*' -ErrorAction SilentlyContinue; "
             "$s | ForEach-Object { $_.Name + '=' + $_.Status + '/' + $_.StartType }")
    add("hailo service present", bool(svc) and "ERR" not in svc, svc or "aucun service hailo*", mandatory=False)

    # c) device present
    dev = ps("Get-PnpDevice -PresentOnly | Where-Object { $_.InstanceId -like 'USB\\VID_0B05&PID_1D6F*' } | "
             "ForEach-Object { $_.InstanceId + ' ' + $_.Status }")
    add("UGen300 present (USB VID_0B05 PID_1D6F)", "OK" in dev, dev or "absent")
    speed = ps("(Get-PnpDeviceProperty -InstanceId (Get-PnpDevice -PresentOnly | Where-Object { $_.InstanceId -like "
               "'USB\\VID_0B05&PID_1D6F*' } | Select-Object -First 1).InstanceId -KeyName "
               "'DEVPKEY_Device_LocationInfo' -ErrorAction SilentlyContinue).Data")
    add("USB location", True, speed or "?", mandatory=False)

    # d) lock
    ok, det = check_lock()
    add("bench/.LOCK libre", ok, det)

    # e) runtime
    on_path = any("hailort" in p.lower() for p in os.environ.get("PATH", "").split(os.pathsep))
    add("HailoRT bin dans le PATH", on_path, "oui" if on_path else "non (hailortcli absent du PATH)", mandatory=False)
    try:
        import hailo_platform
        add("hailo_platform importable", True, getattr(hailo_platform, "__version__", "?"))
    except Exception as e:  # noqa: BLE001
        add("hailo_platform importable", False, str(e))

    # f) host minimal budget
    free_gb = ps("[math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB, 2)")
    try:
        fg = float(free_gb.replace(",", "."))
    except ValueError:
        fg = -1
    add("RAM hote libre >= 2 Go (profil host minimal)", fg >= 2.0, f"{fg} Go libres")
    add("CPU logiques hote", True, os.cpu_count(), mandatory=False)

    # g) probe
    if a.probe:
        t0 = time.perf_counter()
        r = subprocess.run([sys.executable, "-c", PROBE], capture_output=True, text=True, timeout=120, cwd=str(ROOT))
        m = re.search(r"PROBE_OK ([0-9.]+)", r.stdout)
        add("probe inference (squeezenet_v1.1)", bool(m),
            f"{m.group(1)} ms, total {time.perf_counter() - t0:.1f}s" if m else (r.stdout + r.stderr)[-300:])

    fails = [c for c in checks if c["mandatory"] and not c["ok"]]
    if a.json:
        print(json.dumps({"ok": not fails, "checks": checks}, indent=2, ensure_ascii=False, default=str))
    else:
        for c in checks:
            tag = "OK  " if c["ok"] else ("FAIL" if c["mandatory"] else "WARN")
            print(f"[{tag}] {c['check']}: {c['detail']}")
        print("PREFLIGHT", "OK" if not fails else f"FAIL ({len(fails)})")
    sys.exit(0 if not fails else 1)


PROBE = r"""
import sys, time, numpy as np
sys.path.insert(0, '.')
import bench.bench_common as bc
from hailo_platform import FormatType
vd = bc.get_vdevice(retries=3, delay=2.0)
m = vd.create_infer_model('models/zoo_bench/squeezenet_v1.1.hef')
m.input().set_format_type(FormatType.UINT8); m.output().set_format_type(FormatType.FLOAT32)
cm = m.configure(); bc.keep(m, cm)
out = np.empty(m.output().shape, np.float32)
b = cm.create_bindings(output_buffers={m.output().name: out})
b.input().set_buffer(np.zeros(m.input().shape, np.uint8))
cm.run([b], 10000)
t = time.perf_counter(); cm.run([b], 10000)
print('PROBE_OK %.2f' % ((time.perf_counter() - t) * 1000), flush=True)
bc.exit_now()
"""

if __name__ == "__main__":
    main()
