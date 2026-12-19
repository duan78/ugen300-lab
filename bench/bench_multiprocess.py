"""bench_multiprocess.py - can two host processes share the UGen300? (AUDIT §4, challenge #5)

Historically on Windows only one process at a time could drive the module (a second
process wedges the first one). HailoRT exposes VDeviceParams.group_id +
multi_process_service for sharing via the hailort service; the forum reports
HAILO_INTERNAL_FAILURE(8) on Windows with HailoRT 4.23. This re-tests on 5.5.0.

Runs (each worker with UGEN_NO_LOCK=1 so our own lock does not serialize them):
  A) 1 worker alone (baseline fps)
  B) 2 workers in parallel, default params            (expected: failure/timeouts)
  C) 2 workers in parallel, group_id="SHARED" + multi_process_service=True
Each worker runs squeezenet_v1.1 sync for 8 s and reports fps / errors.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

WORKER = r"""
import os, sys, time, json
sys.path.insert(0, '.')
os.environ.setdefault('HAILO_REQUEST_TIMEOUT_SECONDS', '30')
import numpy as np
mode = sys.argv[1]
res = {'mode': mode, 'pid': os.getpid()}
try:
    from hailo_platform import VDevice, FormatType
    from hailo_platform.pyhailort import _pyhailort
    p = _pyhailort.VDeviceParams.default()
    if mode in ('shared', 'group'):
        p.group_id = 'SHARED'
    if mode == 'shared':
        try:
            p.multi_process_service = True
        except Exception as e:
            res['mps_err'] = str(e)
    t0 = time.perf_counter()
    vd = VDevice(p)
    res['open_s'] = round(time.perf_counter() - t0, 2)
    m = vd.create_infer_model('models/zoo_bench/squeezenet_v1.1.hef')
    m.input().set_format_type(FormatType.UINT8); m.output().set_format_type(FormatType.FLOAT32)
    cm = m.configure()
    out = np.empty(m.output().shape, np.float32)
    b = cm.create_bindings(output_buffers={m.output().name: out})
    b.input().set_buffer(np.zeros(m.input().shape, np.uint8))
    n, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < 8.0:
        cm.run([b], 10000); n += 1
    res['frames'] = n; res['fps'] = round(n / (time.perf_counter() - t0), 1); res['ok'] = True
except Exception as e:
    res['ok'] = False; res['error'] = f'{type(e).__name__}: {e}'[:300]
print('RES ' + json.dumps(res), flush=True)
sys.stdout.flush(); os._exit(0)
"""


def launch(mode):
    env = dict(os.environ, UGEN_NO_LOCK="1")
    return subprocess.Popen([sys.executable, "-c", WORKER, mode], cwd=str(ROOT), env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def collect(ps):
    out = []
    for p in ps:
        try:
            so, se = p.communicate(timeout=120)
        except subprocess.TimeoutExpired:
            p.kill()
            so, se = p.communicate()
        line = next((l for l in so.splitlines() if l.startswith("RES ")), None)
        out.append(json.loads(line[4:]) if line else {"ok": False, "error": (se or so)[-300:]})
    return out


def restart_device():
    if os.name == "nt":
        subprocess.run(["powershell", "-ExecutionPolicy", "Bypass", "-File", str(ROOT / "scripts" / "restart_device.ps1")],
                       capture_output=True, text=True, timeout=60)
        time.sleep(5)
    else:
        # Linux: the firmware flash reboots the module even from a wedged state (~3 min).
        # Requires the polkit rule scripts/linux/50-ugen300.rules for unattended runs.
        subprocess.run(["pkexec", "hailo_usb_loader", "fw-update"],
                       capture_output=True, text=True, timeout=420)
        time.sleep(30)


def main():
    sys.path.insert(0, str(ROOT))
    import bench.bench_common as bc
    bc.acquire_device_lock()  # hold the lock for the whole experiment (other benches wait)
    results = {}
    only_group = "--group-only" in sys.argv
    if not only_group:
        results["A_single_default"] = collect([launch("default")])
        print("A", results["A_single_default"], flush=True)
        results["B_two_default"] = collect([launch("default"), (time.sleep(1.0), launch("default"))[1]])
        print("B", results["B_two_default"], flush=True)
        restart_device()
        results["C_two_shared_group_id"] = collect([launch("shared"), (time.sleep(1.0), launch("shared"))[1]])
        print("C", results["C_two_shared_group_id"], flush=True)
        restart_device()
        results["D_single_shared"] = collect([launch("shared")])
        print("D", results["D_single_shared"], flush=True)
    else:
        prev = ROOT / "bench" / "results" / "multiprocess_group_id.json"
        if prev.exists():
            results = json.loads(prev.read_text(encoding="utf-8"))
    results["E_single_group_id_no_service"] = collect([launch("group")])
    print("E", results["E_single_group_id_no_service"], flush=True)
    results["F_two_group_id_no_service"] = collect([launch("group"), (time.sleep(1.0), launch("group"))[1]])
    print("F", results["F_two_group_id_no_service"], flush=True)
    results["G_four_group_id_no_service"] = collect([launch("group") for _ in range(4)])
    print("G", results["G_four_group_id_no_service"], flush=True)
    (ROOT / "bench" / "results" / "multiprocess_group_id.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    os._exit(0)


if __name__ == "__main__":
    main()
