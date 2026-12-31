"""bench_multiprocess_linux.py - M3 (NEXT_WORKSTREAMS): multi-process sharing on Linux 5.5.0.

Spawns N child processes that each open their OWN VDevice and run a squeezenet loop,
with UGEN_GROUP_ID=SHARED (+ UGEN_NO_LOCK=1 in the children, the parent owns nothing).
Windows result for reference: SHARED rejected (HailoRTInvalidOperationException) and a
second default-mode process kills the first — this bench settles the Linux claim
"4 procs = 1681 fps" found in the delegation guide.

Scenarios: 1 proc default (baseline), 2 procs SHARED, 4 procs SHARED.
Output: bench/results/multiprocess_group_id_linux.json
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import bench.bench_common as bc  # noqa: E402

RES = ROOT / "bench" / "results"
HEF = ROOT / "models" / "zoo_bench" / "squeezenet_v1.1.hef"
DURATION_S = 8.0

CHILD = r"""
import json, os, sys, time
os.environ.setdefault('HAILO_REQUEST_TIMEOUT_SECONDS', '120')
import numpy as np
from hailo_platform import VDevice, FormatType
from hailo_platform.pyhailort import _pyhailort
params = _pyhailort.VDeviceParams.default()
gid = os.environ.get('UGEN_GROUP_ID')
if gid:
    params.group_id = gid
t_open0 = time.perf_counter()
vd = VDevice(params)
open_s = time.perf_counter() - t_open0
im = vd.create_infer_model(sys.argv[1])
im.input().set_format_type(FormatType.UINT8)
im.output().set_format_type(FormatType.FLOAT32)
cm = im.configure()
b = cm.create_bindings()
b.input().set_buffer(np.zeros(tuple(im.input().shape), np.uint8))
out = np.empty(tuple(im.output().shape), np.float32)
b.output().set_buffer(out)
cm.run([b], 10000)  # warm-up
n = 0
t0 = time.perf_counter()
dur = float(sys.argv[2])
while time.perf_counter() - t0 < dur:
    cm.run([b], 10000)
    n += 1
fps = n / (time.perf_counter() - t0)
print("CHILD " + json.dumps({"pid": os.getpid(), "open_s": round(open_s, 2), "fps": round(fps, 1), "ok": True}), flush=True)
import os as _os
_os._exit(0)
"""


def run_scenario(label: str, n_procs: int, group_id: str | None) -> list[dict]:
    env = os.environ.copy()
    env["HAILO_REQUEST_TIMEOUT_SECONDS"] = "120"
    env["UGEN_NO_LOCK"] = "1"
    if group_id:
        env["UGEN_GROUP_ID"] = group_id
    else:
        env.pop("UGEN_GROUP_ID", None)
    procs = [subprocess.Popen([sys.executable, "-c", CHILD, str(HEF), str(DURATION_S)],
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              text=True, env=env) for _ in range(n_procs)]
    rows = []
    for p in procs:
        try:
            out, err = p.communicate(timeout=DURATION_S + 60)
        except subprocess.TimeoutExpired:
            p.kill()
            out, err = p.communicate()
            rows.append({"mode": group_id or "default", "pid": p.pid, "ok": False,
                         "error": "timeout"})
            continue
        child = None
        for line in (out or "").splitlines():
            if line.startswith("CHILD "):
                child = json.loads(line[6:])
        if child:
            child["mode"] = group_id or "default"
            rows.append(child)
        else:
            rows.append({"mode": group_id or "default", "pid": p.pid, "ok": False,
                         "error": (err or out or "")[-300:]})
    print(f"[m3] {label}: " + json.dumps(rows), flush=True)
    return rows


def main() -> None:
    rows: dict[str, list] = {}
    rows["A_single_default"] = run_scenario("1 proc default", 1, None)
    rows["C_two_shared_group_id"] = run_scenario("2 procs SHARED", 2, "SHARED")
    rows["G_four_group_id_no_service"] = run_scenario("4 procs SHARED", 4, "SHARED")

    out = {"status": "ok", "hef": HEF.name, "duration_s": DURATION_S,
           "hailo_rt": "5.5.0", "host": bc.host_info(), "scenarios": rows,
           "note": "children open their own VDevice (UGEN_NO_LOCK=1, UGEN_GROUP_ID=SHARED); "
                   "Windows reference: SHARED rejected, 2nd default process kills the 1st"}
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "multiprocess_group_id_linux.json").write_text(json.dumps(out, indent=2),
                                                          encoding="utf-8")
    print(f"[m3] saved {RES / 'multiprocess_group_id_linux.json'}", flush=True)
    bc.exit_now()


if __name__ == "__main__":
    main()
