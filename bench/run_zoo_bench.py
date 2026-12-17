#!/usr/bin/env python3
"""Run bench_vision.py sequentially on all HEFs in models/zoo_bench/ not yet benchmarked."""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ZOO_DIR = ROOT / "models/zoo_bench"
RES_DIR = ROOT / "bench/results"
PY = sys.executable

hefs = sorted(ZOO_DIR.glob("*.hef"))
print(f"[zoo-bench] {len(hefs)} HEFs in {ZOO_DIR}", flush=True)
t_all = time.perf_counter()

ok = 0
err = 0
skip = 0
def restart_device():
    subprocess.run(["powershell", "-ExecutionPolicy", "Bypass", "-File", str(ROOT / "scripts" / "restart_device.ps1")],
                   capture_output=True, text=True, timeout=60)
    time.sleep(5)


def run_one(hef, out_json):
    try:
        p = subprocess.run(
            [PY, str(ROOT / "bench/bench_vision.py"), str(hef), "--frames", "60", "--warmup", "10"],
            capture_output=True, text=True, timeout=240,
        )
        rc, txt = p.returncode, p.stdout + "\n" + p.stderr
    except subprocess.TimeoutExpired:
        rc, txt = -9, "TIMEOUT"
    good = rc == 0 and out_json.exists() and '"status": "ok"' in out_json.read_text(errors="ignore")
    return good, [ln for ln in txt.splitlines() if ln.strip()][-3:]


for idx, hef in enumerate(hefs, 1):
    out_json = RES_DIR / f"vision_{hef.stem}.json"
    if out_json.exists() and '"status": "ok"' in out_json.read_text(errors="ignore"):
        skip += 1
        continue
    t0 = time.perf_counter()
    good, last_line = run_one(hef, out_json)
    if not good:
        # A crashing HEF can wedge the module (HAILO_COMMUNICATION_CLOSED): reset USB, retry once.
        restart_device()
        good, last_line = run_one(hef, out_json)
        if not good:
            restart_device()
    dt = time.perf_counter() - t0
    if good:
        ok += 1
        print(f"  [{idx:02d}/{len(hefs)} OK  {dt:4.1f}s] {last_line[-1] if last_line else hef.stem}", flush=True)
    else:
        err += 1
        print(f"  [{idx:02d}/{len(hefs)} ERR {dt:4.1f}s] {hef.stem}: {' | '.join(last_line)}", flush=True)

print(f"[zoo-bench] DONE in {time.perf_counter()-t_all:.1f}s | ok={ok} skip={skip} err={err}", flush=True)
