#!/usr/bin/env python3
"""Run bench_vision.py sequentially on all HEFs in models/zoo_bench/ not yet benchmarked."""
import os
import subprocess
import sys
import time
from pathlib import Path

import bench_common as bc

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


def lock_is_free():
    """True when no other process holds bench/.LOCK. A child that merely timed out waiting for
    the lock must NEVER trigger a USB reset under whoever legitimately owns the module."""
    lock_path = ROOT / "bench" / ".LOCK"
    if not lock_path.exists():
        return True
    fh = open(lock_path, "a+")
    try:
        if os.name == "nt":
            import msvcrt
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        return True
    except OSError:
        return False
    finally:
        fh.close()


def restart_device():
    """Software USB reset (Windows only — Linux resets via scripts/linux/recover_ugen300.sh)."""
    if os.name != "nt":
        print("  [zoo-bench] USB reset skipped (not Windows); use scripts/linux/recover_ugen300.sh", flush=True)
        return
    subprocess.run(["powershell", "-ExecutionPolicy", "Bypass", "-File", str(ROOT / "scripts" / "restart_device.ps1")],
                   capture_output=True, text=True, timeout=60)
    time.sleep(5)


def run_one(hef, out_json):
    try:
        p = subprocess.run(
            [PY, str(ROOT / "bench/bench_vision.py"), str(hef), "--frames", "60", "--warmup", "10"],
            capture_output=True, text=True, timeout=240, encoding="utf-8", errors="replace",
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
        # Only when the lock is free — a held lock means someone else is using the module.
        if not lock_is_free():
            err += 1
            print(f"  [{idx:02d}/{len(hefs)} SKIP-ERR {time.perf_counter()-t0:4.1f}s] {hef.stem}: "
                  f"bench/.LOCK held by another process — no USB reset", flush=True)
            bc.fail("vision", str(hef), "skipped: device lock held by another process")
            continue
        restart_device()
        good, last_line = run_one(hef, out_json)
        if not good:
            restart_device()
            bc.fail("vision", str(hef), " | ".join(last_line))  # record so future sweeps don't retry forever
    dt = time.perf_counter() - t0
    if good:
        ok += 1
        print(f"  [{idx:02d}/{len(hefs)} OK  {dt:4.1f}s] {last_line[-1] if last_line else hef.stem}", flush=True)
    else:
        err += 1
        print(f"  [{idx:02d}/{len(hefs)} ERR {dt:4.1f}s] {hef.stem}: {' | '.join(last_line)}", flush=True)

print(f"[zoo-bench] DONE in {time.perf_counter()-t_all:.1f}s | ok={ok} skip={skip} err={err}", flush=True)
