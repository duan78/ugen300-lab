"""bench_thermal_soak.py - sustained-load soak test (AUDIT §6 / §17, challenge #14).

Runs yolov8n in a deep async pipeline continuously for --minutes, sampling throughput every
10 s and, when the runtime exposes it, the chip temperature
(physical_device.control.get_chip_temperature()). The forum reports an irreversible
throughput drop (125 -> 41 fps) within minutes on USB (thread 19218) and throttling ~75 C:
this checks both on the UGen300.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import bench.bench_common as bc  # noqa: E402
from hailo_platform import FormatType  # noqa: E402


def temp_reader(vd):
    try:
        devs = vd.get_physical_devices()
        bc.keep(devs)  # the physical device wrapper must stay alive, else "device has been released"
        ctrl = devs[0].control
        bc.keep(ctrl)
        t = ctrl.get_chip_temperature()
        desc = {a: getattr(t, a) for a in dir(t) if not a.startswith("_")}
        return lambda: ctrl.get_chip_temperature(), f"control.get_chip_temperature OK {desc}"
    except Exception as e:  # noqa: BLE001
        return None, f"temperature unavailable: {type(e).__name__}: {e}"[:200]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=15)
    ap.add_argument("--model", default="yolov8n")
    a = ap.parse_args()
    vd = bc.get_vdevice()
    out = {"model": a.model, "minutes": a.minutes, "samples": []}
    try:
        rd, note = temp_reader(vd)
        print(f"[soak] {note}", flush=True)
        p = ROOT / "models" / "zoo_bench" / f"{a.model}.hef"
        if not p.exists():
            p = ROOT / "models" / "vision" / f"{a.model}.hef"
        m = vd.create_infer_model(str(p))
        m.input().set_format_type(FormatType.UINT8)
        for o in m.outputs:
            o.set_format_type(FormatType.FLOAT32)
        cm = m.configure()
        bc.keep(m, cm)
        pool = []
        for _ in range(16):
            b = cm.create_bindings()
            b.input().set_buffer(np.random.randint(0, 255, m.input().shape, dtype=np.uint8))
            for o in m.outputs:
                b.output(o.name).set_buffer(np.empty(o.shape, np.float32))
            pool.append(b)
        bc.keep(pool)
        samples, q = [], collections.deque()
        t_end = time.time() + a.minutes * 60
        k = n_win = 0
        t_win = time.perf_counter()
        t0 = time.perf_counter()
        while time.time() < t_end:
            while len(q) < 8:
                cm.wait_for_async_ready(timeout_ms=10000)
                q.append(cm.run_async([pool[k % 16]], lambda completion_info: None))
                k += 1
            q.popleft().wait(10000)
            n_win += 1
            if time.perf_counter() - t_win >= 10.0:
                el = time.perf_counter() - t_win
                s = {"t_s": round(time.perf_counter() - t0, 1), "fps": round(n_win / el, 1)}
                if rd:
                    try:
                        tv = rd()
                        s["temp"] = [round(float(getattr(tv, x)), 1) for x in ("ts0_temperature", "ts1_temperature") if hasattr(tv, x)] or str(tv)
                    except Exception as e:  # noqa: BLE001
                        s["temp_err"] = str(e)[:80]
                samples.append(s)
                print(f"[soak] {s}", flush=True)
                n_win, t_win = 0, time.perf_counter()
        while q:
            q.popleft().wait(10000)
        fps = [s["fps"] for s in samples]
        k3 = max(1, len(fps) // 3)
        out = {"model": a.model, "minutes": a.minutes, "temperature_source": note, "samples": samples,
               "fps_first_third": round(float(np.mean(fps[:k3])), 1), "fps_last_third": round(float(np.mean(fps[-k3:])), 1),
               "drift_pct": round(100 * (np.mean(fps[-k3:]) / np.mean(fps[:k3]) - 1), 2), "fps_min": min(fps), "fps_max": max(fps)}
        print(json.dumps({k: v for k, v in out.items() if k != "samples"}), flush=True)
    except Exception:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        out = {"model": a.model, "minutes": a.minutes, "status": "error", "samples": samples}
    finally:
        # persist whatever was collected, even after a mid-soak error (was: write inside try)
        try:
            (ROOT / "bench" / "results" / "thermal_soak.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        except Exception as e:  # noqa: BLE001
            print(f"[soak] save failed: {e}", flush=True)
        bc.exit_now()


if __name__ == "__main__":
    main()
