"""
bench_soak_power.py - Long-duration 600 MHz soak with power/thermal/DRAM telemetry.

Coral-methodology run: sustained load at the nominal NNC clock (600 MHz), sampled
every N seconds, watching for the forum-reported irreversible CMA degradation
(community.hailo.ai/t/19218: throughput falls monotonically, cma_alloc -EBUSY).

What it measures:
  - vision: async-16 pipeline fps on one model, plus per-sample temp ts0/ts1, SoC DRAM
    used, NNC utilization, current clock, and (Linux only) on-chip power via
    ctrl.power_measurement() -> img/s/W at the end;
  - optional LLM phase (--llm <hef>): periodic decode tok/s -> tok/s/W on Linux.

Drift detection: fps over the last third vs first third (a monotonic fall with flat
temperature = the CMA bug signature; a rise with temperature = normal thermal state).
"""
import argparse
import collections
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys_path = str(ROOT / "bench")
if sys_path not in sys.path:
    sys.path.insert(0, sys_path)
import bench_common as bc  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=30)
    ap.add_argument("--model", default="yolov8n", help="vision HEF stem under models/zoo_bench or models/vision")
    ap.add_argument("--llm", default="", help="optional GenAI HEF for a tok/s phase (1 GenAI max per VDevice)")
    ap.add_argument("--sample-s", type=float, default=10.0)
    ap.add_argument("--clock", type=int, default=600, help="NNC MHz to pin during the soak")
    ap.add_argument("--restore-clock", action="store_true", help="restore the default nominal clock at exit")
    a = ap.parse_args()

    dev = bc_import_ugen()
    ctrl = None
    vd = dev.vdevice
    devs = vd.get_physical_devices()
    if devs:
        ctrl = devs[0].control
        bc.keep(devs, ctrl)

    from hailo_platform.pyhailort import _pyhailort

    NNC = _pyhailort.ClockDomain.NNC
    default_mhz = ctrl.get_default_nominal_clock_frequency(NNC) if ctrl else None
    if ctrl and a.clock:
        ctrl.set_nominal_clock_frequency(NNC, a.clock)
    pin_mhz = ctrl.get_nominal_clock_frequency(NNC) if ctrl else None
    print(f"[soak] pinned NNC {pin_mhz} MHz (default {default_mhz}) for {a.minutes} min", flush=True)

    # power path: Linux-only in practice (Windows USB firmware returns HAILO_OPEN_FILE_FAILURE)
    power_ok = False
    if ctrl:
        try:
            ctrl.power_measurement()
            power_ok = True
            print("[soak] on-chip power_measurement available (Linux path)", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[soak] power_measurement unavailable here ({str(e)[:80]}) — telemetry-only soak", flush=True)

    out = {"minutes": a.minutes, "model": a.model, "clock_mhz": pin_mhz, "default_mhz": default_mhz,
           "power_measurement": power_ok, "samples": []}
    try:
        # vision phase
        p = ROOT / "models" / "zoo_bench" / f"{a.model}.hef"
        if not p.exists():
            p = ROOT / "models" / "vision" / f"{a.model}.hef"
        if not p.exists():
            raise FileNotFoundError(f"model HEF not found: {a.model}")
        im = vd.create_infer_model(str(p))
        im.input().set_format_type(_fmt_uint8())
        for o in im.outputs:
            o.set_format_type(_fmt_f32())
        cm = im.configure()
        bc.keep(im, cm)
        pool = []
        for _ in range(16):
            b = cm.create_bindings()
            b.input().set_buffer(np.random.randint(0, 255, im.input().shape, dtype=np.uint8))
            for o in im.outputs:
                b.output(o.name).set_buffer(np.empty(o.shape, np.float32))
            pool.append(b)
        bc.keep(pool)
        q = collections.deque()
        k = n_win = 0
        t_win = t0 = time.perf_counter()
        t_end = time.time() + a.minutes * 60
        llm_stats = []
        llm_engine = None
        if a.llm:
            from ugen300.llm import LLMEngine

            llm_engine = LLMEngine(ROOT / "models" / "genai" / a.llm, kv_cache=None)
            print(f"[soak] LLM {a.llm} loaded in {llm_engine.load_s:.1f}s (co-resident phase)", flush=True)
        next_llm = time.perf_counter() + 60.0
        while time.time() < t_end:
            while len(q) < 16:
                cm.wait_for_async_ready(timeout_ms=10000)
                q.append(cm.run_async([pool[k % 16]], lambda completion_info: None))
                k += 1
            q.popleft().wait(10000)
            n_win += 1
            if time.perf_counter() - t_win >= a.sample_s:
                el = time.perf_counter() - t_win
                s = {"t_s": round(time.perf_counter() - t0, 1), "fps": round(n_win / el, 1)}
                tel = dev.telemetry().to_dict()
                s.update({"temp": tel.get("temp_max_c"), "ddr_mb": tel.get("ram_used_mb"),
                          "nnc_util": tel.get("nnc_util_pct"), "mhz": tel.get("nnc_mhz")})
                if power_ok and ctrl:
                    try:
                        s["power_w"] = round(float(ctrl.power_measurement()), 2)
                    except Exception:  # noqa: BLE001
                        power_ok = False
                out["samples"].append(s)
                print(f"[soak] {s}", flush=True)
                n_win, t_win = 0, time.perf_counter()
                # optional LLM decode probe (brief, keeps the vision pipeline mostly loaded)
                if llm_engine and time.perf_counter() >= next_llm:
                    next_llm = time.perf_counter() + 120.0
                    t1 = time.perf_counter()
                    tf = None
                    n = 0
                    for c in llm_engine.stream([{"role": "user", "content": "List 10 numbers."}],
                                               max_tokens=32, temperature=0.0):
                        if tf is None:
                            tf = time.perf_counter()
                        n += 1
                    dt = time.perf_counter() - tf if tf else 0
                    tps = (n - 1) / dt if dt > 0 else 0.0
                    row = {"t_s": s["t_s"], "tok_s": round(tps, 2)}
                    if power_ok and ctrl:
                        try:
                            row["power_w"] = round(float(ctrl.power_measurement()), 2)
                        except Exception:  # noqa: BLE001
                            pass
                    llm_stats.append(row)
                    print(f"[soak][llm] {row}", flush=True)
        while q:
            q.popleft().wait(10000)
        fps = [s["fps"] for s in out["samples"]]
        if fps:
            k3 = max(1, len(fps) // 3)
            out["fps_first_third"] = round(float(np.mean(fps[:k3])), 1)
            out["fps_last_third"] = round(float(np.mean(fps[-k3:])), 1)
            out["drift_pct"] = round(100 * (out["fps_last_third"] / out["fps_first_third"] - 1), 2)
            out["fps_min"] = min(fps)
            out["fps_max"] = max(fps)
            temps = [s["temp"] for s in out["samples"] if s.get("temp") is not None]
            out["temp_max_c"] = max(temps) if temps else None
            if power_ok:
                pw = [s.get("power_w") for s in out["samples"] if s.get("power_w")]
                out["power_w_mean"] = round(float(np.mean(pw)), 2) if pw else None
                out["img_per_w"] = round(out["fps_last_third"] / out["power_w_mean"], 1) if pw else None
            out["cma_degradation_suspect"] = bool(
                out.get("drift_pct", 0) < -15 and (out.get("temp_max_c") or 0) < 60)
            out["llm_stats"] = llm_stats
        print("[soak] summary:", json.dumps({k: v for k, v in out.items() if k != "samples"}), flush=True)
    except Exception:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        out["status"] = "error"
    finally:
        bc.save("soak_power", [out])
        if ctrl and a.restore_clock and default_mhz:
            try:
                ctrl.set_nominal_clock_frequency(NNC, default_mhz)
                print(f"[soak] clock restored to default {default_mhz} MHz", flush=True)
            except Exception:  # noqa: BLE001
                pass
        bc.exit_now()


def bc_import_ugen():
    """ugen300 lives at the repo root; reuse its telemetry through a ugen300.device."""
    import sys as _s

    root = str(ROOT)
    if root not in _s.path:
        _s.path.insert(0, root)
    from ugen300.device import get_device

    return get_device()


def _fmt_uint8():
    from hailo_platform import FormatType

    return FormatType.UINT8


def _fmt_f32():
    from hailo_platform import FormatType

    return FormatType.FLOAT32


if __name__ == "__main__":
    main()
