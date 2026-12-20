"""bench_thermal_genai.py - sustained GenAI soak: LLM decode throughput + chip temperature.

GenAI counterpart of bench_thermal_soak.py (which soaks vision): runs one LLM .hef
(default Qwen3-4B-Instruct-2507) in continuous back-to-back generations for --minutes,
counting streamed tokens and sampling every --sample-s seconds:
  - tok/s in the window (streamed chunks; ~decode tok/s, prefill is 1 chunk/session)
  - chip temperature via physical_device.control.get_chip_temperature()
  - sessions completed / errors

Detects GenAI throttling (tok/s drift first third vs last third) over the long run -
the vision soak does not exercise the LLM/NPU decode path at all.

Usage: python bench_thermal_genai.py [--minutes 30] [--model Qwen3-4B-Instruct-2507.hef]
                                     [--max-tokens 256] [--sample-s 10]
Result: bench/results/thermal_genai.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import bench.bench_common as bc  # noqa: E402

# Short prompt, long generation: keeps the session in decode (the thermal-heavy path).
PROMPT = ("Write a very detailed technical report about edge AI accelerators. "
          "Cover architecture, memory bandwidth, thermal design and use cases in depth.")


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
    ap.add_argument("--minutes", type=float, default=30)
    ap.add_argument("--model", default="Qwen3-4B-Instruct-2507.hef")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--sample-s", type=float, default=10.0)
    a = ap.parse_args()

    hef = ROOT / "models" / "genai" / a.model
    if not hef.exists():
        raise SystemExit(f"HEF not found: {hef}")

    vd = bc.get_vdevice()
    try:
        rd, note = temp_reader(vd)
        print(f"[genai-soak] {note}", flush=True)

        from hailo_platform.genai import LLM
        t0 = time.perf_counter()
        llm = LLM(vd, str(hef))
        bc.keep(llm)
        print(f"[genai-soak] {a.model} loaded in {time.perf_counter() - t0:.1f}s "
              f"(max_context={llm.max_context_capacity()})", flush=True)
        prompt = [{"role": "user", "content": PROMPT}]

        samples = []
        t_end = time.time() + a.minutes * 60
        t_win = time.perf_counter()
        t_start = t_win
        n_win = 0          # chunks streamed in current window
        sess_done = 0
        sess_err = 0
        while time.time() < t_end:
            try:
                llm.clear_context()
                with llm.generate(prompt=prompt, max_generated_tokens=a.max_tokens,
                                  do_sample=False) as gen:
                    for _tok in gen:
                        n_win += 1
                        now = time.perf_counter()
                        if now - t_win >= a.sample_s:
                            s = {"t_s": round(now - t_start, 1),
                                 "tok_s": round(n_win / (now - t_win), 2)}
                            if rd:
                                try:
                                    tv = rd()
                                    s["temp"] = [round(float(getattr(tv, x)), 1)
                                                 for x in ("ts0_temperature", "ts1_temperature")
                                                 if hasattr(tv, x)] or str(tv)
                                except Exception as e:  # noqa: BLE001
                                    s["temp_err"] = str(e)[:80]
                            samples.append(s)
                            print(f"[genai-soak] {s} sessions={sess_done} err={sess_err}", flush=True)
                            n_win, t_win = 0, time.perf_counter()
                        if time.time() >= t_end:
                            break
                sess_done += 1
            except Exception as e:  # noqa: BLE001
                sess_err += 1
                print(f"[genai-soak] session error ({type(e).__name__}: {e}); continuing", flush=True)
                if time.time() >= t_end:
                    break

        # drift on windowed tok/s
        toks = [s["tok_s"] for s in samples]
        k3 = max(1, len(toks) // 3)
        temps = [t for s in samples for t in s.get("temp", [])]
        out = {
            "model": a.model, "minutes": a.minutes, "max_generated_tokens": a.max_tokens,
            "sample_s": a.sample_s, "temperature_source": note,
            "sessions_completed": sess_done, "session_errors": sess_err,
            "samples": samples,
            "tok_s_first_third": round(float(np.mean(toks[:k3])), 2) if toks else 0,
            "tok_s_last_third": round(float(np.mean(toks[-k3:])), 2) if toks else 0,
            "drift_pct": round(100 * (np.mean(toks[-k3:]) / np.mean(toks[:k3]) - 1), 2) if toks else 0,
            "tok_s_min": min(toks) if toks else 0, "tok_s_max": max(toks) if toks else 0,
            "temp_first_third": round(float(np.mean(temps[:k3 * 2])), 1) if temps else None,
            "temp_last_third": round(float(np.mean(temps[-k3 * 2:])), 1) if temps else None,
            "temp_max": max(temps) if temps else None,
        }
        print(json.dumps({k: v for k, v in out.items() if k != "samples"}), flush=True)
        (ROOT / "bench" / "results" / "thermal_genai.json").write_text(
            json.dumps(out, indent=2), encoding="utf-8")
        print(f"[saved] {ROOT / 'bench' / 'results' / 'thermal_genai.json'}", flush=True)
    except Exception:  # noqa: BLE001
        import traceback
        traceback.print_exc()
    finally:
        bc.exit_now(0)


if __name__ == "__main__":
    main()
