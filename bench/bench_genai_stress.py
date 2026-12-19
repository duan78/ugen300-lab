"""bench_genai_stress.py - GenAI stability stress: N successive LLM requests, per-request metrics.

Runs --requests back-to-back generations on one LLM .hef (default Qwen3-4B-Instruct-2507),
KV cache cleared between requests, and records per request: TTFT, decode tok/s, output
tokens, wall time and chip temperature. Detects progressive degradation (KV/context leak,
DRAM fragmentation) by comparing the first/last quintiles and fitting a linear trend over
the request index. Complements bench_thermal_genai.py, which only windows the tok/s.

Usage: python bench_genai_stress.py [--requests 20] [--model Qwen3-4B-Instruct-2507.hef]
                                    [--max-tokens 256]
Result: bench/results/genai_stress_<model-stem>_<n>req.json  ("verdict": "stable" | "degraded")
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

PROMPT = ("Write a very detailed technical report about edge AI accelerators. "
          "Cover architecture, memory bandwidth, thermal design and use cases in depth.")
DEGRADE_RATIO = 0.95  # last-quintile tok/s below 95% of first quintile => degraded


def temp_reader(vd):
    try:
        devs = vd.get_physical_devices()
        bc.keep(devs)
        ctrl = devs[0].control
        bc.keep(ctrl)
        ctrl.get_chip_temperature()
        return lambda: ctrl.get_chip_temperature()
    except Exception:  # noqa: BLE001
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", type=int, default=20)
    ap.add_argument("--model", default="Qwen3-4B-Instruct-2507.hef")
    ap.add_argument("--max-tokens", type=int, default=256)
    a = ap.parse_args()

    hef = ROOT / "models" / "genai" / a.model
    if not hef.exists():
        raise SystemExit(f"HEF not found: {hef}")

    vd = bc.get_vdevice()
    try:
        rd = temp_reader(vd)
        from hailo_platform.genai import LLM
        t0 = time.perf_counter()
        llm = LLM(vd, str(hef))
        bc.keep(llm)
        print(f"[stress] {a.model} loaded in {time.perf_counter() - t0:.1f}s "
              f"(max_context={llm.max_context_capacity()})", flush=True)
        prompt = [{"role": "user", "content": PROMPT}]

        rows = []
        t_start = time.perf_counter()
        for i in range(1, a.requests + 1):
            llm.clear_context()
            r = {"request": i}
            try:
                ts = time.perf_counter()
                t_first = None
                n = 0
                with llm.generate(prompt=prompt, max_generated_tokens=a.max_tokens,
                                  do_sample=False) as gen:
                    for _tok in gen:
                        n += 1
                        if t_first is None:
                            t_first = time.perf_counter()
                te = time.perf_counter()
                r.update({
                    "status": "ok",
                    "output_tokens": n,
                    "ttft_s": round(t_first - ts, 3),
                    "decode_tok_s": round((n - 1) / (te - t_first), 3) if n > 1 else 0.0,
                    "tok_s_e2e": round(n / (te - ts), 3),
                    "total_s": round(te - ts, 2),
                })
            except Exception as e:  # noqa: BLE001
                r.update({"status": "error", "error": f"{type(e).__name__}: {e}"[:200]})
            if rd:
                try:
                    tv = rd()
                    r["temp"] = [round(float(getattr(tv, x)), 1)
                                 for x in ("ts0_temperature", "ts1_temperature") if hasattr(tv, x)]
                except Exception as e:  # noqa: BLE001
                    r["temp_err"] = str(e)[:80]
            rows.append(r)
            print(f"[stress] {r}", flush=True)

        oks = [r for r in rows if r["status"] == "ok"]
        toks = [r["decode_tok_s"] for r in oks]
        q = max(1, len(toks) // 5)
        first_q, last_q = float(np.mean(toks[:q])), float(np.mean(toks[-q:]))
        idx = np.arange(len(toks))
        slope = float(np.polyfit(idx, toks, 1)[0]) if len(toks) > 2 else 0.0
        ratio = last_q / first_q if first_q else 0.0
        temps = [t for r in oks for t in r.get("temp", [])]
        summary = {
            "model": a.model, "requests": a.requests, "ok": len(oks),
            "errors": a.requests - len(oks), "max_generated_tokens": a.max_tokens,
            "wall_s": round(time.perf_counter() - t_start, 1),
            "decode_tok_s_mean": round(float(np.mean(toks)), 3) if toks else 0,
            "decode_tok_s_std": round(float(np.std(toks)), 3) if toks else 0,
            "decode_tok_s_min": min(toks) if toks else 0,
            "decode_tok_s_max": max(toks) if toks else 0,
            "ttft_s_mean": round(float(np.mean([r["ttft_s"] for r in oks])), 3) if oks else 0,
            "first_quintile_tok_s": round(first_q, 3), "last_quintile_tok_s": round(last_q, 3),
            "degrade_ratio": round(ratio, 4),
            "slope_tok_s_per_request": round(slope, 5),
            "temp_start": temps[0] if temps else None, "temp_end": temps[-1] if temps else None,
            "temp_max": max(temps) if temps else None,
            "verdict": "stable" if ratio >= DEGRADE_RATIO else "degraded",
        }
        out = {"summary": summary, "rows": rows}
        print(json.dumps(summary), flush=True)
        stem = Path(a.model).stem
        dest = ROOT / "bench" / "results" / f"genai_stress_{stem}_{a.requests}req.json"
        dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"[saved] {dest}", flush=True)
    except Exception:  # noqa: BLE001
        import traceback
        traceback.print_exc()
    finally:
        bc.exit_now(0)


if __name__ == "__main__":
    main()
