"""bench_ttft_cold_warm.py - Mesure TTFT (Time To First Token) froid vs chaud.

Compare le TTFT après :
- 30 min d'inactivité (cold)
- back-to-back (warm)

Usage:
    python bench/bench_ttft_cold_warm.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import bench.bench_common as bc

PROMPT = [{"role": "user", "content": "Write a detailed technical report about edge AI accelerators."}]


def measure_ttft(llm, prompt, max_tokens=128):
    """Mesure le TTFT pour une génération."""
    t0 = time.perf_counter()
    first_token_time = None
    chunks = []
    with llm.generate(prompt=prompt, max_generated_tokens=max_tokens, do_sample=False) as gen:
        for i, chunk in enumerate(gen):
            if i == 0:
                first_token_time = time.perf_counter() - t0
            chunks.append(chunk)
    return first_token_time, len(chunks)


def main():
    from hailo_platform.genai import LLM
    
    vd = bc.get_vdevice()
    try:
        t0 = time.perf_counter()
        llm = LLM(vd, str(ROOT / "models" / "genai" / "Qwen3-4B-Instruct-2507.hef"))
        bc.keep(llm)
        load_s = time.perf_counter() - t0
        print(f"[ttft] LLM chargé en {load_s:.1f}s", flush=True)
        
        results = {
            "model": "Qwen3-4B-Instruct-2507.hef",
            "load_s": round(load_s, 2),
            "cold": [],
            "warm": [],
        }
        
        # Test cold (après inactivité)
        print("\n[ttft] Test COLD (après inactivité)...", flush=True)
        print("[ttft] Attente 30 secondes pour simuler l'inactivité...", flush=True)
        time.sleep(30)
        
        for i in range(3):
            ttft, n_tok = measure_ttft(llm, PROMPT)
            results["cold"].append({
                "trial": i + 1,
                "ttft_s": round(ttft, 3),
                "n_tok": n_tok,
            })
            print(f"[ttft] Cold trial {i+1}: TTFT={ttft:.3f}s ({n_tok} tok)", flush=True)
        
        # Test warm (back-to-back)
        print("\n[ttft] Test WARM (back-to-back)...", flush=True)
        for i in range(3):
            ttft, n_tok = measure_ttft(llm, PROMPT)
            results["warm"].append({
                "trial": i + 1,
                "ttft_s": round(ttft, 3),
                "n_tok": n_tok,
            })
            print(f"[ttft] Warm trial {i+1}: TTFT={ttft:.3f}s ({n_tok} tok)", flush=True)
        
        # Calculer les moyennes
        cold_ttfts = [x["ttft_s"] for x in results["cold"]]
        warm_ttfts = [x["ttft_s"] for x in results["warm"]]
        results["cold_avg"] = round(sum(cold_ttfts) / len(cold_ttfts), 3)
        results["warm_avg"] = round(sum(warm_ttfts) / len(warm_ttfts), 3)
        results["speedup"] = round(results["cold_avg"] / results["warm_avg"], 2)
        
        print(f"\n[ttft] Résultats:", flush=True)
        print(f"[ttft] Cold avg: {results['cold_avg']}s", flush=True)
        print(f"[ttft] Warm avg: {results['warm_avg']}s", flush=True)
        print(f"[ttft] Speedup: {results['speedup']}x", flush=True)
        
        out_path = ROOT / "bench" / "results" / "ttft_cold_warm.json"
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"[saved] {out_path}", flush=True)
        
    except Exception:
        import traceback
        traceback.print_exc()
    finally:
        bc.exit_now(0)


if __name__ == "__main__":
    main()
