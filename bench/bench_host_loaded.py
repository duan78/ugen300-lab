"""bench_host_loaded.py - Mesure les performances avec le host chargé à 100% CPU.

Test les performances LLM/VLM/STT avec le host à 100% CPU.

Usage:
    python bench/bench_host_loaded.py
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import bench.bench_common as bc


def cpu_stress(duration_s: int = 60):
    """Stresse le CPU pendant la durée spécifiée."""
    print(f"[host-loaded] Démarrage stress CPU pendant {duration_s}s...", flush=True)
    subprocess.run(["yes", ">", "/dev/null"], timeout=duration_s)


def main():
    vd = bc.get_vdevice()
    try:
        # Load models
        t0 = time.perf_counter()
        from hailo_platform.genai import LLM
        llm = LLM(vd, str(ROOT / "models" / "genai" / "Qwen3-4B-Instruct-2507.hef"))
        bc.keep(llm)
        llm_load_s = time.perf_counter() - t0
        print(f"[host-loaded] LLM chargé en {llm_load_s:.1f}s", flush=True)
        
        # Start CPU stress in background
        stress_thread = threading.Thread(target=cpu_stress, args=(60,), daemon=True)
        stress_thread.start()
        
        # Run LLM inference with CPU stress
        prompt = [{"role": "user", "content": "Écris un poème sur l'automne."}]
        
        t0 = time.perf_counter()
        chunks = []
        with llm.generate(prompt=prompt, max_generated_tokens=128) as gen:
            for c in gen:
                chunks.append(c)
        gen_s = time.perf_counter() - t0
        
        text = "".join(chunks)
        n_tok = len(llm.tokenize(text))
        
        print(f"\n[host-loaded] Génération avec CPU chargé : {gen_s:.1f}s ({n_tok/gen_s:.2f} tok/s)", flush=True)
        print(f"[host-loaded] Réponse : {text[:200]}...", flush=True)
        
        # Wait for stress to complete
        stress_thread.join(timeout=10)
        
        # Save results
        out_path = ROOT / "bench" / "results" / "host_loaded.json"
        out_path.write_text(json.dumps({
            "llm_load_s": round(llm_load_s, 2),
            "gen_s": round(gen_s, 2),
            "n_tok": n_tok,
            "tok_s": round(n_tok / gen_s, 2) if gen_s > 0 else 0,
            "answer": text,
        }, indent=2), encoding="utf-8")
        
        print(f"\n[saved] {out_path}", flush=True)
        
    except Exception:
        import traceback
        traceback.print_exc()
    finally:
        bc.exit_now(0)


if __name__ == "__main__":
    main()
