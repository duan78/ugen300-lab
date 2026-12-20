"""bench_power_llm.py - Mesure la puissance pendant l'inférence LLM.

Utilise turbostat pour mesurer la consommation électrique du CPU
pendant les inférences LLM sur le module UGen300.

Usage:
    python bench/bench_power_llm.py
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import bench.bench_common as bc

PROMPT = [{"role": "user", "content": "Write a detailed technical report about edge AI accelerators."}]


def run_turbostat(duration_s: int = 30):
    """Lance turbostat pendant la durée spécifiée et retourne la sortie."""
    try:
        # turbostat avec interval de 1 seconde
        result = subprocess.run(
            ["turbostat", "--interval", "1", "--add", "pwr"],
            capture_output=True,
            text=True,
            timeout=duration_s + 5
        )
        return result.stdout
    except subprocess.TimeoutExpired:
        return None
    except Exception as e:
        print(f"[power] Erreur turbostat: {e}", flush=True)
        return None


def measure_power_during_inference(llm, prompt, duration_s: int = 30):
    """Mesure la puissance pendant l'inférence LLM."""
    import subprocess
    import threading
    
    power_data = []
    stop_event = threading.Event()
    
    def run_turbostat():
        try:
            # turbostat avec interval de 1 seconde
            result = subprocess.run(
                ["turbostat", "--interval", "1"],
                capture_output=True,
                text=True,
                timeout=duration_s + 5
            )
            power_data.append(result.stdout)
        except subprocess.TimeoutExpired:
            pass
        except Exception as e:
            print(f"[power] Erreur turbostat: {e}", flush=True)
    
    # Lance turbostat en arrière-plan
    turbostat_thread = threading.Thread(target=run_turbostat)
    turbostat_thread.daemon = True
    turbostat_thread.start()
    
    # Effectue l'inférence
    t0 = time.perf_counter()
    chunks = []
    with llm.generate(prompt=prompt, max_generated_tokens=256, do_sample=False) as gen:
        for c in gen:
            chunks.append(c)
    gen_s = time.perf_counter() - t0
    
    text = "".join(chunks)
    n_tok = len(llm.tokenize(text))
    
    # Attend que turbostat se termine
    turbostat_thread.join(timeout=10)
    
    return {
        "gen_s": round(gen_s, 2),
        "n_tok": n_tok,
        "tok_s": round(n_tok / gen_s, 2) if gen_s > 0 else 0,
        "turbostat_output": power_data[0] if power_data else None,
    }


def main():
    from hailo_platform.genai import LLM
    
    vd = bc.get_vdevice()
    try:
        t0 = time.perf_counter()
        llm = LLM(vd, str(ROOT / "models" / "genai" / "Qwen3-4B-Instruct-2507.hef"))
        bc.keep(llm)
        load_s = time.perf_counter() - t0
        print(f"[power] LLM chargé en {load_s:.1f}s", flush=True)
        
        # Mesure pendant l'inférence
        print("\n[power] Mesure de puissance pendant l'inférence...", flush=True)
        result = measure_power_during_inference(llm, PROMPT, duration_s=30)
        
        print(f"[power] Génération: {result['gen_s']}s ({result['tok_s']} tok/s)", flush=True)
        print(f"[power] Tokens: {result['n_tok']}", flush=True)
        
        if result["turbostat_output"]:
            print(f"[power] turbostat output (extrait):")
            print(result["turbostat_output"][:500])
        
        out_path = ROOT / "bench" / "results" / "power_llm.json"
        out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"[saved] {out_path}", flush=True)
        
    except Exception:
        import traceback
        traceback.print_exc()
    finally:
        bc.exit_now(0)


if __name__ == "__main__":
    main()
