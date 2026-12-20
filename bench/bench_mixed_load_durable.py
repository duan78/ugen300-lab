"""bench_mixed_load_durable.py - Charge mixte durable : alternance LLM↔STT↔vision.

Test de charge mixte pendant 1 heure avec alternance des tâches.

Usage:
    python bench/bench_mixed_load_durable.py --hours 1
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import bench.bench_common as bc

from hailo_platform.genai import LLM, VLM, Speech2Text, Speech2TextTask


def run_llm_task(llm, prompt: str, max_tokens: int = 64) -> float:
    """Exécute une tâche LLM et retourne le temps."""
    t0 = time.perf_counter()
    chunks = []
    with llm.generate(prompt=[{"role": "user", "content": prompt}], max_generated_tokens=max_tokens) as gen:
        for c in gen:
            chunks.append(c)
    return time.perf_counter() - t0


def run_vlm_task(vlm, image_path: Path, prompt: str = "Décris cette image.") -> float:
    """Exécute une tâche VLM et retourne le temps."""
    t0 = time.perf_counter()
    chunks = []
    with vlm.generate(prompt=[{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}],
                      frames=[image_path], max_generated_tokens=64) as gen:
        for c in gen:
            chunks.append(c)
    return time.perf_counter() - t0


def run_stt_task(stt, audio_path: Path) -> float:
    """Exécute une tâche STT et retourne le temps."""
    import numpy as np
    import wave
    
    with wave.open(str(audio_path), "rb") as w:
        audio = np.frombuffer(w.readframes(-1), dtype=np.int16).astype(np.float32) / 32768.0
        if w.getnchannels() > 1:
            audio = audio.reshape(-1, w.getnchannels()).mean(1)
    
    t0 = time.perf_counter()
    stt.generate_all_text(audio_data=audio.astype("<f4"), task=Speech2TextTask.TRANSCRIBE)
    return time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=1, help="Durée en heures")
    a = ap.parse_args()
    
    vd = bc.get_vdevice()
    try:
        # Load models
        t0 = time.perf_counter()
        llm = LLM(vd, str(ROOT / "models" / "genai" / "Qwen3-4B-Instruct-2507.hef"))
        bc.keep(llm)
        llm_load_s = time.perf_counter() - t0
        print(f"[mixed-load] LLM chargé en {llm_load_s:.1f}s", flush=True)
        
        t0 = time.perf_counter()
        vlm = VLM(vd, str(ROOT / "models" / "genai" / "Qwen3-VL-2B-Instruct.hef"))
        bc.keep(vlm)
        vlm_load_s = time.perf_counter() - t0
        print(f"[mixed-load] VLM chargé en {vlm_load_s:.1f}s", flush=True)
        
        t0 = time.perf_counter()
        stt = Speech2Text(vd, str(ROOT / "models" / "genai" / "Whisper-Small.hef"))
        bc.keep(stt)
        stt_load_s = time.perf_counter() - t0
        print(f"[mixed-load] STT chargé en {stt_load_s:.1f}s", flush=True)
        
        # Find test assets
        audio_files = list((ROOT / "bench" / "audio").glob("*.wav"))[:1]
        image_files = list((ROOT / "bench" / "assets" / "vlm_real" / "images").glob("*.jpg"))[:1]
        
        if not audio_files or not image_files:
            print("[mixed-load] Assets manquants. Arrêt.", flush=True)
            return
        
        audio_path = audio_files[0]
        image_path = image_files[0]
        
        # Run mixed load
        duration_s = a.hours * 3600
        t_start = time.perf_counter()
        t_end = t_start + duration_s
        
        stats = {"llm": [], "vlm": [], "stt": []}
        cycle = 0
        
        while time.perf_counter() < t_end:
            cycle += 1
            
            # LLM task
            llm_s = run_llm_task(llm, "Écris un poème sur l'automne.")
            stats["llm"].append(llm_s)
            
            # VLM task
            vlm_s = run_vlm_task(vlm, image_path)
            stats["vlm"].append(vlm_s)
            
            # STT task
            stt_s = run_stt_task(stt, audio_path)
            stats["stt"].append(stt_s)
            
            if cycle % 10 == 0:
                elapsed = time.perf_counter() - t_start
                print(f"[mixed-load] Cycle {cycle} - {elapsed:.0f}s écoulés", flush=True)
        
        total_s = time.perf_counter() - t_start
        
        # Summary
        print(f"\n[mixed-load] Résumé après {total_s:.0f}s ({cycle} cycles) :", flush=True)
        for task, times in stats.items():
            if times:
                print(f"  {task}: {len(times)} exécutions, moy {sum(times)/len(times):.2f}s", flush=True)
        
        # Save results
        out_path = ROOT / "bench" / "results" / "mixed_load_durable.json"
        out_path.write_text(json.dumps({
            "duration_s": round(total_s, 2),
            "cycles": cycle,
            "stats": {k: {"count": len(v), "mean_s": round(sum(v)/len(v), 2) if v else 0} for k, v in stats.items()},
        }, indent=2), encoding="utf-8")
        
        print(f"\n[saved] {out_path}", flush=True)
        
    except Exception:
        import traceback
        traceback.print_exc()
    finally:
        bc.exit_now(0)


if __name__ == "__main__":
    main()
