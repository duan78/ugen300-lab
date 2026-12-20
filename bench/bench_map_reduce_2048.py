"""bench_map_reduce_2048.py - Map-reduce pour dépasser le cap de contexte 2048.

Pipeline :
1. Découper le document en chunks
2. Résumer chaque chunk avec LLM 1.5B (map)
3. Fusionner les résumés avec Qwen3-4B (reduce)

Usage:
    python bench/bench_map_reduce_2048.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import bench.bench_common as bc

from hailo_platform.genai import LLM


def chunk_text(text: str, max_chars: int = 1500) -> list[str]:
    """Découpe le texte en chunks de taille maximale."""
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        # Essayer de couper à une frontière de phrase
        if end < len(text):
            # Chercher la dernière ponctuation avant la fin
            for i in range(end, start, -1):
                if text[i] in ".!?":
                    end = i + 1
                    break
        chunks.append(text[start:end].strip())
        start = end
    return chunks


def summarize_chunk(llm, chunk: str, max_tokens: int = 64) -> tuple[str, float]:
    """Résume un chunk avec le LLM."""
    prompt = [{
        "role": "user",
        "content": f"Résume ce texte en 2-3 phrases :\n\n{chunk}"
    }]
    
    t0 = time.perf_counter()
    chunks = []
    with llm.generate(prompt=prompt, max_generated_tokens=max_tokens) as gen:
        for c in gen:
            chunks.append(c)
    gen_s = time.perf_counter() - t0
    text = "".join(chunks).strip()
    return text, gen_s


def merge_summaries(llm, summaries: list[str], question: str = "Résume l'ensemble de ces informations en un paragraphe cohérent.") -> tuple[str, float]:
    """Fusionne les résumés avec le LLM."""
    combined = "\n\n".join(summaries)
    prompt = [{
        "role": "user",
        "content": f"Voici des résumés de différentes parties d'un document :\n\n{combined}\n\n{question}"
    }]
    
    t0 = time.perf_counter()
    chunks = []
    with llm.generate(prompt=prompt, max_generated_tokens=256) as gen:
        for c in gen:
            chunks.append(c)
    gen_s = time.perf_counter() - t0
    text = "".join(chunks).strip()
    return text, gen_s


def main():
    vd = bc.get_vdevice()
    try:
        # Load LLMs
        t0 = time.perf_counter()
        llm_small = LLM(vd, str(ROOT / "models" / "genai" / "Qwen2.5-1.5B-Instruct.hef"))
        bc.keep(llm_small)
        llm_small_load_s = time.perf_counter() - t0
        print(f"[map-reduce] LLM small chargé en {llm_small_load_s:.1f}s", flush=True)
        
        t0 = time.perf_counter()
        llm_large = LLM(vd, str(ROOT / "models" / "genai" / "Qwen3-4B-Instruct-2507.hef"))
        bc.keep(llm_large)
        llm_large_load_s = time.perf_counter() - t0
        print(f"[map-reduce] LLM large chargé en {llm_large_load_s:.1f}s", flush=True)
        
        # Test avec un document long
        # Pour l'instant, utilisons un texte synthétique
        sample_text = """
        L'intelligence artificielle représente une transformation majeure de notre société. 
        Les modèles de langage comme GPT, BERT, et T5 ont montré des capacités impressionnantes 
        dans la compréhension et la génération de texte. Ces modèles sont entraînés sur d'immenses 
        corpus de texte et peuvent effectuer une variété de tâches sans entraînement spécifique.
        
        L'edge AI, ou intelligence artificielle en périphérie, permet d'exécuter ces modèles 
        directement sur les appareils, sans dépendance au cloud. Cela offre plusieurs avantages : 
        latence réduite, confidentialité accrue, et fonctionnement hors ligne.
        
        Les accélérateurs comme Hailo-10H permettent d'exécuter ces modèles sur des appareils 
        embarqués avec une efficacité énergétique exceptionnelle. Le Hailo-10H offre 40 TOPS 
        en INT4, ce qui en fait l'un des accélérateurs les plus performants pour l'edge AI.
        
        Les applications de l'edge AI sont nombreuses : reconnaissance vocale, vision par ordinateur, 
        traitement du langage naturel, et bien d'autres. Ces applications permettent de créer des 
        produits plus intelligents et plus autonomes.
        
        Le futur de l'edge AI est prometteur, avec des capacités croissantes et une efficacité 
        énergétique toujours meilleure. Les accélérateurs comme le Hailo-10H joueront un rôle 
        crucial dans le développement de ces technologies.
        """ * 10  # Répéter pour créer un document plus long
        
        print(f"[map-reduce] Document de test : {len(sample_text)} caractères", flush=True)
        
        # Step 1: Chunk the text
        chunks = chunk_text(sample_text)
        print(f"[map-reduce] Découpé en {len(chunks)} chunks", flush=True)
        
        # Step 2: Summarize each chunk (map)
        t0 = time.perf_counter()
        summaries = []
        for i, chunk in enumerate(chunks):
            summary, chunk_s = summarize_chunk(llm_small, chunk)
            summaries.append(summary)
            print(f"[map-reduce] Chunk {i+1}/{len(chunks)} résumé en {chunk_s:.1f}s", flush=True)
        map_s = time.perf_counter() - t0
        
        # Step 3: Merge summaries (reduce)
        t0 = time.perf_counter()
        merged, reduce_s = merge_summaries(llm_large, summaries)
        print(f"[map-reduce] Résumés fusionnés en {reduce_s:.1f}s", flush=True)
        
        total_s = map_s + reduce_s
        print(f"\n[map-reduce] Total : {total_s:.1f}s", flush=True)
        print(f"[map-reduce] Résumé final : {merged[:300]}...", flush=True)
        
        # Save results
        out_path = ROOT / "bench" / "results" / "map_reduce_2048.json"
        out_path.write_text(json.dumps({
            "llm_small_load_s": round(llm_small_load_s, 2),
            "llm_large_load_s": round(llm_large_load_s, 2),
            "document_chars": len(sample_text),
            "n_chunks": len(chunks),
            "map_s": round(map_s, 2),
            "reduce_s": round(reduce_s, 2),
            "total_s": round(total_s, 2),
            "summaries": summaries,
            "merged_summary": merged,
        }, indent=2, ensure_ascii=False), encoding="utf-8")        
        print(f"\n[saved] {out_path}", flush=True)
        
    except Exception:
        import traceback
        traceback.print_exc()
    finally:
        bc.exit_now(0)


if __name__ == "__main__":
    main()
