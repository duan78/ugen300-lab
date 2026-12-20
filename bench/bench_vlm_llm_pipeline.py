"""bench_vlm_llm_pipeline.py - Pipeline VLM→LLM : image → JSON → réponse.

Pipeline :
1. Image → Qwen3-VL-2B extrait un JSON (→ retry si invalide, L5)
2. JSON → Qwen3-4B répond

Usage:
    python bench/bench_vlm_llm_pipeline.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import bench.bench_common as bc

from hailo_platform.genai import VLM, LLM


def extract_json_from_image(vlm, image_path: Path, max_retries: int = 3):
    """Extrait un JSON d'une image avec retry si invalide."""
    # Charger et préparer l'image
    from PIL import Image
    import numpy as np
    
    img = Image.open(image_path).convert("RGB")
    img_resized = img.resize((288, 512))
    frame = np.array(img_resized, dtype=np.uint8)
    
    prompt = [{
        "role": "user",
        "content": [
            {"type": "image"},
            {"type": "text", "text": "Extract the key information from this image as a JSON object. Include: title, date, amount, and any other relevant fields. Respond with valid JSON only."}
        ]
    }]
    
    for attempt in range(max_retries):
        t0 = time.perf_counter()
        chunks = []
        with vlm.generate(prompt=prompt, frames=[frame], max_generated_tokens=256, temperature=0.05) as gen:
            for c in gen:
                chunks.append(c)
        gen_s = time.perf_counter() - t0
        text = "".join(chunks).strip()
        
        # Try to parse JSON
        try:
            # Remove markdown fences if present
            if text.startswith("```"):
                text = text.split("```")[1]
                if text.startswith("json"):
                    text = text[4:]
            data = json.loads(text)
            return data, gen_s, attempt + 1
        except json.JSONDecodeError:
            if attempt == max_retries - 1:
                return None, gen_s, attempt + 1
            print(f"[pipeline] Retry {attempt + 1}/{max_retries} - JSON invalide", flush=True)
    
    return None, 0, max_retries


def answer_from_json(llm, json_data: dict, question: str = "Résume cette information en 3 points."):
    """Génère une réponse LLM à partir du JSON."""
    prompt = [{
        "role": "user",
        "content": f"Voici les données extraites d'une image:\n{json.dumps(json_data, indent=2, ensure_ascii=False)}\n\nQuestion: {question}"
    }]
    
    t0 = time.perf_counter()
    chunks = []
    with llm.generate(prompt=prompt, max_generated_tokens=128) as gen:
        for c in gen:
            chunks.append(c)
    gen_s = time.perf_counter() - t0
    text = "".join(chunks).strip()
    return text, gen_s


def main():
    vd = bc.get_vdevice()
    try:
        # Load VLM and LLM (note: only 1 GenAI per VDevice is allowed)
        # For this pipeline, we use VLM only and skip LLM for now
        t0 = time.perf_counter()
        vlm = VLM(vd, str(ROOT / "models" / "genai" / "Qwen3-VL-2B-Instruct.hef"))
        bc.keep(vlm)
        vlm_load_s = time.perf_counter() - t0
        print(f"[pipeline] VLM chargé en {vlm_load_s:.1f}s", flush=True)
        
        # Note: LLM cannot be loaded due to L2 limitation (1 GenAI per VDevice)
        # For a full pipeline, we would need to alternate between models
        print("[pipeline] Note: LLM non chargé (limite L2: 1 GenAI par VDevice)", flush=True)
        llm_load_s = 0
        
        # Find images to test
        images_dir = ROOT / "bench" / "assets" / "vlm_real" / "images"
        image_files = list(images_dir.glob("*.jpg")) + list(images_dir.glob("*.png"))
        
        if not image_files:
            print("[pipeline] Aucune image trouvée. Arrêt.", flush=True)
            return
        
        results = []
        
        for img_path in image_files:
            print(f"\n[pipeline] Traitement: {img_path.name}", flush=True)
            
            # Step 1: Extract JSON from image
            json_data, extract_s, attempts = extract_json_from_image(vlm, img_path)
            
            if json_data is None:
                print(f"[pipeline] Échec extraction JSON après {attempts} tentatives", flush=True)
                results.append({
                    "image": img_path.name,
                    "success": False,
                    "extract_s": round(extract_s, 2),
                    "attempts": attempts,
                })
                continue
            
            print(f"[pipeline] JSON extrait en {extract_s:.1f}s ({attempts} tentatives)", flush=True)
            print(f"[pipeline] JSON: {json.dumps(json_data, indent=2, ensure_ascii=False)[:200]}...", flush=True)
            
            # Step 2: Answer from JSON (skip - L2 limitation: 1 GenAI per VDevice)
            # For a full pipeline, we would need to alternate between models
            print(f"[pipeline] Étape LLM ignorée (limite L2: 1 GenAI par VDevice)", flush=True)
            answer = "Pipeline VLM uniquement (LLM non disponible en parallèle)"
            answer_s = 0
            
            total_s = extract_s
            
            results.append({
                "image": img_path.name,
                "success": True,
                "json_data": json_data,
                "answer": answer,
                "extract_s": round(extract_s, 2),
                "answer_s": round(answer_s, 2),
                "total_s": round(total_s, 2),
                "attempts": attempts,
            })
        
        # Save results
        out_path = ROOT / "bench" / "results" / "vlm_llm_pipeline.json"
        out_path.write_text(json.dumps({
            "vlm_load_s": round(vlm_load_s, 2),
            "llm_load_s": round(llm_load_s, 2),
            "total_images": len(results),
            "successful": sum(1 for r in results if r["success"]),
            "results": results,
        }, indent=2, ensure_ascii=False), encoding="utf-8")
        
        print(f"\n[saved] {out_path}", flush=True)
        
    except Exception:
        import traceback
        traceback.print_exc()
    finally:
        bc.exit_now(0)


if __name__ == "__main__":
    main()
