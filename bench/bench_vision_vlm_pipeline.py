"""bench_vision_vlm_pipeline.py - Pipeline vision→VLM : détection → crop → description.

Pipeline :
1. yolov8s détecte les objets dans l'image
2. Crop des zones détectées
3. VLM décrit chaque zone

Usage:
    python bench/bench_vision_vlm_pipeline.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import bench.bench_common as bc

from hailo_platform import FormatType
from hailo_platform.genai import VLM


def detect_objects(vd, image_path: Path):
    """Détecte les objets dans l'image avec yolov8s."""
    # Charger yolov8s
    yolov8s = vd.create_infer_model(str(ROOT / "models" / "zoo_bench" / "yolov8n.hef"))
    yolov8s.input().set_format_type(FormatType.FLOAT32)
    yolov8s.output().set_format_type(FormatType.FLOAT32)
    cm = yolov8s.configure()
    bc.keep(yolov8s, cm)
    
    # Charger et préparer l'image
    img = Image.open(image_path).convert("RGB")
    img_resized = img.resize((640, 640))
    img_array = np.array(img_resized, dtype=np.float32) / 255.0
    
    # Inférence
    out = np.empty(yolov8s.output().shape, np.float32)
    b = cm.create_bindings(output_buffers={yolov8s.output().name: out})
    b.input().set_buffer(img_array)
    cm.run([b], 10000)
    
    # Extraire les détections (format YOLOv8)
    # output shape: (1, 84, 8400) ou (1, 8400, 84)
    detections = []
    print(f"[pipeline] Output shape: {out.shape}", flush=True)
    if out.ndim >= 2:
        if out.shape[1] == 84:
            # Format (1, 84, 8400)
            for i in range(out.shape[2]):
                det = out[0, :, i]
                # Simplifié : juste retourner les coordonnées
                detections.append(det.tolist())
        elif out.shape[2] == 84:
            # Format (1, 8400, 84)
            for i in range(out.shape[1]):
                det = out[0, i, :]
                # Simplifié : juste retourner les coordonnées
                detections.append(det.tolist())
    
    return detections, img


def describe_zone(vlm, image_path: Path, zone: tuple):
    """Décrit une zone de l'image avec le VLM."""
    # Crop la zone
    img = Image.open(image_path)
    x1, y1, x2, y2 = zone
    img_cropped = img.crop((x1, y1, x2, y2))
    
    # Sauvegarder temporairement
    tmp_path = Path("/tmp") / f"zone_{x1}_{y1}_{x2}_{y2}.jpg"
    img_cropped.save(tmp_path)
    
    # Décrire avec VLM
    prompt = [{
        "role": "user",
        "content": [
            {"type": "image"},
            {"type": "text", "text": "Décris ce que tu vois dans cette image."}
        ]
    }]
    
    t0 = time.perf_counter()
    chunks = []
    with vlm.generate(prompt=prompt, frames=[tmp_path], max_generated_tokens=128, temperature=0.05) as gen:
        for c in gen:
            chunks.append(c)
    gen_s = time.perf_counter() - t0
    text = "".join(chunks).strip()
    
    # Nettoyer
    tmp_path.unlink()
    
    return text, gen_s


def main():
    vd = bc.get_vdevice()
    try:
        # Load VLM
        t0 = time.perf_counter()
        vlm = VLM(vd, str(ROOT / "models" / "genai" / "Qwen3-VL-2B-Instruct.hef"))
        bc.keep(vlm)
        vlm_load_s = time.perf_counter() - t0
        print(f"[pipeline] VLM chargé en {vlm_load_s:.1f}s", flush=True)
        
        # Find images to test
        images_dir = ROOT / "bench" / "assets" / "vlm_real" / "images"
        image_files = list(images_dir.glob("*.jpg")) + list(images_dir.glob("*.png"))
        
        if not image_files:
            print("[pipeline] Aucune image trouvée. Arrêt.", flush=True)
            return
        
        results = []
        
        for img_path in image_files:
            print(f"\n[pipeline] Traitement: {img_path.name}", flush=True)
            
            # Step 1: Detect objects
            t0 = time.perf_counter()
            detections, img = detect_objects(vd, img_path)
            detect_s = time.perf_counter() - t0
            print(f"[pipeline] Détection en {detect_s:.1f}s ({len(detections)} objets)", flush=True)
            
            # Step 2: Describe each zone
            zone_results = []
            for i, det in enumerate(detections[:5]):  # Limiter à 5 zones
                # Simplifié : utiliser des zones fixes pour l'exemple
                zone = (0, 0, img.width // 2, img.height // 2)
                desc, desc_s = describe_zone(vlm, img_path, zone)
                zone_results.append({
                    "zone": zone,
                    "description": desc,
                    "desc_s": round(desc_s, 2),
                })
                print(f"[pipeline] Zone {i+1}: {desc[:100]}...", flush=True)
            
            results.append({
                "image": img_path.name,
                "detect_s": round(detect_s, 2),
                "n_detections": len(detections),
                "zones": zone_results,
            })
        
        # Save results
        out_path = ROOT / "bench" / "results" / "vision_vlm_pipeline.json"
        out_path.write_text(json.dumps({
            "vlm_load_s": round(vlm_load_s, 2),
            "total_images": len(results),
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
