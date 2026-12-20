"""
bench_vlm_real_images.py - Benchmark VLM sur images réelles (factures, photos, captures d'écran)
avec vérité terrain JSON.

Usage:
  python bench/bench_vlm_real_images.py --hef models/genai/Qwen3-VL-4B-Instruct.hef

Structure des données :
  bench/assets/vlm_real/
    images/           # Images réelles (factures, photos, captures)
    labels/           # Vérité terrain JSON par image
    results/          # Résultats des benchmarks
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Any

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))

# Import bench_common
import bench.bench_common as bc
from hailo_platform.genai import VLM


def load_image(image_path: Path, target_h: int, target_w: int) -> np.ndarray:
    """Charge et redimensionne une image pour l'inférence VLM."""
    img = Image.open(image_path).convert("RGB")
    img = img.resize((target_w, target_h), Image.Resampling.LANCZOS)
    return np.array(img, dtype=np.uint8)


def load_labels(labels_path: Path) -> Dict[str, Any]:
    """Charge la vérité terrain pour une image."""
    if not labels_path.exists():
        return {}
    with open(labels_path, "r", encoding="utf-8") as f:
        return json.load(f)


def compute_accuracy(answer: str, ground_truth: str) -> float:
    """Calcule un score de similarité entre la réponse et la vérité terrain."""
    if not ground_truth:
        return 0.0
    answer_lower = answer.lower().strip()
    ground_truth_lower = ground_truth.lower().strip()
    
    # Simple exact match
    if answer_lower == ground_truth_lower:
        return 1.0
    
    # Partial match (contains)
    if ground_truth_lower in answer_lower:
        return 0.8
    
    # Word overlap
    answer_words = set(answer_lower.split())
    ground_truth_words = set(ground_truth_lower.split())
    if ground_truth_words:
        overlap = len(answer_words & ground_truth_words) / len(ground_truth_words)
        return overlap
    
    return 0.0


def run_vlm_real_images(hef_path: Path, out_json: Path):
    """Benchmark VLM sur images réelles avec vérité terrain."""
    
    images_dir = ROOT / "bench" / "assets" / "vlm_real" / "images"
    labels_dir = ROOT / "bench" / "assets" / "vlm_real" / "labels"
    results_dir = ROOT / "bench" / "results" / "vlm_real_images"
    results_dir.mkdir(parents=True, exist_ok=True)
    
    if not images_dir.exists():
        print(f"[WARNING] Directory {images_dir} not found. Please add real images.")
        return
    
    # Find all images
    image_files = list(images_dir.glob("*.jpg")) + list(images_dir.glob("*.png")) + list(images_dir.glob("*.jpeg"))
    
    if not image_files:
        print(f"[WARNING] No images found in {images_dir}. Please add real images.")
        return
    
    print(f"[vlm-real] Found {len(image_files)} images in {images_dir}", flush=True)
    
    # Initialize VDevice and VLM
    vd = bc.get_vdevice()
    bc.keep(vd)
    
    t0 = time.perf_counter()
    vlm = VLM(vd, str(hef_path.resolve()))
    bc.keep(vlm)
    load_s = time.perf_counter() - t0
    print(f"[vlm-real] {hef_path.name} loaded in {load_s:.2f}s", flush=True)
    
    in_shape = vlm.input_frame_shape()  # (H, W, C)
    target_h, target_w = in_shape[0], in_shape[1]
    print(f"[vlm-real] Input shape: {in_shape}", flush=True)
    
    results = []
    
    for img_path in image_files:
        print(f"\n[vlm-real] Processing: {img_path.name}", flush=True)
        
        # Load image
        frame = load_image(img_path, target_h, target_w)
        
        # Load labels if available
        label_path = labels_dir / f"{img_path.stem}.json"
        labels = load_labels(label_path)
        
        # Default question if not specified
        question = labels.get("question", "Describe this image in detail.")
        
        # Generate response
        prompt = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
        
        t0 = time.perf_counter()
        chunks = []
        with vlm.generate(prompt=prompt, frames=[frame], max_generated_tokens=256, temperature=0.05) as gen:
            for c in gen:
                chunks.append(c)
        answer = "".join(chunks).strip()
        gen_s = time.perf_counter() - t0
        
        n_tok = len(vlm.tokenize(answer))
        decode_tok_s = round(n_tok / gen_s, 2) if gen_s > 0 else 0
        
        # Compute accuracy if ground truth available
        ground_truth = labels.get("ground_truth", "")
        accuracy = compute_accuracy(answer, ground_truth) if ground_truth else None
        
        result = {
            "image": img_path.name,
            "question": question,
            "answer": answer,
            "ground_truth": ground_truth,
            "accuracy": accuracy,
            "gen_s": round(gen_s, 2),
            "tokens": n_tok,
            "decode_tok_s": decode_tok_s,
            "hef": hef_path.name,
            "load_s": round(load_s, 2),
        }
        
        results.append(result)
        print(f"  Question: {question}", flush=True)
        print(f"  Answer: {answer[:200]}...", flush=True)
        if accuracy is not None:
            print(f"  Accuracy: {accuracy:.2f}", flush=True)
        print(f"  Time: {gen_s:.2f}s ({decode_tok_s} tok/s)", flush=True)
    
    # Save results
    output = {
        "model": hef_path.name,
        "load_s": round(load_s, 2),
        "input_shape": list(in_shape),
        "total_images": len(results),
        "results": results,
    }
    
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    
    print(f"\n[saved] {out_json}", flush=True)
    bc.exit_now(0)


def main():
    ap = argparse.ArgumentParser(description="Benchmark VLM sur images réelles")
    ap.add_argument("--hef", required=True, help="Chemin du HEF VLM")
    ap.add_argument("--save", default=str(ROOT / "bench" / "results" / "vlm_real_images_results.json"),
                    help="Chemin de sortie JSON")
    a = ap.parse_args()
    
    run_vlm_real_images(Path(a.hef), Path(a.save))


if __name__ == "__main__":
    main()
