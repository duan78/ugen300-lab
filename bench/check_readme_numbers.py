#!/usr/bin/env python3
"""Source de vérité unique pour les chiffres du README.

Recalcule les valeurs clés depuis `bench/results/*.json` et vérifie que le
README les contient. Lancer après toute campagne pour détecter une dérive.

Usage : ../.venv/bin/python bench/check_readme_numbers.py
Exit code 1 si un chiffre du README ne correspond plus aux résultats.
"""
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "bench", "results")


def load(name):
    with open(os.path.join(RES, name), encoding="utf-8") as fh:
        return json.load(fh)


def canon():
    """Valeurs canoniques, calculées depuis les JSON (jamais à la main)."""
    y8 = load("vision_yolov8s.json")[0]
    sq = load("async_pipeline.json")["squeezenet_v1.1"]
    llama = load("llm_Llama3.2-1B-Instruct.json")[0]
    short = next(c for c in llama["cases"] if c["case"] == "short")
    decode = short["output_tokens"] / max(short["total_s"] - short["ttft_s"], 1e-9)
    return {
        "nb_json_results": len(glob.glob(os.path.join(RES, "*.json"))),
        "nb_hef_zoo_bench": len(glob.glob(os.path.join(ROOT, "models", "zoo_bench", "*.hef"))),
        "nb_hef_vision": len(glob.glob(os.path.join(ROOT, "models", "vision", "*.hef"))),
        "nb_hef_genai": len(glob.glob(os.path.join(ROOT, "models", "genai", "*.hef"))),
        "nb_hef_community": len(glob.glob(os.path.join(ROOT, "models", "community", "*.hef"))),
        "yolov8s_ms": round(y8["latency_ms"]["mean"]),
        "yolov8s_fps_sync": round(y8["fps_sync"]),
        "yolov8s_fps_batch8": round(y8["fps_batch8"]),
        "squeezenet_fps_sync": round(sq["sync"]["fps"]),
        "squeezenet_fps_batch8": round(sq["batch8"]["fps"]),
        "squeezenet_fps_batch16": round(sq["batch16"]["fps"]),
        "llama32_1b_ttft_s": round(short["ttft_s"], 2),
        "llama32_1b_decode_tok_s": round(decode, 1),
    }


# Fragments attendus dans le README, dérivés des valeurs canoniques.
def fr(n):
    """Séparateur de milliers français (espace), comme dans le README."""
    return f"{n:,}".replace(",", " ")


def expected_fragments(c):
    return {
        f"{c['nb_json_results']} JSON": "compteur de résultats",
        f"{c['yolov8s_ms']} ms": "latence YOLOv8s",
        f"{c['yolov8s_fps_sync']} img/s": "fps sync YOLOv8s",
        f"{c['yolov8s_fps_batch8']} in batches of 8": "batch8 YOLOv8s",
        f"{c['squeezenet_fps_sync']}→": "squeezenet sync",
        fr(c["squeezenet_fps_batch8"]): "squeezenet batch8",
        fr(c["squeezenet_fps_batch16"]): "squeezenet batch16",
        f"{c['nb_hef_zoo_bench']} zoo": "zoo_bench",
        f"{c['nb_hef_vision']} vision": "vision",
        f"{c['nb_hef_genai']} GenAI": "genai",
        f"{c['nb_hef_community']} community": "community",
    }


def main():
    c = canon()
    print("Valeurs canoniques (bench/results/) :")
    for k, v in c.items():
        print(f"  {k}: {v}")
    readme = open(os.path.join(ROOT, "README.md"), encoding="utf-8").read()
    print("\nCohérence README :")
    ok = True
    for frag, label in expected_fragments(c).items():
        present = frag in readme
        ok &= present
        print(f"  {'OK ' if present else 'FAIL'} {label}: {frag!r}")
    # 7-N07: catch stale hardcoded counts/badges that expected_fragments misses
    forbidden = ("503_JSON_results", "503 on-device", "11/11**", "validator 11/11")
    for bad in forbidden:
        if bad in readme:
            ok = False
            print(f"  FAIL stale occurrence: {bad!r}")
    print("\n✅ README synchronisé" if ok else "\n❌ DÉRIVE : mettre à jour le README")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
