"""recommend.py - automatic model recommender per use-case, generated from bench/results/*.json
(AMELIORATIONS §11 / §15: "matrice de décision modèle x usage régénérée automatiquement").

For each use-case (Zoo category groups), lists the Pareto front (latency vs size) of models
actually measured on the UGen300, and the fastest / best-throughput pick. Writes
bench/results/RECOMMENDATIONS.md and recommendations.json.

Usage: python bench/recommend.py [--max-latency-ms 20]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "bench" / "results"

GROUPS = {
    "Classification": ["classification"],
    "Détection d'objets": ["object_detection"],
    "Détection zero-shot": ["zero_shot_object_detection"],
    "Segmentation d'instances": ["instance_segmentation", "zero_shot_instance_segmentation"],
    "Segmentation sémantique": ["semantic_segmentation"],
    "Boîtes orientées (OBB)": ["oriented_object_detection"],
    "Visage (détection)": ["face_detection"],
    "Visage (reconnaissance/attributs/landmarks)": ["face_recognition", "face_attribute", "facial_landmark_detection", "age_gender_classification"],
    "Personne (Re-ID / attributs)": ["person_re_id", "person_attribute"],
    "Pose / main": ["pose_estimation", "single_person_pose_estimation", "hand_landmark_detection"],
    "Suivi": ["single_object_tracking", "multiple_object_tracking"],
    "Profondeur": ["depth_estimation", "zero_shot_depth_estimation", "stereo_depth_estimation"],
    "Restauration d'image": ["super_resolution", "image_denoising", "low_light_enhancement"],
    "OCR": ["text_detection", "text_recognition"],
    "Vision-texte (CLIP/SigLIP)": ["zero_shot_classification", "text_image_retrieval"],
    "NLP / embeddings": ["sentence_embedding_generation", "text_classification"],
    "Audio / vidéo": ["audio_classification", "video_classification"],
}


def load_vision():
    cat = json.loads((ROOT / "bench" / "zoo_catalog_hailo10h.json").read_text(encoding="utf-8"))
    name2cat = {}
    for c, items in cat.items():
        for it in items:
            name2cat.setdefault(it["name"], []).append(c)
    name2cat["all_minilm_l6_v2_v2a"] = ["sentence_embedding_generation"]
    asyncp = {}
    ap = RES / "async_pipeline.json"
    if ap.exists():
        for k, v in json.loads(ap.read_text(encoding="utf-8")).items():
            asyncp[k] = v.get("best", {})
    rows = []
    zm_p = ROOT / "bench" / "zoo_catalog_hailo10h_metrics.json"
    zm = json.loads(zm_p.read_text(encoding="utf-8")) if zm_p.exists() else {}
    for p in RES.glob("vision_*.json"):
        d = json.loads(p.read_text(encoding="utf-8"))
        r = d[0] if isinstance(d, list) else d
        if r.get("status") != "ok":
            continue
        stem = p.stem.removeprefix("vision_")
        lat = r["latency_ms"]["mean"]
        meta = zm.get(stem) or zm.get(stem.removesuffix("_v2a")) or {}
        hw_k = next((k for k in meta if k.startswith("Hardware")), None)
        hw_v = meta.get(hw_k) if hw_k else None
        fl_k = hw_k.replace("Hardware", "float") if hw_k else None
        ref1, ref8 = meta.get("FPS (Batch Size=1)"), meta.get("FPS (Batch Size=8)")
        rows.append({"model": stem, "cats": name2cat.get(stem, []), "lat_ms": round(lat, 2),
                     "fps_sync": round(r.get("fps_sync") or 0, 1),
                     "fps_b8": round(r.get("fps_batch8") or 0, 1), "size_mb": r["size_mb"],
                     "input": "x".join(str(x) for x in r["input_shape"]) if isinstance(r["input_shape"], list) else str(r["input_shape"]),
                     "async_best_fps": asyncp.get(stem, {}).get("fps"),
                     "metric": hw_k.replace("Hardware ", "").replace("Hardware", "metric") if hw_k else None,
                     "hw_value": hw_v if isinstance(hw_v, (int, float)) else None,
                     "float_value": meta.get(fl_k) if fl_k and isinstance(meta.get(fl_k), (int, float)) else None,
                     "ref_pcie_fps_b1": ref1 if isinstance(ref1, (int, float)) else None,
                     "ref_pcie_fps_b8": ref8 if isinstance(ref8, (int, float)) else None,
                     "dataset": meta.get("dataset")})
    return rows


LOWER_IS_BETTER = ("AbsRel", "EPE", "NME", "RMSE")


def pareto(rows):
    """Pareto front latency (lower) vs hardware accuracy (better) within one metric/dataset."""
    rows = [r for r in rows if r["hw_value"] is not None]
    if not rows:
        return []
    by = {}
    for r in rows:
        by.setdefault((r["metric"], r["dataset"]), []).append(r)
    key, grp = max(by.items(), key=lambda kv: len(kv[1]))
    sign = -1 if any(t in (key[0] or "") for t in LOWER_IS_BETTER) else 1
    front, best = [], None
    for r in sorted(grp, key=lambda x: x["lat_ms"]):
        v = sign * r["hw_value"]
        if best is None or v > best:
            front.append(r)
            best = v
    return front


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-latency-ms", type=float, default=0)
    a = ap.parse_args()
    rows = load_vision()
    out, md = {}, ["# Recommandations automatiques par usage (générées depuis `bench/results/*.json`)\n",
                   f"Modèles vision/NLP/audio mesurés sur l'UGen300 : **{len(rows)}**. Latence = synchrone "
                   "(1 image, entrées UINT8 du bench), débit = lot de 8 ; `async` = meilleur débit en pipeline "
                   "asynchrone profond quand mesuré (`async_pipeline.json`). **Précision HW** = précision publiée par "
                   "Hailo pour le .hef quantifié (docs Zoo v5.5.0, `zoo_catalog_hailo10h_metrics.json`). Front de Pareto "
                   "= aucun modèle à la fois plus rapide **et** plus précis (même métrique/jeu de données). "
                   "**USB/PCIe** = notre FPS synchrone USB ÷ FPS batch 1 publié par Hailo (PCIe Gen3 x4). "
                   "Régénérer : `python bench/recommend.py`.\n"]
    for g, cats in GROUPS.items():
        sel = [r for r in rows if set(r["cats"]) & set(cats)]
        if a.max_latency_ms:
            sel = [r for r in sel if r["lat_ms"] <= a.max_latency_ms]
        if not sel:
            continue
        fastest = min(sel, key=lambda r: r["lat_ms"])
        best_tp = max(sel, key=lambda r: max(r["fps_b8"], r["async_best_fps"] or 0))
        front = pareto(sel)
        out[g] = {"n_measured": len(sel), "fastest": fastest, "best_throughput": best_tp, "pareto": front}
        md.append(f"## {g} ({len(sel)} mesurés)\n")
        md.append(f"- **Le plus rapide** : `{fastest['model']}` — {fastest['lat_ms']} ms ({fastest['input']}, {fastest['size_mb']} Mo)")
        tp = max(best_tp["fps_b8"], best_tp["async_best_fps"] or 0)
        md.append(f"- **Meilleur débit** : `{best_tp['model']}` — {tp} img/s")
        md.append("\n| Pareto (latence ↔ précision HW) | Métrique | Précision HW | Latence (ms) | Lot 8 (img/s) | Async (img/s) | USB/PCIe b1 | Entrée |")
        md.append("|---|---|---:|---:|---:|---:|---:|---|")
        for r in front:
            ratio = f"{r['fps_sync'] / r['ref_pcie_fps_b1']:.2f}" if r["ref_pcie_fps_b1"] else "-"
            md.append(f"| `{r['model']}` | {r['metric']} ({r['dataset']}) | {r['hw_value']} | {r['lat_ms']} | {r['fps_b8']} | "
                      f"{r['async_best_fps'] or '-'} | {ratio} | `{r['input']}` |")
        md.append("")

    # Global USB vs PCIe efficiency
    ratios = sorted(((r["fps_sync"] / r["ref_pcie_fps_b1"], r) for r in rows if r["ref_pcie_fps_b1"]), key=lambda x: x[0])
    if ratios:
        import statistics
        vals = [x[0] for x in ratios]
        md.append("## Pénalité USB vs PCIe (référence Hailo)\n")
        md.append(f"Sur **{len(vals)}** modèles du Zoo : FPS synchrone USB / FPS PCIe batch 1 publié = médiane "
                  f"**{statistics.median(vals):.2f}**, min {vals[0]:.2f} (`{ratios[0][1]['model']}`), max {vals[-1]:.2f} "
                  f"(`{ratios[-1][1]['model']}`). Les modèles à petite entrée et calcul court sont les plus pénalisés "
                  "(latence fixe USB par appel) ; l'async/batch récupère l'essentiel du débit.\n")
        b8 = [(r["fps_b8"] / r["ref_pcie_fps_b8"], r) for r in rows if r["ref_pcie_fps_b8"] and r["fps_b8"]]
        if b8:
            md.append(f"Lot de 8 USB / lot de 8 PCIe : médiane **{statistics.median([x[0] for x in b8]):.2f}** sur {len(b8)} modèles.\n")
        out["_usb_vs_pcie"] = {"n": len(vals), "median_sync_over_pcie_b1": round(statistics.median(vals), 3),
                               "median_b8_over_pcie_b8": round(statistics.median([x[0] for x in b8]), 3) if b8 else None}
    (RES / "recommendations.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    (RES / "RECOMMENDATIONS.md").write_text("\n".join(md), encoding="utf-8")
    print(f"[recommend] {len(out)} usages, {len(rows)} modèles -> {RES / 'RECOMMENDATIONS.md'}")


if __name__ == "__main__":
    main()
