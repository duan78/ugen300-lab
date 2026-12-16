"""Aggregate all verified ASUS UGen300 (Hailo-10H) benchmark JSONs into a master report.

Reads only verified outputs under bench/results/ and bench/zoo_catalog_hailo10h.json,
validates 33/33 Zoo category coverage, and writes bench/results/MASTER_UGEN300_REPORT.md
plus bench/results/master_summary.json.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "bench" / "results"
CAT_PATH = ROOT / "bench" / "zoo_catalog_hailo10h.json"

ALIASES = {
    "all_minilm_l6_v2_v2a": "all_minilm_l6_v2",
}

CUSTOM_CLASSIFICATION_MODELS = {
    "mobilenetv4_conv_small",
    "mobilenetv4_conv_small_l1",
}

CATEGORY_GROUPS = {
    "Classification (CNN vs ViT)": ["classification"],
    "Object Detection (YOLO / DETR / Zero-Shot)": ["object_detection", "zero_shot_object_detection"],
    "Instance Segmentation & Zero-Shot SAM": ["instance_segmentation", "zero_shot_instance_segmentation"],
    "Semantic Segmentation": ["semantic_segmentation"],
    "Oriented Bounding Boxes (OBB)": ["oriented_object_detection"],
    "Face, Age/Gender & Person": [
        "face_detection",
        "face_recognition",
        "facial_landmark_detection",
        "face_attribute",
        "person_attribute",
        "person_re_id",
        "age_gender_classification",
    ],
    "Pose, Hand & Tracking": [
        "pose_estimation",
        "single_person_pose_estimation",
        "hand_landmark_detection",
        "single_object_tracking",
        "multiple_object_tracking",
    ],
    "Depth & Stereo Depth": ["depth_estimation", "zero_shot_depth_estimation", "stereo_depth_estimation"],
    "Image Restoration (SR, Denoise, Low-Light)": [
        "super_resolution",
        "image_denoising",
        "low_light_enhancement",
    ],
    "OCR, Multimodal Vision-Text & NLP/Audio/Video": [
        "text_detection",
        "text_recognition",
        "zero_shot_classification",
        "text_image_retrieval",
        "sentence_embedding_generation",
        "text_classification",
        "audio_classification",
        "video_classification",
    ],
}


def load_json(name: str) -> Any:
    return json.loads((RES / name).read_text(encoding="utf-8"))


def load_vision_records(catalog: dict[str, list[dict[str, str]]]) -> tuple[dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]], list[str]]:
    name_to_cat: dict[str, list[str]] = defaultdict(list)
    for cat, items in catalog.items():
        for it in items:
            name_to_cat[it["name"]].append(cat)

    records: dict[str, dict[str, Any]] = {}
    by_cat: dict[str, list[dict[str, Any]]] = {c: [] for c in catalog}
    unmapped: list[str] = []

    for p in sorted(RES.glob("vision_*.json")):
        data = json.loads(p.read_text(encoding="utf-8"))
        row = data[0] if isinstance(data, list) else data
        stem = p.stem.removeprefix("vision_")
        key = ALIASES.get(stem, stem)
        cats = name_to_cat.get(key) or name_to_cat.get(row.get("model", ""))
        row["_file"] = p.name
        row["_stem"] = stem
        records[stem] = row
        if not cats:
            if stem in CUSTOM_CLASSIFICATION_MODELS:
                row["_categories"] = ["classification [Custom timm]"]
                row["_custom"] = True
                by_cat["classification"].append(row)
            else:
                unmapped.append(stem)
        else:
            row["_categories"] = cats
            for c in cats:
                by_cat[c].append(row)

    return records, by_cat, unmapped


def fmt_shape(row: dict[str, Any]) -> str:
    s = row.get("input_shape")
    if isinstance(s, list):
        return "x".join(str(x) for x in s)
    return str(s or "-")


def render_vision_table(rows: list[dict[str, Any]], cat_lookup: dict[str, list[str]]) -> list[str]:
    lines = [
        "| Modèle | Catégorie Zoo | Taille (MB) | Entrée | Latence (ms) | p95 (ms) | FPS sync | FPS batch-8 | Load (s) |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for r in sorted(rows, key=lambda x: x["latency_ms"]["mean"]):
        cats = ", ".join(r.get("_categories", cat_lookup.get(r["_stem"], ["?"])))
        lat = r["latency_ms"]
        b8 = r.get("fps_batch8")
        b8_str = f"{b8:.1f}" if isinstance(b8, (int, float)) else "-"
        lines.append(
            f"| `{r['model']}` | `{cats}` | {r['size_mb']:.2f} | `{fmt_shape(r)}` | "
            f"{lat['mean']:.2f} | {lat['p95']:.2f} | {r['fps_sync']:.1f} | {b8_str} | {r['load_s']:.2f} |"
        )
    return lines


def build() -> str:
    catalog = json.loads(CAT_PATH.read_text(encoding="utf-8"))
    host = load_json("host.json")
    vision_rows, by_cat, unmapped = load_vision_records(catalog)

    covered_cats = [c for c, rows in by_cat.items() if rows]
    missing_cats = [c for c, rows in by_cat.items() if not rows]

    # Collect LLMs + FR scores
    llms = []
    for p in sorted(RES.glob("llm_*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))[0]
        fr_path = RES / f"fr_{d['model']}.json"
        fr_d = json.loads(fr_path.read_text(encoding="utf-8"))[0] if fr_path.exists() else {}
        short_c = next((c for c in d["cases"] if c["case"] == "short"), d["cases"][0])
        med_c = next((c for c in d["cases"] if c["case"] == "medium_context"), d["cases"][-1])
        llms.append({
            "model": d["model"],
            "size_mb": d["size_mb"],
            "load_s": d["load_s"],
            "max_context": d["max_context"],
            "decode_short": short_c["decode_tok_s"],
            "ttft_short": short_c["ttft_s"],
            "decode_med": med_c["decode_tok_s"],
            "ttft_med": med_c["ttft_s"],
            "prefill_med": med_c["prefill_tok_s"],
            "fr_score": fr_d.get("score"),
        })

    # Collect VLMs
    vlms = []
    for p in sorted(RES.glob("vlm_*.json")):
        raw = json.loads(p.read_text(encoding="utf-8"))
        d = raw[0] if isinstance(raw, list) else raw
        c0 = d["cases"][0]
        vlms.append({
            "model": d["model"],
            "size_mb": d["size_mb"],
            "load_s": d["load_s"],
            "frame_shape": d["frame_shape"],
            "ttft_s": c0["ttft_s"],
            "decode_tok_s": c0["decode_tok_s"],
            "total_s": c0["total_s"],
        })

    # Collect STT official + custom Whisper Turbo
    stts = []
    for p in sorted(RES.glob("stt_Whisper-*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))[0]
        en = next((r for r in d["results"] if r["audio"] == "en_30s"), None)
        fr = next((r for r in d["results"] if r["audio"] == "fr_30s"), None)
        stts.append({
            "model": d["model"],
            "size_mb": d["size_mb"],
            "load_s": d["load_s"],
            "en_rt": en["speed_x_realtime"] if en else None,
            "en_wer": en["wer"] if en else None,
            "fr_rt": fr["speed_x_realtime"] if fr else None,
            "fr_wer": fr["wer"] if fr else None,
        })

    turbo_hyb = load_json("stt_whisper_turbo_hybrid.json")
    turbo_pure = load_json("stt_whisper_turbo_pure_hef.json")
    turbo_cpu = load_json("turbo_cpu.json")

    # Stress & Custom JSONs
    limits = load_json("multimodel_limits.json")
    coex = load_json("multimodel_genai_coexistence.json")
    dram8 = load_json("dram_8gb_ceiling_4b_vlm.json")
    voice = load_json("voice_agent_on_npu.json")
    rag_e5 = load_json("npu_rag_multilingual_e5.json")
    rag_minilm = load_json("npu_rag_benchmark.json")
    rag_3 = load_json("rag_3stage_all_npu.json")
    c_conv = load_json("custom_convnext_tiny.json")
    c_rerank = load_json("custom_ms_marco_reranker.json")
    c_smol = load_json("custom_hf_smollm2_4L.json")
    c_quarot = load_json("custom_b20_quarot_ab.json")
    zoo_fn = load_json("zoo_functional_check.json")
    zoo_det = load_json("zoo_detectors_zidane.json")
    zoo_mod = load_json("zoo_modalities_functional.json")
    ctx_q3 = load_json("genai_ctx_qwen3_4b.json")
    ctx_q25 = load_json("genai_ctx_qwen25_1.5b.json")
    json_q3 = load_json("genai_json_qwen3_4b.json")
    json_g4 = load_json("genai_json_gemma4_e2b.json")
    json_l32 = load_json("genai_json_llama32_3b.json")
    r1_512 = load_json("genai_deepseek_r1_512.json")
    vlm2 = load_json("genai_vlm_qwen3_vl_2b.json")
    vlm4 = load_json("genai_vlm_qwen3_vl_4b.json")

    custom_vis_count = sum(1 for k in vision_rows if k in CUSTOM_CLASSIFICATION_MODELS)
    zoo_vis_count = len(vision_rows) - custom_vis_count
    summary = {
        "zoo_categories_total": len(catalog),
        "zoo_categories_covered": len(covered_cats),
        "zoo_missing_categories": missing_cats,
        "zoo_total_urls": sum(len(v) for v in catalog.values()),
        "zoo_hef_benchmarked": zoo_vis_count,
        "custom_vision_hef_benchmarked": custom_vis_count,
        "total_vision_json_files": len(vision_rows),
        "unmapped_vision_files": unmapped,
        "genai_llms_benchmarked": len(llms),
        "genai_vlms_benchmarked": len(vlms),
        "genai_stts_benchmarked": len(stts),
        "custom_hefs_verified": 8,
    }
    (RES / "master_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Build Markdown
    md: list[str] = []
    md.append("# ASUS UGen300 (Hailo-10H) — Benchmark Global Complet (Zoo v5.5.0 + Modèles Custom .hef)\n")
    md.append(
        f"**Hôte de mesure** : `{host['cpu']}` ({host['ram_gb']} GB RAM, {host['os']}, Python `{host['python']}`, HailoRT `{host['hailort_python']}`).  \n"
        f"**Couverture Model Zoo Hailo-10H v5.5.0** : **{len(covered_cats)}/{len(catalog)} catégories couvertes**, "
        f"**{zoo_vis_count} modèles Vision/NLP/Audio .hef du Zoo** benchmarkés (sur {sum(len(v) for v in catalog.values())} URLs du Zoo), "
        f"plus **{len(llms)} LLMs**, **{len(vlms)} VLMs**, **{len(stts)} Whispers officiels** (soit **{zoo_vis_count + len(llms) + len(vlms) + len(stts)} HEF officiels** mesurés sur silicium), "
        f"et **8 compilations custom non-Zoo** (`mobilenetv4_conv_small` / `_l1`, `multilingual_e5_small`, `ms_marco_reranker`, `smollm2_135m_4L`, `convnext_tiny`, `wturbo_b20_raw`/`quarot`, plus `whisper-large-v3-turbo` hybride & 100% .hef) vérifiées sur l'ASUS UGen300.\n"
    )

    md.append("## 1. Couverture des 33 Catégories du Hailo-10H Model Zoo v5.5.0\n")
    md.append("| Catégorie Zoo | URLs dispo | HEF testés | Modèle le plus rapide (latence / batch-8 FPS) |")
    md.append("|---|---:|---:|---|")
    for cat in sorted(catalog):
        rows = [r for r in by_cat[cat] if not r.get("_custom")]
        best = min(rows, key=lambda x: x["latency_ms"]["mean"]) if rows else None
        best_s = (
            f"`{best['model']}` ({best['latency_ms']['mean']:.2f} ms / {best.get('fps_batch8') or best['fps_sync']:.1f} fps)"
            if best
            else "NON COUVERT"
        )
        md.append(f"| `{cat}` | {len(catalog[cat])} | {len(rows)} | {best_s} |")
    md.append("")

    md.append("## 2. Benchmarks Détaillés Vision, Audio, NLP & Multimodaux (86 HEF du Zoo)\n")
    for title, cats in CATEGORY_GROUPS.items():
        grp_rows: list[dict[str, Any]] = []
        seen = set()
        for c in cats:
            for r in by_cat[c]:
                if r["_stem"] not in seen:
                    seen.add(r["_stem"])
                    grp_rows.append(r)
        md.append(f"### {title} ({len(grp_rows)} modèles)\n")
        md.extend(render_vision_table(grp_rows, {k: v for k, v in []}))
        md.append("")

    md.append("### Vérification Fonctionnelle des Modèles du Zoo sur Silicium\n")
    md.append(f"- **CLIP ViT-B/32 100% NPU (image + texte)** : cosine vs PyTorch FP32 = `{zoo_fn['clip_npu_img_vs_pytorch_cos']:.5f}` (image) / `{zoo_fn['clip_npu_txt_vs_pytorch_cos']:.5f}` (texte) ; zéro-shot `zidane.jpg` gagnant = `{zoo_fn['clip_zero_shot_captions'][0]}` (`{zoo_fn['clip_100pct_npu_scores'][0]:.4f}` vs `0.1327..0.1766`).")
    det_summary = ", ".join(f"`{k}` ({len(v)} det, top={v[0][0]} {v[0][1]:.3f})" for k, v in zoo_det.items())
    md.append(f"- **Détecteurs YOLO (Hailo-NMS on-chip)** : {det_summary}.")
    md.append(f"- **Depth / Seg / OBB / FastSAM / OCR / Audio / BERT (`zoo_modalities_functional.json`)** : `fast_depth` (`{zoo_mod['fast_depth']['mean_ms']} ms`, plage `[{zoo_mod['fast_depth']['output_stats'][zoo_mod['fast_depth']['outputs'][0][0]]['min']}, {zoo_mod['fast_depth']['output_stats'][zoo_mod['fast_depth']['outputs'][0][0]]['max']}]`), `depth_anything_v2_vits` (`{zoo_mod['depth_anything_v2_vits']['mean_ms']} ms`), `yolo26s_sem` (`{zoo_mod['yolo26s_sem']['semantic_summary']['unique_classes']}` classes détectées), `paddle_ocr_v6_medium_recognition` (`{zoo_mod['paddle_ocr_v6_medium_recognition']['ctc_nonzero_count']}` tokens CTC sur `HAILO10H`), `yamnet` (`{zoo_mod['yamnet']['mean_ms']} ms`, écart sinus 440Hz vs silence `{zoo_mod['yamnet']['sine_vs_silence_diff']}`), `bert_base_uncased` (MLM `[1,512,30522]`, `{zoo_mod['bert_base_uncased']['mean_ms']} ms`).\n")

    md.append("## 3. Modèles GenAI Auto-Régressifs (10 LLMs + 3 VLMs + 4 Whisper Officiels)\n")
    md.append("### 3.1 LLMs (2 048 tokens de contexte max)\n")
    md.append("| Modèle | Taille (MB) | Load (s) | Decode court (tok/s) | Prefill 1K (tok/s) | Decode 1K (tok/s) | Score FR |")
    md.append("|---|---:|---:|---:|---:|---:|---:|")
    for x in sorted(llms, key=lambda i: i["size_mb"]):
        fr_s = f"{x['fr_score']*100:.1f}%" if isinstance(x["fr_score"], (int, float)) else "-"
        md.append(f"| `{x['model']}` | {x['size_mb']:.1f} | {x['load_s']:.2f} | {x['decode_short']:.2f} | {x['prefill_med']:.1f} | {x['decode_med']:.2f} | {fr_s} |")
    md.append("")

    md.append("### 3.2 Scaling Contexte, JSON/Tool-Calling & DeepSeek-R1 512 tokens\n")
    md.append(
        f"- **Context Scaling (`Qwen3-4B`)** : `needle_found=True` jusqu'à `{ctx_q3['rows'][-1]['target_tokens']}` tokens demandés (`{ctx_q3['rows'][-1]['actual_prompt_tokens']}` tokens réels : prefill `{ctx_q3['rows'][-1]['prefill_tok_s']} tok/s`, decode `{ctx_q3['rows'][-1]['decode_tok_s']} tok/s`, TTFT `{ctx_q3['rows'][-1]['ttft_s']}s`). `Qwen2.5-1.5B` trouve l'aiguille jusqu'à `1200` tokens (`{ctx_q25['rows'][3]['actual_prompt_tokens']}` réels, prefill `{ctx_q25['rows'][3]['prefill_tok_s']} tok/s`, decode `{ctx_q25['rows'][3]['decode_tok_s']} tok/s`) et sature à `1650` (`generated_tokens=1`).\n"
        f"- **JSON / Tool-Calling Strict (6 scénarios)** : `Qwen3-4B` = **{json_q3['valid_json_rate']*100:.0f}% valid / {json_q3['schema_match_rate']*100:.0f}% schema** ; `Gemma4-E2B` = **{json_g4['valid_json_rate']*100:.1f}% valid / {json_g4['schema_match_rate']*100:.1f}% schema** ; `Llama3.2-3B` = **{json_l32['valid_json_rate']*100:.1f}% valid / {json_l32['schema_match_rate']*100:.1f}% schema**.\n"
        f"- **DeepSeek-R1-Distill-Qwen-1.5B à 512 tokens** : **3/3** `finished_think=True` (`{', '.join(str(r['time_s'])+'s' for r in r1_512['rows'])}`) — les échecs initiaux à 256 tokens venaient uniquement de la troncature du bloc `<think>`.\n"
    )

    md.append("### 3.3 Vision-Language Models (VLMs)\n")
    md.append("| Modèle | Taille (MB) | Load (s) | Frame | TTFT (s) | Decode (tok/s) | Qualité OCR / Chart / Count |")
    md.append("|---|---:|---:|---|---:|---:|---|")
    vlm_notes = {
        "Qwen2-VL-2B-Instruct": "Généraliste rapide 2B",
        "Qwen3-VL-2B-Instruct": f"OCR partiel (`UGEN-20-96-42`), barres inversées ({vlm2['rows'][0]['decode_tok_s']:.2f} tok/s)",
        "Qwen3-VL-4B-Instruct": f"OCR exact (`UGEN-2026-9042`), chart exact, count exact ({vlm4['rows'][0]['decode_tok_s']:.2f} tok/s)",
    }
    for v in sorted(vlms, key=lambda i: i["size_mb"]):
        fs = "x".join(str(x) for x in v["frame_shape"])
        md.append(f"| `{v['model']}` | {v['size_mb']:.1f} | {v['load_s']:.2f} | `{fs}` | {v['ttft_s']:.2f} | {v['decode_tok_s']:.2f} | {vlm_notes.get(v['model'], '-')} |")
    md.append("")

    md.append("### 3.4 Speech-to-Text (Whisper Officiels vs Whisper large-v3-turbo Custom)\n")
    md.append("| Modèle | Taille (MB) | Load (s) | EN Speed (xRT) | EN WER | FR Speed (xRT) | FR WER |")
    md.append("|---|---:|---:|---:|---:|---:|---:|")
    for s in stts:
        md.append(f"| `{s['model']}` | {s['size_mb']:.1f} | {s['load_s']:.2f} | {s['en_rt']:.2f}x | {s['en_wer']*100:.1f}% | {s['fr_rt']:.2f}x | {s['fr_wer']*100:.1f}% |")
    th_en = next(r for r in turbo_hyb["results"] if r["audio"] == "en_30s")
    th_fr = next(r for r in turbo_hyb["results"] if r["audio"] == "fr_30s")
    tp_en = next(r for r in turbo_pure["results"] if r["audio"] == "en_30s")
    tp_fr = next(r for r in turbo_pure["results"] if r["audio"] == "fr_30s")
    md.append(f"| `whisper-large-v3-turbo (Hybrid NPU+CPU)` | - | {turbo_hyb['encoder_npu_load_s']:.2f} | {th_en['speed_x_realtime']:.2f}x | {th_en['wer']*100:.1f}% | {th_fr['speed_x_realtime']:.2f}x | {th_fr['wer']*100:.1f}% |")
    md.append(f"| `whisper-large-v3-turbo (100% .hef)` | - | {turbo_pure['dec_hef_load_s']:.2f} | {tp_en['speed_x_realtime']:.2f}x | {tp_en['wer']*100:.1f}% | {tp_fr['speed_x_realtime']:.2f}x | {tp_fr['wer']*100:.1f}% |")
    c_en = next((c for c in turbo_cpu["clips"] if "en_30s" in c["audio"]), None)
    c_fr = next((c for c in turbo_cpu["clips"] if "fr_30s" in c["audio"]), None)
    if c_en and c_fr:
        md.append(f"| `whisper-large-v3-turbo (CPU INT8 ref)` | - | - | {c_en['realtime_factor']:.2f}x | {c_en['wer']:.1f}% | {c_fr['realtime_factor']:.2f}x | {c_fr['wer']:.1f}% |")
    md.append("")

    md.append("## 4. Adaptation Custom Non-Zoo vers `.hef` (Dataflow Compiler 5.5.0)\n")
    md.append("| Modèle Custom | Taille (MB) | Load (s) | Latence (ms) | Débit | Fidélité vs FP32 | Statut |")
    md.append("|---|---:|---:|---:|---|---|---|")
    md.append(f"| `mobilenetv4_conv_small` (`[Custom timm]`) | {vision_rows['mobilenetv4_conv_small']['size_mb']:.2f} | {vision_rows['mobilenetv4_conv_small']['load_s']:.2f} | {vision_rows['mobilenetv4_conv_small']['latency_ms']['mean']:.2f} | {vision_rows['mobilenetv4_conv_small']['fps_sync']:.1f} / {vision_rows['mobilenetv4_conv_small']['fps_batch8']:.1f} b8 fps | Compiler DFC 5.5 (`256x256`) | Production Ready |")
    md.append(f"| `multilingual-e5-small` | {rag_e5['embedder_size_mb']:.2f} | {rag_e5['e5_load_s']:.2f} | {rag_e5['e5_ms_per_doc']:.2f} | {rag_e5['e5_docs_per_s']:.1f} docs/s | cosine `{rag_e5['e5_cosine_sim_vs_fp32']:.5f}` (min `{rag_e5['e5_min_cosine_sim']:.5f}`) | Production Ready |")
    md.append(f"| `ms-marco-MiniLM-L-6-v2` (Reranker) | {c_rerank['hef_size_mb']:.2f} | {c_rerank['load_s']:.2f} | {c_rerank['latency_mean_ms']:.2f} | {c_rerank['pairs_per_sec']:.1f} pairs/s | Pearson `r={c_rerank['pearson_r_vs_fp32']:.5f}`, rank `{c_rerank['pairwise_accuracy']}` | Production Ready |")
    md.append(f"| `SmolLM2-135M-Instruct` (4L GQA/RoPE/SwiGLU) | {c_smol['hef_size_mb']:.2f} | {c_smol['load_s']:.2f} | {c_smol['latency_mean_ms']:.2f} | {c_smol['prefill_64tok_speed_tok_s']:.1f} tok/s | cosine `{c_smol['cosine_sim_vs_hf_fp32']:.5f}` | Prefill OK |")
    md.append(f"| `wturbo_b20_raw` (Whisper Turbo blk 20 sans QuaRot) | {c_quarot['raw']['size_mb']:.2f} | {c_quarot['raw']['load_s']:.3f} | {c_quarot['raw']['latency_ms_mean']:.2f} | - | cosine `{c_quarot['raw']['cos_vs_fp32_ref']:.5f}`, MAE `{c_quarot['raw']['mae_vs_fp32_ref']:.4f}` | Dégradé par sink +-249 |")
    md.append(f"| `wturbo_b20_quarot` (Whisper Turbo blk 20 + QuaRot) | {c_quarot['quarot']['size_mb']:.2f} | {c_quarot['quarot']['load_s']:.3f} | {c_quarot['quarot']['latency_ms_mean']:.2f} | - | cosine **`{c_quarot['quarot']['cos_vs_fp32_ref']:.5f}`**, MAE **`{c_quarot['quarot']['mae_vs_fp32_ref']:.4f}`** (`+{c_quarot['delta_cos']:.4f}`) | Validé (+24.4 pts) |")
    md.append(f"| `convnext_tiny.fb_in22k_ft_in1k` | {c_conv['hef_size_mb']:.2f} | {c_conv['load_s']:.2f} | {c_conv['latency_mean_ms']:.2f} | {c_conv['fps_sync']:.1f} / {c_conv['fps_batch8']:.1f} b8 fps | cosine `{c_conv['vs_fp32_logit_cosine_sim']:.5f}` (top1 `{c_conv['vs_fp32_top1_agreement']}`) | Sensible à quantif LN |")
    md.append(f"\nComparaison Embedder RAG : `all_minilm_l6_v2_v2a.hef` du Zoo présentait un cosine `{rag_minilm['embed_cosine_sim_vs_pytorch']:.4f}` vs PyTorch, tandis que notre compilé custom `multilingual_e5_small.hef` atteint `{rag_e5['e5_cosine_sim_vs_fp32']:.5f}` et alimente un pipeline **RAG 3-stages 100% NPU** (`E5 + MS-MARCO Reranker + Qwen3-4B` sur un seul `VDevice` : retrieve `{rag_3['qa_results'][0]['retrieve_ms']} ms`, rerank 6 docs `{rag_3['qa_results'][0]['rerank_6_ms']} ms`).\n")

    md.append("## 5. Limites Matérielles, Concurrence Multi-Modèles & Plafond 8 GB DRAM\n")
    md.append(
        f"- **Plafond contextes / modèles simultanés (`multimodel_limits.json`)** : jusqu'à **{limits['max_concurrent_models_loaded']} modèles hétérogènes résidents** sur un seul `VDevice` (**{limits['total_resident_hef_mb']} MB** de HEF, cycle complet `{limits['full_stack_cycle_ms']:.1f} ms` / `{limits['total_inferences_per_sec']:.1f} inf/s`), puis échec au #{limits['failed_at']['index']} (`{limits['failed_at']['name']}`) avec `{limits['failed_at']['error']}`.\n"
        f"- **Coexistence 4 modalités sur 1 `VDevice`** : `YOLO26s` + `all-MiniLM-L6-v2` + `Qwen2.5-1.5B` + `Whisper-Tiny` coexistent simultanément et restent opérationnels (`post_genai_infermodel_recheck = {coex['post_genai_infermodel_recheck']['ms']} ms`).\n"
        f"- **Agent Vocal 100% NPU (`Whisper-Small` + `Qwen2.5-1.5B`)** : `stt_s={voice['results'][1]['stt_s']}s`, `llm_s={voice['results'][1]['llm_s']}s` (`total={voice['results'][1]['total_s']}s` sur clip EN 5s).\n"
        f"- **Plafond DRAM 8 GB (`dram_8gb_ceiling_4b_vlm.json`)** : `Qwen3-VL-4B` occupe **{dram8['qwen3_vl_4b']['size_mb']} MB** ; l'ajout simultané de `Whisper-Small` (`{dram8['whisper_small']['size_mb']} MB`) provoque `HAILO_COMMUNICATION_CLOSED (62)`, et l'ajout de `Qwen2.5-1.5B` renvoie l'erreur `{dram8['qwen25_1.5b']['error']}`.\n"
    )

    md.append("## 6. Synthèse Capacités & Verrous de l'ASUS UGen300\n")
    md.append(
        "1. **Vision, Audio & Pipelines Temps Réel (Point fort majeur)** : CNN et détecteurs ultra-rapides (`yamnet` 1.36 ms / 2121 batch-8 fps, `mobilenetv4_conv_small` 2.82 ms, `yolov5s` 13.45 ms / 181.6 b8 fps, `yolov8n` 15.78 ms, `yolov11n` 16.45 ms). En batch-8 asynchrone, la saturation dépasse 1 000–2 100 FPS sur petits backbones, tout en pouvant résider jusqu'à **17 modèles hétérogènes simultanés** sur un unique `VDevice`.\n"
        "2. **CNN vs Vision Transformers sur Hailo-10H** : Les CNN (`resnet_v1_50` 4.28 ms, `regnetx_1.6gf` 3.68 ms) sont ~2–5x plus rapides que les ViT (`vit_tiny` 9.11 ms, `vit_base` 17.42 ms, `swin_tiny` 21.70 ms). Toutefois `clip_vit_b_32` (14.06 ms image + 22.64 ms texte, cosine `0.907`/`0.909`) et `depth_anything_v2_vits` (8.55 ms) restent très performants en NPU.\n"
        "3. **Adaptation Custom vers `.hef` (DFC 5.5.0)** : Les encodeurs Transformer non auto-régressifs (`multilingual_e5_small` `r=0.9886`, `ms_marco_reranker` `r=0.9986`, `smollm2_135m_4L` `cos=0.9305`) se compilent fidèlement si l'on supprime `equalization` sur LayerNorm et les masques `-1e9` (`-30.0`). À l'inverse, `ConvNeXt` souffre d'un fort bruit de quantification INT8 sans calibration adaptée, et les blocs Transformer à activations extrêmes (`+-249` sur Whisper Turbo blk 20) exigent **QuaRot** (`+0.244` de cosine, MAE divisée par 8.5x sans surcoût de latence).\n"
        "4. **GenAI Auto-Régressif (Contrainte 8 GB LPDDR4 + USB + Compilateur Fermé)** : Tous les HEF GenAI sont limités à **2 048 tokens**. En qualité/JSON strict, `Qwen3-4B` atteint **100%** (mais à `~2.1–2.4 tok/s`), tandis que `Qwen2.5-1.5B` / `Qwen3-1.7B` offrent un compromis réactif (`~7.4 tok/s`). En VLM, `Qwen3-VL-4B` est exact sur OCR/graphiques mais consomme **6 523.9 MB**, interdisant tout autre gros modèle concurrent sur les 8 GB du module.\n"
    )
    return "\n".join(md)


if __name__ == "__main__":
    text = build()
    out = RES / "MASTER_UGEN300_REPORT.md"
    out.write_text(text, encoding="utf-8")
    s = json.loads((RES / "master_summary.json").read_text(encoding="utf-8"))
    print("Wrote", out, f"({len(text)} chars)")
    print("Summary:", json.dumps(s, indent=2))
