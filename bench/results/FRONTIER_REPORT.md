# ASUS UGen300 (Hailo-10H, 8 Go DRAM, 40 TOPS) — Rapport des Limites & Possibilités Maximales

Toutes les expériences, compilations DFC 5.5.0 et mesures ci-dessous ont été **exécutées et vérifiées sur le matériel réel ASUS UGen300 USB-8G** (HailoRT 5.5.0, Windows 11).

---

## 1. Plafonds Matériels : Concurrence Multi-Modèles & DRAM 8 Go

| Test de charge | Résultat mesuré sur l'UGen300 | Plafond / Cause | Source JSON |
|---|---|---|---|
| **Empilement Vision + NLP** sur 1 `VDevice` (`ROUND_ROBIN`) | **17 modèles hétérogènes simultanés** (273,8 Mo : YOLO26n/s/m, Pose, Seg, SCRFD, ArcFace, Hand, MobileNetV4, PaddleOCR det+rec, Depth-Anything-V2, SigLIP2, MiniLM-L6-v2, Real-ESRGAN, Zero-DCE, DnCNN) → **670,1 ms / cycle complet (25,4 inf/s)** | Plafond au 18e modèle (`yolov8m_pose`) : `HAILO_RESOURCE_EXHAUSTED(81)` (table de context-switch USB ~64 contextes) | `multimodel_limits.json` |
| **Coexistence 4 modalités** sur 1 `VDevice` | **`YOLO26s` + `all_minilm_l6_v2` + `Qwen2.5-1.5B-Instruct` (LLM) + `Whisper-Tiny` (STT)** actifs simultanément ! Re-check `YOLO + MiniLM` post-GenAI : **30,41 ms** | ~5 Go DRAM encore libres | `multimodel_genai_coexistence.json` |
| **Assistant Vocal 100 % NPU** sur 1 `VDevice` | **`Whisper-Small.hef`** (3,24 s) + **`Qwen2.5-1.5B-Instruct.hef`** (7,14 s) → Audio→Texte→Résumé en **5,29 s (EN)** / **12,88 s (FR)** | Fonctionne en continu sur 1 `VDevice` | `voice_agent_on_npu.json` |
| **Plafond DRAM 8 Go (VLM 4B)** | **`Qwen3-VL-4B-Instruct.hef`** occupe **6 523,9 Mo** seul ; empiler `Whisper-Small` (408 Mo) par-dessus déclenche `HAILO_COMMUNICATION_CLOSED(62)` (OOM firmware, récupération USB auto) | Budget DRAM utilisable ≈ **6,5–6,8 Go** (OS/firmware + KV-cache prennent ~1,2–1,5 Go) | `dram_8gb_ceiling_4b_vlm.json` |
| **RAG 100 % NPU (4B + Embedder)** | **`Qwen3-4B-Instruct-2507.hef`** (~5,1 Go) + **`multilingual_e5_small.hef`** (22,16 Mo, custom) coexistent sur 1 `VDevice` | ~2,8 Go de marge | `npu_rag_multilingual_e5.json` |

---

## 2. Stress-Tests GenAI : Scaling Contexte, JSON/Tool-Calling & VLM Approfondi

### A. Scaling de contexte (`190 → 2 777` tokens) & *Needle-in-a-Haystack*
| Modèle | Prefill (tok/s) | Decode (tok/s) | *Needle* jusqu'à 2 029 tok | Comportement à 2 777 tok | Source |
|---|---:|---:|---|---|---|
| **`Qwen3-4B-Instruct-2507.hef`** | **~60 tok/s** (linéaire : 3,07 s → 33,69 s) | **2,40 → 2,36 tok/s** (constant !) | **4/4 (100 %)** | **5/5 (100 %)** via KV-cache glissant (2,24 tok/s) | `genai_ctx_qwen3_4b.json` |
| **`Qwen2.5-1.5B-Instruct.hef`** | **~252 tok/s** (linéaire : 0,74 s → 8,01 s) | **7,36 → 7,37 tok/s** (constant !) | **4/4 (100 %)** | Mur dur (`needle=False`, sortie vide) | `genai_ctx_qwen25_1.5b.json` |

### B. JSON Strict & Function-Calling (6 schémas réels EN + FR)
- **`Qwen3-4B-Instruct-2507.hef`** (`genai_json_qwen3_4b.json`) : **6/6 (100 %) JSON valide et 6/6 (100 %) conformité stricte de schéma** (météo, extraction facture, plan SQL, analyse de sentiment FR, commandes domotiques, triage de bug).
- **`Qwen2-1.5B-Instruct-Function-Calling-v1.hef`** : 2/2 JSON valides sur les premiers tests avant `HAILO_OUT_OF_HOST_MEMORY(3)` en multi-requête rapide sur le driver USB Windows.

### C. VLM Approfondi (`288×512×3` : OCR dense, Lecture de graphique, Comptage spatial)
| Modèle | Chargement | TTFT | Decode | OCR (`UGEN-2026-9042`, `4.8 WATTS`) | Graphique (`YOLO:220, POSE:150, DEPTH:90`) | Comptage (3 cercles rouges haut, 2 carrés bleus bas) | Source |
|---|---:|---:|---:|---|---|---|---|
| **`Qwen3-VL-2B-Instruct.hef`** | 11,50 s | **1,47 s** | **5,0 tok/s** | Erreurs chiffres (`UGEN-20-96-42`) | Valeurs inversées (`2200`) | **100 % exact** | `genai_vlm_qwen3_vl_2b.json` |
| **`Qwen3-VL-4B-Instruct.hef`** | 26,82 s | 3,51 s | 2,4 tok/s | **100 % exact** | **100 % exact** | **100 % exact** | `genai_vlm_qwen3_vl_4b.json` |

---

## 3. Modèles Custom Compilés Hors Model Zoo (DFC 5.5.0 → ASUS UGen300)

Nous avons prouvé qu'il est possible de **dépasser largement le catalogue officiel Hailo** en compilant nos propres architectures Transformer avec DFC 5.5.0 :

| Modèle custom (hors Zoo Hailo) | Architecture | Taille `.hef` | Perf. mesurée sur UGen300 | Précision vs PyTorch FP32 | Source |
|---|---|---:|---|---|---|
| **`multilingual_e5_small.hef`** | 12 couches BERT multilingue (FR/EN + 100 langues, `d=384`, masque `-30.0`) | **22,16 Mo** (11 ctx) | **0,35 s** load, **75,9 ms/doc** (13,2–16,3 docs/s), RAG 100 % NPU avec Qwen3-4B | **`cosine_sim = 0,98863`** (min `0,98524`) | `npu_rag_multilingual_e5.json` |
| **`smollm2_135m_4L.hef`** | 4 couches **vrais poids pré-entraînés HF** `SmolLM2-135M-Instruct` (GQA 9/3 + RoPE plat + RMSNorm + SwiGLU, `use_saitama=True`) | **17,42 Mo** (4 ctx) | **13,53 ms / 64 tok** (**4 729 tok/s prefill**) | **`cosine_sim = 0,93051`** | `custom_hf_smollm2_4L.json` |
| **`proto_tiny_4k.hef`** | Prototype compilateur LLM causal custom (GQA + RoPE + RMSNorm + SwiGLU, `use_saitama=True`) | **1,36 Mo** (2 ctx) | **5,78 ms / 64 tok** (**~11 000 tok/s**) | **`cosine_sim = 0,92413`** | `custom_models/llm_compiler/` |
| **`Whisper large-v3-turbo` (Hybride)** | Encodeur `b00_15` NPU (16 couches `.hef`, `cos=0,99905`) + `b16_31` & Dec 4L FP32 CPU | **253,8 Mo** (NPU) | **3,0–4,2× RT** (**EN 1,9 % WER**, **FR 14,3 % sur `fr_60s`** vs 19 % pour `Whisper-Medium.hef` à 1,0× RT) | `cos = 0,99905` sur 16 couches NPU | `stt_whisper_turbo_hybrid.json` |
| **`Whisper large-v3-turbo` (100 % `.hef`)** | 32 couches Encodeur (4×8 blocs, 536,9 Mo) + 4 couches Décodeur `10s_no_kqs` (116,3 Mo) | **653,2 Mo** (104 ctx) | Enc 32L : **505 ms/10 s (19,8× RT)** ; Dec 4L : **157 ms/tok** ; **`en_5s` : 0,0 % WER à 1,58× RT** | Outlier ±278 au bloc 20 identifié ; rotation orthogonale `QuaRot` réduit le pic de **5,9×** (`279 → 47`) | `stt_whisper_turbo_pure_hef.json` |

---

## 4. Verdict Architectural : Quoi Faire Tourner en Production sur l'UGen300 ?

1. **Vision temps réel multi-tâches** : le point le plus fort absolu de la puce — **jusqu'à 17 modèles simultanés** (détection + pose + segmentation + profondeur + OCR + visage + SigLIP2 + embeddings texte) sur un seul dongle USB 5 W.
2. **RAG & Agents Multimodaux 100 % locaux** : **`multilingual_e5_small.hef` (custom, `cos=0,989`) + `Qwen3-4B-Instruct-2507.hef` (100 % JSON/schéma, 100 % needle à 2 048 tok)** ou **`Whisper-Small` + `Qwen2.5-1.5B` + `YOLO26s` + `MiniLM`** coexistent sur un **unique `VDevice`**.
3. **VLM haute précision** : privilégier **`Qwen3-VL-4B-Instruct.hef`** (seul en DRAM, 6,5 Go) pour l'OCR et la lecture de graphiques (**100 % de précision** vs erreurs sur le 2B), et `Qwen3-VL-2B` (5 tok/s) uniquement pour la description rapide de scènes.
4. **STT haute qualité français/anglais** : notre pipeline **Whisper `large-v3-turbo` hybride** (blocs 0–15 sur NPU + 16–31/Dec sur CPU) surpasse le `Whisper-Medium.hef` officiel à la fois en **vitesse (3–4× RT vs 1× RT)** et en **précision FR (`14,3 %` vs `19 %` WER)**.
5. **Extension hors Model Zoo** : tout encodeur Transformer (`BERT`, `E5`, `MiniLM`, `Whisper`, `ViT`) et tout bloc LLM causal (`SmolLM2`, `Qwen2`, `Llama`) se compile vers `.hef` via DFC 5.5.0 en respectant 3 règles d'or : **opset 9 (`OldMHA`)**, **masque causal/padding borné à `-30.0`** (évite l'écrasement INT8), et **RoPE plat sans broadcast**.
