# Whisper `large-v3-turbo` & Compilateur LLM Custom sur ASUS UGen300 (Hailo-10H)

Tous les binaires `.hef` et métriques ci-dessous ont été **compilés avec Hailo DFC 5.5.0** et **exécutés/mesurés sur le matériel réel ASUS UGen300 USB-8G** (HailoRT 5.5.0, Windows 11).

---

## 1. Whisper `large-v3-turbo` sur ASUS UGen300

### Architecture compilée (`10s_no_kqs`, `head_groups=4`, body-only)
- **Encodeur 32 couches** découpé en 4 chunks de 8 blocs (`[1, 500, 1280] -> [1, 500, 1280]`, total **536,88 Mo / 88 contextes**), calibrés chacun sur les activations intermédiaires réelles de `bench/audio/*.wav` :
  - `wturbo_enc_b00_07.hef` : 121,18 Mo (23 contextes)
  - `wturbo_enc_b08_15.hef` : 132,65 Mo (21 contextes) — *seul : 126,1 ms, `cos = 0,99966`*
  - `wturbo_enc_b16_23.hef` : 139,21 Mo (21 contextes)
  - `wturbo_enc_b24_31.hef` : 143,84 Mo (23 contextes)
  - **Latence NPU mesurée sur les 32 couches** : **505,2 ms / fenêtre de 10 s (~19,8× temps réel sur le NPU)**.
  - **Découverte clé (quantification INT8)** : les blocs `0..15` (`b00_07 + b08_15`, 253 ms/10 s) n'ont aucun outlier (`max = 1,21`) et conservent **`cosine_sim = 0,99905`** en INT8. Au **bloc 20**, Whisper `large-v3-turbo` injecte un *massive-activation sink* (**29 valeurs sur 640 000 à ±278** sur les frames `t=492,493`), ce qui détruit la quantification INT8 sans rotation Hadamard (`QuaRot`) ou résiduel 16 bits.
- **Décodeur 4 couches** (`10s_no_kqs`, `seq_len=64`, masque causal `-30.0`, `dec.ln` hôte `<0,05 ms`, total **116,27 Mo / 16 contextes**) :
  - `v2/wturbo_dec_b0.hef` (25,50 Mo, 4 ctx), `b1` (29,95 Mo, 4 ctx), `b2` (29,22 Mo, 4 ctx), `b3` (31,60 Mo, 4 ctx)
  - Chargement combiné sur un unique `VDevice` : **3,28 s**, latence **157–158 ms/token (~6,4 tok/s)**.
- **Contraintes matérielles HailoRT 5.5.0 USB** :
  - La table de context-switch USB limite le chargement simultané à ~64 contextes (2 chunks encodeur = 44 contextes OK ; 4 chunks = 88 contextes → `HAILO_RESOURCE_EXHAUSTED(81)`).
  - Contournement propre : exécution par paires dans des sous-processus (`run_hef_pair_worker.py`) terminés par `os._exit(0)`.

### Résultats mesurés sur `bench/audio/*.wav` (ASUS UGen300 réel)

| Clip | Durée | **Hybride** (NPU `b00_15` + CPU `b16_31` + Dec CPU) | **100 % `.hef`** (Enc NPU + Dec 4L `v2` NPU) | Réf. `Whisper-Medium.hef` officiel |
|---|---:|---|---|---|
| `en_5s` | 5,8 s | **0,0 % WER** — **3,56× RT** (1,62 s) | **0,0 % WER** — **1,58× RT** (3,66 s) | ~1,0× RT |
| `en_30s` | 41,9 s | **3,5 % WER** — **4,21× RT** (9,96 s) | 18,3 % WER — **1,71× RT** (24,45 s) | ~1,0× RT |
| `en_60s` | 62,1 s | **2,3 % WER** — **4,04× RT** (15,39 s) | 22,1 % WER — **1,55× RT** (40,09 s) | ~1,0× RT |
| `fr_5s` | 6,6 s | **0,0 % WER** — **2,83× RT** (2,33 s) | 77,8 % WER — **1,07× RT** (6,17 s) | ~1,0× RT |
| `fr_30s` | 47,9 s | 31,8 % WER — **3,01× RT** (15,94 s) | 45,0 % WER — **1,21× RT** (39,76 s) | ~1,0× RT |
| `fr_60s` | 68,5 s | **14,3 % WER** — **3,08× RT** (22,24 s) | 54,2 % WER — **1,27× RT** (54,00 s) | ~19,0 % WER / ~1,0× RT |

Fichiers de résultats complets :
- `bench/results/stt_whisper_turbo_hybrid.json`
- `bench/results/stt_whisper_turbo_pure_hef.json`

---

## 3. Diagnostic QuaRot 17/12 — cause racine : le sink ±280 du bloc 20 noie le bulk en INT8 per-tensor

- La métrique cosinus raw aplatie est **trompeuse** : dominée par ~5 canaux du sink
  (cos canal 594 = 1,000), elle affiche 0,99 alors que le bulk (~1) est détruit.
  Métrique correcte = cos après standardisation par token (`debug_chunk_std.py`) :
  b16–b19 = 0,99 ✅, **b20 = 0,21**, b21–b31 = 0,06–0,18 ❌ (même avec entrée FP32 parfaite).
- Conséquence : post-ln_post cos 0,05 → WER 100 % en 100 % HEF QuaRot 1-bloc.
  LN ne change pas le cos (vérifié numériquement) : il ne fait que révéler le bulk.
- **FP16 (a16_w16/a16_w8) est un mur sur Hailo-10H** (« mercury ») : crash LN decomp en
  16 bits, `precision_change` sur Add/ew non supporté ; per-channel activations
  inexistant (per-tensor obligatoire). Chunks FP16 2 blocs exportés anyway
  (`export_fp16_chunks.py` → `whisper_turbo_enc_chunks_fp16/`, `compile_encf_chunk.py`).
- **Leçons de coût** : 1 chunk = 1 HEF ≈ 23 ms d'overhead → 16 HEF 1-bloc = 375 ms/win,
  **aussi lent que le CPU FP32** (376 ms/win). Aucun gain à découper en 1 bloc.
  L'encodeur 100 % HEF viable = **hybride** : b00_15 NPU INT8 (253 ms/win, cos 0,999)
  + b16_31 CPU FP32 → 3,0–4,2× RT, WER EN 2,3–3,5 %, FR 14,3 %.
- Décodeur : 4 HEF 1-bloc chaînés = **158 ms/tok** (overhead ×4). Cible : HEF
  monolithique `wturbo_dec10s.hef` (1 inférence/tok, `compile_dec10s_hef.py`).

## 2. Dissection `qwen2_1.5b_instruct_compilation.alls` / `Saitama` & Prototype Compilateur LLM Custom

- **Dissection complète** : `custom_models/llm_compiler/DISSECTION_REPORT.md` (scripts officiels Hailo téléchargés dans `custom_models/llm_compiler/reference/`, analysés par `dissect_qwen2_alls.py` et `extract_qwen2_blueprint.py`).
- **Prototype compilateur** : `custom_models/llm_compiler/custom_llm_compiler.py` (export ONNX opset 9 canonique 6 entrées `hidden, mask, cos_q, sin_q, cos_k, sin_k` + génération `.alls` programmatique pour contextes 4k : `generated_presets/qwen2_1.5b_4k_*` et `ministral_3b_4k_*`).
- **Validation bout-en-bout sur l'ASUS UGen300 (`proto_tiny_4k.hef`)** :
  - Compilé avec **`use_saitama=True` sur CPU** dans DFC 5.5.0 (1 min 45 s total, compile 14,6 s, **1,36 Mo**, 2 contextes).
  - Exécuté sur le vrai ASUS UGen300 : chargement **0,59 s**, latence **5,78 ms** (5,43 ms min) pour 64 tokens (~11 000 tok/s), similarité cosinus **0,924** vs PyTorch float32.
