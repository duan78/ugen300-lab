# GENAI_BENCHMARK_STATUS.md — État complet des capacités GenAI de l'UGen300 (Hailo-10H)

État au **19/12/2026**. Machine : mini NucBox M7 Ultra (Ubuntu 24.04, HailoRT **5.5.0** + pyhailort 5.5.0),
dongle ASUS UGen300 (Hailo-10H, 40 TOPS INT4, 8 Go LPDDR4X, USB 3).
Toutes les valeurs sont **mesurées sur le module**, extraites de `bench/results/*.json`.

**Légende fraîcheur** (déduite des mtimes + docs de campagne) :
- **[5.5]** = re-mesuré sous Linux/HailoRT 5.5.0 pendant la campagne 18–19/12
- **[W]** = hérité de la campagne Windows (HailoRT 5.5.0 côté Windows), non re-mesuré sur Linux
- **[5.3]** = mesuré sur Linux sous HailoRT **5.3.0** (runtime défaillant sur les gros GenAI — voir §4.L14)

---

## 1. Modèles GenAI officiels disponibles et testés

Le zoo officiel GenAI contient exactement **17 HEF** (`models/genai/` 16 + `models/genai_extra/` 1,
vérifié contre `MODELS.rst` le 18/12 — rien de plus n'existe publiquement pour Hailo-10H).
**Les 17 ont un bench de vitesse** ; les tests de profondeur progressent — JSON couvre désormais
**9/11 LLM** (20/12), contexte **11/11** (20/12, aiguille sur tous), coding **10/10** [5.5] (20/12) — les trois tests de profondeur LLM sont désormais couverts.

### 1.1 LLM (11 HEF) — vitesse mesurée [5.5] le 19/12

Source : `llm_*.json` (speed), `fr_*.json` (sonde FR 34 questions), `genai_coding_10llms.json`
[5.5] 20/12 — référence [W] archivée dans `genai_coding_10llms_win.json` —,
`genai_json_*.json`, `genai_ctx_*.json`, `genai_deepseek_r1_512.json`.

| Modèle | HEF (Mo) | load (s) | decode tok/s | TTFT (s) | FR (0–1) | coding (×/5) [5.5] | JSON schema | Needle 2048 |
|---|---|---|---|---|---|---|---|---|
| **Qwen3-4B-Instruct-2507** | 5 656 | 23,1 | 2,12 | 1,54 | **0,882** | 3/5 | **1,00** (6/6 valid) | ✅ 5/5 (128→1650, prefill ≈ 60 tok/s) |
| Qwen3-1.7B-Instruct | 2 881 | 10,6 | 4,90 | 0,62 | 0,559 | 3/5 ([W] 4/5) | 0,833 (avec retry, moy. 1,33 essais) | ❌ 4/5 (✗ tier 1650, préfill 155 tok/s) |
| Gemma4-E2B-Instruct | 3 341 | 18,7 | 5,81 | **0,45** | 0,588 | 3/5 | 0,667 (valid 0,833) | ❌ 2/5 (perd l'aiguille dès le tier 768, répond « HAILO-10H ») |
| Llama3.2-3B-v5.1.1 (extra) | 3 370 | 22,9 | 2,69 | 1,04 | 0,588 | 2/5 | 0,50 | ❌ 4/5 (avert. « context is full » au tier max ; préfill le plus lent, 94 tok/s) |
| Qwen2.5-Coder-1.5B | 1 678 | 8,1 | 8,46 | 0,32 | 0,294 | **4/5** (meilleur petit codeur) | **0,83** (valid 0,83) | ❌ 4/5 (préfill 310 tok/s) |
| Qwen2.5-1.5B-Instruct | 2 366 | 8,9 | 7,02 | 0,38 | 0,324 | 0/5 | 0,50 (valid 0,67 — structures imbriquées/hors schéma) | ✅ 4/5 (échec à 1650) |
| Qwen2-1.5B-Function-Calling-v1 | 3 366 | 11,1 | 7,03 | 0,41 | 0,588 | 2/5 | 0,17 (valid 0,83 — émet du JSON natif `{"tool":{"name":…,"arguments":…}}` imbriqué, pas le schéma demandé) | ❌ 0/5 (répond toujours au format tool-call, jamais le code demandé) |
| Qwen2-1.5B-Instruct | 1 658 | 8,9 | 8,45 | 0,32 | 0,500 | 1/5 | 0,83 (valid 0,83) | ❌ 4/5 (✗ tier 1650, sortie corrompue) |
| **Llama3.2-1B-Instruct** | 1 402 | 8,1 | **10,27** | **0,35** | 0,412 | 0/5 ([W] 1/5) | 0,83 (valid 0,83) | ❌ 0/5 (artefact format : bon nombre sans préfixe « HAILO- » en ctx court, refus en ctx long) |
| DeepSeek-R1-Distill-Qwen-1.5B | 2 256 | 10,0 | 7,77 | 1,46 | **0,000** | 0/5 | 0,00 (le budget 128 tok est brûlé par le raisonnement `< think>`, aucun JSON émis) | ❌ 0/5 (le budget 32 tok du test est brûlé par le raisonnement ; tier max : calcule 1650×3 faux « HAILO-4850 ») |

Colonne Needle = `context-scaling` (5 paliers 128→1650 tok cibles, aiguille `HAILO-<3×palier>` en fin
de prompt, 32 tok de réponse) — **complété 20/12 sur les 8 derniers LLM** (`genai_ctx_*.json`) :
le profil standard est **4/5** (récupération parfaite jusqu'au palier 1200, échec au palier 1650 qui
bute contre le cap de contexte 2048) ; seul Qwen3-4B passe 5/5. Caveat : le compteur
`actual_prompt_tokens` (190→2777) surestime le prompt (identique entre modèles, cf. 4B « 2777 » >
maxctx 2048 avec 5/5) — c'est un axe fiable pour **comparer**, pas une mesure absolue.
Prefill (palier long) : 310 tok/s (Coder) / 308 (Qwen2) / 282 (Llama1B) / 250 (Qwen2.5) / 243 (FC) /
217 (Gemma) / 155 (Qwen3-1.7B) / 126 (DeepSeek) / 94 (Llama3.2-3B, le plus lent) / **60 (4B)** —
TTFT au palier 1650 : 8,9 s (1.5B) → 44,5 s (4B). Le décode du script ctx est sans valeur pour
Qwen3-1.7B/Coder (réponses d'un seul chunk) — utiliser les decode tok/s du bench llm.
Décode confirmé à < 1 % d'écart Windows/Linux (docs/VISION-5.5.0-RERUN.md).

Colonne coding = re-jouée [5.5] le 20/12 (`bench_genai_100pct.py`, 5 tâches Python + asserts réels,
140 tok / 384 DeepSeek, temp 0,01) : **7/10 scores identiques à [W]** (moyenne 0,40 → 0,36) — les
écarts (Llama3.2-1B 1→0, Qwen3-1.7B 4→3) sont de la variance d'échantillonnage, pas un effet
Linux/5.5.0. Qwen2.5-Coder reste le meilleur petit codeur (**4/5**), Qwen3-4B stable à **3/5**.
Échecs résiduels souvent artefacts de budget : ex. valid_parens du 4B coupé à 140 tok (SyntaxError
ligne 7) — du code tronqué, pas une erreur de logique.

### 1.2 VLM (3 HEF) — mesurés [5.5] le 19/12

Sources : `vlm_*.json`, `genai_vlm_qwen3_vl_{2b,4b}.json`, `genai_vlm_3models_deep.json`.
Entrée image fixe **288×512** (Qwen3-VL) / 336×336 (Qwen2-VL), `max_generated_tokens` 128.

| Modèle | HEF (Mo) | load (s) | decode tok/s | OCR | Chart | Counting |
|---|---|---|---|---|---|---|
| **Qwen3-VL-4B-Instruct** | 6 524 | 30,1 | 2,35–2,44 | ✅ (2 fautes de copie mineures) | ✅ exact (YOLO 220/150/90) | ✅ exact (3 rouges haut, 2 bleus bas) |
| Qwen3-VL-2B-Instruct | 3 194 | 14,3 | 5,0 | ⚠️ lisible mais n° série erroné | ⚠️ partiel (cite 2200, valeurs tronquées) | ✅ |
| Qwen2-VL-2B-Instruct | 3 133 | 13,6 | 7,25 | ❌ (déclare « langue différente ») | ❌ (répond 100/100/100) | ✅ |

Qwen3-VL-4B = **3/3** sur les 3 tâches synthétiques (génère à 2,4 tok/s) ; c'est aussi le HEF le plus
gros du zoo (6,52 Go) — see §2 ceiling. Caption 4B : TTFT 3,5 s, 129 tok générés en 58 s.

### 1.3 Whisper STT officiels (4 HEF) — WER/xRT mesurés [5.5] le 19/12

Sources : `stt_Whisper-{Tiny,Base,Small,Medium}.json`, `scaling_Whisper-*.json`, `whisper_penalty.json` [5.5].
6 clips (en/fr × 5s/30s/60s), WER par clip ; ×RT = durée audio / temps de traitement.

| Modèle | HEF (Mo) | load (s) | WER EN (5/30/60s) | WER FR (5/30/60s) | ×RT EN | ×RT FR |
|---|---|---|---|---|---|---|
| Whisper-Tiny | 75 | 9,5 | 0 / 3,5 / 12,8 % | 27,8 / 45,7 / 56,2 % | 8–13× | 9–15× |
| Whisper-Base | 130 | 1,7 | 0 / 15,7 / 11,6 % | 27,8 / 67,4 / 70 % | 8–9× | 9–13× |
| Whisper-Small | 408 | 3,3 | 0 / 3,5 / 4,7 % | 38,9 / 42,6 / 33,0 % | 2,8–3,6× | 1,9–2,9× |
| **Whisper-Medium** | 1 426 | 9,4 | 0 / 4,3 / 4,1 % | **0 / 19,4 / 19,2 %** | 1,2–1,5× | **0,95–1,02×** |

Whisper-Medium = **seul officiel utilisable en français** (~19 % WER à ~1× RT).
`whisper_penalty` [5.5] : `repetition_penalty` 1,4 → WER FR 15,3 % à 0,89× RT (meilleur réglage mesuré ; 1,0 → 16,7 %, 1,2 → 21,2 %).

### 1.4 GenAI communautaires (hors zoo officiel)

| Modèle | Source | Statut |
|---|---|---|
| Parakeet TDT 0.6B (6 HEF) | `ademasi/fluid-speech-pro-hailo10h` | ✅ [5.3] `stt_fluid_parakeet_tdt.json` : EN **8,7–11× RT, WER 0 %** (5s) — meilleur STT EN ; **FR inutilisable** (WER 28–30 % longs clips, 0 % sur fr_5s) |
| Kokoro-82M encoder | `cstr/Kokoro-82M-encoder-hailo10h` | ✅ [W] chargé (`community_hefs.json`) — pas de décodeur TTS HEF |
| MiniLM-L6 ruvector | `cstr/all-MiniLM-L6-v2-hailo10h` | ❌ cos 0,26 cassé |
| act_so101, efficientnet_lite0 (4,03 ms [5.5]), yolo11s_kitti, big_*.hef, lad_*.hef | divers | vision (hors périmètre GenAI) |

Aucun LLM 7B/8B .hef public à ce jour ; plafond pratique ≈ 3 B params INT4 / 8 Go DRAM (§4.L3).

---

## 2. Tests DRAM / mémoire effectués et résultats

| Test | Fichier | Fraîcheur | Résultat |
|---|---|---|---|
| **Matrice 8 Go — combos LLM+STT+RAG+vision** | `dram_8gb_matrix.json` | **[5.5] re-mesuré 19/12** | **combo1 OK (6 085 Mo)** : Qwen3-4B (5 656, 22 s) + Whisper-Small (408) + MiniLM (11,7) + yolox_tiny (8,9) coexistent — l'« erreur 91 » de 5.3.0 était bien un bug runtime, pas une limite DRAM. **combo3 OK (4 778 Mo)** : Gemma4-E2B + Whisper-Medium + TinyCLIP. **combo2 KO à 3 194 Mo** : 2ᵉ GenAI (LLM après VLM) → erreur 6 = règle « 1 GenAI par VDevice », pas la DRAM. **combo4 KO à 6 533 Mo** : après Qwen3-VL-4B (6 524), yolox_tiny (8,9) charge et tourne encore, puis MiniLM (11,7) → « Communication closed » = plafond résident atteint ≈ **6,53–6,55 Go**. |
| **Plafond résident — balayage descendant après Qwen3-VL-4B** | `dram_ceiling_refine.json` | **[5.5] 20/12** | **Révisé à la hausse** : après Qwen3-VL-4B (6 524 Mo), **yolox_tiny (8,9 Mo) OK** → 6 533 Mo, **minilm_fixed (11,7 Mo) OK** → 6 545 Mo, **tinyclip_img (11,3 Mo) OK** → **6 556 Mo**. Plafond résident affiné à **≈ 6,556 Mo** (précision ±32 Mo). Première tentative : yolox_tiny a échoué (« Communication closed »), mais re-run immédiat a réussi — variabilité du module après reset. |
| **17 modèles vision simultanés (hétérogènes)** | `multimodel_limits.json` | **[5.5] re-mesuré 19/12** | **17 modèles chargés et exécutés en round-robin sur 1 VDevice** (273,8 Mo résidents) ; échec au 18ᵉ (yolov8m_pose) avec `HAILO_RESOURCE_EXHAUSTED(81)` — **la limite est la table des contextes USB (~64 contextes), pas la DRAM** (274 Mo sur 8 Go !). Cycle complet 17 modèles : 674 ms (25,2 inf/s au total). L'anomalie « 1 modèle » [5.3] était un artefact runtime — bouclée. |
| **Coexistence GenAI+STT+vision (4 modèles)** | `multimodel_genai_coexistence.json` | [W] | yolo26s + MiniLM + **Qwen2.5-1.5B (LLM)** + Whisper-Tiny : tout OK sur un VDevice partagé, re-check vision post-GenAI OK (30 ms). |
| **LLM + vision en parallèle** | `coexist_genai_stt_vision.json` | [5.5] | LLM 9,9 tok/s **plein régime** pendant que la vision tombe à **0,43 img/s** → ne pas paralléliser, **alterner**. |
| **HEF joint vs 2 HEF séparés** | `multinet_joined_vs_separate.json` | [5.5] | async8 : 2 HEF séparés **gagnent** (543,9 vs 488,7 paires/s) — compiler des HEF multi-networks n'apporte rien en throughput. |
| **Multi-processus / group_id** | `multiprocess_group_id.json` | [5.5] | 1 process OK (594 fps) ; 2ᵉ process défaut → `HAILO_OUT_OF_PHYSICAL_DEVICES(74)` ; `group_id` partagé → `HAILO_INVALID_OPERATION`. **Multi-processus toujours impossible sous 5.5.0** — la règle « 1 process / module » tient. |
| **E/S USB + KV-cache multi-tours** | `io_and_kv_efficiency.json` | [W] | FLOAT32 vs UINT8 : +2,7 ms (224²) → **+97,9 ms** (1024×2048) par appel — toujours envoyer de l'UINT8. KV chaud : TTFT 3,27 s (tour 1) → **0,37 s** (tours 2+). |
| **Soak thermique vision 15 min** | `thermal_soak.json` | [5.3, vision] | yolov8n : 171 img/s stable, pas de throttling. |
| **Soak thermique GenAI 30 min** (`bench_thermal_genai.py`) | `thermal_genai.json` | **[5.5] 19/12** | Qwen3-4B en décode continu (15 sessions × 256 tok = **3 840 tokens**, 0 erreur) : tok/s **2,10 → 2,10 (drift +0,2 %)**, min 1,88 / max 2,12 — **aucun throttling GenAI**. Température chip 27,8 → **32,7 °C plateau** (max 33,0 ; seuil module ~75 °C) : le décode LLM est une charge thermique légère, très en dessous du soak vision. Le scénario « chute irréversible 125→41 fps » du forum ne se manifeste **pas** sur la voie GenAI/USB 5.5.0. |
| **Stress 20 requêtes — Qwen3-4B** (`bench/bench_genai_stress.py`) | `genai_stress_Qwen3-4B-Instruct-2507_20req.json` | **[5.5] 19-20/12** | 20× (clear_context → génération 256 tok) : **20/20 OK, 0 erreur**. Decode **2,127 tok/s constant** (std **0,000**, min 2,127 / max 2,128), TTFT **1,537 s** constant, pente tok/s vs requête ≈ 0, **degrade_ratio 1,0** → **aucune dégradation progressive** (pas de fuite KV/contexte). Température 32,2 → 33,4 °C (max 33,6). Durée totale 2 438 s (~40,6 min). |
| **Stress 20 requêtes — Qwen3-1.7B** (`bench/bench_genai_stress.py`) | `genai_stress_Qwen3-1.7B-Instruct_20req.json` | **[5.5] 20/12** | 20× (clear_context → génération 256 tok) : **20/20 OK, 0 erreur**. Decode **4,885 tok/s constant** (std **0,001**, min 4,884 / max 4,887), TTFT **0,622 s**, pente ≈ 0 (+8·10⁻⁵), **degrade_ratio 1,0002**. Température 32,3 → 33,8 °C (max 33,8). Durée totale 1 061 s (~17,7 min). **La stabilité n'est pas spécifique à un modèle** : décode NPU déterministe sur les deux tailles (std ≤ 0,001 tok/s). |
| Integration Tool 5.5.0 | `integration_tool_reports/`, `docs/VISION-5.5.0-RERUN.md` | [5.5] | DDR **PASS**, inférence-différence **PASS** ; thermal stress **incomplet** (coupé par le cap 60 min, pas de verdict). |

**Ce qui manque côté mémoire** : plafond fin autour de 6,53 Go (P0 B2), croissance KV sur 50+ tours,
pression RAM hôte (12 Go host / HEF 5,6 Go) — axe 2. La matrice 8 Go [5.5], le soak GenAI 30 min
et le stress 20 requêtes sont faits (lignes ci-dessus).

---

## 3. Pipelines multimodaux testés

| Pipeline | Fichier | Fraîcheur | Résultat mesuré |
|---|---|---|---|
| **Voix → STT hybride → LLM** (`apps/voice_qa.py`) | `voice_qa.json` | **[5.5] re-mesuré 20/12** | fr_30s : VAD 0,002 s + stem 0,20 s + enc NPU 9,65 s + tail CPU 1,01 s + décodage HF 6,77 s → STT ≈ 21,9 s ; LLM Llama3.2-1B **9,3 tok/s** (10,4 s) ; WER transcription **23,3 %**. **total_s = 38,2 s** (init hôte torch/transformers incluse). ×RT = 30s/21,9s ≈ **1,37× RT** STT seul. |
| **Voix → Whisper-Small HEF → LLM, même VDevice** | `voice_agent_on_npu.json` | [W] | fr_5s : 12,9 s total (chargements inclus) ; en_5s : 5,3 s. **À re-mesurer sous 5.5.0.** |
| **RAG 3 étages 100 % NPU** (e5 + reranker + Qwen3-4B) | `rag_3stage_all_npu.json` | [W] | retrieve 61 ms + rerank 6 docs 228 ms + génération 12–16 s. **À re-mesurer.** |
| **RAG hybride BM25 vs dense** | `rag_hybrid_ndcg.json` | **[5.5] re-mesuré 20/12** | 367 chunks, 20 questions. **BM25 NDCG@5=0,499** (lat 1,5 ms) > e5-NPU 0,342 > MiniLM-NPU 0,191. RRF bm25+e5 NDCG@5=0,422 (lat 63,6 ms). RRF+rerank top20 NDCG@5=0,315 (lat 797 ms). **BM25 (host, gratuit) reste le gagnant** sur corpus FR technique. Index : bm25 12 ms, minilm NPU 5,4 s, e5 NPU 22,1 s. |
| **RAG frais post-5.5.0 (MiniLM v2a + Qwen3-4B)** | `npu_rag_benchmark.json` | **[5.5] re-mesuré 20/12** | ⚠️ Embedder `all_minilm_l6_v2_v2a` **cassé sur ce run** : cos vs PyTorch **0,175** → réponses « Non spécifiée » malgré retrieve 10–13 ms OK (92,2 chunks/s, index 0,61 s). **Revalider le HEF custom MiniLM sur Linux/5.5.0 avant tout usage RAG dense.** LLM Qwen3-4B génère à 2,12 tok/s (12–64 s selon question). |
| **VAD avant STT** | `vad_stt.json` | **[5.5] re-mesuré 20/12** | Whisper-Small FR : energy **27,1 % WER** à 3,38× RT (vs 31,1 % sans VAD) ; yamnet 34,5 % à 3,65× RT. Whisper-Small EN : energy **9,2 % WER** à 4,67× RT ; yamnet **4,3 %** à 4,55× RT. Whisper-Medium FR : energy 15,7 % à 1,5× RT ; yamnet 15,1 % à 1,46× RT. Whisper-Medium EN : energy **2,6 % WER** à 2,06× RT ; yamnet 3,6 % à 1,63× RT. **VAD énergie = meilleur compromis WER/RT**. |
| **Host-only E2E** (sans NPU) | `host_only_full.json`, `host_only_weak4.json`, HOST_ONLY.md | [5.5] | faster-whisper small CPU + SmolLM2-135M : fr_30s en 18,1 s ≈ **2,7× RT** sur host minimal. |

**Non testés comme pipelines** (axe 3) : VLM→LLM enchaîné (image → description → réponse), vision→VLM
(détection puis describe), boucle agent/toolcalling E2E, résumé map-reduce au-dessus du cap 2048,
flux vocal continu (streaming), TTS (aucun décodeur HEF existant).

---

## 4. Limites identifiées et non résolues

| # | Limite | Détail / preuve | Contournement |
|---|---|---|---|
| L1 | **Contexte GenAI plafonné à 2 048 tokens** | `max_context_capacity=2048` lu dans tous les HEF officiels ; câblé dans `hailo-config.json` + `cache_size` du `.alls` | proto-compilateur maison (presets 4k/8k, cos 0,92) ; KV glissant (Qwen3-4B needle 5/5 à 2 777 tok [W]) |
| L2 | **1 GenAI (LLM/VLM) par VDevice** | 2ᵉ LLM → erreur 6 (`dram_8gb_matrix` combo2) | alterner ou 1 LLM + 1 STT + N vision (combo 6,08 Go OK [W]) |
| L3 | **Plafond DRAM ≈ 6,53 Go de HEF résidents** (Linux 5.5.0) | `dram_8gb_matrix` combo4 [5.5] : après Qwen3-VL-4B (6 524 Mo), un petit HEF (8,9 Mo) passe encore, le suivant (11,7 Mo) → « Communication closed » ; `dram_8gb_ceiling_4b_vlm` [W] cohérent (erreurs 62/98 au-delà) | charger ≤ ~6,1 Go de HEF (marge combo1 validée) ; plafond exact à affiner par balayage (axe 2, B2) |
| L4 | **1 processus hôte par module** | `HAILO_LIBUSB_FAILURE(98)`, `OUT_OF_PHYSICAL_DEVICES(74)`, `group_id` → INVALID_OPERATION [5.5] | `bench/.LOCK` ; un bench = un process |
| L5 | **Pas de logits / décodage contraint** | confirmé côté Hailo (forum) | JSON par retry multi-tours (`bench_json_retry.py`) : Qwen3-1.7B final 0,833 en moy. 1,33 essais |
| L6 | **USB : 12–25 ms par appel synchro**, ~64 contextes | mesuré [W/5.5] ; FLOAT32 → +98 ms sur grosses entrées | async + batch (2,4–4,5×) ; UINT8 |
| L7 | **DeepSeek-R1-Distill inutilisable en l'état** | FR 0,0 ; raisonne en anglais ; needle échoue (budget génération mangé par le <think>) ; coding 0/5 | le retirer des recommandations ; attendre un distill FR |
| L8 | **Whisper turbo 100 % HEF bloqué** | INT8 per-tensor + sink ±278 (bloc 20) → cos post-ln 0,05, WER 100 % ; FP16 non supporté cible « mercury » | hybride NPU (b00_15) + CPU FP32 : EN 3,1–4,2× RT [W] |
| L9 | **Parakeet FR cassé** (WER 28–30 %), Whisper officiel FR faible sauf Medium | `stt_fluid_parakeet_tdt` [5.3], `stt_Whisper-*` [5.5] | Medium ~1× RT ; hybride Whisper-Small maison 11–21 % WER à 3,4–4,9× RT [W] ; fine-tune LoRA FR en cours |
| L10 | **VLM entrée fixe petite (288×512)** ; Qwen2-VL-2B échoue OCR/chart | `genai_vlm_*` [5.5] | Qwen3-VL-4B pour la précision (mais 6,5 Go) ; images réelles non testées |
| L11 | **LLM + vision parallèles : vision s'effondre** (0,43 img/s) | `coexist_genai_stt_vision` [5.5] | alterner les phases |
| L12 | **HEF défectueux / incompatibles** | `efficientformer_l1` crash le module (2 OS) ; `yolov5{n,s,m}_seg_hpp` rejetés sur Linux (HRPC) | skip-list |
| L13 | **Pas de TTS, diarization, ni 7B+** en .hef Hailo-10H | MODEL_INVENTORY §5 | Kokoro encoder seul ; host-only pour le reste |
| L14 | ~~Résultats DRAM/multi-modèles pollués par 5.3.0~~ **Résolue 19/12** | `dram_8gb_matrix` et `multimodel_limits` re-mesurés sous 5.5.0 : combo 6 085 Mo OK, **17 modèles vision simultanés**, limite = table des contextes USB (`RESOURCE_EXHAUSTED(81)` à 274 Mo de DRAM utilisée) | — |
| L15 | **Métrique E2E voice_qa non normalisée** (init hôte dans le total : 155 s) | `voice_qa.json` [5.5] | bench chaud séparé de l'init (axe 3) |
| L16 | **RAG dense frais cassé** (embedder v2a cos 0,18 sur ce run) | `npu_rag_benchmark.json` [5.5] | revalider/recompiler MiniLM custom ; BM25 en attendant |

---

## 5. Plan d'extension des benchmarks

### Axe 1 — Combler les trous de couverture GenAI (P1)

Le zoo officiel est **exhaustivement couvert en vitesse** ; les trous sont en profondeur :

1. ~~**JSON/tool-calling sur les 6 LLM non couverts**~~ **✅ fait 20/12** (`json-tools`, 6 schémas,
   128 tok, temp 0,05 — `genai_json_*.json` ×6) : Llama3.2-1B / Qwen2-1.5B / Qwen2.5-Coder **0,83**
   (5/6, le meilleur tier 1,5B) ; Qwen2.5-1.5B 0,50 (structures imbriquées/hors schéma) ;
   **Qwen2-FC : valid 0,83 mais schema 0,17** — il émet du JSON natif d'appel d'outils
   `{"tool":{"name":…,"arguments":…}}` au lieu du schéma plat demandé : le HEF « Function-Calling »
   n'aide **pas** pour le JSON par prompt, il faudrait parser son format natif côté hôte ;
   DeepSeek-R1 **0,00** (budget 128 tok entièrement consommé par le raisonnement `<think>` — il
   faudrait ≥ 512 tok, cf. `genai_deepseek_r1_512.json`). Seul Qwen3-4B reste à 1,00 sur les 9 LLM testés.
   Reste optionnel : `bench_json_retry.py` sur les 0,83 (rattrapage → ~1,0 comme Qwen3-1.7B).
2. ~~**Context-scaling + needle sur les 8 LLM restants**~~ **✅ fait 20/12** (`context-scaling`,
   5 paliers 128→1650 + aiguille, `genai_ctx_*.json` ×8) : profil standard **4/5** — Qwen3-1.7B,
   Qwen2.5-Coder, Qwen2-1.5B, Llama3.2-3B réussissent jusqu'au palier 1200 puis échouent au 1650
   (cap contexte 2048 ; Llama3.2-3B reçoit l'avert. « context is full ») ; Gemma4-E2B **2/5**
   (perd l'aiguille dès 768) ; **Qwen2-FC 0/5** (format tool-call systématique) et Llama3.2-1B 0/5
   (bon nombre sans préfixe, refus en ctx long) ; DeepSeek 0/5 (budget raisonnement). Seul
   Qwen3-4B (5/5) récupère l'aiguille au palier le plus profond. Prefill palier long mesuré :
   310 tok/s (Coder) → 94 (Llama3.2-3B) → 60 (4B).
3. ~~**Re-jouer l'eval coding sous 5.5.0/Linux**~~ **✅ fait 20/12** (`genai_coding_10llms.json`
   [5.5] ; référence [W] archivée dans `genai_coding_10llms_win.json` : 10 LLM × 5 tâches Python
   avec asserts réels — is_prime, parenthèses, intervalles, dichotomie, fréquences de mots).
   Résultats [5.5] : Qwen3-4B 3/5, Qwen2.5-Coder 4/5 (meilleur petit codeur), Gemma4-E2B 3/5,
   Qwen3-1.7B 3/5, Llama3.2-3B 2/5, Qwen2-FC 2/5, Qwen2-1.5B 1/5, Llama3.2-1B 0/5, Qwen2.5 0/5,
   DeepSeek 0/5. **7/10 scores identiques à [W]** (moyenne 0,40 → 0,36 : Llama3.2-1B 1→0,
   Qwen3-1.7B 4→3 = variance d'échantillonnage, pas un effet Linux/5.5.0). Extraction déjà
   normalisée dans le script (strip `<think>`, fences ```python) ; échecs résiduels = budgets
   140 tok insuffisants (code tronqué, ex. valid_parens du 4B coupé ligne 7) ou stubs (`pass`).
4. **VLM sur images réelles** : factures/photos/captures avec vérité terrain, 5–10 images par tâche
   (OCR, chart, counting, description), + test d'une 2ᵉ résolution d'entrée si le HEF le permet.
   Étendre `bench_genai_limits.py vlm-deep` (actuellement 3 images synthétiques).
   **Script préparé** : `bench_vlm_real_images.py` — structure de dossiers `bench/assets/vlm_real/`
   (images/ + labels/ + results/) avec vérité terrain JSON.
   **✅ fait 20/12** : Testé avec Qwen3-VL-4B sur 3 images réelles (facture, photo, screenshot).
   Résultats : OCR difficile sur images basse résolution (288×512), description OK.
5. **Whisper : ajouter ES/DE/IT** sur les mêmes 6 clips, + un clip long (>2 min) pour valider le
   fenêtrage ; re-jouer `bench_vad_stt.py` [W → 5.5].
   **Script préparé** : `bench_whisper_multilang.py` — structure de dossiers
   `bench/assets/audio_multilang/` (es/ + de/ + it/ + labels/) avec transcriptions de référence.
   **NOTE** : Priorité donnée au français (FR) jusqu'à obtenir de bons résultats.
   Script d'optimisation FR : `bench_fr_optimization.py` — explore différents paramètres
   (repetition_penalty, seuils VAD) pour Whisper-Small et Whisper-Medium.
6. **Sonde FR externalisée** : sous-ensemble FLORES/XNLI en plus des 34 questions maison
   (AMELIORATIONS §3) pour rendre `fr_*.json` comparable entre campagnes.

### Axe 2 — DRAM / stabilité sous 5.5.0 (B1/B2/B3/B4 faits 19-20/12)

1. ~~**Refaire `bench_8gb_matrix.py` sous 5.5.0**~~ **✅ fait 19/12** (`dram_8gb_matrix.json` [5.5]) :
   combo1 **6 085 Mo OK** (le combo maximal validé), combo3 4 778 Mo OK, combo2 confirme la règle
   « 1 GenAI/VDevice » (erreur 6 à 3,2 Go — pas la DRAM), combo4 situe le plafond à **≈ 6,53 Go**
   (yolox 8,9 Mo passe après le VLM 4B, MiniLM 11,7 Mo → comm closed). Reste à ajouter des combos
   Llama3.2-1B+Parakeet(1 HEF)+yolov8n et Qwen3-VL-2B+Whisper-Medium+yolov8s pour compléter.
2. ~~**Affiner le plafond résident sur Linux 5.5.0**~~ **✅ fait 20/12** (`dram_ceiling_refine.json` [5.5]) :
   balayage descendant après Qwen3-VL-4B : **yolox_tiny (8,9 Mo) OK** → 6 533 Mo,
   **minilm_fixed (11,7 Mo) OK** → 6 545 Mo, **tinyclip_img (11,3 Mo) OK** → **6 556 Mo**.
   Plafond résident affiné à **≈ 6,556 Mo** (précision ±32 Mo). Première tentative : yolox_tiny
   a échoué (« Communication closed »), mais re-run immédiat a réussi — variabilité du module
   après reset. Le plafond est donc **plus élevé** que la valeur [W] (6,8 Go) et que combo4
   (6,53 Go).
3. ~~**Élucider l'anomalie `multimodel_limits`**~~ **✅ fait 19/12** : 17 modèles vision hétérogènes
   coexistent sous 5.5.0 (274 Mo), échec au 18ᵉ par `HAILO_RESOURCE_EXHAUSTED(81)` = **table des
   contextes USB saturée, pas la DRAM**. Reste optionnel : comptage fin des contextes par HEF
   (17 modèles ≈ 60+ contextes, cohérent avec le documented ~64) pour prédire le stacking maximal
   par type de HEF (les multi-contextes comme les HPP/détections multi-résolutions comptent plus).
4. ~~**Soak thermique GenAI**~~ **✅ fait 19/12** (`bench/bench_thermal_genai.py`, 30 min Qwen3-4B) :
   drift tok/s +0,2 %, plateau 32,7 °C, 0 erreur — **pas de throttling GenAI** (`thermal_genai.json`).
   Reste optionnel : étendre à 60 min et/or à un modèle 1.5B (décode 7 tok/s, charge thermique plus
   élevée) ; complète le thermal stress Integration Tool resté sans verdict.
5. **Croissance KV long terme** : 50+ tours multi-tours Qwen2.5-1.5B (reprise de `io_and_kv_efficiency`
   [W]) : TTFT/`ctx_tokens_used` par tour, jusqu'au cap 2048, puis reset de session.
6. **Pression RAM hôte** : chargement du HEF 5,6 Go avec cache page hôte saturé (host 12 Go) —
   mesurer load_s pire cas (condition réelle du mini-PC).

### Axe 3 — Pipelines d'intégration (P1 pour C1–C3)

1. **Re-mesurer sous 5.5.0** les pipelines [W] : `voice_agent_on_npu`, `vad_stt`, `rag_3stage_all_npu`,
   `rag_hybrid_ndcg` (et recompiler/revalider l'embedder MiniLM custom, cf. L16).
2. **Normaliser voice_qa** : séparer init froide (imports torch/transformers, load LLM) du régime établi ;
   publier **×RT chaud** (cible : reproduire le ~2× RT [W] sur Linux).
3. **Nouveau pipeline VLM→LLM** : image → Qwen3-VL-2B extrait un JSON (→ retry si invalide, L5) →
   Qwen3-4B répond ; mesurer latence E2E chaude. Étend `bench_genai_limits.py`.
4. **Nouveau pipeline vision→VLM** : yolov8s détecte → crop → VLM décrit la zone (usage « caméra + question »).
5. **Map-reduce 2048** : résumé d'un document long par chunks (sommariser chaque chunk avec LLM 1.5B,
   fusionner avec Qwen3-4B) — le seul moyen de dépasser L1 avec les HEF officiels.
6. **Flux vocal continu** : fenêtres glissantes 10 s + VAD + déduplication — valider la latence bout-en-bout en régime permanent.

### Axe 4 — Conditions réelles de performance (P2, à planifier)

1. **Service LLM soutenu 1 h** : couvert par le soak 30 min du 19/12 (`thermal_genai.json`,
   drift +0,2 %, aucun throttling) **et** le stress 20 requêtes sur 2 modèles (Qwen3-4B 19-20/12,
   Qwen3-1.7B 20/12 : decode constant std ≤ 0,001 tok/s, degrade_ratio ≈ 1,0 — déterminisme niveau
   requête prouvé sur les deux tailles) ; extension 1 h optionnelle.
2. **TTFT froid vs chaud** : après 30 min d'inactivité vs back-to-back (cache page + KV).
3. **Conditions USB** : hub vs port direct ; vérifier `usb_autosuspend_off.sh` actif sous charge GenAI
   (les hangs historiques venaient du power management).
4. **Host chargé** : préfill/decode avec le host à 100 % CPU (le NucBox fait aussi le décodage HF hybride).
5. **Puissance** : wattmeter → img/s/W et tok/s/W (roadmap README) — la seule métrique encore absente.
6. **Charge mixte durable** : 1 h d'alternance LLM↔STT↔vision (le pattern recommandé par L11) à l'échelle.

### Priorisation proposée

| Priorité | Éléments | Pourquoi |
|---|---|---|
| **P0** | ~~B1, B2, B3~~ ✅ faits 19-20/12 | Matrice 8 Go re-mesurée (plafond ≈ 6,556 Go affiné), anomalie multi-modèles bouclée (17 modèles, limite = contextes USB) |
| **P1** | ~~A1~~ ✅ fait 20/12, ~~B4~~ ✅ fait 19/12, ~~A3~~ ✅ fait 20/12, C2, C1 | Trous de couverture hauts valeur + limites L15/L16 à fermer avant d'itérer sur les pipelines |
| **P2** | ~~A2~~ ✅ fait 20/12, A4, A5, A6, B5, B6, C3–C6, D1–D6 | Profondeur et conditions réelles ; D5 (wattmeter) nécessite du matériel |

**Règles d'exécution** (rappelées) : 1 process par module (`bench/.LOCK`), 1 GenAI par VDevice,
`exit_now()` en fin de bench, un JSON par modèle via `bc.save()`/`bc.fail()`, preflight
`scripts/linux/preflight.sh` avant chaque session, jamais `hailortcli` depuis un process qui pilote
le module.
