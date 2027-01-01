# Chantiers restants — Vitesse, Performances & Robustesse (UGen300)

Ce document recense ce qui reste à faire pour continuer à tirer le maximum de l'ASUS UGen300 (Hailo-10H, USB-C, HailoRT 5.5.0), après l'intégration des optimisations zéro-PyTorch, du pipelining STT, de l'OCR async `UINT8`, de l'auto-prefix KV et des nouvelles tâches vision (`upscale`, `clip_embed`).

> **Périmètre et garde-fous** : voir [FIRMWARE_AND_UNLOCK_ANALYSIS.md](FIRMWARE_AND_UNLOCK_ANALYSIS.md). Le module est en `lcs=5` (secure boot actif) : tous les chantiers ci-dessous sont 100 % logiciels, compilateur (DFC) ou mesure plateforme, sans flash de firmware non signé.

---

## 1. État actuel (acquis & vérifiés)

| Domaine | Résultat mesuré | Référence |
|---|---|---|
| **STT HTTP `npu-turbo-ct2` (pipeliné)** | `12,07× → 15,16× RT` en moyenne (`+25,6 %`, jusqu'à `19,51× RT` sur `en_30s`), `WER 7,07 %` | `bench/results/stt_server_pipelined_turbo.json` |
| **STT HTTP `npu-ct2` (Whisper-Small ORT INT8)** | `25,02× RT` en batch / `22,33× RT` pipeliné, `WER 9,68 %` | `bench/results/stt_server_npu_ort_ct2.json` |
| **OCR (`invoice_2024_001.jpg`)** | `2 132,3 ms → 967,3 ms` (`2,20×`, async + `UINT8` natif) | `bench/results/ocr_async_unlock.json` |
| **Reranker (`ms_marco_reranker.hef`)** | Chargement `6,9 s → 0,4 s` (`17×`), zéro PyTorch, `36,48 ms/doc` | `bench/results/rerank_async_unlock.json` |
| **Auto-prefix KV (`Llama3.2-1B-Instruct`)** | TTFT `692,7 ms → 339,0 ms` (`2,04×`) sur prompts système OpenAI répétés | `bench/results/auto_prefix_kv.json` |
| **Nouvelles tâches vision serveur** | `upscale` (`spanf_x4.hef`, `15,0 fps` async4) & `clip_embed` (`siglip2_b_32_256_image_encoder.hef`, `64,4 fps` async4) | `bench/results/vision_new_models.json` |
| **Suite de tests & cohérence** | `116/116 OK` (`skipped=2`), `459 JSON`, `check_readme_numbers.py` `11/11 OK` | `bench/results/stt_matrix.json` |

---

## 2. Chantiers P0 — Gains immédiats (logiciel pur, sans Docker)

### 2.1 Calibration du seuil Auto-Prefix KV (`ugen300/llm.py`)
- **Constat** : sur `Llama3.2-1B-Instruct`, un prompt système de ~600 caractères voit son **TTFT divisé par 2,04×** (`692,7 → 339,0 ms`), mais `load_context()` coûte ~`947 ms` sur USB, ce qui rend le temps *total* légèrement plus élevé (`4,51 s → 5,10 s`).
- **Actions** :
  - Mesurer la courbe de rentabilité `(longueur prompt, TTFT cold, load_context_ms, total_ms)` pour `Llama3.2-1B-Instruct`, `Qwen2.5-1.5B-Instruct` et `Qwen3-4B-Instruct-2507`.
  - Remplacer le seuil fixe `AUTO_PREFIX_MIN_CHARS = 400` par un seuil calibré (ou par modèle) visant un gain net sur le temps **total** (probablement ≥ `1 500–2 000` caractères sur 1B, plus bas sur 4B).
  - Optionnel : précharger/sauvegarder le KV snapshot de façon asynchrone entre deux requêtes pour masquer `save_context()`.
- **Validation** : `bench/bench_auto_prefix_kv.py` montrant `warm_total_ms < cold_total_ms` au-dessus du seuil.

### 2.2 Routage adaptatif `stt_encode` vs `stt_encode_stream` (`ugen300/server.py`)
- **Constat** : le pipelining fenêtre-par-fenêtre apporte **+25,6 %** sur `npu-turbo-ct2` (`encode_s ≈ decode_s`), mais perd un peu sur `npu-ct2` Small (`25,02× → 22,33× RT`) car l'encodage y est très rapide (~88 ms/fenêtre) et le dispatch IPC par fenêtre domine.
- **Actions** :
  - Dans `WorkerSupervisor.transcribe()`, utiliser `stt_encode_stream` lorsque `self.stt_backend == "npu-turbo-ct2"` (et idéalement `len(audio) > 10 s`), et conserver `stt_encode` (batch unique) pour `npu-ct2` Small et les clips courts (`≤ 10 s`).
  - Exposer un flag optionnel `--stt-pipeline auto|on|off` pour les benchmarks reproductibles.
- **Validation** : combiner `~25× RT` (Small) et `~15,2× RT` (Turbo) par défaut sur le même serveur.

### 2.3 Isolation du benchmark `UINT8` natif sur les embedders (`minilm_l6_v2_fixed.hef`, `multilingual_e5_small.hef`)
- **Constat** : les deux HEF exposent des entrées/sorties natives `UINT8`, actuellement exécutées en `FLOAT32` (`182,3` et `21,1 chunks/s` en `async8`). `bench/bench_embed_native.py` plante (`0xC0000409`) quand il charge simultanément les deux `InferModel` (`FLOAT32` et `UINT8`) dans le même processus.
- **Actions** :
  - Scinder le benchmark en **deux sous-processus** (un pour `FLOAT32`, un pour `UINT8` sync/async) pour isoler proprement la cause du crash (`double InferModel` vs `UINT8 run_async`).
  - Si `UINT8` async est stable et plus rapide, basculer `NpuEmbedder` en `UINT8` natif avec déquantification NumPy.
- **Validation** : comparaison débit (`chunks/s`) + cosinus vs référence `FLOAT32` ≥ `0,999`.

### 2.4 Suppression de PyTorch dans `apps/voice_qa.py`
- **Constat** : `apps/npu_rag.py` est déjà zéro-PyTorch, mais `apps/voice_qa.py` importe encore `torch` et `transformers` dans `stt_hybrid()`.
- **Actions** :
  - Remplacer l'encodage manuel dans `stt_hybrid()` par `HybridWhisperTranscriber(prefer_ort=True)` (ou `HybridTurboEncoder` via `--turbo`), et réutiliser `ugen300.stt.vad_energy` / `split_audio_smart`.
- **Validation** : temps de démarrage à froid réduit, `torch` absent de `sys.modules`, même WER sur `fr_30s.wav` / `en_30s.wav`.

### 2.5 Hygiène tests & `preflight.py` sous Windows
- **Actions** :
  - Corriger les `ResourceWarning: unclosed <socket.socket>` restants dans la suite `tests/`.
  - Fiabiliser la lecture `powercfg` USB3 LPM / selective suspend dans `bench/preflight.py` (aujourd'hui `{'ac': None, 'dc': None}` provoque un faux `[FAIL]` même quand la sonde `squeezenet_v1.1` est OK à `1,99 ms`).
- **Validation** : `tests` sans `ResourceWarning` et `bench/preflight.py --probe` sans faux négatif Windows.

---

## 3. Chantiers P1 — Nouvelles capacités & compilation DFC 5.5.0

### 3.1 Encodeur texte `SigLIP-2` pour recherche multimodale complète
- **Constat** : `task="clip_embed"` tourne déjà à `64,4 fps` (async4) sur `siglip2_b_32_256_image_encoder.hef`.
- **Actions** :
  - Ajouter l'encodeur texte `SigLIP-2` côté host (ONNX INT8, zéro PyTorch) et un endpoint ou script de démo de recherche texte → image locale (RAG multimodal).
- **Validation** : rappel top-1/top-5 sur un jeu d'images de `bench/assets/`.

### 3.2 `Gemma-4 E2B` / contournement ONNX par construction directe HN
- **Constat** : `repos/gemma4-hailo10h/docs/NOTES.md` documente la construction `ClientRunner(hn=dict)` sans passer par l'export ONNX/Keras (contourne les bugs DFC 5.5.0 sur Moonshine / Gemma).
- **Prérequis** : acceptation manuelle de la licence Hugging Face `google/gemma-4-E2B-it` + Docker DFC 5.5.0.
- **Validation** : compilation HEF + parité cosinus + benchmark tok/s sur UGen300.

### 3.3 Repros HailoRT `0xC0000409` prêts pour `community.hailo.ai`
- **Constat** : deux bugs natifs HailoRT 5.5.0 sous Windows sont identifiés :
  1. `ms_marco_reranker.hef` dans `run_async()` (crash `0xC0000409`).
  2. Coexistence / double `InferModel` sur `minilm_l6_v2_fixed.hef` (à confirmer via le chantier 2.3).
- **Actions** : scripts de repro minimalistes locaux (publication externe uniquement sur accord explicite).

### 3.4 Benchmark `SPANF ×4` end-to-end HTTP
- Mesurer la latence complète HTTP (`/v1/vision`, `task="upscale"`), incluant décodage + encodage PNG `2048×2048` + transfert base64/shm, et optimiser si la sérialisation PNG devient le goulot (ex. option JPEG/WebP ou binaire brut).

---

## 4. Chantiers P2 — Plateforme, USB & matériel

### 4.1 Campagne comparative Linux (`scripts/linux/run_m1_m3.sh`)
- **Objectif** : mesurer M1–M3 sous Linux (`load_context`, bande passante KV réelle vs plafond `42–75 MB/s`, latence bulk USB) afin de séparer ce qui vient de la pile Windows HailoRT vs du silicium / lien USB.
- **Validation** : JSON ajoutés dans `bench/results/` et intégrés au rapport global.

### 4.2 Stabilité thermique et horloge (`TI HD3SS3220`)
- Le contrôleur USB-C négocie la fréquence selon le courant (`900/1500/3000 mA → 300/450/600 MHz`).
- **Actions** : test d'endurance (10–15 min) en charge mixte LLM + Vision + STT à `600 MHz`, en surveillant throttling, latence p95 et éventuelles déconnexions USB.

### 4.3 Service / résilience hôte (optionnel)
- Ajouter un mode watchdog / auto-redémarrage propre du serveur HTTP en cas de débranchement USB (uniquement sur décision utilisateur si un service Windows SYSTEM est envisagé).

---

## 5. Matrice de priorisation

| Priorité | Chantier | Gain attendu | Effort | Risque |
|---|---|---|---|---|
| **P0** | 2.2 Routage adaptatif STT (`auto`) | `+25,6 %` Turbo sans perte Small (`25× RT`) | Faible | Très faible |
| **P0** | 2.1 Calibration seuil Auto-Prefix KV | Gain net sur temps *total* LLM | Faible | Très faible |
| **P0** | 2.3 Benchmark `UINT8` natif embedders isolé | Bande passante USB / débit RAG | Faible | Faible |
| **P0** | 2.4 `apps/voice_qa.py` zéro-PyTorch | Démarrage instantané, RAM réduite | Moyen | Faible |
| **P0** | 2.5 Tests sans `ResourceWarning` + `preflight` | Robustesse CI / diagnostic | Faible | Très faible |
| **P1** | 3.1 `SigLIP-2` texte + recherche multimodale | Nouvelle capacité RAG image | Moyen | Faible |
| **P1** | 3.4 Benchmark HTTP `upscale` + format sortie | Latence pipeline image `4×` | Faible | Très faible |
| **P1** | 3.2 `Gemma-4 E2B` direct HN | Nouveau modèle LLM/VLM | Élevé | Moyen (licence HF + DFC) |
| **P1** | 3.3 Repros HailoRT `0xC0000409` | Amélioration amont pilote | Faible | Très faible |
| **P2** | 4.1 Campagne Linux M1–M3 | Mesure écart Windows vs Linux | Moyen | Faible |
| **P2** | 4.2 Endurance thermique `600 MHz` | Robustesse charge continue | Faible | Faible |
