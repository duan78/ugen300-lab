# Chantiers restants — Vitesse, Performances & Robustesse (UGen300)

Ce document recense ce qui reste à faire pour continuer à tirer le maximum de l'ASUS UGen300 (Hailo-10H, USB-C, HailoRT 5.5.0), après l'intégration des optimisations zéro-PyTorch, du pipelining STT, de l'OCR async `UINT8`, de l'auto-prefix KV et des nouvelles tâches vision (`upscale`, `clip_embed`).

> **Périmètre et garde-fous** : voir [FIRMWARE_AND_UNLOCK_ANALYSIS.md](FIRMWARE_AND_UNLOCK_ANALYSIS.md). Le module est en `lcs=5` (secure boot actif) : tous les chantiers ci-dessous sont 100 % logiciels, compilateur (DFC) ou mesure plateforme, sans flash de firmware non signé.
>
> **Mise à jour 2027-01-01** : les chantiers P0 (2.1 → 2.5), P1 3.1, 3.3, 3.4 et P2 4.2 ont été traités et validés sur le module — chaque section porte son statut. Restent ouverts : 3.2 (licence HF + Docker DFC), 4.1 (module sur la box Ubuntu), 4.3 (décision utilisateur).

---

## 1. État actuel (acquis & vérifiés)

| Domaine | Résultat mesuré | Référence |
|---|---|---|
| **STT `npu-turbo-ct2` (routage auto 2.2)** | `15,45× RT` moyen (`WER 7,07 %`) — clips > 10 s pipelinés (19,18×/18,71×), clips 5 s en batch (9,73×/10,36× vs 8,9×/9,93× pipelinés) | `bench/results/stt_server_auto_turbo.json` |
| **STT `npu-ct2` (routage auto 2.2)** | `24,02× RT` moyen en batch (`WER 9,68 %`) — retrouve le ~25× perdu par le pipelining (22,33×) | `bench/results/stt_server_auto_small.json` |
| **OCR (`invoice_2024_001.jpg`)** | `2 132,3 ms → 967,3 ms` (`2,20×`, async + `UINT8` natif) | `bench/results/ocr_async_unlock.json` |
| **Reranker (`ms_marco_reranker.hef`)** | Chargement `6,9 s → 0,4 s` (`17×`), zéro PyTorch, `36,48 ms/doc` | `bench/results/rerank_async_unlock.json` |
| **Auto-prefix KV (seuils calibrés 2.1)** | TTFT `695,0 → 339,9 ms` (`2,04×`) sur répétitions (seuil forcé) ; seuils par modèle écrits : 1B `1500` / Qwen2.5-1.5B `1200` / Qwen3-4B `1200` car. | `bench/results/auto_prefix_kv.json` + `auto_prefix_kv_calibration.json` |
| **Upscale HTTP 3.4** | `PNG 262,6 ms / 5,07 MB` → **`JPEG q95 153,1 ms / 0,74 MB`** (`-42 %` e2e, `-85 %` payload) ; WebP perd (encode 216 ms). `out_format` + stages (`prep/infer/encode`) exposés | `bench/results/upscale_http.json` |
| **Recherche multimodale SigLIP-2 (3.1)** | Texte+image sur NPU zéro-PyTorch : **top-1 100 % / top-5 100 %** (3 requêtes × 3 images bench) ; tour texte ≈ HF (cos 0,97-1,00), tour image ≈ HF (cos 0,90-0,93) | `bench/results/siglip2_multimodal_search.json` |
| **voice_qa zéro-PyTorch (2.4)** | `WER 8,7 %` sur `en_30s` (vs 9,48 % voie torch), STT `6,5 s`/30 s, `torch` absent de `sys.modules` (assert en fin de run) | `bench/results/voice_qa.json` |
| **Endurance 600 MHz (4.2)** | 12 min charge mixte LLM+Vision+STT : 459 req (3×153), **0 erreur, 0 déconnexion**, horloge `600 MHz` constante, `41,6 °C` plate, p95 stables (aucun throttling) | `bench/results/thermal_endurance_600mhz.json` |
| **Suite de tests & cohérence** | `117/117 OK` (`skipped=2`), `0 ResourceWarning`, `467 JSON`, `check_readme_numbers.py` `OK` | `tests/` |

---

## 2. Chantiers P0 — Gains immédiats (logiciel pur, sans Docker)

### 2.1 Calibration du seuil Auto-Prefix KV (`ugen300/llm.py`) — ✅ FAIT (2027-01-01)
- **Courbes mesurées** (`bench_auto_prefix_kv.py --calibrate`, 3 modèles × 7 longueurs × miss/saved/hit, un sous-processus par modèle) :
  - Llama3.2-1B : kv_load ≈ 0,9 s ; gain net total +97 ms à 1593 car., +1443 ms à 3186 car. ; break-even ≈ 1350 car. → **seuil 1500**.
  - Qwen2.5-1.5B : à 999 car. le hit **perd 71 ms** (kv_load 806 ms > gain TTFT) ; +322 ms à 1593 ; break-even ≈ 1120 → **seuil 1200**.
  - Qwen3-4B : kv_load massif (≈ 3,4 s USB) mais préfill ≈ 5 ms/char ; break-even ≈ 975 → **seuil 1200** (marge, mesures bruitées ±2 s sur les totaux 4B).
- **Implémentation** : `AUTO_PREFIX_MIN_CHARS_BY_MODEL` + `_auto_prefix_min_chars()` (override env `UGEN_AUTO_PREFIX_MIN_CHARS` pour les benchs). Headline revalidée avec seuil forcé : TTFT `695,0 → 339,9 ms` (`2,04×`), warm total 5091 ms vs cold 4523 ms à 600 car. — d'où le désengagement automatique sous le seuil calibré.
- **Optionnel restant** : précharger/sauvegarder le KV snapshot de façon asynchrone entre deux requêtes (non traité).

### 2.2 Routage adaptatif `stt_encode` vs `stt_encode_stream` (`ugen300/server.py`) — ✅ FAIT (2027-01-01)
- **Implémentation** : `--stt-pipeline auto|on|off` (défaut `auto`) ; `auto` = pipeliné uniquement pour `npu-turbo-ct2` sur clips > 10 s (estimation de durée via header WAV), batch (`stt_encode` + un seul `decode` multi-fenêtres) sinon ; `_stt_transcribe_batch` retourne la même forme de réponse avec `stages.pipelined=false, mode=batch`.
- **Validation** : combiné par défaut sur le même serveur = `24,02× RT` (Small) + `15,45× RT` (Turbo), WER identiques (9,68 % / 7,07 %) — le Turbo en auto **dépassé** le pipeliné pur (15,16×) grâce aux clips courts en batch.
- **Tests** : matrice de routage mock (`auto`/`on`/`off` × longueur clip) dans `tests/test_ugen300_audit.py::TestNpuCt2Backend`.
- **Piège corrigé au passage** : `bench_server_stt_npu_ct2.py` ne passe plus son défaut `fw_small_ct2` au backend turbo (décodeur 768-dim vs fenêtres 1280-dim → erreur de forme) ; sans `--stt-model`, le serveur prend `DEFAULT_TURBO_CT2`.

### 2.3 Benchmark `UINT8` natif sur les embedders — ✅ FAIT (verdict : pas de bascule)
- **Le bench scindé a tranché** : le crash `0xC0000409` du bench initial n'est **ni** le double InferModel **ni** l'usage UINT8 en soi — tous les modes isolés passent (f32 async, u8 sync, u8 async, double InferModel, voir `bench/repros/README.md`). Le child UINT8 de `bench_embed_native.py` a planté en ~1,3 s sans output, lancé ~0,1 s après le `exit_now` du child F32 → suspicion de **course au handoff USB** entre process successifs (à confirmer : 2 process enchaînés < 200 ms vs délai 5 s).
- **Décision** : `NpuEmbedder` reste en FLOAT32 (182,0 chunks/s minilm confirmé dans `bench/results/embed_native_uint8_ab.json`) — la condition « UINT8 stable et plus rapide » n'est pas démontrée.
- **Fichiers** : `bench/bench_embed_native.py` (parent + child par phase), `bench/repros/` (locaux, non publiés).

### 2.4 Suppression de PyTorch dans `apps/voice_qa.py` — ✅ FAIT (2027-01-01)
- **Implémentation** : VAD `ugen300.stt.vad_energy_causal` + `split_audio_smart` ; encodage dans un **process enfant** qui possède le VDevice (`HybridWhisperTranscriber(prefer_ort=True, decoder="ort-ct2")` ou `HybridTurboEncoder` via `--turbo`) ; décodage CT2 dans le parent (sans VDevice — rule 12), détruit avant l'ouverture genai ; import `onnxruntime` **avant** `hailo_platform` dans l'enfant (règle DLL Windows) ; `torch`/`transformers` réservés au chemin optionnel `--host-only`.
- **Validation** : `WER 8,7 %` (en_30s) vs 9,48 % voie torch ; STT 30 s en 6,5 s ; `assert "torch" not in sys.modules` en fin de run NPU ; résultat `bench/results/voice_qa.json` (`zero_pytorch_stt: true`).

### 2.5 Hygiène tests & `preflight.py` sous Windows — ✅ FAIT (2027-01-01)
- `ResourceWarning` : 0 restant (fermeture des `HTTPError` + `server.server_close()` manquants dans `tests/test_ugen300_audit.py`) ; suite `117/117 OK`.
- `preflight.py` : parsing powercfg locale-proof (fallback « 2 tokens 0x = AC/DC ») ; sortie non analysable → **WARN** au lieu d'un faux FAIL (la sonde squeezenet reste l'autorité) ; `PREFLIGHT OK` complet sur la machine.

---

## 3. Chantiers P1 — Nouvelles capacités & compilation DFC 5.5.0

### 3.1 Encodeur texte `SigLIP-2` + recherche multimodale — ✅ FAIT (2027-01-01)
- **Implémentation** (`apps/multimodal_search.py`) : les deux tours tournent sur le NPU, zéro PyTorch — image `siglip2_b_32_256_image_encoder.hef` (256×256×3 UINT8 → 768), texte `siglip2_b_32_256_text_encoder.hef` (embeddings de tokens pré-calculés [1,64,768] UINT16 → 768). Tables host construites par téléchargement *ranged HTTP* ciblé du safetensors (`custom_models/export_siglip2_tables.py`, sans télécharger les 408 tenseurs).
- **Interface texte établie empiriquement** (validée contre HF `google/siglip2-base-patch32-256`, cos 0,97-1,00) : tokenizer style Gemma (`<pad>`=0, `<eos>`=1, pas de BOS), `emb(token) + pos` pour les tokens réels, **pads = embedding du token 0 SANS position** (le compile zoo gère les pads à sa façon — 0,74 d'alignement si on met les positions sur les pads). Sortie NPU = features projetées (pas de LN/head host requis — la variante `--head host` est fournie pour diagnostic).
- **Calibres HF confirmés** : image NPU vs HF 0,90-0,93 ; cosinus croisé SigLIP2 petit par nature (match ≈ 0,11-0,15, mismatch ≈ 0,01 — loss sigmoïde).
- **Validation** : top-1 100 % / top-5 100 % sur les 3 requêtes bench (`bench/results/siglip2_multimodal_search.json`).

### 3.2 `Gemma-4 E2B` / contournement ONNX par construction directe HN — ⏸ BLOQUÉ (prérequis utilisateur)
- **Prérequis** : acceptation manuelle de la licence Hugging Face `google/gemma-4-E2B-it` + Docker DFC 5.5.0. Non débloqué à ce jour.

### 3.3 Repros HailoRT `0xC0000409` prêts pour `community.hailo.ai` — ✅ SCRIPTS PRÊTS, NON PUBLIÉS (crashs non reproduits en iso)
- **État** : 2 scripts minimaux + README dans `bench/repros/` (publication externe uniquement sur accord explicite d'Arnaud).
- **Résultat de la session** : le crash reranker (run_async) ne se reproduit ni à 1 ni à 8 jobs avec buffers à zéro ; aucun mode UINT8/double-InferModel iso ne plante. Le seul crash observé (child UINT8 du bench, 1,3 s, sans output) pointe vers une course au handoff USB entre process successifs. Les repros restent en l'état avec les pistes de reproduction documentées ; rien à publier tant que la cause n'est pas isolée.

### 3.4 Benchmark `SPANF ×4` end-to-end HTTP — ✅ FAIT (2027-01-01)
- **Mesures** (`bench/bench_upscale_http.py`, serveur réel, Llama résidente) : NPU 109,6 ms ; sérialisation PNG 2048×2048 = 87,2 ms + 5,07 MB de payload → e2e 262,6 ms ; **JPEG q95 : encode 7,9 ms, 0,74 MB → e2e 153,1 ms (-42 %)** ; WebP perd (encode 216 ms sur ce CPU).
- **Optimisation livrée** : champ `out_format: png|jpeg|webp` sur `/v1/vision/infer` (upscale/restore) + `stages {prep_ms, infer_ms, encode_ms}` et `out_bytes` dans la réponse.

---

## 4. Chantiers P2 — Plateforme, USB & matériel

### 4.1 Campagne comparative Linux (`scripts/linux/run_m1_m3.sh`) — ⏸ PRÊT (module sur Windows)
- **Runbook complet de la session Ubuntu** : [`docs/LINUX-SESSION-RUNBOOK.md`](docs/LINUX-SESSION-RUNBOOK.md) (préparation, assets git-ignorés à copier/régénérer, M1-M3, validation des unlocks 2027-01-01 en suffixe `_linux`, pièges Linux, retour Windows).
- À lancer quand le module retourne sur la box Ubuntu 24.04 (HailoRT 5.5.0, user `mini`) : JSON `*_linux.json` ajoutés dans `bench/results/`, puis comparaison Windows vs Linux ici.

### 4.2 Stabilité thermique et horloge (`TI HD3SS3220`) — ✅ FAIT (2027-01-01)
- **Endurance 12 min** (`bench/bench_thermal_endurance.py`, serveur réel + 3 threads clients chat/upscale/STT) : 459 requêtes, **0 erreur, 0 déconnexion**, `600 MHz` constant (négociation 3A), `41,6 °C` plate, p95 stables du début à la fin (aucun throttling, aucune dérive) → `bench/results/thermal_endurance_600mhz.json`.

### 4.3 Service / résilience hôte (optionnel) — ⏸ EN ATTENTE DE DÉCISION
- Mode watchdog / auto-redémarrage du serveur HTTP en cas de débranchement USB : uniquement sur décision utilisateur (service Windows SYSTEM envisagé).

---

## 5. Matrice de priorisation (état au 2027-01-01)

| Priorité | Chantier | Statut | Résultat |
|---|---|---|---|
| **P0** | 2.2 Routage adaptatif STT (`auto`) | ✅ FAIT | Small 24,02× + Turbo 15,45× par défaut, WER inchangés |
| **P0** | 2.1 Calibration seuil Auto-Prefix KV | ✅ FAIT | Seuils 1500/1200/1200 car. ; headline 2,04× TTFT forcé |
| **P0** | 2.3 Benchmark `UINT8` natif embedders isolé | ✅ FAIT | UINT8 n'est pas en cause ; handoff USB suspecté ; FLOAT32 conservé |
| **P0** | 2.4 `apps/voice_qa.py` zéro-PyTorch | ✅ FAIT | WER 8,7 % (en_30s), torch absent du chemin NPU |
| **P0** | 2.5 Tests sans `ResourceWarning` + `preflight` | ✅ FAIT | 117/117, 0 warning, preflight locale-proof |
| **P1** | 3.1 `SigLIP-2` texte + recherche multimodale | ✅ FAIT | top-1/top-5 100 %, tours alignées HF (0,97-1,00 / 0,90-0,93) |
| **P1** | 3.4 Benchmark HTTP `upscale` + format sortie | ✅ FAIT | JPEG q95 : -42 % e2e, -85 % payload ; `out_format` + stages |
| **P1** | 3.2 `Gemma-4 E2B` direct HN | ⏸ BLOQUÉ | licence HF + Docker DFC (Arnaud) |
| **P1** | 3.3 Repros HailoRT `0xC0000409` | ✅ SCRIPTS PRÊTS | non reproduits en iso ; non publiés (accord requis) |
| **P2** | 4.1 Campagne Linux M1–M3 | ⏸ BLOQUÉ | module actuellement sur Windows |
| **P2** | 4.2 Endurance thermique `600 MHz` | ✅ FAIT | 12 min, 459 req, 0 erreur, 600 MHz constant, 41,6 °C |
| **P2** | 4.3 Watchdog USB (optionnel) | ⏸ EN ATTENTE | décision utilisateur |
