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

### 2.3 Benchmark `UINT8` natif sur les embedders — ✅ FAIT + **BASCULE IMPLÉMENTÉE** (rectification 2027-01-01 soir)
- **Cause racine du crash `0xC0000409` trouvée (session Linux)** : la **signature du callback async** — pyhailort 5.5.0 appelle `callback(completion_info=...)` par mot clé ; l'ancienne `on_done(ci)` positionnelle levait un TypeError dans le wrapper C++ → abort natif (0xC0000409 Windows / rc -6 Linux). Avec `on_done(completion_info=None, **_kw)` (fix `2a539b4`) + le dossier `_tmp/` créé (`8dc89dc`), les phases u8 **passent des deux côtés**. La thèse « course au handoff USB » est **réfutée** (elle n'expliquait pas rc -6 côté Linux).
- **Mesures Linux** (`bench/results/embed_native_uint8_ab_linux.json`, n=64 depth=8) : minilm u8 async **247,7 ch/s vs f32 169,9 (+46 %)**, e5 neutre (21,2 vs 21,1), **cos vs f32 = 1,0** sur les deux → la condition « UINT8 stable et plus rapide » est **remplie**.
- **Bascule ACTIVE PARTOUT** : `NpuEmbedder(native_u8="auto")` = ON sur tous les OS — **re-test Windows réussi** (`bench/results/embed_native_uint8_ab.json` : minilm u8 async **247,6 vs f32 182,3 ch/s (+36 %)**, e5 neutre, cos 1,0) et **l'implémentation `NpuEmbedder` elle-même validée sur le hardware** (246,9 vs 183,4 ch/s, ×1,35, cos 1,000000). Env `UGEN_EMBED_NATIVE_U8=0/1` pour forcer le FLOAT32. Quantization affine via les `quant_infos` du HEF, déquantification de la sortie avant pooling ; tests mock (`TestEmbedNativeU8`).
- **Fichiers** : `bench/bench_embed_native.py` (fix callback), `ugen300/embeddings.py` (`resolve_native_u8` + chemin u8), `bench/repros/README.md` (rectification).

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

### 3.2 `Gemma-4 E2B` — 🔴 RÉSOLU (2027-01-01 soir) : licence HF acceptée (Arnaud7513), 12 HEFs + tables hôtes installés, **mais le runtime multi-chunk est PCIe-only** — la table de contextes USB sature à 5/12 chunks (~118 requis vs 46-57) → voir L4 (`bench/results/l4_gemma4_e2b_usb_verdict.json`) et `NEXT_WORKSTREAMS.md`
- **Prérequis** : acceptation manuelle de la licence Hugging Face `google/gemma-4-E2B-it` + Docker DFC 5.5.0. Non débloqué à ce jour.

### 3.3 Repros HailoRT `0xC0000409` prêts pour `community.hailo.ai` — ✅ SCRIPTS PRÊTS, NON PUBLIÉS (crashs non reproduits en iso)
- **État** : 2 scripts minimaux + README dans `bench/repros/` (publication externe uniquement sur accord explicite d'Arnaud).
- **Résultat de la session** : le crash reranker (run_async) ne se reproduit ni à 1 ni à 8 jobs avec buffers à zéro ; aucun mode UINT8/double-InferModel iso ne plante. Le seul crash observé (child UINT8 du bench, 1,3 s, sans output) pointe vers une course au handoff USB entre process successifs. Les repros restent en l'état avec les pistes de reproduction documentées ; rien à publier tant que la cause n'est pas isolée.

### 3.4 Benchmark `SPANF ×4` end-to-end HTTP — ✅ FAIT (2027-01-01)
- **Mesures** (`bench/bench_upscale_http.py`, serveur réel, Llama résidente) : NPU 109,6 ms ; sérialisation PNG 2048×2048 = 87,2 ms + 5,07 MB de payload → e2e 262,6 ms ; **JPEG q95 : encode 7,9 ms, 0,74 MB → e2e 153,1 ms (-42 %)** ; WebP perd (encode 216 ms sur ce CPU).
- **Optimisation livrée** : champ `out_format: png|jpeg|webp` sur `/v1/vision/infer` (upscale/restore) + `stages {prep_ms, infer_ms, encode_ms}` et `out_bytes` dans la réponse.

---

## 4. Chantiers P2 — Plateforme, USB & matériel

### 4.1 Campagne comparative Linux (`scripts/linux/run_m1_m3.sh`) — ✅ FAIT (2027-01-01, box Ubuntu)
- **Runbook complet de la session Ubuntu** : [`docs/LINUX-SESSION-RUNBOOK.md`](docs/LINUX-SESSION-RUNBOOK.md) (préparation, assets git-ignorés à copier/régénérer, M1-M3, validation des unlocks 2027-01-01 en suffixe `_linux`, pièges Linux, retour Windows).
- Campagne exécutée le 2027-01-01 sur la box Ubuntu 24.04 (NUCBox M7 Ultra, HailoRT 5.5.0, user `mini`, lien USB **10 Gbps** confirmé sysfs). Tous les JSON `*_linux.json` dans `bench/results/`, poussés au fil des étapes.

#### M1-M3
| Mesure | Linux (box) | Windows (PC) | Verdict |
|---|---|---|---|
| M2 lien USB | 10 Gbps (sysfs `speed=10000`) | 10 Gbps | identique |
| M3 multi-process | SHARED 1/2/4 procs : 605 / 2×544 / 4×420 fps | 2e process refusé (`HAILO_LIBUSB_FAILURE(98)`) | **Linux mieux** |
| M1 soak 10 min @ 600 MHz | drift fps **-0.38 %**, temp max 36.9 °C, LLM **10.13 tok/s** | ~10.3 tok/s | écart ~1.5 % = silicium/lien, pas la pile |
| M1 watts on-chip | `power_measurement` erreur 13 | erreur 13 | **indisponible sur ce firmware USB, Win ET Linux** → soak en télémétrie seule |

#### Unlocks 2027-01-01 (suffixe `_linux`)
| Unlock | Linux | Windows (réf.) | Verdict |
|---|---|---|---|
| STT Small (2.2) | WER **9.82 %**, xRT 16.87× | WER 9.68 %, xRT 24.02× | WER identiques ; xRT -30 % = étapes hôte (ORT tail + décodage CT2) plus lentes sur la box (enc 1.40 s vs 0.66 s) |
| STT Turbo (2.2) | WER **7.93 %**, xRT 8.34× | WER 7.07 %, xRT 15.45× | idem : encode ORT/tails hôte-CPU 4-7 s vs 1.9-3.5 s |
| Auto-prefix KV (2.1) | TTFT **2.05×** (694→339 ms), `kv_load` 1.22 s | TTFT 2.04× (695→340 ms), `kv_load` 0.93 s | gain TTFT porté par le NPU = identique ; chargement snapshot 48 MB à ~40 MB/s vs ~55 MB/s |
| Upscale HTTP (3.4) | inférence NPU **114 ms**, JPEG q95 e2e **140.5 ms** | inférence 110 ms, JPEG e2e 153.1 ms | NPU +4 % ; JPEG e2e meilleur sur la box ; payloads identiques au bit près |
| SigLIP-2 (3.1) | top-1/top-5 **100 %** | top-1/top-5 100 % | identique (tables régénérées sur la box) |
| voice_qa zéro-torch (2.4) | total **14.1 s**, transcript identique | total 13.5 s | transcript au mot près ; zéro torch confirmé |
| Endurance 12 min (4.2) | **0 erreur**, 600 MHz constant, **29.8 °C**, p95 ~7.26 s | 0 erreur, 600 MHz, 41.6 °C, p95 ~5.17 s | boîtier bien plus frais ; latences hôte +30 % mais stables |
| Embeddings A/B (2.3) | f32 169.9 / u8 sync 157.9 / **u8 async 247.7 ch/s**, cos 1.0 (minilm) ; e5 f32 21.1 / u8 21.2, cos 1.0 | f32 182.0, phases u8 **crashées** (0xC0000409) | **u8 aboutit pour la 1re fois** — voir rectification 2.3 ci-dessous |

#### Conclusions générales
1. **Le NPU et la pile HailoRT USB Linux sont au niveau de Windows** : TTFT auto-prefix identiques (2.05× vs 2.04×), inférence upscale +4 %, WER/transcripts/recall identiques, tok/s LLM -1.5 %.
2. **Les étapes hôte sont ~20-30 % plus lentes sur la box** (ORT tail STT, décodage CT2, sérialisation HTTP) → les ratios xRT STT sont plus bas ici. Le lien USB KV charge à ~40 MB/s vs ~55 MB/s.
3. **Linux offre le multi-process SHARED** (refusé par la pile Windows), une thermique bien meilleure (29.8 vs 41.6 °C) et zéro throttle.
4. **Pièges Linux découverts et corrigés** (détail runbook §8-§9) : `resource_tracker` shm (attachant qui unlinkait le segment du créateur), coalescence TCP loopback (test WS), portage `taskkill`→`pkill` de 6 benches, garde « port déjà en écoute » (serveur résiduel = résultats silencieusement faux), `_tmp/` manquant + callback `on_done(completion_info=...)` pyhailort 5.5.0 (embeddings u8).
5. **Stabilité module** : 1 wedge MCU (pluie de SIGKILL sur workers) + 2 drops bus physiques — échelle de récupération documentée runbook §9 (toggle `authorized` → reset xHCI → replug physique).

#### Rectification 2.3 (embeddings UINT8)
La conclusion Windows (« UINT8 n'est pas en cause ; handoff USB suspecté ») est **remplacée** : le crash des phases u8 venait d'un bug de signature de callback — pyhailort 5.5.0 appelle `callback(completion_info=...)` par mot clé, le bench définissait `on_done(ci)` positionnel → TypeError → abort. Fixé (`bench_embed_native.py`, commit 2027-01-01) : les phases u8 aboutissent, **u8 async est le mode le plus rapide** (minilm 247.7 ch/s vs f32 169.9, +46 %), cosinus vs FLOAT32 = 1.0 sur les deux modèles. L'UINT8 natif est donc validé, pas infirmé.

### 4.2 Stabilité thermique et horloge (`TI HD3SS3220`) — ✅ FAIT (2027-01-01)
- **Endurance 12 min** (`bench/bench_thermal_endurance.py`, serveur réel + 3 threads clients chat/upscale/STT) : 459 requêtes, **0 erreur, 0 déconnexion**, `600 MHz` constant (négociation 3A), `41,6 °C` plate, p95 stables du début à la fin (aucun throttling, aucune dérive) → `bench/results/thermal_endurance_600mhz.json`.

### 4.3 Résilience hôte — ✅ FAIT (2027-01-01 soir, go Arnaud)
- `scripts/serve_supervised.py` : wrapper **sans élévation ni service SYSTEM** — lance `ugen300.server` comme enfant et le relance avec backoff ; 3 morts précoces consécutives → restart USB (`scripts/restart_device.ps1`, élévation ponctuelle uniquement). Usage : `python scripts/serve_supervised.py --model Llama3.2-1B-Instruct --port 8470` (flags inconnus transférés au serveur). Complémentaire de `scripts/watchdog.py` (qui surveille le module, pas le serveur). Un install en service SYSTEM reste possible mais non nécessaire.

---

## 5. Matrice de priorisation (état au 2027-01-01)

| Priorité | Chantier | Statut | Résultat |
|---|---|---|---|
| **P0** | 2.2 Routage adaptatif STT (`auto`) | ✅ FAIT | Small 24,02× + Turbo 15,45× par défaut, WER inchangés |
| **P0** | 2.1 Calibration seuil Auto-Prefix KV | ✅ FAIT | Seuils 1500/1200/1200 car. ; headline 2,04× TTFT forcé |
| **P0** | 2.3 Benchmark `UINT8` natif embedders isolé | ✅ FAIT (rectifié 2027-01-01) | Crash = bug callback pyhailort 5.5.0 (`on_done(completion_info=...)`), pas le handoff USB ; u8 async aboutit : minilm 247.7 ch/s vs f32 169.9 (+46 %), cos 1.0 — cf. §4.1 |
| **P0** | 2.4 `apps/voice_qa.py` zéro-PyTorch | ✅ FAIT | WER 8,7 % (en_30s), torch absent du chemin NPU |
| **P0** | 2.5 Tests sans `ResourceWarning` + `preflight` | ✅ FAIT | 117/117, 0 warning, preflight locale-proof |
| **P1** | 3.1 `SigLIP-2` texte + recherche multimodale | ✅ FAIT | top-1/top-5 100 %, tours alignées HF (0,97-1,00 / 0,90-0,93) |
| **P1** | 3.4 Benchmark HTTP `upscale` + format sortie | ✅ FAIT | JPEG q95 : -42 % e2e, -85 % payload ; `out_format` + stages |
| **P1** | 3.2 `Gemma-4 E2B` direct HN | 🔴 RÉSOLU (PCIe-only) | licence HF OK, 12 HEFs installés — table de contextes USB saturée à 5/12 (`l4_gemma4_e2b_usb_verdict.json`) |
| **P1** | 3.3 Repros HailoRT `0xC0000409` | ✅ SCRIPTS PRÊTS | non reproduits en iso ; non publiés (accord requis) |
| **P2** | 4.1 Campagne Linux M1–M3 | ✅ FAIT (2027-01-01) | 10 Gbps confirmés, SHARED 1/2/4 procs, soak drift -0.38 %, 8 unlocks validés — synthèse §4.1 |
| **P2** | 4.2 Endurance thermique `600 MHz` | ✅ FAIT | 12 min, 459 req, 0 erreur, 600 MHz constant, 41,6 °C |
| **P2** | 4.3 Résilience hôte (`serve_supervised.py`) | ✅ FAIT | wrapper sans élévation + reset firmware `hailortcli` + `taskkill /T /F` |

---

## 6. Session perf 2027-01-02 — « quels leviers de vitesse/performances restent-ils ? » (tous traités)

Suite à la revue des 7 leviers restants proposés le 2027-01-02 ; chaque item a son verdict mesuré et son JSON.

| # | Levier | Verdict mesuré | Artifact |
|---|---|---|---|
| 1 | **KV snapshots asynchrones** | ✅ **Build différée entre requêtes** : la 2ᵉ occurrence d'un système ≥ seuil répond en prefill normal et la build (warm-up + save_context) part en thread APRÈS la réponse (hook worker `start_pending_build()` ; fallback inline dans la requête suivante) — req2 **7976 ms vs 10013 ms legacy (−2,0 s)**, TTFT 1693 vs ~3744 ms, 3ᵉ occurrence = même hit propre. Piège corrigé : le binding pybind11 ne lâche pas le GIL pendant `generate()` → spawn dans le `finally` retardait la fermeture de ~1,7 s ; `UGEN_KV_DEFER=0` = legacy | `kv_deferred_build.json`, 3 tests mock |
| 2 | **Rerank preload + batch** | ✅ preload au démarrage worker (défaut ON) : 1ᵉʳ `/v1/rerank` **163 ms** (était : secondes) ; 🔴 **batch>1 = mur parse DFC 5.5.0** — le b8 tracé depuis le graphe b1 identique crashe le parseur de façon reproductible (`fused_standalone_ew_add` IndexError ; b4 aussi), même famille qu'E3. Exporter + script de compile conservés pour un DFC futur | `rerank_preload.json` |
| 3 | **Tuning hôte STT (box −30 % xRT)** | ✅ **ORT intra_op=8 par défaut** : tail 17,4-17,8 ms vs 20,8-21,0 défaut (**−16 %**), 32 threads = 56,9 ms (effondrement) ; CT2 : défaut déjà optimal (explicite 16/32 perd). Knobs `UGEN_ORT_THREADS` / `UGEN_CT2_THREADS`. Bench host-only (jamais de VDevice) ; à revalider sur la box au prochain passage | `host_stt_threads.json` |
| 4 | **Sweeps profondeur async** | ✅ **plafonds prouvés** : vision plateau depth 8-16 (déjà mesuré, `async_pipeline.json`) ; embedder u8 **plat 246-248 ch/s de depth 4 à 64** (e5 plat 21,2) → 247 ch/s = vrai plafond, depth 8 reste le défaut | `embed_depth_sweep.json` |
| 5 | **Profilage décodage LLM** | ✅ **DEVICE-BOUND** : intervalle inter-token 99,4 ms p50 (p99 101), zéro dérive (99,5 → 97,1 ms), CPU hôte **0,4-1,1 %** du mur (0,36-1,09 ms/token) → aucun gain hôte possible sur les HEF GenAI officiels (non recompilables) | `llm_decode_profile.json` |
| 6 | **OCR det doc-résolution** | ✅ **le HEF existe dans le zoo** (V1 le croyait absent) : `paddle_ocr_v6_small_detection` 544×960 natif téléchargé ; mode `ocr_det=full` par défaut = **1 passe det (26,2 ms) au lieu du tuilage 10 tuiles** → OCR **246 ms chaud vs 983 ms (×4,0)**, 24 vs 17 régions ; rec v5 inchangé (maillon qualité connu). Fallback tiled conservé ; HEF = asset git-ignoré (scp ou re-téléchargement zoo pour la box) | `ocr_full_det.json` |
| 7 | **Serving vision multi-process (Linux SHARED)** | ✅ **`ugen300.vision_shard`** : shards HTTP standalone (toutes les tâches vision via `_vision_task_impl`), `ShardDispatcher` round-robin + fail-over ; Windows K=1 : **20,9 fps e2e HTTP** (~8× le chemin serveur principal sous LLM résident), K=2 refusé par la pile Windows (règle 1) et consigné ; **table 1/2/4 à prendre sur la box** (M3 a déjà mesuré 1681 fps cumulés à K=4 en bench brut) | `vision_sharded.json` |
| 8 | **Parakeet TDT « batching »** (basse prio) | 🔴 **COMPUTE-BOUND, voie fermée** : machine à états 2 chaînes interleave = 884 ms vs 907 ms séquentiel (**2,5 %**), tokens identiques → le 12,7× (vs DoD 13×) est un vrai plafond NPU sériel ; rien côté hôte/USB | `parakeet_tdt_interleave.json` |

**Chiffres README mis à jour** (OCR 246 ms, rerank 163 ms 1ᵉʳ appel, LLM device-bound, KV deferred) ; `check_readme_numbers.py` exit 0 (11/11) — rectification : le « 490/490 OK » annoncé ici même était un comptage erroné (lignes OK comptées sans voir les FAIL) ; le README était resté à 480 JSON / 24 vision, corrigé à **493 / 25** le 2027-01-02 ; suite complète OK (127 tests, skipped=2).

## 7. Plan de suite — `PERF_PLAN.md`

La direction « binding natif, zéro-copie, robustesse » est planifiée dans [`PERF_PLAN.md`](PERF_PLAN.md) : 9 tickets fondés sur des mesures faites le 2027-01-02 (`gil_genai.json`, `abort_latency_decomposed.json`, `ipc_arena_edges.json`). Trois affirmations de la revue initiale y sont **corrigées par la mesure** (le GIL n'est tenu que pendant les appels longs, pas pendant `generate()` ; l'abort n'est pas limité par le GIL ; `dma_map` est fermé par HRT-15167). Ordre : (A) Z1 → R1 → R3 sans dongle, (B) G3 + G1 en un seul rebuild, (C) G2 sonde, Z2, R2.
**Exécution 2027-01-02 soir** : session A livrée (Z1 bug ND corrigé + vues, R1 test AST, R3 `-P`, R2 faulthandler + codes typés, Z2 — verdict **déplacement de charge, e2e neutre**, kill-switch `UGEN_Z2`) ; session B livrée — **wheel MSVC 14.29 reconstruit (G3 py::buffer + G1 gil)**, validé 5/5 en venv distinct puis `.venv` : **save 720 → 304 ms, load 923 → 298 ms, ticker 7 % → ~200 %**, hits KV −655 ms ; G2 **fermé analytiquement** (`set_model` = `LLMParams`, pas `LLM`) ; non-régressions : abort 200,4 ms, decode 10,15 tok/s, OCR 249 ms, suite 133 tests OK.
