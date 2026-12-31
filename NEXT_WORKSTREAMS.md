# NEXT_WORKSTREAMS.md — Guide de délégation vérifié (débridage ASUS UGen300 / Hailo-10H)

> **Historique** : version originale rédigée par l'agent parallèle sur la base `516ae70` ; relue ligne à ligne,
> mesurée sur le métal et augmentée le 2026-12-31 sur `origin/main @ 58c1ac0` (après la fusion `ubuntu-support`,
> les correctifs P0 du serveur, les endpoints vision/VLM/STT et la sémantique HailoRT 5.5.0).
> **Légende** : ✔ vérifié (source indiquée) · ⚠ non adossé (aucun fichier du dépôt ne le soutient — à mesurer) ·
> ✗ faux (corrigé ici) · ⟂ obsolète (fait depuis) · 🔒 nécessite une décision d'Arnaud.
> **Matériel cible** : ASUS UGen300 USB-8G (Hailo-10H, 40 TOPS INT4, **`7 408,2 Mo`** de DRAM SoC utilisable ✔ télémétrie,
> NNC `600 MHz` = stock **et plafond firmware** ✔, FW & HailoRT `5.5.0`, lien USB-C **≥ 5 Gbps constaté** ✔ —
> les « 10 Gbps » annoncés sont ⚠ non vérifiés).
> **Objectif** : dépasser les limites du stack Hailo-10H stock (modèles officiels, contexte 2 048 tokens, runtime
> boîte noire) sur **vitesse, mémoire, précision, capacités multimodales et robustesse 24/7**.

---

## 0. Corrections apportées au document externe (à lire en premier)

| # | Affirmation d'origine | Verdict | Correction / source |
|---|---|---|---|
| 1 | « Lien USB-C **vérifié** 10 Gbps SuperSpeedPlus » | ⚠ | Aucun artifact dans le dépôt (`notes/AUDIT_APPROFONDI.md` parle de « théoriques »). Windows n'expose pas la vitesse négociée (propriétés PnP du module lues le 31/12). Le chargement HEF mesure **438 Mo/s** (Llama 1 402 Mo en 3,2 s) → lien **≥ 5 Gbps**. À trancher par `lsusb -t` sur la box Ubuntu (WS-G2). |
| 2 | « `7 408,2 Mo` DRAM utilisable » | ✔ | `ram_total_mb` de la télémétrie dans 5 JSON + re-mesure 31/12 (`kv_transfer_probe.json`). |
| 3 | « compression disque `zlib-1` (`-73 %`) » | ⚠ mesuré | Le blob `save_context()` a une **taille fixe** (tout le cache 2 048 tokens) : ratio **−96 % à 81 tokens, −87 % à 465, −76 % à 929, −57 % à 1 681** (`kv_transfer_probe.json`). |
| 4 | « `squeezenet` 586 sync / 1 716 async16 » | ✗ | Le JSON cité (`unlock_clock_sweep.json`) dit **570,1 / 1 358,5** à 600 MHz (et 1 579 à 300 MHz : l'async16 léger est limité par l'hôte, pas par le NNC). |
| 5 | « Sweep 300→600 MHz : +83 % LLM » | ✔ | TTFT 652 → 339 ms **et** décodage 5,76 → 10,54 tok/s (+83 %). Mais 600 MHz est le **plafond** : levier d'économie d'énergie uniquement (300 MHz = −45 % tok/s). |
| 6 | « `33/33` tests unitaires » | ⟂ | **73** tests (40 audit + 11 linux + 12 pkg + 10 unlock), 2 ignorés sous Windows ; CI Ubuntu + Windows. |
| 7 | « Sous Linux 5.5.0, 4 procs = `1 681 fps` avec `group_id="SHARED"` » | ⚠ | Aucun artifact Linux dans le dépôt. Sous Windows `SHARED` est rejeté (`HailoRTInvalidOperationException` ×3, `multiprocess_group_id.json`). À mesurer sur la box Ubuntu (WS-G3). |
| 8 | « Hot-swap `os._exit(0)` en `7,59 s` 0 fuite » | ⚠ | Aucun JSON. |
| 9 | « **Cause racine** des échecs `hidden ≥ 576` (Findings #14/#16) = recette de quantification par défaut » | ✗ | Les findings disent l'inverse : « **Status: open, not investigated further yet** », « **Root cause … is not yet found** ». La quantification y est le *candidat non testé*. |
| 10 | « Pattern `_handle_tiling_conv` : **÷4 à ÷6 RAM KV** » (Finding #9) | ⚠ | Introuvable dans les findings. Le `_handle_tiling_conv` n'y est qu'une expérience **optionnelle non intégrée** ; la moitié validée du Finding #9 est le `format_conversion` des couches `cache` (silicium, TinyStories-25M, 8/8). |
| 11 | « `lm_head_split` (`N=4` ou `8`) » (Finding #12) | ~ | `N=4` = défaut du pipeline ; `N=5` a réellement servi pour Qwen2.5-0.5B (`ceil(151936/32000)`) ; `N=8` est une valeur empirique pour `VOCAB=32000`. |
| 12 | « `s4` : partir de `recipes/hailo-llm.alls` (`quarot`, `token_equalization`, `smart_softmax_stats`…) » présenté comme la solution | ✗ | Toutes les directives existent bien dans ce fichier ✔, mais le `recipes/README.md` du compilateur **mesure la recette complète plus mauvaise que la recette par défaut** sur TinyStories-25M sur puce (cos `0,936`, 7/16 vs `0,982`) ; `set_input_mask_to_softmax()` seul coûte `0,985 → 0,945`. L'effet sur `hidden ≥ 576` n'a **jamais** été A/B testé → c'est la première expérience à mener (jalon C0). |
| 13 | Référence `reference/qwen2_1.5b_instruct_compilation.alls` pour `s4` | ✗ | Ce fichier (4 481 lignes) est la recette de **placement**. La quantification officielle est dans `reference/qwen2_1.5b_instruct.alls` et `recipes/hailo-qwen2-1.5b-instruct.alls`. |
| 14 | « Le serveur ne sert pas encore l'audio, la vision ni le VLM » | ⟂ | Livrés (commit `2aa76da`) : `POST /v1/audio/transcriptions`, `/v1/vision/infer`, `/v1/vlm/analyze`. Restent `image_url` dans le chat, `/v1/vision/{detect,pose,ocr}`, WebSocket, IPC zéro-copie, auto-recovery. |
| 15 | WS-A.3 « un thread NPU … pendant que le CPU **ORT/CT2** traite le chunk *i* » | ✗ tel quel | **ctranslate2 + VDevice ouvert = mort native du process** (vérifié 31/12, dans les deux ordres). Le pipeline chevauché doit être **2 process** (NPU ↔ pipe ↔ CT2) ou **ORT seul** dans le worker NPU. |
| 16 | WS-D.2 « Diagnostiquer le plafond `47–71 Mo/s` » | ✔ fait | Blob de taille fixe (50,73 Mo Llama-1B / 180 Mo Qwen3-4B / 140 Mo VLM-2B) ; save 63–75 Mo/s, load 42–61 Mo/s ; **7 configurations de knobs `HAILO_*` sans effet** (`kv_knobs.json`) → goulot **interne au module** (firmware), pas l'USB ni l'hôte. |
| 17 | WS-E.5 « `ClientRunner.join()` … **+40,3 %** déjà mesuré » | ⚠ | Aucune mesure dans le dépôt. `join_two_hars.py` en est à `optimization_level=0` et sans normalisation par scope. |
| 18 | WS-F.1 « évaluer `DeepSeek-R1-1.5B` avec `skip_thinking=True` » | ✗ | `skip_thinking` n'existe pas dans le binding. L'API réelle est `set_chat_template_kwargs({"enable_thinking": …})`, **sans effet mesuré** sur Qwen3-1.7B (sorties identiques, `unlock_qwen3_think.json`). `generate_json_prefilled()` existe, mais dans **notre SDK** (`ugen300/llm.py`), pas chez Hailo. |
| 19 | WS-F.2 « `host.json` optionnel », « `bench_multinet.py` profondeur `depth/2` » | précision | `host.json` est **obligatoire** (`load_json` sans try) — la correction reste donc à faire ; `bench_multinet.py` n'a pas de `depth/2` (profondeur fixe 8). |
| 20 | WS-F.2 « `Qwen3-1.7B = 4,90 tok/s` » | ✔ | 4,87 tok/s mesuré (`unlock_qwen3_think.json`) ; la prose de `build_master_report.py` annonce encore « ~7,4 tok/s ». |
| 21 | `scripts/configure_usb_power.ps1` | chemin | Fichier réel : `scripts/windows/configure_usb_power.ps1` (existe ✔, exige une session élevée). |
| 22 | `unlock_embed_minilm_l6_v2.json`, `unlock_embed_multilingual_e5_small.json`, `kv_snapshot_qwen3-4b.json` | noms faux | `unlock_embed_zero_pt.json`, `unlock_embed_cosine_verified.json`, `kv_snapshot_qwen3_4b.json`. |
| 23 | WS-D.2 « logs HailoRT (`HAILO_logger_level`, `HAILO_RT_LOG_LEVEL`) » | ✗ | Noms réels dans `libhailort.dll` : `HAILORT_CONSOLE_LOGGER_LEVEL`, `HAILORT_SYSLOG_LOGGER_LEVEL`. |
| 24 | WS-B.5 « auto-recovery via `scripts/restart_device.ps1` » | 🔒 | Ce script exige une session **élevée** et ne s'auto-élève pas ; `scripts/watchdog.py` l'appelle sans élévation → **inopérant depuis un shell normal** (31/12 : `pnputil` → « Accès refusé », `sudo` Windows désactivé, tâche `UGen300Runner` supprimée en décembre). |
| 25 | Règle 4 « charger les modèles non-GenAI **avant** le GenAI » | recommandation | L'ordre inverse fonctionne aussi (31/12 : moteur vision créé dans un worker où le LLM est déjà chargé, zidane détecté). C'est un conseil de robustesse, pas une contrainte. |
| 26 | §5 « `bench\preflight.py --probe` » comme contrôle systématique | ✔ corrigé | Sous un environnement `PYTHONUTF8=1` (shells d'agent, futur défaut Windows de Python) le préflight affichait un **faux** `FAIL` sur « USB3 Link Power Management » (sortie `powercfg` en code page OEM décodée en UTF-8). Corrigé le 31/12 (`encoding="oem"`) : `PREFLIGHT OK` dans les deux modes ; valeurs réelles LPM = 0 / suspend = 0. |

---

## 1. État actuel acquis (vérifié — ne pas refaire)

| Domaine | Résultat mesuré sur le dongle | Source | Statut |
|---|---|---|---|
| **SDK installable** | Package `ugen300` (`pip install -e . --no-deps`) : `device.py`, `vision.py`, `llm.py`, `embeddings.py`, `server.py`, `cli.py`, `hef.py`, `postprocess.py`, `stt.py`, **`transcribe.py`** ; CLI `doctor·models·serve·bench-vision·bench-kv·inspect·clock·export-embed` | `ugen300/` | ✔ |
| **DRAM LLM & coexistence** | `optimize_memory_on_device=True` par défaut : Llama3.2-1B **+916 Mo au-dessus de l'idle**, chargé en **3,2 s** (5,5 s avant) ; Qwen3-4B 5 631–5 644 Mo (6 236 avant). **`Qwen3-4B` + `Whisper-Medium` résidents : `7 045,2 / 7 408,2 Mo`** | `unlock_llm_footprint.json`, `unlock_qwen4b_whisper_med.json`, `kv_snapshot_*.json` | ✔ |
| **KV-Cache Snapshots** | `save_context()` / `load_context()` + cache résident gardé (`_active_kv_key`, `_context_dirty`) + store disque borné. TTFT `Qwen3-4B` **19 896 → 5 383 ms (×3,70)** ; `Llama3.2-1B` **4 694 → 1 490 ms (×3,15)** ; VLM `Qwen3-VL-2B` follow-up **1 463 → 627 ms (×2,33, contexte résident seulement** — avec reload depuis le store c'est ×0,48, donc plus lent qu'un préfill à froid) | `kv_snapshot_llama32_1b.json`, `kv_snapshot_qwen3_4b.json`, `unlock_vlm_kv.json` | ✔ |
| **Préfill incrémental** | Un tour qui prolonge exactement le tour précédent ne re-préfillle que la queue (vérifié sur le module, garde de correction) | `ugen300/llm.py` `_try_incremental` | ✔ |
| **API natives HailoRT exposées** | Stop tokens on-device (remplacent les défauts, le texte est nettoyé côté serveur), `finish_reason`/`usage` depuis `generation_status` et `get_context_usage_size`, `seed`, `tools` (function-calling natif), `lora_name`, `set_chat_template_kwargs` | `tests/test_ugen300_audit.py`, CLAUDE.md | ✔ |
| **Embeddings zéro-PyTorch** | `NpuEmbedder` : `minilm_l6_v2` **183,4 chunks/s** async8 (69,9 sync), `0,70 s` de chargement, `cos 0,959` ; `multilingual_e5_small` `cos 0,988` (fix XLM-R `pad_id=1, pos_offset=2`) | `unlock_embed_zero_pt.json`, `unlock_embed_cosine_verified.json` | ✔ |
| **Whisper-Small hybride v2** | **15,8–22,3× RT** sur clips 30/60 s, mais WER EN 0–33 %, **FR 16,7–40,9 %** (découpe fixe toutes les 10,0 s) | `unlock_whisper_small_hybrid_v2.json` | vitesse ✔ · qualité KO (WS-A) |
| **Vision & horloges** | Bindings pré-alloués + async + sortie native : `yolov8s` 52,9 → **163,2 fps** async16, `squeezenet` **570 / 1 359 fps**. NNC 300/450/600 MHz : Llama 5,76 / 8,27 / 10,54 tok/s, +0,7 °C seulement | `unlock_clock_sweep.json` | ✔ |
| **Serveur OpenAI** | `ugen300 serve` (Superviseur HTTP/SSE + Worker isolé, respawn `os._exit`) : `/v1/chat/completions`, `/v1/embeddings`, **`/v1/audio/transcriptions`**, **`/v1/vision/infer`** (NMS on-chip décodé, zidane = 2 personnes 0,818/0,758), **`/v1/vlm/analyze`**, `/v1/models`, `/v1/telemetry`, `/v1/kv/stats`, `/v1/swap`, dashboard. Watchdog IPC 300 s / 120 s, modèle inconnu → 404 sans tuer le worker, `ThinkSplitter`, `--api-key`/`--cors-origin` (via `python -m ugen300.server` uniquement) | `ugen300/server.py` | ✔ (hot-swap 7,59 s ⚠) |
| **Inspecteur HEF & Ops** | `ugen300 inspect <hef>` (v0–v3, zéro-OOM), `ugen300 clock <300·450·600>`, scripts Linux en LF + polkit + `watchdog.sh` + `scripts/windows/configure_usb_power.ps1` | `ugen300/hef.py`, `scripts/` | ✔ |
| **Tests & CI** | **73** tests sans matériel (`MOCKUGEN=1`), 2 ignorés sous Windows ; CI GitHub Ubuntu + Windows, Python 3.12 | `tests/`, `.github/workflows/ci.yml` | ✔ |
| **Robustesse longue durée** | Soak 30 min à 600 MHz en charge async-16 continue : **zéro drop, drift +0,36 %**, la dégradation CMA du forum 19218 n'apparaît pas sous 5.5.0 ; 1 drop USB ponctuel capturé sur un run précédent (MTBF observé ≥ 42 min) | `bench/results/soak_power.json`, `SOAK_ANALYSIS.md` | ✔ |
| **Transferts KV-cache** | Blob de taille fixe, 63–75 Mo/s en save / 42–61 en load, insensible aux knobs `HAILO_*` ; un seul `generate()` à la fois par LLM (sinon `HAILO_INVALID_OPERATION(6)` et l'objet LLM reste mort) | `kv_transfer_probe.json`, `kv_knobs.json`, `llm_concurrent_generate.json` | ✔ |

### Environnement local (relevé le 31/12)
- **Python** : `.venv\Scripts\python.exe` (3.12) avec `hailort 5.5.0`, `onnxruntime 1.32.0`, `faster-whisper 1.2.1`, `ctranslate2 4.9.3`, `tokenizers 0.23.3`, `opencv-python 5.1.0`, `torch 2.15.0+cpu`, `transformers 5.27.1`, `av 12.3.0`.
- **HailoRT C++ SDK** : `C:\Program Files\HailoRT\include\hailo\genai\{llm,vlm,speech2text,common.hpp}` et `lib\libhailort.lib` ; `bin\` contient `hailo-ollama.exe` (0.5.1), `hailortcli.exe`, `hailo_usb_loader.exe`, `hailo_usb_service.exe`, `usb_fw_update.exe`.
- **Outils C++** : `cmake`, `g++` (Strawberry) et `ninja` présents.
- **Docker Desktop** : image **`hailo_ai_sw_suite_2026-10:1`** (DFC 5.5.0, 29,3 Go) ; le conteneur persistant **`ugen300_dfc`** tourne (chaîne éprouvée : `scripts/wsl_dfc_start.sh` puis `scripts/wsl_dfc_exec.sh <script.sh> [args]` — le montage direct ci-dessous convient pour un script ponctuel) :
  ```bash
  docker run --rm -v "c:/Users/Arnaud/Desktop/ugen300:/ugen300" -w /ugen300 hailo_ai_sw_suite_2026-10:1 /local/workspace/hailo_virtualenv/bin/python <script>
  ```
- **Tables embeddings générées (gitignorées)** : `custom_models/embed_tables/{minilm_l6_v2,multilingual_e5_small}_{tables.npz,tokenizer.json}` (regénérables via `ugen300 export-embed`).
- **Piège d'encodage** : les shells d'agent posent `PYTHONUTF8=1` / `PYTHONIOENCODING=utf-8`. Les outils Windows (`powercfg`…) écrivent en code page **OEM** : décoder explicitement (`encoding="oem"`), sinon les espaces insécables deviennent U+FFFD et les regex échouent en silence (cas vécu : `bench/preflight.py`, corrigé ✔).

---

## 2. Règles matérielles non négociables (à lire avant toute modification)

1. **Un seul processus hôte possède le dongle USB** (`bench/.LOCK`). Sous Windows 5.5.0, un second processus tue le premier (`HAILO_LIBUSB_FAILURE 98`) et `group_id="SHARED"` est rejeté. *(Linux 5.5.0 : ⚠ à mesurer, WS-G3.)*
2. **Ne jamais appeler `.release()` / destructeurs HailoRT sur USB** : utiliser `ugen300.device.exit_now()` (`os._exit`). `llm.release()` ne libère qu'une petite partie de la mémoire et casse le chargement du LLM suivant (`HAILO_INTERNAL_FAILURE 8`).
3. **Toujours utiliser `VDeviceParams.default()`** (`scheduling_algorithm=1`, ROUND_ROBIN) et `HAILO_REQUEST_TIMEOUT_SECONDS=120` positionné **avant** la création du VDevice.
4. **Ordre de chargement sur 1 `VDevice`** : de préférence les modèles non-GenAI (`InferModel` : vision, embeddings, STT custom) **avant** le GenAI (`LLM`/`VLM`/`Speech2Text`). *(Recommandation : l'ordre inverse fonctionne aussi ✔.)*
5. **1 seul `LLM` ou `VLM` par `VDevice`** (le 2ᵉ lève le statut 6). En revanche `1 LLM + 1 STT + N InferModel` coexistent (`Qwen3-4B + Whisper-Medium` prouvé ✔).
6. **Garde-fou DMA** : sur `HailoRTTimeout` / abort, marquer le binding `broken` et jeter ses buffers (le DMA USB peut encore écrire dedans).
7. **`temperature=None` quand `do_sample=False`** (HailoRT 5.5.0 rejette `temperature=0.0`).
8. **Ne jamais paralléliser LLM + Vision/STT** : même à `prio=31`, le GenAI monopolise le silicium et réduit la vision à `0,59–0,74 fps` ✔ (`unlock_scheduler.json`). Toujours **alterner les phases**.
9. **Ne pas lancer `hailortcli` depuis un process Python qui pilote aussi le module** (sa fermeture de session propre wedge le module).
10. **Fins de ligne `LF` obligatoires** sur `scripts/linux/*` (vérifié par `tests/test_ugen300_linux.py`).
11. **Un seul `generate()` à la fois par objet LLM** ✔ : un second flux concurrent lève `HAILO_INVALID_OPERATION(6)` (« Failed to read generator ») et **l'objet LLM reste inutilisable** (même erreur après `clear_context()`) jusqu'au respawn du process. Pas de batching multi-utilisateur côté hôte ; le worker isolé du serveur absorbe ce cas.
12. **Jamais de `ctranslate2` dans un process qui a ouvert le VDevice** ✔ : mort native du process, sans traceback, dans les deux ordres de chargement. STT hôte = process dédié ; STT hybride dans le worker LLM = décodeur torch (`decoder="hf"`). `torch`/`transformers` cohabitent sans problème avec GenAI.
13. **Les vstreams (`ConfigureParams` + `InferVStreams`) lèvent `HAILO_NOT_IMPLEMENTED` sur le device USB** ✔ : passer par `InferModel`/`ConfiguredInferModel`. La sortie NMS on-chip est un **vecteur plat de `n_classes × 501` floats**, par classe `[count, count × (y_min, x_min, y_max, x_max, score)]` (score en dernier), coordonnées normalisées sur le canvas letterboxé → `ugen300/postprocess._decode_flat_hailo_nms`, puis remap letterbox.
14. **`abort()` n'existe pas dans le binding Python** ✔ (C++ seulement) ; on l'émule avec `set_stop_tokens()` — qui **remplace** les défauts (rajouter `get_stop_tokens()`) et dont les marqueurs apparaissent dans le texte émis (à filtrer).
15. **Le contexte LLM persiste entre `generate()` jusqu'à `clear_context()`** ; messages système/tools refusés sur un contexte déjà utilisé ; une coupure `max_tokens` émet un chunk de récupération en trop ; `run_async` ne signale ses erreurs que via `completion_info.exception`.
16. **NNC : `600 MHz` est le stock ET le plafond** ✔ (points {300, 450, 600} ; 610 → 3 000 MHz rejetés `HAILO_INVALID_ARGUMENT` ; le réglage persiste entre processus). Sous 600 MHz le décodage LLM est linéaire avec l'horloge.
17. **Sous Windows, `power_measurement()` (erreur 13) et `set_throttling_state()` (erreur 16) sont indisponibles** sur le firmware USB ; `query_performance_stats()` fonctionne (unités KiB, `-1` = erreur). Les img/s·W se mesurent sur la box Ubuntu.
18. **`save_context()` transfère toujours tout le cache** (taille fixe par modèle) à ~50–75 Mo/s, goulot interne au module ✔. Garder les contextes chauds résidents ; raisonner en **delta** de DRAM (l'idle résiduel varie de 351 à 511 Mo selon les runs précédents ✔).

---

## 3. Chantiers à exécuter (prêts à déléguer)

### WS-A — Whisper Hybride propre (`>18× RT` + bas WER FR/EN) — **Priorité P0**
- **Problème actuel** ✔ : `bench/bench_whisper_hybrid_v2.py` atteint `15,8–22,3× RT` mais découpe brutalement toutes les `10,0 s` (coupure en plein mot → WER FR `16,7–40,9 %`, EN `0–33 %`) alors que `Whisper-Small` entièrement sur NPU donne **WER moyen 9,85 %** (`stt_whisper_small_fr_npu.json`) mais seulement `3,4–4,9× RT`. Le stem et la queue (`b6–b11` Small / `b16–b31` Turbo) tournent en PyTorch FP32. **Ligne de base CPU à battre** : `faster-whisper small` INT8 sur l'hôte = `10,7× RT` à qualité ≈ Medium-sur-module (mémoire du 16/12).
- **Contrainte d'architecture** (✗ correction du plan d'origine) : `ctranslate2` ne peut pas vivre dans le process NPU (règle 12). Deux schémas possibles :
  - **S1 — 2 process** : worker NPU (stem + HEFs `b00–05` / `b00–15`) → pipe (`multiprocessing.shared_memory`) → process CT2 (queue + décodeur). Le serveur a déjà un process STT dédié pour les backends hôte : étendre ce découpage.
  - **S2 — ORT seul dans le worker NPU** : queue encodeur + décodeur en ONNX Runtime (zéro CT2, zéro torch). Plus simple, un seul process, mais tout le CPU est dans le worker LLM.
- **Fichiers concernés** : `ugen300/stt.py`, `ugen300/transcribe.py`, `bench/bench_whisper_hybrid_v2.py`, `apps/voice_qa.py` (importe `torch` au top du module ✔), `custom_models/whisper_turbo/whisper_turbo_hybrid.py` (où vit `split_audio_smart`).
- **Tâches** :
  1. `vad_energy_causal()` (`ugen300/stt.py` ✔ existe) + découpe sur silences (`split_audio_smart`, max 10 s, sans couper les mots) **avant** tout découpage fixe.
  2. Ajouter `suppress_blank` à `CTranslate2WhisperDecoder.decode()` (n'existe pas aujourd'hui ✔) ; mêmes options dans le décodeur ORT.
  3. Exporter les queues encodeur `b6–b11` (Small) et `b16–b31` (Turbo) + `conv1/conv2 + pos_emb` en ONNX Runtime Dynamic INT8. *Hypothèse à valider* (⚠ non testée) : la quantification d'activations per-token « immuniserait » contre le sink ±278 / ±790 — un sink concentré sur une dimension domine le scale per-token ; **mesurer le cosinus bloc par bloc** avant d'y croire, avec repli QuaRot.
  4. Pipeline chevauché S1 ou S2 (chunk *i+1* sur NPU pendant que le CPU traite le chunk *i*).
  5. Même pipeline pour **`Whisper-Large-v3-Turbo`** hybride.
  6. Brancher dans `apps/voice_qa.py` et dans `/v1/audio/transcriptions` (backend `npu-hybrid`, déjà routé).
- **Critères d'acceptation (DoD)** : `Whisper-Small` **≥ 18× RT** sur `en_30s/60s` et `fr_30s/60s`, **WER EN ≤ 4 %**, **WER FR ≤ 21 %**, `0 import torch` **et `0 import ctranslate2`** dans le process NPU. `Whisper-Turbo` **≥ 10× RT**, **WER FR ≤ 16 %** sur `fr_60s`. Résultats dans `bench/results/unlock_whisper_{small,turbo}_hybrid_v3.json` (avec `status`, `host`, `n` échantillons).

---

### WS-B — Serveur multimodal complet + auto-recovery USB + benchmark vs `hailo-ollama` — **Priorité P1**
- **Problème actuel** ✔ (mis à jour) : audio, vision et VLM sont servis. Manquent : `image_url` dans le chat, les endpoints métier de vision, une WebSocket, l'IPC zéro-copie, et `_ensure_worker_unlocked()` **respawne le process sans reset USB** quand le dongle est mort. `--api-key`/`--cors-origin` n'existent que via `python -m ugen300.server`, pas via `ugen300 serve` (gain rapide : 2 options à ajouter à `cli.py`).
- **Fichiers concernés** : `ugen300/server.py`, `ugen300/cli.py`, `tests/test_ugen300_audit.py`, `tests/test_ugen300_pkg.py`, nouveau `bench/bench_vs_hailo_ollama.py`.
- **Tâches** :
  1. `POST /v1/vision/detect`, `/v1/vision/pose`, `/v1/vision/ocr` via `VisionEngine` async + `ugen300/postprocess.py` (`decode_yolo_nms`, `ctc_greedy_decode` ✔ existants) ; `image_url` (base64) dans `/v1/chat/completions` routé vers le VLM (une seule image → `/v1/vlm/analyze`).
  2. **IPC zéro-copie** : `multiprocessing.shared_memory` pour les frames vision / images VLM entre Superviseur et Worker.
  3. **Auto-recovery USB réel** 🔒 : dans `_ensure_worker_unlocked()`, sur `COMMUNICATION_CLOSED` / `LIBUSB_FAILURE`, appeler le restart avec backoff exponentiel (`scripts/restart_device.ps1` sous Windows, `scripts/linux/recover_ugen300.sh` sous Linux). **Blocage connu** ✔ : sous Windows `pnputil /restart-device` exige une élévation qui n'est plus disponible de façon non interactive. Options à faire valider par Arnaud : (a) recréer une tâche planifiée élevée (`UGen300Runner`, comme en décembre) que le superviseur déclenche par `schtasks /run` ; (b) service Windows SYSTEM au démarrage (WS-F.5) ; (c) sans élévation : replug manuel uniquement.
  4. **WebSocket `/v1/ws/live`** (alternance de phases caméra `Vision → Crop → VLM` et voix `VAD → STT → LLM`, règle 8).
  5. Test unitaire « `generate()` concurrent » : l'erreur 6 doit tuer le worker et déclencher le respawn (règle 11).
  6. `bench/bench_vs_hailo_ollama.py` : `ugen300 serve` vs `C:\Program Files\HailoRT\bin\hailo-ollama.exe` (0.5.1) sur `Llama3.2-1B`, `Qwen3-1.7B`, `Qwen3-4B` (TTFT froid, TTFT KV-cache, decode tok/s, RAM SoC, temps de hot-swap). ⚠ Le port `8000` est aujourd'hui occupé par Docker : lancer `hailo-ollama` avec `OLLAMA_HOST=127.0.0.1:<port libre>` (variable lue par le binaire, cf. `hailo_ollama_serve.log`).
- **Critères d'acceptation (DoD)** : tests `MOCKUGEN=1` couvrant chaque nouvel endpoint (dont multipart et crash worker) ; comparaison mesurée dans `bench/results/vs_hailo_ollama.json`.

---

### WS-C — Compilateur LLM custom DFC 5.5.0 : casser le mur `2 048 tokens` & viser `7B INT4` — **Priorité P2 (R&D, haut risque)**
- **Contexte vérifié** ✔ : Docker `hailo_ai_sw_suite_2026-10:1` fonctionne (`ugen300_dfc` actif). Hailo ne fournit **aucun compilateur GenAI public** (forum, thread 19368) ; le compilateur communautaire `repos/hailo-10h-llm-compiler` est « hautement expérimental ». Mécanismes disséqués dans `custom_models/llm_compiler/DISSECTION_REPORT.md` et `repos/hailo-10h-llm-compiler/docs/findings/`.
- **Où en est réellement le compilateur** ✔ (d'après ses propres findings) :
  - Modèles **cohérents sur le silicium** : `hidden ≤ 288` uniquement (TinyStories-25M, tinyllama-15M), cache de **128 tokens**, KV exact vs FP32 (8/8).
  - **Plus gros modèle ayant tourné** : `Qwen2.5-0.5B-Instruct` (24 couches, `hidden=896`, `VOCAB=151936`) — compilé, servi via GenAI, mais **dégradé : cos préfill `0,858`, argmax faux**.
  - **Échecs** : tous les checkpoints `hidden ≥ 576` (SmolLM2-135M compilé en 4 h 16 mais dégradé ; TinyMistral-248M, llama-160m…) ; `Qwen3-0.3B-distil` (`hidden=1024`) : placement lm_head infaisable.
  - **Findings** : #4 (masque) ✔ fixé en pipeline, validé en émulateur ; #5 (`prefill_input_tokens_count`) ✔ ; #9 : la moitié `format_conversion` des couches `cache` ✔ validée sur silicium, la moitié « cache non expansé » = expérience optionnelle (⚠ « ÷4–÷6 » introuvable) ; #12 (lm_head shardé) ✔ ; #17 (`allocator_param(enable_auto_spatial_reshapes=False)` : `__tbt` 1 h 22 → 15 min sur SmolLM2-135M ✔, mais la même compile échoue ensuite sur `__prefill` « Reshape input/output factor is not supported » — ouvert).
- **Ce que le plan d'origine affirmait à tort** ✗ : la « cause racine » n'est **pas** identifiée (#14/#16 « open ») ; la recette avancée `hailo-llm.alls` a été mesurée **moins bonne** que la recette par défaut sur TinyStories ; l'effet de `quarot`/`token_equalization`/`a16_w16` sur `hidden ≥ 576` n'a **jamais** été testé.
- **Fichiers concernés** : `custom_models/llm_compiler/` (dont le runtime hôte `har_cache_rewrite.py`, `multi_group_kv.py`, `WISHLIST369_RECIPE.md` ✔), `repos/hailo-10h-llm-compiler/pipeline/`, `recipes/hailo-llm.alls` (toutes les directives citées y existent ✔), `custom_models/llm_compiler/reference/qwen2_1.5b_instruct_compilation.alls` (placement) et `reference/qwen2_1.5b_instruct.alls` (quantification).
- **Recette candidate** (directives ✔ présentes dans `recipes/hailo-llm.alls`, efficacité ⚠ à établir) :
  - `s1–s3` : export matmul-trick (`AutoConfig`, GQA/MHA, biais QKV, QK-Norm, last-position slice) + chirurgie `lm_head_split` (N=4 par défaut) + câblage direct du masque + clé `prefill_input_tokens_count`.
  - `s4` (quantification) — **en A/B, une directive à la fois** : `ew_add_fusing=disabled`, `llm_modifications(conv_splits=4)`, `quarot`, `layer_norm_decomposition(token_equalization=enabled)`, `smart_softmax_stats(force_zero_centered=True, optimize_bias=enabled, MSE, use_saitama=True)`, `matmul_correction(zp_comp_block_3)`, `a16_w16` sur `input_layer1`/résiduels/SwiGLU/`final_slice`, `a8_w4` (`weight_group_size=128`) sur les projections, `a16_w4_a16` sur `down_proj`. **Ne pas activer `set_input_mask_to_softmax()`** ✔ (0,985 → 0,945 sur puce). `calibset_size=64` sur texte réel, positions `[0..SEQ)`, `compilation_only=True, compressed=True`.
  - `s6` : ne compiler que `__prefill` et `__tbt` ; `allocator_param(enable_auto_spatial_reshapes=False)` ✔ ; `format_conversion` sur toutes les couches `io_type == "cache"` ✔ ; scoping `block0__..block{L-1}__` + `spatial_reshape(..., collapse=True)` + `mirror()` calqué sur `reference/qwen2_1.5b_instruct_compilation.alls`.
- **Jalons séquentiels (validation sur silicium UGen300 à chaque jalon)** :
  0. **Jalon C0 — trancher l'hypothèse quantification** (nouveau, le plus important) : sur un checkpoint `hidden=576–896` (SmolLM2-135M ou Qwen2.5-0.5B), A/B directive par directive en mesurant le cos préfill. Si aucune directive ne bouge `0,858`, la cause est ailleurs (topologie/placement) et **il faut le savoir avant d'investir** dans C1–C4.
  0b. **Jalon C0b — mécanique KV multi-chunk** (parallèle, indépendant de la qualité) : première compile DFC d'un chunk KV de **3 blocs max** avec `har_cache_rewrite.py` (offset des `cache_id`, net par chunk) et `multi_group_kv.py` (runtime ✔ selftesté) ; valider sur TinyStories-25M en 2 chunks chaînés, sortie exacte vs mono-bloc ; résoudre le handoff préfill→tbt (aujourd'hui contourné par `mode="tbtonly"`).
  1. **Jalon C1** : `Qwen2.5-0.5B-Instruct` — préfill **cos ≥ 0,99** (aujourd'hui `0,858`) et génération cohérente.
  2. **Jalon C2** : `Llama3.2-1B-Instruct` ou `Qwen2.5-1.5B-Instruct` avec `cache_size=4096` puis `8192` (+ YaRN) → needle-in-a-haystack 100 % à 4k/8k.
  3. **Jalon C3** : `Ministral-3B` avec `sliding_cache_size=2048/4096`.
  4. **Jalon C4** : `Qwen2.5-7B-Instruct` W4A8/GPTQ (`~4,5 Go` de poids + `~0,4 Go` de KV 8k ≈ `5,8–6,2 Go < 7,4 Go` — arithmétique plausible ✔, mais à deux ordres de grandeur de l'état actuel).
- **Critères d'acceptation (DoD)** : `.hef` validés sur le dongle via `bench/bench_genai_limits.py context-scaling` étendu à `4096/8192`, JSON dans `bench/results/custom_llm_*.json`.

---

### WS-D — Extension C++ `ugen300_native` — **Priorité P1** (le diagnostic USB est terminé ✔)
- **API C++ présentes dans les headers et absentes du binding Python** ✔ (`C:\Program Files\HailoRT\include\hailo\genai\`) :
  - `LLMGeneratorCompletion::abort()` (`llm/llm.hpp`) — interruption instantanée (barge-in).
  - toute l'API **write-then-generate** : `LLMGenerator::write()` ×2 + `generate()`, `VLMGenerator`, `LLM::create_generator_params()` / `create_generator()` — piste pour un **préfill par morceaux natif** (à inspecter avant de promettre).
  - `VLM::generate_from_embeddings(prompt, image_embeddings)` ×2 (`vlm/vlm.hpp`) — injection d'embeddings visuels pré-calculés.
- **Plafond `save_context` : diagnostic terminé** ✔ (31/12) — blob de taille fixe, 63–75 Mo/s en save et 42–61 en load sur tous les modèles (Llama-1B 50,73 Mo ; Qwen3-4B 180 Mo, soit 3,0 s / 3,8 s ; VLM-2B 140 Mo), alors que le chargement HEF tourne à ≥ 438 Mo/s. **Sept configurations de knobs `HAILO_*` testées sans effet** (`HAILO_ENABLE_IDLE_OPT` 0/1, `HAILO_ALIGNED_CCWS_MAPPED_BUFFER_SIZE` 64/256 MiB, `HAILO_CACHE_DESC_LISTS_COUNT=1024`, `HAILO_DISABLE_ALIGNED_CCWS`, `HAILO_DISABLE_NOTIFICATION`). Variables existantes mais non testées : `HAILO_DISABLE_MULTIPLEXER_INTERNAL`, `HAILO_DISABLE_PP`, `HAILO_FORCE_CONF_CHANNEL_OVER_DESC`, `HAILO_FORCE_INFER_CONTEXT_CHANNEL_OVER_DESC`, `HAILO_HW_INFER_BOUNDARY_CHANNELS_OVER_CCB`, `HAILO_CUSTOM_DMA_ALIGNMENT` ; logs : `HAILORT_CONSOLE_LOGGER_LEVEL`. Verdict : goulot **côté firmware/module** — rien à gagner côté hôte, la tâche « rapport sur la cause exacte » est close.
- **Tâches** :
  1. Module `pybind11` minimal (`native/`, lié à `libhailort.lib`) exposant `abort()` et `generate_from_embeddings()`.
  2. `abort()` branché dans le serveur : `POST /v1/abort` + coupure du stream SSE à la déconnexion client. Aujourd'hui, sur une déconnexion SSE, le superviseur **draine le reste de la génération** (`server.py`, `chat_stream`, « drain remainder so IPC stays synchronized ») : le NPU continue de décoder jusqu'à `max_tokens` avant de servir la requête suivante — c'est le gain concret du barge-in.
  3. Cache d'embeddings visuels + VLM haute résolution par 4 tuiles via `generate_from_embeddings()`.
  4. Évaluer `LLMGenerator::write()` comme préfill incrémental natif (remplacerait le contournement « contexte persistant »).
- **Critères d'acceptation (DoD)** : `abort()` interrompt un stream long en **< 50 ms** sans corrompre le KV-cache (génération suivante correcte) ; test métal dans `bench/results/native_abort.json`.

---

### WS-E — Écosystème Audio/Vision additionnel & compilation DFC — **Priorité P2/P3**
- **Tâches indépendantes (parallélisables)** :
  1. **Parakeet TDT 0.6B** ✔ (`bench/bench_fluid_parakeet.py`, 6 HEFs) : aujourd'hui en **float32 forcé et synchrone** ; EN `8,7–11,0× RT` (WER 0–2,6 %), FR `9,4–10,1× RT` mais **WER 27,6–30,2 %** sur 30/60 s → réservé à l'anglais. Passer en natif `UINT8/INT16` + pipeline async sur `enc00–02` → cible `13–15× RT` EN.
  2. **TTS hybride Kokoro-82M** ✔ (`models/community/kokoro_82m_enc/`) : `cos moyen 0,724` sur 16 échantillons (min 0,547, max 0,800, `kokoro-eval-results.json`). Extraire `kokoro-pre.onnx` / `kokoro-post.onnx` (vocoder en ORT INT8 CPU), recalibrer l'encodeur ALBERT NPU sur de vraies séquences `misaki` → cible `cos > 0,90`.
  3. **Moonshine-Base NPU** ✔ : `models/community/kokoro_82m_enc/recipe/compile_moonshine_ruvector.py` existe ; le parse DFC échoue sur `UnsupportedSoftmaxLayerError` → re-exporter depuis PyTorch avec eager attention + `OldMHA` rank-4 + RoPE matmul-trick.
  4. **Export Ultralytics natif** : `custom_models/export_onnx.py` ne sait aujourd'hui que `timm` ✔ (le mode `ultralytics <weights.pt>` est **à créer**) : troncature des nœuds `cv2`/`cv3` (`YOLO26 one2one` NMS-free ou `YOLOv8/11` + `nms_postprocess`), calibration *letterbox* ; ajouter le **build guard anti-`optimization_level=0`** dans `scripts/dfc/compile.sh` (n'existe pas ✔ — sans GPU le DFC se met silencieusement au niveau 0).
  5. **Multi-Net `ClientRunner.join()`** ✔ (`custom_models/tools/join_two_hars.py`) : passer de `optimization_level=0` à `1`, ajouter la `normalization` par scope ; mesurer le gain (le « +40,3 % » d'origine ⚠ n'est adossé par rien).
  6. **GPU cloud 2 h (RunPod/Vast.ai)** 🔒 (coût) : compiler les modèles vision custom en DFC niveaux 2/3/4 (AdaRound) → cible ≥ 95 % d'accord (vs ~70–72 % au niveau 1 ⚠).
  7. **Piste** (non vérifiée) : exposer le reranker MS-MARCO déjà benché sur NPU comme `/v1/rerank` pour un RAG 100 % NPU via le serveur.

---

### WS-F — Finitions produit, benchmarks résiduels & déploiement 24/7 — **Priorité P2**
- **Tâches** :
  1. Évaluer `generate_json_prefilled()` (SDK ✔) sur les 10 LLM (taux *first-pass valid* vs retry) ; tester `set_chat_template_kwargs({"enable_thinking": False})` sur un HEF qui émet des `<think>` (ex. `DeepSeek-R1-Distill-Qwen-1.5B`) — sans effet mesuré sur Qwen3-1.7B ✔.
  2. **Réparer les scripts de bench/rapports restants** (état vérifié ✔ par lecture) :
     - `bench/build_master_report.py` : `host.json` obligatoire (rendre optionnel), `genai_vlm_3models_deep.json` chargé mais jamais utilisé, `next()` sans valeur par défaut (StopIteration si un JSON manque), compteurs et chiffres en dur à resynchroniser (« ~7,4 tok/s » pour Qwen3-1.7B → 4,87 mesuré ; cas `medium` déjà corrigé).
     - `bench/bench_multinet.py` : profondeur async fixe 8 pour tous les modèles → profondeur par modèle.
     - `bench/bench_vad_stt.py` : YAMNet appelé en synchrone, `mask_to_segments` sans bornage à la longueur, silence pur mal géré (seuil relatif), `wave.open` sans `with`.
     - `apps/npu_rag.py` : `overlap=80` déclaré mais jamais utilisé, dépend de `torch` → basculer sur `ugen300.embeddings.NpuEmbedder`.
     - `bench/bench_single_session.py` : déprécié (bugs `temperature=0` / Llama corrigés ✔), à supprimer ou à rediriger vers `run_all.py`.
  3. **Nettoyage & portabilité** ✔ : 52 fichiers `.log`/`.out` orphelins (16 racine, 36 `bench/`, tous non suivis) ; chemins hardcodés `C:\Users\Arnaud\…` / `/home/mini/…` dans **14 des 19** scripts `scripts/*.ps1`, 7 `scripts/dfc/*.sh`, 2 `scripts/linux/*.sh` et 7 fichiers `bench/` ; **six scripts `.ps1` contiennent `Get-Process python … | Stop-Process -Force`** (`kill_and_run_night`, `flash_recover`, `night_bench`, `on_replug`, `register_night_task`, `watch_reboot_and_bench`) — ils tueraient le serveur `ugen300` ou tout autre process Python : à remplacer par un filtrage sur la ligne de commande.
  4. **Manifeste modèles + `ugen300 models pull`** (URLs S3 Zoo v5.5.0 / HF + SHA-256 ; n'existe pas ✔) + build wheel `ugen300-*.whl`.
  5. **Services auto-boot** 🔒 : `scripts/windows/install_service.ps1` (`AtStartup`, SYSTEM) — c'est aussi ce qui rendrait l'auto-recovery de WS-B.3 possible sans UAC ; validation Ubuntu 24.04 de `scripts/linux/ugen300-server.service`, `watchdog.sh`, `preflight.sh`, `50-ugen300.rules`.

---

### WS-G — Fondations mesurées (nouveau : adosser les chiffres restants) — **Priorité P1, dont une partie sans dongle**
- **G1. img/s·W et tok/s·W** : lancer `bench/bench_soak_power.py --llm` sur la box Ubuntu, où `power_measurement()` s'active automatiquement (indisponible sous Windows, règle 17).
- **G2. Lien USB** : `lsusb -t` sur la box Ubuntu (lit `5000M`/`10000M` en une seconde). Si le port/câble négocie 5 Gbps, un passage en 10 Gbps n'accélère que le chargement des gros HEF (Qwen3-4B 20 s, VL-4B), pas les transferts KV. Optionnel : `bench/bench_usb_throughput.py` (téléversement HEF + `save_context` + grosse sortie) pour une mesure reproductible.
- **G3. Multi-process sous Linux 5.5.0** : mesurer `group_id="SHARED"` (2 puis 4 process) sur la box Ubuntu ; si deux `VDevice` coexistent, tester « 1 LLM brouillon + 1 LLM vérificateur » (*speculative decoding*) ou au minimum un serveur vision et un serveur LLM séparés.
- **G4. Soak > 1 h** : la température glisse de 50 → 55,5 °C en 30 min sans effet sur les fps ✔ ; surveiller le seuil de throttling (~75 °C) et affiner le MTBF du drop USB avec `scripts/watchdog.py` (élévation requise 🔒).
- **G5. Garde OOM** : recalibrer l'idle DRAM (`_reserved_dram_mb`, 351 → 511 Mo observés ✔) et dimensionner `KVCacheStore` avec la taille réelle des blobs (50,73 / 140 / 180 Mo ✔).
- **G6. Convention de résultats** : seuls `unlock_llm_footprint.json` et les JSON de la relecture portent `status` + `host` ; compléter les autres `unlock_*.json` et supprimer les chiffres sans artifact du README si un run ne les reproduit pas.

---

## 4. Voies fermées (vérifiées — ne pas y perdre de temps)

| Voie | Verdict | Source |
|---|---|---|
| NNC au-dessus de 600 MHz | ✗ rejeté par le firmware (610 → 3 000 MHz) | `clock_probe`, CLAUDE.md |
| Deux `generate()` simultanés sur un LLM (batching hôte) | ✗ `HAILO_INVALID_OPERATION(6)`, objet LLM mort ensuite | `llm_concurrent_generate.json` |
| Vstreams (`InferVStreams`) sur l'USB | ✗ `HAILO_NOT_IMPLEMENTED` | `ugen300/vision.py` |
| `abort()` / `generate_from_embeddings` / `LLMGenerator` depuis le Python | ✗ absents du binding (C++ seulement) | `pyhailort.py`, headers |
| `skip_thinking`, `HAILO_logger_level`, `HAILO_RT_LOG_LEVEL` | ✗ n'existent pas | grep bindings / `libhailort.dll` |
| Accélérer `save_context`/`load_context` par un knob hôte | ✗ 7 configurations sans effet | `kv_knobs.json` |
| `power_measurement`, `set_throttling_state` sous Windows USB | ✗ erreurs 13 / 16 | CLAUDE.md |
| Compiler un GenAI avec le DFC officiel | ✗ Hailo : « DFC supports only non-GenAI models » (forum 19368) | mémoire projet |
| Whisper-Turbo en un seul HEF | ✗ limites DFC (transposes > 1,5 Mo) ; la version chunkée 4×8 blocs tourne | mémoire projet |
| `efficientformer_l1.hef` | ✗ crashe le module (USB disconnect) | CLAUDE.md |

---

## 5. Ordre de délégation recommandé

| Lot | Chantiers | Matériel | Peut tourner en parallèle ? | Dépendance |
|---|---|---|---|---|
| **Lot 1 (immédiat)** | **WS-A** (Whisper propre, architecture S1/S2) · **WS-F.2/F.3** (hygiène & benchs) · **WS-G.1/G.2/G.3** (mesures Ubuntu) | WS-A : dongle + CPU ; WS-F.2/3 : aucun ; WS-G : box Ubuntu | Oui | Aucune |
| **Lot 2** | **WS-B** (serveur : `image_url`, `/v1/vision/*`, WebSocket, `--api-key` via CLI, `vs_hailo_ollama`) | dongle pour la validation ; code HTTP en `MOCKUGEN=1` | Oui | WS-A pour la route STT |
| **Lot 3** | **WS-D** (`ugen300_native` : `abort()`, `generate_from_embeddings`, `LLMGenerator`) | build C++ sans dongle ; validation sur dongle | Oui | SDK HailoRT installé ✔ |
| **Lot 4** | **WS-C** (compilateur : C0 A/B quantification, C0b mécanique KV) | Docker ; dongle pour la validation finale | Oui | Image DFC ✔ |
| **Lot 5** | **WS-E** (Parakeet natif, Kokoro, Moonshine, Ultralytics, join, GPU cloud 🔒) | variable | Oui, chaque sous-tâche est autonome | — |
| **Lot 6** | **WS-B.3 + WS-F.5** (auto-recovery élévé, services 24/7) | dongle + 🔒 décision Arnaud | Oui | — |

Priorité au **gain vérifiable** : WS-A et WS-E.1 apportent le plus gros gain fonctionnel mesurable à risque
maîtrisé ; WS-C est la seule voie vers le contexte > 2 048 et le 7B mais son issue est incertaine — le jalon C0
dit en une journée d'expériences s'il faut continuer.

---

## 6. Commandes de vérification systématique avant chaque commit

```powershell
# 1. Tests unitaires multi-OS (sans matériel) — 73 tests attendus
$env:MOCKUGEN = "1"
.venv\Scripts\python.exe -m unittest discover -s tests -v
Remove-Item Env:MOCKUGEN -ErrorAction SilentlyContinue

# 2. Santé du dongle USB en direct (Windows) — un seul process à la fois (règle 1)
$env:PATH = "C:\Program Files\HailoRT\bin;" + $env:PATH
.venv\Scripts\python.exe bench\preflight.py --probe
.venv\Scripts\ugen300.exe doctor
```

Convention à respecter pour tout nouveau chiffre : un JSON dans `bench/results/` avec `model`, `status`, `host`,
`hailo_rt`, `nnc_mhz` et le nombre d'échantillons derrière chaque moyenne.

---

## Annexe A — Mesures de la relecture du 31/12/2026 (Llama3.2-1B, 600 MHz, Windows)

| Mesure | Valeur | Fichier |
|---|---|---|
| DRAM totale / idle / après chargement | `7 408,2` / `511,0` / `1 418,1 Mo` (+907 Mo) | `kv_transfer_probe.json` |
| Chargement (`optimize_memory_on_device=True`) | `3,20 s` pour 1 402,4 Mo → `438 Mo/s` | idem |
| Préfill | `236 tok/s` (81 tokens) puis `275–277 tok/s` (465 → 1 681 tokens) | idem |
| Décodage (64 tokens, glouton) | `10,19–10,22 tok/s`, TTFT `0,34–0,35 s` | idem |
| Contexte max | `2048` (`max_context_capacity()`) | `llm_concurrent_generate.json` |
| Blob `save_context()` | `50,73 Mo` quelle que soit la longueur (81 → 1 683 tokens) | `kv_transfer_probe.json` |
| Save / load | `0,68–0,79 s` (64–75 Mo/s) / `0,85–0,94 s` (54–60 Mo/s) | idem |
| `zlib-1` | `−96 %` / `−87 %` / `−76 %` / `−57 %` à 83 / 467 / 931 / 1 683 tokens ; `0,09–0,65 s` de CPU | idem |
| Knobs `HAILO_*` (7 configurations) | aucune différence hors bruit | `kv_knobs.json` |
| `generate()` concurrent | `HAILO_INVALID_OPERATION(6)` ; objet LLM inutilisable ensuite ; module sain | `llm_concurrent_generate.json` |

Ces valeurs recoupent les JSON de l'agent parallèle (`kv_snapshot_*`, `unlock_clock_sweep`, `unlock_llm_footprint`)
là où ils existent ; les écarts résiduels (±20 Mo sur l'idle, ±2 % sur le débit) sont du bruit de run.
