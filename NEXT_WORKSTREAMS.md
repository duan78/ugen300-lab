# NEXT_WORKSTREAMS.md — Guide de délégation (débridage ASUS UGen300 / Hailo-10H)

> **Base de référence** : `origin/main` @ `516ae70` (31 décembre 2026)  
> **Matériel cible** : ASUS UGen300 USB-8G (Hailo-10H, 40 TOPS INT4, `7 408,2 Mo` DRAM SoC utilisable, NNC `600 MHz`, FW & HailoRT `5.5.0`, lien USB-C vérifié **10 Gbps SuperSpeedPlus**)  
> **Objectif** : dépasser largement les performances et limites du stack Hailo-10H stock (modèles officiels, contexte 2 048 tokens, runtime boîte noire) sur **vitesse, mémoire, précision, capacités multimodales et robustesse 24/7**.

---

## 1. État actuel acquis (ne pas refaire)

| Domaine | Résultat déjà livré et mesuré sur le dongle | Référence |
|---|---|---|
| **SDK installable** | Package `ugen300` (`pyproject.toml`, `pip install -e . --no-deps`) : `device.py`, `vision.py`, `llm.py`, `embeddings.py`, `server.py`, `cli.py`, `hef.py`, `postprocess.py`, `stt.py` | `ugen300/` |
| **DRAM LLM & coexistence** | `optimize_memory_on_device=True` par défaut : `-418 Mo` sur `Llama3.2-1B` (`5,5 → 3,18 s` load), `-605 Mo` sur `Qwen3-4B` (`6 236 → 5 631 Mo`). **Record** : **`Qwen3-4B` + `Whisper-Medium` coexistent** (`7 045 / 7 408 Mo`) | `bench/results/unlock_qwen4b_whisper_med.json` |
| **KV-Cache Snapshots** | `save_context()` / `load_context()` + cache résident `_active_kv_key` + compression disque `zlib-1` (`-73 %`). `Qwen3-4B` TTFT **`19,90 → 5,38 s` (×3,70)** ; `Llama3.2-1B` **`4,69 → 1,49 s` (×3,15)** ; VLM `Qwen3-VL-2B` follow-up **`1 463 → 627 ms` (×2,33)** | `bench/results/kv_snapshot_*.json`, `unlock_vlm_kv.json` |
| **Embeddings zéro-PyTorch** | `NpuEmbedder` (`tokenizers` + NumPy `.npz` + `embed_async`) : `minilm_l6_v2` **`183,4 chunks/s`** (`0,70 s` load, `cos 0,959`) ; `multilingual_e5_small` (**fix XLM-R `pad_id=1, pos_offset=2`, `cos 0,988`**) | `bench/results/unlock_embed_*.json` |
| **Whisper-Small hybride v2** | `NPU UINT8` (`39 ms/10 s`) + `CTranslate2 INT8 StorageView` : **`19,8–22,3× RT`** sur clips 30/60 s *(qualité à finaliser au chantier WS-A)* | `bench/results/unlock_whisper_small_hybrid_v2.json` |
| **Vision & Horloges** | Bindings pré-alloués + `ULTRA_PERFORMANCE` + sortie native : `yolov8s` **`163,2 fps` async16**, `squeezenet` **`586 sync / 1 716 async16`**. Sweep NNC `300→600 MHz` : `+83 %` LLM, `+90 %` `yolov8s`, `+0,7 °C` | `bench/results/unlock_clock_sweep.json`, `unlock_scheduler.json` |
| **Serveur OpenAI** | `ugen300 serve` (Superviseur HTTP/SSE + Worker isolé, hot-swap `os._exit(0)` en **`7,59 s` 0 fuite**, `/v1/embeddings`, drain `stderr`, sécurité déconnexion SSE, `ThinkSplitter`, raw-prefix JSON / R1 `<think>` bypass) | `ugen300/server.py` |
| **Inspecteur HEF & Ops** | `ugen300 inspect <hef>` (header v0–v3 zéro-OOM), `ugen300 clock <300|450|600>`, scripts Linux en **LF** + polkit durci + `watchdog.sh` réparé + `configure_usb_power.ps1` | `ugen300/hef.py`, `scripts/` |
| **Tests & CI** | **`33/33` tests unitaires verts** sans matériel (`MOCKUGEN=1`) sur Windows + Ubuntu (`.github/workflows/ci.yml`) | `tests/` |

### Environnement local prêt
- **Python** : `.venv\Scripts\python.exe` (3.12) avec `hailo_platform 5.5.0`, `onnxruntime 1.32.0`, `faster_whisper 1.2.1`, `ctranslate2 4.9.3`, `tokenizers 0.23.3`, `cv2 5.1.0`, `torch 2.15.0+cpu`, `transformers 5.27.1`.
- **HailoRT C++ SDK** : `C:\Program Files\HailoRT\include\hailo\*.hpp` et `lib\libhailort.lib` (+ `bin\hailo-ollama.exe`).
- **Outils C++** : `cmake` et `g++` (Strawberry) / `ninja` présents.
- **Docker Desktop** : actif avec l'image **`hailo_ai_sw_suite_2026-10:1` (DFC 5.5.0, 29,3 Go)**. Utiliser un montage direct Windows :
  ```bash
  docker run --rm -v "c:/Users/Arnaud/Desktop/ugen300:/ugen300" -w /ugen300 hailo_ai_sw_suite_2026-10:1 /local/workspace/hailo_virtualenv/bin/python <script>
  ```
- **Tables embeddings générées (gitignorées)** : `custom_models/embed_tables/{minilm_l6_v2,multilingual_e5_small}_{tables.npz,tokenizer.json}` (régénérables via `ugen300 export-embed`).

---

## 2. Règles matérielles non négociables (à lire avant toute modification)

1. **Un seul processus hôte possède le dongle USB** (`bench/.LOCK`). Sous Windows 5.5.0, `group_id="SHARED"` échoue (`HAILO_LIBUSB_FAILURE(98)`). *(Fonctionne sous Linux 5.5.0 : 4 procs = `1 681 fps`.)*
2. **Ne jamais appeler `.release()` / destructeurs HailoRT sur USB** : utiliser `ugen300.device.exit_now(0)` (`os._exit`). `llm.release()` ne libère que `~75 Mo` sur `1,9 Go` et casse le chargement du LLM suivant (`HAILO_INTERNAL_FAILURE(8)`).
3. **Toujours utiliser `VDeviceParams.default()`** (`scheduling_algorithm=1`, ROUND_ROBIN) et `HAILO_REQUEST_TIMEOUT_SECONDS=120`.
4. **Ordre de chargement sur 1 `VDevice`** : charger les modèles non-GenAI (`InferModel` : vision, embeddings, STT custom) **avant** le GenAI (`LLM`/`VLM`/`Speech2Text`).
5. **1 seul `LLM` ou `VLM` par `VDevice`** (le 2ᵉ lève `status 6`). En revanche `1 LLM + 1 STT + N InferModel` coexistent (`Qwen3-4B + Whisper-Medium` prouvé).
6. **Garde-fou DMA** : sur `HailoRTTimeout` / `Abort`, marquer `broken=True` et jeter les buffers (le DMA USB peut encore écrire dedans).
7. **`temperature=None` quand `do_sample=False`** (HailoRT 5.5.0 rejette `temperature=0.0`).
8. **Ne jamais paralléliser LLM + Vision/STT** (même à `prio=31`, GenAI monopolise le silicium et réduit la vision à `0,59–0,74 fps`). Toujours **alterner les phases**.
9. **Ne pas lancer `hailortcli` depuis un process Python qui pilote aussi le module**.
10. **Fins de ligne `LF` obligatoires** sur `scripts/linux/*` (vérifié par `tests/test_ugen300_linux.py`).

---

## 3. Chantiers à exécuter (prêts à déléguer)

### WS-A — Whisper Hybride v2 propre (`>20× RT` + bas WER FR/EN, zéro PyTorch) — **Priorité P0**
- **Problème actuel** : `bench/bench_whisper_hybrid_v2.py` atteint **`19,8–22,3× RT`**, mais découpe brutalement toutes les `10,0 s` (coupure en plein mot → WER `33–41 %` sur 30/60 s contre `11–21 %` avec découpe sur silences dans `stt_whisper_small_fr_npu.json`). De plus, le stem et la queue CPU (`b6–b11` Small / `b16–b31` Turbo) tournent encore en PyTorch FP32.
- **Fichiers concernés** : `ugen300/stt.py`, `bench/bench_whisper_hybrid_v2.py`, `apps/voice_qa.py`, `custom_models/whisper_turbo/whisper_turbo_hybrid.py`.
- **Tâches** :
  1. Intégrer `vad_energy_causal()` (`ugen300/stt.py`) + découpe sur silences (`split_audio_smart`, max 10 s, sans couper les mots) + `suppress_blank=True` dans `CTranslate2WhisperDecoder.decode()`.
  2. Exporter les queues encodeur `b6–b11` (Whisper-Small) et `b16–b31` (Whisper-Large-v3-Turbo) + `conv1/conv2 + pos_emb` en **ONNX Runtime Dynamic INT8** (`MatMulInteger`, quantification activations *per-token* donc **immunisée contre le sink ±278 / ±790**).
  3. **Pipeline NPU/CPU chevauché** : un thread NPU exécute `wtsm_enc_b00_05.hef` / `wturbo_enc_b00_15.hef` (en natif `UINT8`, `39 ms/10 s`) sur le chunk `i+1` pendant que le CPU ORT/CT2 traite le chunk `i`.
  4. Appliquer le même pipeline à **`Whisper-Large-v3-Turbo` hybride**.
  5. Brancher ce pipeline dans `apps/voice_qa.py` (mode par défaut, sans import `torch`/`transformers`).
- **Critères d'acceptation (DoD)** :
  - `Whisper-Small` hybride v2 : **`≥ 18× RT` sur `en_30s/60s` et `fr_30s/60s`**, **WER EN ≤ 4 %**, **WER FR ≤ 21 %**, **0 import `torch`** en inférence.
  - `Whisper-Turbo` hybride v2 : **`≥ 10× RT`**, **WER FR ≤ 16 %** sur `fr_60s`.
  - Résultats sauvés dans `bench/results/unlock_whisper_{small,turbo}_hybrid_v3.json`.

---

### WS-B — Serveur multimodal complet + auto-recovery USB + benchmark vs `hailo-ollama` — **Priorité P1**
- **Problème actuel** : `ugen300/server.py` sert `/v1/chat/completions` et `/v1/embeddings`, mais pas encore l'audio, la vision ni le VLM ; `_ensure_worker_unlocked()` respawne le process sans appeler de reset USB si le dongle est figé.
- **Fichiers concernés** : `ugen300/server.py`, `ugen300/cli.py`, `tests/test_ugen300_pkg.py`, nouveau `bench/bench_vs_hailo_ollama.py`.
- **Tâches** :
  1. Ajouter **`POST /v1/audio/transcriptions`** (`multipart/form-data`, compatible OpenAI SDK) routant automatiquement EN → `Parakeet TDT` (100 % NPU) et FR/multi → `Whisper-Small/Turbo` hybride v2 (WS-A) ou `Whisper-Medium`.
  2. Ajouter **`POST /v1/vision/infer`**, `/v1/vision/detect`, `/v1/vision/pose`, `/v1/vision/ocr` via `VisionEngine` async + `ugen300/postprocess.py`.
  3. Ajouter **`POST /v1/vlm/analyze`** (via `VLMEngine` avec KV-cache image chaud en DRAM SoC pour follow-up **×2,33**) et supporter `image_url` (base64) dans `/v1/chat/completions`.
  4. **IPC zéro-copie** : utiliser `multiprocessing.shared_memory` pour les frames vision / images VLM entre Superviseur et Worker.
  5. **Auto-recovery USB réel** : dans `WorkerSupervisor._ensure_worker_unlocked()`, en cas d'erreur `COMMUNICATION_CLOSED` / `LIBUSB_FAILURE`, exécuter `scripts/restart_device.ps1` (Windows) ou `scripts/linux/recover_ugen300.sh` (Linux) avec backoff exponentiel, puis relancer le Worker.
  6. **WebSocket `/v1/ws/live`** (alternance de phases caméra `Vision → Crop → VLM` et voix `VAD → STT → LLM`).
  7. Créer `bench/bench_vs_hailo_ollama.py` comparant `ugen300 serve` vs `C:\Program Files\HailoRT\bin\hailo-ollama.exe` (port 8000) sur `Llama3.2-1B`, `Qwen3-1.7B`, `Qwen3-4B` (TTFT froid, TTFT KV-cache, decode tok/s, RAM SoC, temps de hot-swap).
- **Critères d'acceptation (DoD)** :
  - Tests unitaires `MOCKUGEN=1` couvrant tous les nouveaux endpoints (incl. `multipart/form-data` et simulation crash worker).
  - Comparaison mesurée publiée dans `bench/results/vs_hailo_ollama.json`.

---

### WS-C — Compilateur LLM custom DFC 5.5.0 : casser le mur `2 048 tokens` & viser `7B INT4` — **Priorité P1/P2**
- **Contexte vérifié** : Docker `hailo_ai_sw_suite_2026-10:1` (DFC 5.5.0) fonctionne localement. Tous les mécanismes internes ont déjà été disséqués dans `custom_models/llm_compiler/DISSECTION_REPORT.md` et `repos/hailo-10h-llm-compiler/docs/findings/`.
- **Cause racine des échecs précédents sur `hidden ≥ 576` (*Findings #14/#16*)** : la recette de quantification par défaut quantifie SwiGLU, résiduels, `down_proj` et softmax en 8-bit sans `QuaRot` ni `a16_w16` ni `token_equalization`.
- **Fichiers concernés** : `custom_models/llm_compiler/`, `repos/hailo-10h-llm-compiler/pipeline/`, `repos/hailo-10h-llm-compiler/recipes/hailo-llm.alls`, `custom_models/llm_compiler/reference/qwen2_1.5b_instruct_compilation.alls`.
- **Recette exacte à implémenter (`s1 → s6`)** :
  - `s1–s3` : export matmul-trick (`AutoConfig`, GQA/MHA, biais QKV, QK-Norm, last-position slice) + chirurgie `lm_head_split` (`N=4` ou `8`, *Finding #12*) + câblage direct du masque (*Finding #4*) + clé `prefill_input_tokens_count` (*Finding #5*) + pattern **`_handle_tiling_conv` pour KV-cache non-expansé (`÷4` à `÷6` RAM KV !)** (*Finding #9*).
  - `s4` (quantification) : partir de `recipes/hailo-llm.alls` :
    - `ew_add_fusing=disabled`, `llm_modifications(conv_splits=4)`, **`quarot`**, **`layer_norm_decomposition(token_equalization=enabled)`**, **`smart_softmax_stats(force_zero_centered=True, optimize_bias=enabled, MSE, use_saitama=True)`**, `matmul_correction(zp_comp_block_3)`
    - `a16_w16` sur `input_layer1`, résiduels, SwiGLU, `final_slice` ; `a8_w4` (`weight_group_size=128`) sur projections ; `a16_w4_a16` sur `down_proj` *(avec fallback auto vers `a16_w16` si bug `log2(negative)`)*
    - **NE PAS activer `set_input_mask_to_softmax()`** (prouvé néfaste : `0,985 → 0,945`)
    - `calibset_size=64` sur texte réel + positions entières brutes `[0..SEQ)`, sauvegarde `compilation_only=True, compressed=True`.
  - `s6` (compilation) :
    - Ne compiler **que** `__prefill` et `__tbt` (supprimer le scope de base → évite `Memory units capacity exceeded 128`).
    - **`allocator_param(enable_auto_spatial_reshapes=False)`** (*Finding #17* : réduit `__tbt` de `1h22m → 15m`).
    - **`format_conversion(tf_rgb_to_hailo_rgb / hailo_rgb_to_tf_rgb)`** sur toutes les couches `io_type == "cache"` dans `__prefill` **et** `__tbt` (*Finding #9*).
    - **Scoping `block0__..block{L-1}__` + `spatial_reshape(..., collapse=True)` + `mirror()`** calqué sur `qwen2_1.5b_instruct_compilation.alls`.
- **Jalons séquentiels (validation sur silicium UGen300 à chaque jalon)** :
  1. **Jalon C1** : `Qwen2.5-0.5B-Instruct` (`hidden=896`, 24L) → prefill `cos ≥ 0,99` et génération cohérente *(ferme Findings #14/#16)*.
  2. **Jalon C2** : `Llama3.2-1B-Instruct` ou `Qwen2.5-1.5B-Instruct` avec **`cache_size=4096` puis `8192`** (+ `YaRN` dans `rope_theta_data.bin`) → *needle-in-a-haystack* 100 % à 4k/8k tokens.
  3. **Jalon C3** : `Ministral-3B` avec `sliding_cache_size=2048/4096`.
  4. **Jalon C4** : `Qwen2.5-7B-Instruct` W4A8/GPTQ (`~4,5 Go` poids + `~0,4 Go` KV 8k + `optimize_memory_on_device=True` ≈ `5,8–6,2 Go < 7,4 Go`).
- **Critères d'acceptation (DoD)** : `.hef` validés sur le dongle via `bench/bench_genai_limits.py context-scaling` étendu à `4096/8192`, JSON sauvés dans `bench/results/custom_llm_*.json`.

---

### WS-D — Extension C++ `ugen300_native` & diagnostic USB `47–71 Mo/s` — **Priorité P2**
- **Problème actuel** : `pyhailort` ne expose pas plusieurs fonctions présentes dans `C:\Program Files\HailoRT\include\hailo\genai\`, et le transfert `save_context/load_context` plafonne à **`47–71 Mo/s`** sur un lien USB-C vérifié **`10 Gbps`**.
- **Fichiers concernés** : nouveau dossier `native/` (`CMakeLists.txt`, `ugen300_native.cpp`), headers `C:\Program Files\HailoRT\include\hailo\genai\{llm/llm.hpp,vlm/vlm.hpp}`.
- **Tâches** :
  1. Compiler un module `pybind11` minimal (`native/`) lié à `libhailort.lib` exposant :
     - **`VLM::generate_from_embeddings()`** : injection d'embeddings visuels `uint16` pré-calculés (cache d'embeddings + VLM haute résolution tuilé en 4 tuiles).
     - **`LLMGeneratorCompletion::abort()`** : interruption instantanée (*barge-in* < 50 ms) sans corrompre le KV-cache.
  2. Diagnostiquer le plafond **`47–71 Mo/s`** sur `save_context/load_context` (tester `HAILO_ENABLE_IDLE_OPT`, `HAILO_ALIGNED_CCWS_MAPPED_BUFFER_SIZE`, `HAILO_CACHE_DESC_LISTS_COUNT`, `HAILO_MONITOR=1`, logs HailoRT détaillés) et documenter si le goulot est côté hôte (`libusb`/HRPC) ou CPU Cortex-A53 interne du dongle.
- **Critères d'acceptation (DoD)** : `abort()` interrompt proprement un stream long en `< 50 ms` ; rapport chiffré sur la cause exacte du plafond `47–71 Mo/s`.

---

### WS-E — Écosystème Audio/Vision additionnel & compilation DFC — **Priorité P2/P3**
- **Tâches indépendantes (parallélisables)** :
  1. **Parakeet TDT 0.6B optimisé** (`bench/bench_fluid_parakeet.py` + `ugen300/stt.py`) : passer les 6 HEFs en natif `UINT8/INT16` + pipeline async sur `enc00–02` → cible **`13–15× RT` EN**.
  2. **TTS hybride Kokoro-82M** (`models/community/kokoro_82m_enc/`) : extraire `kokoro-pre.onnx` et `kokoro-post.onnx` (vocoder iSTFTNet en ORT INT8 CPU), recalibrer l'encodeur ALBERT NPU sur de vraies séquences `misaki` → cible `cos > 0,90` (vs `0,724` actuel).
  3. **Moonshine-Base NPU** (`models/community/kokoro_82m_enc/recipe/compile_moonshine_ruvector.py`) : re-exporter depuis PyTorch avec eager attention + `OldMHA` rank-4 + RoPE matmul-trick (corrige `UnsupportedSoftmaxLayerError`).
  4. **Export Ultralytics natif** (`custom_models/export_onnx.py`) : mode `ultralytics <weights.pt>` avec troncature auto des 6 nœuds `cv2`/`cv3` (`YOLO26 one2one` NMS-free ou `YOLOv8/11` + `nms_postprocess`), calibration *letterbox*, et **build guard** anti-`optimization_level=0` dans `scripts/dfc/compile.sh`.
  5. **Multi-Net `ClientRunner.join()`** (`custom_models/tools/join_two_hars.py`) : ajouter `normalization` par scope + `optimization_level=1` pour industrialiser les paires synchrones basse latence (**+40,3 %** déjà mesuré).
  6. **GPU cloud 2 h (RunPod/Vast.ai)** : compiler les modèles vision custom en DFC niveaux 2/3/4 (AdaRound) → cible **`≥ 95 %`** d'accord (vs `72 %`).

---

### WS-F — Finitions produit, benchmarks résiduels & déploiement 24/7 — **Priorité P2**
- **Tâches** :
  1. **Évaluer `DeepSeek-R1-1.5B` avec `skip_thinking=True`** sur `json-tools`, `fr` et `needle` + évaluer **`generate_json_prefilled()`** sur les 10 LLM (taux *first-pass valid* vs retry).
  2. **Réparer les scripts de bench/rapports restants** :
     - `bench/build_master_report.py` (`host.json` optionnel, `medium_context → medium`, `Qwen3-1.7B = 4,90 tok/s`, schéma `genai_vlm_3models_deep.json`)
     - `bench/bench_multinet.py` (profondeur async par modèle au lieu de `depth/2`)
     - `bench/bench_vad_stt.py` (YAMNet async > 2 000 fps, troncature 0,48 s de `mask_to_segments`, silence pur, `with wave.open`)
     - `bench/bench_single_session.py` (bindings hors boucle, `BGR→RGB`, suppression diacritiques)
     - `apps/npu_rag.py` (`overlap=80` + bascule sur `ugen300.embeddings.NpuEmbedder` zéro-PyTorch)
  3. **Nettoyage & portabilité** : purger les 38+ `.log` orphelins (`bench/*.log`, racine `*.log`/`*.out`), retirer les chemins hardcodés (`C:\Users\Arnaud\...`, `/home/mini/...`) et les `Get-Process python | Stop-Process -Force` dans `scripts/*.ps1`.
  4. **Manifeste modèles + `ugen300 models pull`** (URLs S3 Zoo v5.5.0 / HF + vérification SHA-256) + build wheel `ugen300-*.whl`.
  5. **Services auto-boot** : script `scripts/windows/install_service.ps1` (`AtStartup` SYSTEM) + validation Ubuntu 24.04 de `scripts/linux/ugen300-server.service`, `watchdog.sh`, `preflight.sh` et `50-ugen300.rules`.

---

## 4. Ordre de délégation recommandé

| Lot | Chantiers | Peut tourner en parallèle ? | Dépendance |
|---|---|---|---|
| **Lot 1 (immédiat)** | **WS-A** (Whisper v3 `>20× RT`) + **WS-F.2/F.3** (hygiène & benchs) | Oui (WS-F.2/F.3 ne nécessite pas le dongle) | Aucune |
| **Lot 2** | **WS-B** (Serveur multimodal + `vs_hailo_ollama`) | Oui pour le code HTTP/WS (`MOCKUGEN=1`) | WS-A pour `/v1/audio/transcriptions` |
| **Lot 3** | **WS-C** (DFC 5.5.0 LLM `4k/8k/7B` dans Docker) | **Oui** (CPU/Docker, dongle requis seulement pour la validation finale) | Image `hailo_ai_sw_suite_2026-10:1` |
| **Lot 4** | **WS-D** (`ugen300_native` C++ + diagnostic USB `47–71 Mo/s`) | Oui (build C++ indépendant) | HailoRT C++ SDK installé |
| **Lot 5** | **WS-E** (Parakeet `UINT8`, Kokoro, Moonshine, Ultralytics, GPU cloud) | Oui, chaque sous-tâche est autonome | — |

---

## 5. Commandes de vérification systématique avant chaque commit

```powershell
# 1. Tests unitaires multi-OS (sans matériel)
$env:MOCKUGEN = "1"
.venv\Scripts\python.exe -m unittest discover -s tests -v
Remove-Item Env:MOCKUGEN -ErrorAction SilentlyContinue

# 2. Santé du dongle USB en direct (Windows)
$env:PATH = "C:\Program Files\HailoRT\bin;" + $env:PATH
.venv\Scripts\python.exe bench\preflight.py --probe
.venv\Scripts\ugen300.exe doctor
```
