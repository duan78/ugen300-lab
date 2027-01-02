# NEXT_WORKSTREAMS.md — Plan d'exécution vérifié (débridage ASUS UGen300 / Hailo-10H)

> **État courant du projet** : voir **[`docs/STATUS.md`](docs/STATUS.md)** (source de vérité unique : architecture, routes, CLI, comptes/sha vérifiés et backlog actif issu de [`docs/UGEN300-AUDIT-8.md`](docs/UGEN300-AUDIT-8.md)). Ce fichier est conservé comme journal historique d'exécution (2026-12-31 → 2027-01-01).
>
> **Historique** : guide rédigé par l'agent parallèle sur la base `516ae70`, relu ligne à ligne et mesuré sur le
> métal le 2026-12-31 (commit `db4f991`), puis transformé en **plan d'exécution par tickets** le même jour :
> chaque tâche a ses vrais fichiers, ses étapes, sa commande de vérification et son critère de fin.
> **Matériel cible** : ASUS UGen300 USB-8G (Hailo-10H, 40 TOPS INT4, **`7 408,2 Mo`** de DRAM SoC ✔, NNC `600 MHz`
> = stock **et plafond firmware** ✔, FW & HailoRT `5.5.0`, lien USB-C **10 Gbps confirmés** ✔ (box Ubuntu, M2 2027-01-01 ; Windows 5 Gbps constaté).
> **Objectif** : dépasser les limites du stack stock (modèles officiels, contexte 2 048 tokens, runtime boîte noire)
> sur **vitesse, mémoire, précision, capacités multimodales et robustesse 24/7**.

**Légende des faits** : ✔ vérifié (source indiquée) · ⚠ non adossé (à mesurer) · ✗ faux · ⟂ obsolète.
**Légende des tickets** : statut ⬜ à faire · ▶ en cours · ✅ fait · 🔒 décision d'Arnaud requise avant de commencer.
**Où exécuter** : `[H]` hôte seul (aucun matériel, ni Docker) · `[W]` PC Windows + dongle · `[D]` Docker `ugen300_dfc`
(DFC 5.5.0) · `[U]` box Ubuntu + dongle.
**Effort** : S < 1 h · M ½ journée · L 1–2 jours · XL une semaine ou plus.

---

## 0. Mode d'emploi de ce plan

1. **Un ticket = une session de travail.** On lance un ticket en dictant son identifiant (ex. « fais S1 ») ; le
   ticket est auto-suffisant : but, entrées réelles (fichiers et lignes relevés le 31/12), étapes, vérification.
2. **Un ticket terminé = un commit + (si mesure) un JSON dans `bench/results/` portant `model`, `status`, `host`,
   `hailo_rt`, `nnc_mhz` et le nombre d'échantillons + (si code SDK/serveur) un test unitaire** (`MOCKUGEN=1`).
3. **Avant de toucher au dongle** : lire les 18 règles (§2), lancer `bench\preflight.py --probe` (§6), vérifier
   qu'aucun process ne tient `bench/.LOCK`.
4. **Un chiffre sans artifact n'existe pas.** Si un ticket produit une mesure, elle va dans un JSON ; si un chiffre
   du README n'est pas reproduit, on le retire.
5. Les tickets `[H]` tournent en parallèle de tout le reste et n'ont aucune dépendance matérielle.

---

## 1. Par quoi commencer — les 12 prochains tickets

| # | Ticket | Gain attendu | Où | Effort | Dépend de |
|---|---|---|---|---|---|
| 1 ✅ | **Z1** `ugen300 serve --api-key/--cors-origin` | parité CLI/module | [H] | S | — |
| 2 ✅ | **Z2** dépendances déclarées (`faster-whisper`, `av`) | installation reproductible | [H] | S | — |
| 3 ✅ | **Z4** scripts `.ps1` : supprimer les `Stop-Process` aveugles, archiver les leftovers | ne plus tuer le serveur | [H] | M | — |
| 4 ✅ | **S0** matrice STT unifiée | une seule table de référence | [W] | M | — |
| 5 ✅ | **S1** Whisper-Small : encodeur 100 % NPU + décodeur CT2 | WER FR 17–41 % → ≤ 22 %, ≥ 12× RT | [W] | M | S0 |
| 6 ✅ | **S3** Parakeet natif + pipeline | EN 9–11× → 12,7–13,1×, WER FR ÷2 | [W] | M | S0 |
| 7 ✅ | **S2** serveur : backend STT `npu-ct2` | `/v1/audio/transcriptions` rapide et propre | [W] | L | S1 |
| 8 ✅ | **V3** robustesse : erreur 6 → respawn du worker | plus d'objet LLM mort | [W] | S | — |
| 9 ✅ | **V1** endpoints vision métier (pose, OCR, segmentation, depth, restauration) | 10 HEFs vision inutilisés exposés | [W] | L | — |
| 10 ✅ | **N1 + N2** recompiler le binding, exposer `abort()` | barge-in servi : −92,8 % de temps ; sampling déjà exposé | [W] | M + M | — |
| 11 🔒 | **M1–M3** mesures Ubuntu | une commande prête : `bash scripts/linux/run_m1_m3.sh` | [U] | S | **module branché sur la box (action physique d'Arnaud)** |
| 12 ▶ | **L0 ✅ → L1 → L2** compilateur LLM : référence FAITE (4/16 exact, cohérent), A/B recettes puis décision | [D]+[W] | L·L·L | — |

Ensuite : V2 (`image_url`), S5 (Turbo), E1–E6, V4–V7 (WebSocket, IPC, benchmark `hailo-ollama`, auto-recovery 🔒),
P1–P3, puis L3–L7.

---

## 2. Règles matérielles non négociables (à lire avant toute modification)

1. **Un seul processus hôte possède le dongle** (`bench/.LOCK`). Sous Windows 5.5.0, un second process tue le
   premier (`HAILO_LIBUSB_FAILURE 98`) et `group_id="SHARED"` est rejeté. *(Linux : ⚠ M3.)*
2. **Ne jamais appeler `.release()` / destructeurs HailoRT sur USB** : `exit_now()` (`os._exit`). `llm.release()`
   ne libère quasiment rien et casse le chargement du LLM suivant (`HAILO_INTERNAL_FAILURE 8`).
3. **`VDeviceParams.default()`** et `HAILO_REQUEST_TIMEOUT_SECONDS=120` **avant** la création du VDevice.
4. **Charger de préférence les modèles non-GenAI avant le GenAI** (recommandation : l'inverse fonctionne ✔).
5. **1 seul `LLM`/`VLM` par `VDevice`** ; en revanche `1 LLM + 1 STT + N InferModel` coexistent ✔.
6. **Garde-fou DMA** : sur timeout/abort, marquer le binding `broken` et jeter ses buffers.
7. **`temperature=None` quand `do_sample=False`** (5.5.0 rejette `temperature=0.0`).
8. **Ne jamais paralléliser LLM + Vision/STT** (vision réduite à `0,59–0,74 fps` ✔) : alterner les phases.
9. **Pas de `hailortcli` depuis un process Python qui pilote le module.**
10. **LF obligatoire** sur `scripts/linux/*` (`tests/test_ugen300_linux.py`).
11. **Un seul `generate()` à la fois par objet LLM** ✔ : un second flux lève `HAILO_INVALID_OPERATION(6)` et
    **l'objet LLM reste mort** jusqu'au respawn du process (`llm_concurrent_generate.json`).
12. **Jamais de `ctranslate2` dans un process qui a ouvert le VDevice** ✔ (mort native du process, sans traceback).
    `torch`/`transformers` cohabitent sans problème avec GenAI.
13. **Vstreams → `HAILO_NOT_IMPLEMENTED` sur USB** ✔ : `InferModel`/`ConfiguredInferModel`. La sortie NMS on-chip
    est un **vecteur plat `n_classes × 501`**, par classe `[count, count × (y_min, x_min, y_max, x_max, score)]`,
    normalisé sur le canvas letterboxé → `postprocess._decode_flat_hailo_nms` + remap letterbox.
14. **`abort()` absent du Python** ✔ ; on l'émule par `set_stop_tokens()` (remplace les défauts, texte à filtrer).
15. **Le contexte LLM persiste entre `generate()` jusqu'à `clear_context()`** ; système/tools refusés sur un contexte
    utilisé ; une coupure `max_tokens` émet un chunk de récupération ; `run_async` ne signale ses erreurs que via
    `completion_info.exception`.
16. **NNC : 600 MHz = stock et plafond** ✔ (610 → 3 000 MHz rejetés ; le réglage persiste entre processus).
17. **Sous Windows USB** : `power_measurement()` (13) et `set_throttling_state()` (16) indisponibles ;
    `query_performance_stats()` fonctionne (KiB, `-1` = erreur).
18. **`save_context()` transfère toujours tout le cache** (blob de taille fixe, 63–75 Mo/s save / 42–61 load,
    insensible aux knobs `HAILO_*`) ✔. Garder les contextes chauds résidents ; raisonner en **delta** de DRAM
    (idle résiduel 351 → 511 Mo).

---

## 3. État acquis (vérifié — ne pas refaire)

| Domaine | Résultat mesuré | Source |
|---|---|---|
| SDK `ugen300` | `device·vision·llm·embeddings·server·cli·hef·postprocess·stt·transcribe` ; CLI `doctor·models·serve·bench-vision·bench-kv·inspect·clock·export-embed` | `ugen300/` |
| DRAM LLM & coexistence | Llama3.2-1B +916 Mo au-dessus de l'idle, chargé en 3,2 s (5,5 s avant) ; **Qwen3-4B + Whisper-Medium résidents : 7 045 / 7 408 Mo** | `unlock_llm_footprint.json`, `unlock_qwen4b_whisper_med.json` |
| KV snapshots / préfill incrémental | TTFT Qwen3-4B 19,9 → 5,4 s (×3,70), Llama 4,7 → 1,5 s (×3,15), VLM 1 463 → 627 ms (×2,33, contexte résident) ; tour suivant = préfill de la queue seulement | `kv_snapshot_*.json`, `unlock_vlm_kv.json` |
| API natives | stop tokens on-device, `finish_reason`/`usage` (`generation_status`, `get_context_usage_size`), `seed`, `tools`, `lora_name` | `tests/test_ugen300_audit.py` |
| Embeddings zéro-PyTorch | `minilm_l6_v2` 183,4 chunks/s (0,70 s), `cos 0,959` ; `e5-small` `cos 0,988` | `unlock_embed_zero_pt.json`, `unlock_embed_cosine_verified.json` |
| Vision & horloges | `yolov8s` 52,9 → 163,2 fps async16 ; `squeezenet` 570 / 1 359 fps ; NNC 300/450/600 : 5,76 / 8,27 / 10,54 tok/s | `unlock_clock_sweep.json` |
| Serveur OpenAI | `/v1/chat/completions` (SSE), `/v1/embeddings`, `/v1/audio/transcriptions`, `/v1/vision/infer`, `/v1/vlm/analyze`, `/v1/models`, `/v1/telemetry`, `/v1/kv/stats`, `/v1/swap`, dashboard ; watchdog IPC 300 s / 120 s ; 404 sans tuer le worker | `ugen300/server.py` |
| NMS on-chip | zidane = 2 personnes (0,818 / 0,758) via `/v1/vision/infer` | commit `e8d610b` |
| Tests & CI | 73 tests (`MOCKUGEN=1`), CI Ubuntu + Windows, Python 3.12 | `tests/`, `.github/workflows/ci.yml` |
| Soak | 30 min à 600 MHz, charge async-16 continue : zéro drop, drift +0,36 % ; drop USB ponctuel (MTBF ≥ 42 min) | `soak_power.json`, `SOAK_ANALYSIS.md` |
| Transferts KV & concurrence | blob fixe ; knobs sans effet ; `generate()` concurrent refusé | `kv_transfer_probe.json`, `kv_knobs.json`, `llm_concurrent_generate.json` |

**Environnement local** : `.venv\Scripts\python.exe` (3.12) — `hailort 5.5.0`, `onnxruntime 1.32.0`,
`faster-whisper 1.2.1`, `ctranslate2 4.9.3`, `tokenizers 0.23.3`, `opencv-python 5.1.0`, `torch 2.15.0+cpu`,
`transformers 5.27.1`, `av 12.3.0`. SDK C++ : `C:\Program Files\HailoRT\{include,lib,bin}` (`hailo-ollama.exe`
0.5.1). **Visual Studio Build Tools 2022** (C++) installé, `cl.exe` hors PATH ; `cmake`, `g++` (MinGW), `ninja`.
Docker : image `hailo_ai_sw_suite_2026-10:1`, conteneur `ugen300_dfc` —
`MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu -u arnaud -- bash -c "bash /mnt/c/Users/Arnaud/Desktop/ugen300/scripts/wsl_dfc_exec.sh <script.sh> [args]"`
(`scripts/wsl_dfc_start.sh` pour le recréer). **Piège** : les shells d'agent posent `PYTHONUTF8=1` — décoder
explicitement les sorties d'outils Windows (`encoding="oem"`), et `powercfg /q` depuis Git Bash exige
`powershell -NoProfile -Command "…"`.

---

## 4. Tickets

### 4.0 Z — Quick wins sans matériel

#### Z1 · `ugen300 serve --api-key` / `--cors-origin` · ✅ `ffeeafa` [H] S
**But** : les deux options n'existent que via `python -m ugen300.server` (`main()` L1371-1372, repli `UGEN_API_KEY`
L1404) ; `ugen300 serve` ne les transmet pas.
**Entrées** : `ugen300/cli.py` parser `serve` L156-168 ; `cmd_serve` L37-59 (appel `create_server(...)` L39-50).
**Étapes** : 1) ajouter `ps.add_argument("--api-key")` et `ps.add_argument("--cors-origin", default="*")` ; 2) les
passer à `create_server(api_key=…, cors_origin=…)` ; 3) test : lancer `cli.cmd_serve` en mock et vérifier qu'une
requête sans `Authorization` renvoie 401.
**Fin quand** : `ugen300 serve --model mock-llm.hef --api-key toto` → 401 sans clé, 200 avec ; suite verte.

#### Z2 · Dépendances déclarées · ✅ `ffeeafa` [H] S
**But** : `faster-whisper` et `av` sont importés paresseusement (`ugen300/transcribe.py` L44-49, L112) mais
déclarés nulle part ; `requirements.txt` ne les épingle pas.
**Étapes** : ajouter `faster-whisper>=1.0` et `av>=12` à l'extra `stt` de `pyproject.toml` (L15-20) et au profil
TOOLING de `requirements.txt` ; `ct2-transformers-converter` vient avec ctranslate2.
**Fin quand** : `pip install -e ".[stt]"` suffit pour le backend `host` ; `ugen300 doctor` toujours vert en CI.

#### Z3 · Hygiène `bench/` et tests · ✅ `ffeeafa` [H] S
**Entrées** : one-off dans `bench/` (`probe.py`, `tryopen.py`, `probe_big_512p.py`, `test_*.py` hors unittest,
`ugeng300_monitor.py`, `ugeng300_scheduler.py`, `bench_single_session.py` déprécié) ; une cinquantaine de `.log`/`.out` non suivis ;
**`tests/test_ugen300_audit.py` : `if __name__ == "__main__": unittest.main()` au milieu du fichier (L214-215)**
— lancé seul, le fichier n'exécute que la moitié des classes.
**Étapes** : déplacer les one-off vers `bench/attic/` (ou supprimer), remonter le bloc `__main__` en fin de fichier,
supprimer les logs, remplacer les chemins en dur de `bench/` (`probe.py:27`, `tryopen.py:3`, `test_french_model.py:4`,
`test_qwen3_asr_fr.py:15-16`, `test_ugen300_mem0_integration.py`, `ugeng300_monitor.py:20`, `ugeng300_scheduler.py:21,31`)
par `Path(__file__).resolve().parent`.
**Fin quand** : `python tests/test_ugen300_audit.py` exécute 40 tests ; `grep -rn "Users.Arnaud\|home/mini" bench/` vide.

#### Z4 · Scripts PowerShell sûrs · ✅ `bcecb71` [H] M
**Entrées** : `Get-Process python … | Stop-Process -Force` dans **6** scripts — `kill_and_run_night.ps1`,
`flash_recover.ps1`, `night_bench.ps1`, `on_replug.ps1`, `register_night_task.ps1`, `watch_reboot_and_bench.ps1` ;
chemins `C:\Users\Arnaud\…` dans **14 des 19** `scripts/*.ps1` ; leftovers de décembre (`bench_when_ready`,
`diag_on_replug`, `provision_and_bench`, `run_bench_elevated`, `swap_image_and_restart`, `watch_replug`,
`watch_reboot_and_bench`, `kill_and_run_night`, `flash_recover`, `on_replug`, `register_night_task`, `stop_hailo_service`,
`cleanup_unbind`, `wsl_check.sh`, `wsl_step9.sh`, `wsl_dfc_probe.sh`, `wsl_dfc_fix.sh`…).
**Étapes** : 1) remplacer chaque kill aveugle par un ciblage de ligne de commande (`Get-CimInstance Win32_Process`
filtré sur `run_all.py|bench_` et en excluant `$PID`) ; 2) remplacer les chemins par `$PSScriptRoot\..` ; 3) créer
`scripts/attic/` et y déplacer les leftovers (à conserver : `restart_device.ps1`, `restart_hailo.ps1`,
`restart_module.ps1`, `watchdog.py`, `wsl_dfc_start.sh`, `wsl_dfc_exec.sh`, `scripts/windows/configure_usb_power.ps1`,
les `download_*`, `register_runner_task.ps1`, `elevated_runner.ps1`, `elev.sh`).
**Fin quand** : `grep -rn "Get-Process python" scripts/` vide ; `grep -rln "Users.Arnaud" scripts/*.ps1` vide.

#### Z5 · Rapports et benchs résiduels · ✅ `3169714` [H] M
| Fichier | Correction |
|---|---|
| `bench/build_master_report.py` | `host.json` obligatoire (`load_json` L70-71) → optionnel ; `genai_vlm_3models_deep.json` chargé (L203-205) mais jamais utilisé ; `next()` sans défaut (L337-346) ; prose « ~7,4 tok/s » pour Qwen3-1.7B → 4,87 mesuré ; compteurs en dur (L252) |
| `bench/bench_multinet.py` | profondeur async fixe 8 (`async_rate(..., depth=8)` L56) → profondeur par modèle |
| `bench/bench_vad_stt.py` | YAMNet en synchrone (L148) ; `mask_to_segments` sans bornage (L107) ; silence pur mal géré (seuil relatif L86-87) ; `wave.open` sans `with` (L34) |
| `apps/npu_rag.py` | `overlap=80` déclaré, jamais utilisé (L25) ; dépend de `torch` → `ugen300.embeddings.NpuEmbedder` |
**Fin quand** : chaque script relancé produit son JSON sans exception ; chiffres en dur supprimés ou sourcés.

#### Z6 · Manifeste de modèles + `ugen300 models pull` · ✅ `be76bf7` [H] M
**Entrées** : `scripts/download_models*.sh` (4 scripts) + `download_zoo_suite.py` + `dl_community.py` — **aucune
vérification de somme**. URL : Zoo `https://hailo-model-zoo.s3.eu-west-2.amazonaws.com/ModelZoo/Compiled/v5.5.0/hailo10h/<name>.hef`,
GenAI `https://dev-public.hailo.ai/v5.5.0/blob/<Name>.hef`, communauté HF.
**Étapes** : `models/manifest.json` (nom, catégorie, url, sha256, taille) ; `ugen300 models pull [nom]` dans
`cli.py` (L151) avec reprise `.part` et vérification SHA-256 ; génération du manifeste depuis les fichiers présents
(`sha256sum` des 231 HEFs de `models/zoo_bench/` + 25 de `models/vision/` + 15 GenAI).
**Fin quand** : `ugen300 models pull yolov8n` télécharge, vérifie et refuse un fichier corrompu (test avec un faux hash).

---

### 4.1 S — Reconnaissance vocale (le plus gros gain fonctionnel)

**Ligne de base mesurée sur `bench/audio/{en,fr}_{5s,30s,60s}.wav` (références `.txt`, langue `.lang`)**

| Pipeline | Encodeur | Décodeur | Vitesse | WER EN | WER FR | Source |
|---|---|---|---|---|---|---|
| hybride v2 (`bench_whisper_hybrid_v2.py`, `transcribe.py`) | b00-05 NPU + b6-11 torch FP32 | CT2 INT8 | 15,8–22,3× RT | 0–32,6 % | 16,7–40,9 % | `unlock_whisper_small_hybrid_v2.json` |
| NPU complet + HF (`whisper_small_npu_eval.py`, modèle FR fine-tuné) | **b00_05 + 6 HEFs QuaRot b6–b11, 59 ms / 10 s** | HF torch (CPU) | 3,4–4,9× RT | 0–3,5 % | 11–21 % | `stt_whisper_small_fr_npu.json` |
| Parakeet TDT 0.6B (6 HEFs) | NPU | NPU (7,6 ms/appel) | 8,7–11× RT | 0–2,6 % | 27,6–30,2 % | `stt_fluid_parakeet_tdt.json` |
| Turbo hybride | b00-15 NPU + b16-31 FP32 | CPU | 3,0–4,2× RT | 2,3–3,5 % | 14,3–31,8 % | `stt_whisper_turbo_hybrid.json` |
| faster-whisper CPU (`fw_*_ct2`) | CPU | CT2 | 10,7× (small) | — | ≈ Medium-module | mémoire 16/12 |

Les HEFs QuaRot de Small existent déjà sur disque (`custom_models/_downloads/whisper_small_enc_chunks_quarot/b{6..11}_{b}/build/wtsm_encq_b{b}_{b}.hef`,
6,8–7,4 Mo chacun, rapport `fp32_fold_cos ≈ 0,99999`, `out_peak ≈ 790`) : **aucune compilation ni export n'est
nécessaire pour le ticket S1.**

#### S0 · Matrice STT unifiée · ✅ 2027-01-01 — `stt_matrix.json` : 6 clips × 9 backends (module-small/medium, fw-turbo-cpu, hybrid-v2, parakeet, parakeet-fp32, sm-npu-ct2, turbo-v2/v3), mêmes clips / `wer` / xRT, table `markdown` embarquée, citée dans le README ; les 3 backends `fw-small|medium`, `npu-enc-hf` du plan d'origine sont couverts par `sm-npu-ct2` (S1) — non relancés séparément
**But** : une seule table, mêmes clips, même WER (`bc.wer` + `bc.normalize_text`), même xRT, tous backends.
**Entrées** : `bench/bench_common.py` (`AUDIO` L22, `wer` L172, `normalize_text` L161, `save` L138, `fail` L145,
`exit_now` L106) ; patron de bench : `bench/bench_whisper_penalty.py` (verrou, `Speech2Text`, `bc.save`,
`bc.exit_now()`).
**Étapes** : 1) écrire `bench/bench_stt_matrix.py` qui **agrège d'abord les JSON existants** (lignes du tableau
ci-dessus) en `bench/results/stt_matrix.json` ; 2) ajouter un mode `--run <backend>` qui lance chaque backend dans
un sous-process (règle 12 : les backends CT2 CPU dans un process sans device, les backends module dans un process
avec device, comme `run_all.py`) ; 3) backends : `module-small`, `module-medium` (`models/genai/Whisper-{Small,Medium}.hef`
via `Speech2Text`), `fw-small|medium|turbo` (`FasterWhisperTranscriber`), `hybrid-v2`, `npu-enc-hf`, `parakeet`.
**Fin quand** : `stt_matrix.json` contient 6 clips × N backends avec `x_rt`, `wer`, `n` ; le README cite ce fichier.

#### S1 · Whisper-Small : encodeur NPU (b00_05) + décodeur CTranslate2 · ✅ 2026-12-31 — DoD ATTEINT (WER moyen 9,48 % à 25–35× RT ; EN 0–3,5 % ≤ 4 ✔, FR 11,1–20,9 % ≤ 22 ✔, ≥ 18× ✔) · `stt_whisper_small_npu_ct2.json`, `bench/bench_whisper_small_npu_ct2.py` · **portage Linux 2027-01-01 (`0f27c41`)** : npu-turbo-v4 confirmé sur la box — WER moyen **7,93 %** (réf. Windows 7,07 % ; écart concentré sur en_60s 12,2 % vs 4,7 %), `stt_server_auto_turbo_linux.json` ; lesson bench : un serveur résiduel écoutait sur le port → le run mesurait silencieusement le mauvais backend ; garde « port déjà pris » ajoutée + cleanup taskkill→pkill -P portés (`ef9d9d0`, chemin Windows inchangé)
> **Bilan métal (matrice d'ablations dans le JSON)** : la chaîne QuaRot b6–b11 est **morte sur le module** (cos_std 0,221–0,232, min 0,083 ; WER ~100 % même sur la fenêtre unique `en_5s`) — le `fp32_fold_cos ≈ 0,99999` du rapport de chunks ne validait que le fold en float, jamais l'INT8 sur silicium (même maladie que les blocs 16–31 du Turbo). Le fine-tune FR LoRA est inutilisable (55,9 % WER sur son propre bench ; sa conversion CT2 ne sauve rien). Configuration gagnante : modèle **stock**, encodeur b00_05 sur NPU + queue torch FP32 + décodeur CT2 INT8, **découpe sur silences + budget de tokens par fenêtre + `repetition_penalty=1.0`** (1,15 coûtait ~6,5 pts de WER). La parité hybrid-v2 a été validée (en_30s 19,1 % identique). Corollaire : la ligne « Whisper-Small hybride v2 » du README (WER FR 16,7–40,9 %) est battue — S2 intégrera le nouveau pipeline côté serveur.
**But** : joindre la qualité du pipeline NPU complet (WER FR 11–21 %) à la vitesse du décodeur CT2.
**Entrées** : `custom_models/whisper_fr_finetune/whisper_small_npu_eval.py` (stem hôte → `wtsm_enc_b00_05.hef` →
rotation → 6 HEFs QuaRot → contre-rotation → `ln_post` → décodeur ; découpe `split_audio_smart`) ;
`ugen300/stt.py` `CTranslate2WhisperDecoder` L61, `decode()` L82-89 ; `custom_models/whisper_turbo/whisper_turbo_hybrid.py`
`split_audio_smart` L49 ; `custom_models/whisper_turbo/whisper_turbo_quarot_eval2.py` `run_stages` L60 (sous-process) ;
`custom_models/_downloads/fw_small_ct2`.
**Étapes** :
1. Créer `bench/bench_whisper_small_npu_ct2.py` à partir de `whisper_small_npu_eval.py` : remplacer le décodeur HF
   (`hf.generate`) par `CTranslate2WhisperDecoder(ct2_dir, compute_type="int8")`. **Légal** : ce process n'ouvre jamais
   le VDevice (les HEFs tournent dans les sous-process de `run_stages`).
2. Cohérence de modèle — le LoRA FR touche l'attention de **l'encodeur et du décodeur**
   (`finetune_whisper_small_fr.py` L4, L76-77) : mesurer en A/B (A) `fw_small_ct2` (OpenAI small) et (B) le
   fine-tuné converti : fusionner (`merge_and_unload()`) puis `ct2-transformers-converter --model <fusionné>
   --output_dir custom_models/_downloads/fw_small_fr_ct2 --quantization int8`. Garder le meilleur WER.
3. Garder VAD + `split_audio_smart` ; mesurer xRT et WER sur les 6 clips → `bench/results/stt_whisper_small_npu_ct2.json`.
4. Comparer à `stt_whisper_small_fr_npu.json` (même encodeur, décodeur HF).
**Fin quand** : xRT ≥ 12 (vs 3,4–4,9), WER FR ≤ 22 %, WER EN ≤ 4 % sur les 6 clips ; JSON écrit.
**Pièges** : `run_stages` lance un process par groupe d'HEFs (coût fixe de 1 à 3 s → pénalise les clips courts,
c'est normal en bench, réglé en serveur par S2) ; jamais de CT2 dans un process qui a ouvert le VDevice.

#### S2 · Serveur : backend STT `npu-ct2` (le worker NPU encode, le process STT décode) · ✅ 2026-12-31 — DoD ATTEINT (WER par clip = bench S1, moyenne 9,48 % ; xRT bout en bout HTTP 14,1–20,3× ≥ 12 ✔ ; LLM résident) · `stt_server_npu_encoder.json`, `bench/bench_server_stt_npu_ct2.py`
> Réalisé sous le nom de backend `--stt-backend npu-ct2` (serveur et CLI) : le worker NPU expose `stt_encode` (`HybridWhisperTranscriber.encode_windows()` : découpe silences + b00_05 NPU + tail torch + LN), le process STT tourne en mode `ct2-decode` (`Ct2DecodeTranscriber`, budget de tokens par fenêtre + rep 1.0, CT2 chargé eager). Règle 12 respectée des deux côtés (CT2 uniquement dans le process sans device). Métaux : en 0/3,5/1,7 %, fr 11,1/20,9/19,7 % ; encode 0,14–1,26 s + décode 0,22–2,67 s par clip ; corrigé en vol : `StorageView` refuse les tableaux numpy read-only (copie obligatoire). Restes connus : IPC base64 (~2 Mo/fenêtre, V5 la rendra zéro-copie).
**Entrées** : `ugen300/server.py` — worker `cmd == "transcribe"` L386, `get_transcriber` L298-309, warm-up
L329-337, patron InferModel dans le worker L402-440, process STT `_stt_worker_main` L536-594 (cmd `transcribe`),
`_resolve_stt_architecture` L828-848, `_spawn_stt_worker_unlocked` L850-882, `WorkerSupervisor.transcribe` L910-954,
`--stt-backend` L1374 ; `ugen300/transcribe.py` `HybridWhisperTranscriber` L130 (`_encode_window` L210) ;
`ugen300/cli.py` L165 ; test modèle `TestTranscriptionsEndpoint` (`tests/test_ugen300_audit.py` L324-363).
**Étapes** :
1. `ugen300/transcribe.py` : `class NpuEncoderWhisperTranscriber(HybridWhisperTranscriber)` — configure aussi les 6
   HEFs QuaRot (même patron que L158-176 : `create_infer_model`, UINT8 entrée / FLOAT32 sortie, `configure`,
   bindings, `keep`) ; `_encode_window` = stem → b00_05 → rotation → 6 × QuaRot → contre-rotation → `ln_post` ;
   publique `encode_windows(audio, language) -> list[np.ndarray]` (float16, `[500, 768]` par fenêtre de 10 s).
2. Worker NPU : nouveau `cmd == "stt_encode"` → `{"event": "stt_embeddings", "enc": [b64…], "shape": [500, 768], "language": …}`.
3. Process STT : nouveau mode `--stt-worker decode` — charge `CTranslate2WhisperDecoder` ; `cmd == "decode"` avec
   `{enc_b64, language}` → `{"event": "transcription", "text", …}`.
4. `WorkerSupervisor.transcribe()` : backend `npu-encoder` → `_worker_request(payload, event="stt_embeddings")`
   puis envoi au process STT ; `--stt-backend npu-encoder` dans `server.py` et `cli.py`.
5. Test mock (patron L324-363) : requête multipart → réponse contenant `backend: npu-encoder-whisper-small:ct2`.
**Fin quand** : `curl -F file=@bench/audio/fr_30s.wav -F language=fr http://127.0.0.1:8470/v1/audio/transcriptions`
donne WER ≤ 22 % et xRT ≥ 12 sur les 6 clips ; tests verts ; résultat `bench/results/stt_server_npu_encoder.json`.
**Pièges** : 1 Mo par fenêtre en float16+base64 (`MAX_REQUEST_BYTES` = 16 Mo) → V5 si besoin ; 7 HEFs = 7 contexts
USB de plus (~64 max, partagés avec le LLM et la vision) ; CT2 reste interdit dans le worker (règle 12).

#### S3 · Parakeet : sortie native + pipeline · ✅ 2026-12-31 — DoD PARTIEL (en_30s **13,1×** ≥ 13 ✔, en_60s 12,7× < 13 ✗ ; WER EN 0/2,6/1,2 % ≤ 2,6 ✔ inchangé) · `stt_fluid_parakeet_native{,_pipeline}.json`
> **I/O quantifiés natifs** (dtype par flux depuis `format.type`, quant/dequant hôte) au lieu du float32 forcé : +8–15 % de vitesse ET le WER FR est **divisé par deux** (fr_30s 30,2 → **19,4 %**, fr_60s 27,6 → **15,3 %**) — les insertions de conversion float32 dégradaient aussi la précision. **Pipeline croisé fenêtres** (`--pipeline` : chaîne encodeur de la fenêtre k+1 dans un thread pendant que le décodeur TDT consomme la k) : en_30s 11,03 → 13,1×, en_60s 10,57 → 12,7×. Le plafond restant est le temps NPU sériel (encodeur ~356 ms + décodeur ~283 ms par fenêtre, tous deux sur le module) : aller à ≥ 13× sur en_60s demanderait un décodeur plus rapide ou du batching des appels TDT — hors périmètre S3. Deux pièges au passage : `np.int16` (classe) n'a pas `.kind`, et un tampon mal typé sur un flux entier fait tomber la liaison USB (`Communication closed`, ici local au process ; le module est resté sain).
**Entrées** : `bench/bench_fluid_parakeet.py` — float32 forcé L44-47, appel synchrone L60 (`self.cm.run([self.bindings], 30000)`) ;
HEFs `models/community/fluid_speech_pro/nets/{front,cleaner,enc00,enc01,enc02,decoder}.hef` ; timings actuels :
encodeur ≈ 390 ms par fenêtre de 10 s, décodeur 7,6 ms par appel (34–41 appels par fenêtre) → le temps se partage
~50 % encodeur / ~45 % décodeur.
**Étapes** : 1) retirer `set_format_type(FormatType.FLOAT32)`, garder le format natif (uint8/int16) et appliquer
`quant_infos` (scale/zp) côté hôte — patron `bench_whisper_hybrid_v2.py` L71-78 ; 2) async sur
`front/cleaner/enc00-02` (`run_async` + `wait_for_async_ready`, callback capturant `completion_info.exception` —
patron `ugen300/vision.py` `infer_batch_async` L281-335) ; 3) bench → `bench/results/stt_fluid_parakeet_native.json`.
**Fin quand** : EN ≥ 13× RT sur `en_30s`/`en_60s`, WER EN ≤ 2,6 % (inchangé). Gain attendu ~15–20 % (l'appel
synchrone coûte 12–25 ms d'USB par net, le décodeur reste séquentiel).

#### S4 · Parakeet en français : diagnostiquer 27–30 % de WER · ✅ résolu par S3 — **cause = le chemin float32 forcé** (insertions de conversion). En I/O natifs : fr_5s 0 %, fr_30s **19,4 %**, fr_60s **15,3 %** ≤ 20 ✔ (DoD atteint, pas besoin de VAD supplémentaire).
**Étapes** : 1) lire les transcriptions du champ `transcript` de `stt_fluid_parakeet_tdt.json` et les comparer aux
`.txt` ; 2) hypothèses à trancher une à une — silences longes → hallucinations (tester VAD + découpe par segment),
langue non précisée, chiffres vs nombres écrits (piège connu : plier via `bc.normalize_text`), casse/ponctuation.
**Fin quand** : cause identifiée ; soit WER FR ≤ 20 %, soit conclusion « réservé à l'anglais » et routage automatique
EN → Parakeet / FR → Whisper dans `/v1/audio/transcriptions`.

#### S5 · Whisper-Large-v3-Turbo : queue `b16–b31` en ONNX Runtime + décodeur CT2 turbo · ✅ 2026-12-31 — DoD PARTIEL mais gros gain : WER moyen **7,75 %** (EN 0/3,5/2,3 ✔ ≤ 4 ; fr_60s **15,8 ✔** ≤ 16 ; fr_30s 22,5 ✗ > 16) à **xRT moyen 11,8** ✔ ≥ 8 (4,2× le v2 à qualité supérieure) · `stt_whisper_turbo_hybrid_v3.json`, `export_turbo_tail_onnx.py`, `bench_whisper_turbo_hybrid_v3.py`
> **L'hypothèse du sink était fausse pour l'INT8 dynamique** : `quantize_dynamic` (poids QInt8) survit au sink ±278 du bloc 20 avec cos **0,9994** — la queue passe de 418 ms (torch FP32) à **101 ms** (ORT INT8, ×4,1). Zones exportées séparément (b16_19 26,5 ms cos 0,99985 ; b20_31 74,4 ms cos 0,99936), garde FP32 si cos < 0,98 (non déclenchée). Décodeur CT2 turbo + `repetition_penalty=1.15` (1.0 fait répéter le Turbo) + dédup inter-fenêtres exacte. Le reste du trou fr_30s : répétition sur variante accentuée (« dernières/dernière ») que la dédup exacte ne voit pas — une jointure floue (normalisation NFKD + pluriel) la fermerait ; voie morte confirmée : HEF QuaRot b16-31 (cos 0,049).
**Entrées** : `custom_models/whisper_turbo/whisper_turbo_hybrid.py` (`HailoEncoder` L76, `decode_cpu` L115,
`transcribe_hybrid` L140) ; `whisper_turbo_quarot_eval2.py` (`run_stages` L60, HEFs `wturbo_enc_b00_07.hef`,
`wturbo_enc_b08_15.hef`) ; `custom_models/_downloads/fw_turbo_ct2` ; poids `custom_models/_downloads/whisper_openai_pt/large-v3-turbo.pt`.
**Impasse à ne pas retenter** ✔ : blocs 16–31 en HEF QuaRot 2-blocs → cos 0,049 (`stt_whisper_turbo_quarot_2blk.json`).
**Étapes** : 1) exporter les blocs 16–31 depuis le `.pt` (openai-whisper) en ONNX opset ≥ 13, entrée `[1,500,1280]`
fixe ; valider cos > 0,999 vs torch ; 2) ORT FP32 → ms/bloc vs torch FP32 ; 3) INT8 dynamique
(`onnxruntime.quantization.quantize_dynamic`, poids per-channel) → **cos par bloc** (sink ±278 au bloc 20 : si un
bloc s'effondre, le laisser en FP32) ; 4) décodeur `fw_turbo_ct2` ; 5) bench 6 clips → `stt_whisper_turbo_hybrid_v3.json`.
**Fin quand** : ≥ 8× RT, WER EN ≤ 4 %, FR ≤ 16 %.

#### S6 · `apps/voice_qa.py` sur le pipeline S1 · ✅ 2026-12-31 — intégré (décodeur CT2 INT8, budget par fenêtre, rep 1.0, **détruit avant l'ouverture du VDevice** — règle 12) ; métaux : fr_30s WER 23,3 % / xRT pipeline 14,0×, en_30s WER 5,2 % / xRT 7,7×
> Écart vs le bench S1 (20,9/3,5 %, 25-35×) : l'app one-shot paie le spawn des sous-process NPU (~2-3 s) et pré-découpe par VAD. Le chemin servi (S2, worker chaud) garde 16-20× e2e — l'app démo reste utile pour le bout-en-bout voix→réponse (TOTAL fr_30s 34,7 s avec LLM).
**Entrées** : `apps/voice_qa.py` `stt_hybrid` L66 (VAD → `split_audio_smart` → `run_stages` → queue FP32 → décodeur HF).
**Étapes** : remplacer queue FP32 + décodeur HF par le pipeline S1 ; garder `--host-only` (L186). **Fin quand** :
`python apps/voice_qa.py bench/audio/fr_30s.wav` affiche xRT ≥ 12 et WER ≤ 22 %.

---

### 4.2 V — Serveur & vision

**Patron d'un nouvel endpoint** (relevé du code) : bloc `if self.path == "/v1/xxx":` dans `do_POST` de
`create_server()` (`ugen300/server.py`, modèle `/v1/vision/infer` L1179-1188) → `body = self._read_json()` →
méthode `WorkerSupervisor.xxx()` qui appelle `self._worker_request(payload, event="xxx", timeout_s=…)` (L899-908) →
branche `cmd == "xxx"` dans `_worker_main` (L402-455) qui répond `{"event": "xxx", …}` ou `{"event": "error", …}` →
échelle d'erreurs du `/v1/vlm/analyze` (L1206-1212) : `ModelNotFoundError` 404, `RuntimeError` 409, autre 500,
`WorkerTimeout` 504. **Test** : `_server()` de `TestVisionVlmEndpoints` (L476-486, `create_server(host="127.0.0.1",
port=0, model="mock-llm.hef")`), `_png_b64()` L488-497, `try/finally: server.shutdown(); sup.shutdown()`.

#### V1 · Endpoints vision métier · ✅ 2026-12-31 — DoD ATTEINT (pose = 2 personnes × 17 clés sur zidane ; OCR = pipeline det→rec sur l'invoice, chiffres/dates/total lus ; 9 tâches servies, JSON `vision_tasks.json`) · `bench/bench_vision_tasks.py`, décodeurs dans `ugen300/postprocess.py`
> `POST /v1/vision/infer` accepte `task=detect|pose|face|segment|depth|restore|ocr|hand` (HEF par défaut par tâche, surchargeable ; `embed=true` ajoute les vecteurs ArcFace 512-d alignés sur les 5 points SCRFD). Décodeurs portés des démos ASUS : pose DFL 3 échelles (Classroom), SCRFD anchors + NMS (FaceCheckIn), DB boxes + CTC 18 385 (Traffic/ppocrv5_dict). Toutes les sorties natives sont déquantifiées via `VisionEngine.output_quant` (secours `quant_infos`). Métaux (LLM résident) : detect 453 ms, pose 597 ms, face 545 ms, segment 421 ms, depth 365 ms, restore 334–959 ms, ocr 2,9 s (tuilage 3×3 + fusion IoU), hand 198 ms. Limites notées : (1) `paddle_ocr_v6_small_detection` absent de `models/vision` → OCR = v5_mobile det + v6_small rec écarté au profit du pair v5 (dictionnaire disponible) ; (2) le petit prose (< ~10 px sur le canvas 544×960) fragmente — le tuilage 3×3 le compense partiellement, un det doc-résolution serait à compiler pour mieux ; (3) `hand` sur une photo sans main renvoie bien une liste vide.
**But** : le serveur n'expose que la détection YOLO ; `models/vision/` contient 25 HEFs prêts.
**Entrées** : `ugen300/postprocess.py` (`decode_yolo_nms`, `ctc_greedy_decode`, `tile_blend`, `l2_normalize`) ;
`ugen300/vision.py` (`prepare_image` L250, `infer` L259, `infer_batch_async` L281) ; `_find_vision_hef` L515-521 ;
HEFs : `yolov8s_pose`, `yolov8m_pose`, `paddle_ocr_v6_small_detection`, `paddle_ocr_v6_small_recognition`,
`yolo26s_seg`, `depth_anything_v2_vits`, `real_esrgan_x2`, `zero_dce`, `dncnn_color_blind`, `scrfd_10g`,
`arcface_mobilefacenet`, `hand_landmark_lite` ; images de test `bench/assets/zidane.jpg`,
`bench/assets/vlm_real/images/invoice_2024_001.jpg`.
**Étapes** : 1) `POST /v1/vision/infer` accepte `task` (`detect|pose|segment|depth|restore|ocr|face`) ; 2) sonder
sur le métal la forme de sortie de chaque HEF (une inférence, modèle `bench/probe_yolov8n_nms.py`) et écrire les
postprocesseurs manquants dans `postprocess.py` (`decode_pose_nms` — même vecteur plat 501 avec 17 clés par boîte,
à confirder ; masques de `yolo26s_seg` ; `ctc_greedy_decode` avec le charset PaddleOCR) ; 3) worker : `task` dans
`cmd == "vision_infer"` ; 4) tests mock + test métal.
**Fin quand** : `task=pose` sur zidane → 17 clés pour 2 personnes ; `task=ocr` sur l'invoice → texte lisible ;
`bench/results/vision_tasks.json` ; tests verts.

#### V2 · `image_url` dans `/v1/chat/completions` · ✅ 2026-12-31 — routage servi et mock-testé (VLM résident → réponse chat-completions ; LLM résident → **409 wrong_engine_resident** ; `model` = -vl → hot-swap puis réponse ; messages texte inchangés)
> `_extract_vision_request()` extrait la première `image_url` (data URL) et joint les parts texte en question ; la passer 409 est réservée au message « no VLM resident » (une image illisible renvoie 400, pas 409).
**Entrées** : `chat_stream` L979 ; `VLMEngine.analyze` (`ugen300/llm.py` L845) ; garde « no VLM resident » L442-445.
**Étapes** : extraire les `image_url` (data URL base64) des messages, les retirer, router vers `vlm_analyze` si le
VLM est résident, sinon 409 `wrong_engine_resident` (ou hot-swap si `model` est un `-vl`). Test mock
`TestLLMAndKV.test_vlm_engine_mock` (L126-130).
**Fin quand** : une requête OpenAI SDK avec `image_url` renvoie une description ; sans VLM → 409 ; tests verts.

#### V3 · Robustesse : erreur 6 → respawn du worker · ✅ `183d1bc` [W] S
**Entrées** : `_worker_main` sortie fatale L506-512 ; `_ensure_worker_unlocked` L797-805 ; `_TRANSIENT_ERRORS`
(`ugen300/device.py` L37-45) ; fait ✔ règle 11.
**Étapes** : traiter comme fatale toute `HailoRTInvalidOperationException` survenue pendant `chat`/`vlm_analyze`
(`os._exit(1)` → respawn automatique) ; test mock : worker tué en cours de requête → `recover_count == 1` et
requête suivante servie.
**Fin quand** : le test passe ; scénario reproduit sur le métal (deux requêtes concurrentes → la 3ᵉ est servie).

#### V4 · WebSocket `/v1/ws/live` · ✅ 2026-12-31 — servi (client brut RFC 6455 de test : phase vision (pose, 17 clés) → phase chat (done) → erreur typée sur type inconnu ; 400 sans en-tête upgrade) · `ugen300/ws.py` + `do_GET`
> Implémentation RFC 6455 **sans dépendance** (`ugen300/ws.py` : handshake, trames, ping→pong, close ; clé d'accept vérifiée sur le vecteur du RFC). Le **client pilote l'alternance des phases** (`{type: vision|stt|chat|abort, ...}`) ; la règle 8 (jamais de parallélisme sur le silicium) est déjà garantie par la sérialisation du worker unique. Les réponses d'erreur reprennent l'échelle 404/409/timeout. Un vrai client `websockets`/JS se connecte tel quel.
alternées (règle 8). **Fin quand** : un client `websockets` reçoit des détections puis une description VLM ; test mock.

#### V5 · IPC zéro-copie · ✅ 2026-12-31 — `multiprocessing.shared_memory` pour les images et les embeddings STT entre
> `ugen300/ipc.py` PayloadArena (slab first-fit + fusion adjacent, fallback base64 auto, `UGEN_IPC_SHM=0`) ; images/audio/embeddings transportés par descripteurs JSON (worker→STT zéro-copie traversant) ; supervision seule libère ; free_all aux respawns. **Micro transport −97 à −98 %** (25 MB : 210→4,0 ms ; 1,5 MB : 12,5→0,4 ms). Serveur 4K réel : arena ON (puts=10, fallbacks=0, live_blocks=0) vs OFF — à 0,75 MB le gain (~5 ms) est noyé dans le mur NPU (~75 ms). `server_ipc.json`
Superviseur, Worker NPU et process STT. **Fin quand** : `/v1/vision/infer` sur une image 4K ne passe plus par du
JSON base64 ; latence −X % mesurée (`bench/results/server_ipc.json`).

#### V6 · `bench/bench_vs_hailo_ollama.py` · ✅ 2026-12-31 — mesuré (2 modèles, wall froid/chaud, mêmes prompts) : **ugen300 plus rapide** (llama 12,8 s vs 19,5 à froid / 12,8 vs 12,9 à chaud ; qwen2.5 18,5 vs 26,7 à froid) · `vs_hailo_ollama.json`
> hailo-ollama 0.5.1 ne remplit pas les champs de durée de l'API → comparaison par temps mur uniquement ; token counts bornés par EOS (129) des deux côtés. `llama3.2:1b` a été enregistré dans le store officiel (manifests existants sous `HailoRT/share/hailo-ollama`, blob HEF copié dans `%LOCALAPPDATA%/hailo-ollama/models/blob`, serveur redémarré pour rescan). ugen300 apporte en plus TTFT/décodage, snapshots KV et la surface OpenAI complète.
**Entrées** : `C:\Program Files\HailoRT\bin\hailo-ollama.exe` (0.5.1, lit `OLLAMA_HOST` — racine `hailo_ollama_serve.log`) ;
le port 8000 est occupé par Docker → lancer avec `OLLAMA_HOST=127.0.0.1:8055`.
**Étapes** : pour `Llama3.2-1B`, `Qwen3-1.7B`, `Qwen3-4B` : TTFT froid, TTFT KV-cache, tok/s, RAM SoC
(`/v1/telemetry` vs `hailortcli fw-control` côté ollama — hors process Python, règle 9), temps de hot-swap.
**Fin quand** : `bench/results/vs_hailo_ollama.json` avec `status`, `host`.

#### V7 · Auto-recovery USB réel · 🔒 [W] M
**Constat** ✔ : `scripts/restart_device.ps1` exige une session élevée et ne s'auto-élève pas ; `scripts/watchdog.py`
(`--interval 60`, `--once`, log `notes/logs/watchdog.log`) l'appelle sans élévation → « Accès refusé » ;
`restart_device.ps1` ne cible que `VID_0B05&PID_1D6F` (pas `17AB`). Le superviseur ne vérifie aucun type
d'exception Hailo : une panne remonte seulement en chaîne (`"error"` → `RuntimeError`) ou par mort du worker.
**Décision demandée à Arnaud** : (a) recréer une tâche planifiée élevée `UGen300Runner` (`scripts/register_runner_task.ps1`)
déclenchée par `schtasks /run` ; (b) service Windows SYSTEM (P3) ; (c) ne rien installer (replug manuel).
**Étapes (une fois (a) ou (b) choisi)** : dans `_ensure_worker_unlocked`, si le respawn échoue avec une chaîne
`COMMUNICATION_CLOSED|LIBUSB|OUT_OF_PHYSICAL_DEVICES`, lancer le restart avec backoff exponentiel (3 tentatives) ;
côté scripts (prêts en `e65d504`) : `scripts/windows/restart_device.ps1` (cible désormais `PID_1D6F` et `PID_17AB`,
élévation requise), `scripts/windows/install_service.ps1` (option b, vérifié `-DryRun` + AST), et sous Linux
`scripts/linux/recover_ugen300.sh` (`--non-interactive` via `hailortcli fw-control reset --reset-type reboot` ;
udev = `99-hailo-ugen300.rules`, Polkit = `50-ugen300.rules`).
**Fin quand** : module tué par une charge continue → serveur rétabli sans intervention ; `bench/results/auto_recovery.json`.

---

### 4.3 N — Binding natif recompilé (`abort()`, `top_p/top_k`, `generate_from_embeddings`)

**Constat** ✔ : `_pyhailort.cp312-win_amd64.pyd` est compilé avec **MSVC `_MSC_VER` 1929, pybind11 internals v5** ;
une extension séparée devrait forcer le partage des internals (fragile). **Voie propre** : recompiler le binding
depuis les sources HailoRT v5.5.0 et y ajouter les méthodes — procédure validée dans `docs/HAILORT-5.5.0-UPGRADE.md`
L46-70 (`pip wheel .` dans `hailort/libhailort/bindings/python/platform`, `CMAKE_ARGS="-DLIBHAILORT_PATH=…
-DHAILORT_INCLUDE_DIR=…"` ; sources `hailort/libhailort/bindings/python/src`). Absents du Python ✔ : `LLMGeneratorCompletion::abort()`
(`llm.hpp` L281), `LLMGenerator::write()` (L313/L333), `LLM::create_generator_params()` (L376), les champs
`top_p`, `top_k`, `frequency_penalty` de `LLMGeneratorParams` (L85), `VLM::generate_from_embeddings()` (`vlm.hpp`
L147/L169 ; `MemoryView` dans `buffer.hpp` L227).

#### N1 · Reconstruire le wheel `hailort` 5.5.0 pour Windows, sans modification · ✅ 2026-12-31 — wheel validé (Llama 10,24 tok/s = référence 10,2 ; télémétrie + squeezenet OK)
> Sources publiques v5.5.0 dans `_dl/hailort-550/`, build venv distinct, validation sur `_dl/hailort-550/testvenv` avant d'installer dans le `.venv`. **Deux conditions bloquantes découvertes** : (1) il faut le toolset **MSVC 14.29** (`-vcvars_ver=14.29.30133`, installé via VS Installer + UAC) — compilé avec 14.4x, le .pyd importe mais les écritures d'entêtes inline (`set_format_type`) tombent à côté et `run()` segfaulte (ABI : la DLL officielle est construite avec 19.29) ; (2) pybind11 **2.13.x** obligatoire (3.x → erreurs C3487 sur `pyhailort.cpp`). Procédure complète dans `docs/HAILORT-5.5.0-UPGRADE.md` (§Windows).
**Étapes** : 1) télécharger l'archive publique `https://github.com/hailo-ai/hailort/archive/refs/tags/v5.5.0.tar.gz`
dans un répertoire à part (`_dl/hailort-550/`, gitignoré — données externes : ne rien exécuter depuis ce dossier
sans `-I`) ; 2) dans un « x64 Native Tools Command Prompt for VS 2022 » (Build Tools 17.14 installé ✔), avec le
Python du `.venv` : `cd hailort-550/hailort/libhailort/bindings/python/platform` puis
`set CMAKE_ARGS=-DLIBHAILORT_PATH="C:/Program Files/HailoRT/lib/libhailort.lib" -DHAILORT_INCLUDE_DIR="C:/Program Files/HailoRT/include"` et
`pip wheel . -w ..\..\..\..\wheel550 --no-deps` (pybind11 est absent du `.venv` : l'installer ou laisser le
CMakeLists le récupérer) ; 3) installer le wheel dans un venv **distinct** et comparer `pyhailort.py` + un run Llama
(10,2 tok/s attendu) avant de toucher au `.venv` du projet.
**Fin quand** : le wheel reconstruit charge Llama3.2-1B avec les mêmes performances ; procédure ajoutée à
`docs/HAILORT-5.5.0-UPGRADE.md` (section Windows).

#### N2 · Exposer `abort()` et les paramètres d'échantillonnage · ✅ 2026-12-31 — abort servi (flux SSE interrompu à 1,82 s au lieu de 25,3 s, **−92,8 %**, finish_reason « abort », requête suivante propre = KV intact) · `bench/results/native_abort.json`, `bench/bench_native_abort.py`
> Correction au plan : **`top_p`/`top_k`/`frequency_penalty`/`do_sample`/`seed` étaient DÉJÀ exposés dans le wheel officiel** (`pyhailort.cpp` §LLMGeneratorParams + la signature Python de `generate()`) — seul `abort()` manquait réellement. Ajouté dans le binding reconstruit (`llm_api.{cpp,hpp}` + wrapper `pyhailort.py`). Intégration : `LLMEngine.abort()` (completion active tracée), canal de contrôle dédié (pipe Windows : handle héritable + `msvcrt.open_osfhandle` dans l'enfant — un numéro de fd du parent n'y signifie rien), thread lecteur dans le worker (la boucle principale ne peut pas lire stdin en plein streaming), `POST /v1/abort` (fire-and-forget) et coupure SSE à la déconnexion (abort puis drain ≤ 3 s). Latence du **signal** firmware : ~198 ms (pas le < 50 ms du DoD initial — c'est la latence USB/firmware), mais le gain utilisateur est de ~94 %. Leçons du run : tuer l'**arbre** des process (taskkill /T) — TerminateProcess sur le seul serveur laisse worker+STT orphelins tenant verrou et device (faux « wedge ») ; trois benches corrigées en conséquence.
**Étapes** : 1) dans le binding (`bindings/python/src`, classe `LLMGeneratorCompletion`) ajouter
`.def("abort", &LLMGeneratorCompletion::abort)` et exposer `LLMGeneratorParams` (`create_generator_params`,
`generate(params, …)`, `top_p`/`top_k`/`frequency_penalty`) ; 2) `ugen300/llm.py` : `abort()` sur le stream en cours,
`stop_tokens` conservés comme repli ; 3) serveur : `POST /v1/abort` + **coupure réelle du stream SSE à la
déconnexion** (aujourd'hui `chat_stream` draine la génération jusqu'à `max_tokens`, L1004-1016 : le NPU continue de
décoder pour personne) ; 4) test métal `bench/results/native_abort.json`.
**Fin quand** : `abort()` interrompt en < 50 ms, la génération suivante est correcte (KV non corrompu) ; un client
SSE qui se déconnecte libère le NPU immédiatement.

#### N3 · `generate_from_embeddings()` + cache d'embeddings visuels · ✅ 2027-01-01 — même image, 5 questions : TTFT **1 468 → 627 ms (−57 %)**, ré-encodage zéro · `bench/results/vlm_embeddings_cache.json`, `bench/bench_vlm_cache.py`
> **Changement de voie** : `generate_from_embeddings()` n'existe pas dans le binding Python et rien n'y permet d'*extraire* la sortie de l'encodeur visuel (il faut « a separate image encoder » produisant des uint16 dans la quantification de la couche d'embeddings du LLM) — compilation séparée d'un encodeur = XL, gain incertain. Le « cache » livré est le **contexte VLM vivant** : `VLMEngine.analyze(reuse_hot=True)` (défaut) compare le sha1 de la frame à celle déjà encodée → si identique, répond via `ask_followup` sans ré-encoder (`reused_image_kv: true`, plafond `HOT_IMAGE_MAX_TURNS = 8` puis ré-encodage forcé ; image différente → ré-encodage, vérifié avec l'image miroir ; contexte illisible → jamais réutilisé). Serving : `POST /v1/vlm/analyze` (`reuse_hot`), nouveau `POST /v1/vlm/followup` (question texte seule). **Fidélité** : 4 réponses sur 5 identiques au re-encodage ; 1 diverge (« no text visible » vs « C. » sur le maillot) — même phénomène que N4 (KV de décodage ≠ rejeu). Qwen3-VL-2B, zidane.jpg, 288×512.

#### N4 · Évaluer `LLMGenerator::write()` comme préfill incrémental natif · ✅ 2027-01-01 (conclusion : **aucune voie native au-delà du contexte persistant**) · `bench/results/n4_write_prefill.json`, `bench/results/n4_needle.json`, `bench/bench_n4_write_prefill.py`
> **Sources 5.5.0** : le wrapper Python fait `create_generator()` → `write(prompt)` → `generate()` dans **un seul appel** (`bindings/python/src/llm_api.cpp` L80-90) et le générateur meurt avec lui (« inputs discarded if the generator is destructed before generate() », `llm.hpp` L313-345). `write()` n'est donc qu'une mise en tampon de l'entrée, pas un préfill KV : **mesuré** — `llm.generate()` rend en 1,5 ms que le prompt fasse 20 ou 1 200 mots (TTFT 355 ms → 5 348 ms, tout dans la completion).
> **Le contournement actuel (contexte persistant, `_try_incremental`) est la seule voie** : tour 2 en n'écrivant que la suite → TTFT 338 ms contre 674 ms en rejeu complet (−50 %). **Mais il n'est pas équivalent au rejeu** : quand la réponse du tour 1 a été *générée* (KV écrit en mode décodage), la réponse du tour 2 diverge dans 5 cas sur 6 (aiguilles : 3/6 vs 2/6 — aucune des deux voies ne sort meilleure sur un 1B, échantillon trop petit pour trancher) ; quand le tour 1 a été *préfillé* (réponse forcée), les deux voies donnent un texte **identique** (2/2). Hypothèse (non prouvée) : KV décodage ≠ KV préfill numériquement. DoD « sorties identiques » **non atteint et non atteignable** côté runtime → rien à changer au serving ; à retenir : un A/B multi-tours doit se faire en rejeu complet.

---

### 4.4 E — Écosystème (TTS, export, multi-net, rerank)

| Ticket | But | Entrées réelles | Fin quand |
|---|---|---|---|
| **E1** ✅ 2026-12-31 · Pipeline TTS Kokoro complet | **audio réel produit** : `kokoro_tts_cpu.wav` (7,03 s, x_rt 0,11 CPU seul) ET `kokoro_tts_npu.wav` (6,97 s) via encodeur HEF sur module (27 ms, I/O [1,128,128]→[1,128,512]) ; **cos 0,767** sur vraies séquences misaki (Kaggle Gaussien : 0,724) ; split pre/post ONNX + tokenizer.json du modèle ; import ORT AVANT hailo sinon segfault | mesurer la qualité **réelle** : le HEF actuel n'a jamais produit d'audio | `models/community/kokoro_82m_enc/kokoro-albert-encoder.hef` (69 Mo), `recipe/{make_kokoro_encoder_only,replace_pow3_with_mul,compile_moonshine_ruvector,eval-kokoro}.py`, `kokoro-eval_results.json` (`cos_mean 0,724`, n=16) ; **`kokoro-pre.onnx`/`kokoro-post.onnx` absents** → `onnx-community/Kokoro-82M-v1.0-ONNX` (HF) ; phonemiseur `misaki` sur CPU | `bench/bench_kokoro_tts.py` produit un WAV et un JSON (`cos`, xRT, durée) ; écoute notée |
| **E2** ⬜ [D]+[W] L · Qualité Kokoro | cos 0,72 → > 0,90 | recalibrer sur de vraies séquences misaki ; A/B sans `matmul_correction zp_comp_block` ni `ew_add a16_w16` ; `--seq` 128 fixe | cos_mean > 0,90 sur 16 échantillons ; WAV comparable |
> **état 2027-01-01 (figé, v4 — verrou DFC 5.5.0 complet)** : trois formulations mesurées (float cos 1,0 pour toutes) :
> HF original (verify lève au rebuild), qkv-concat + verify neutralisé (SDK_QUANTIZED 0,840 mais module **0,180** —
> le silicium ne reçoit pas le tenseur que l'émulateur du DFC calcule), per-head gather (`e2_preflat_restructure.py`,
> **verify stock qui PASSE** — 1re attention head_dim 64 tolérée nulle part — mais quantification elle-même effondrée :
> SDK_QUANTIZED **0,132**, module **0,157**, 26,7 ms ; `kokoro_e2_eval_perhead.json`). Le run niveau 1 (bias
> correction, tué après 6 h en BC) ne pouvait pas atteindre la cible : la BC corrige des biais de couches, pas
> l'erreur de layout silicium (0,84 → 0,18). **Aucune formulation ne donne un encodeur fidèle sur ce build** →
> voies restantes : image 5.3.0 (refusée 2026-12-31), DFC cloud GPU (E7 — TENTÉ, verdict négatif voir E7), rapport forum (**SOUMIS 2027-01-01 soir** via `fa44c2c` — 4 échecs + 4 questions, en attente d'approbation modérateur sur `arnaud_boyer`). Journal : docs/E2-KOKORO-ENCODER-DFC-5.5.0.md.
| **E3** ⬜ [D] M · Moonshine-Base · **état 2027-01-01 (bloqué sur la même image DFC qu'E2, v2)** : le parse échoue désormais sur une **3e classe** — export Keras **rang-5** `[B,T,C,1,1]` partout (84 Reshape, ex. `[100,416]→[1,100,416,1,1]` : UnsupportedShuffleLayerError) ; passe de squeeze globale écrite (`custom_models/tools/e3_squeeze_5d.py`, checker OK) mais **parité ORT cassée dans mha_with_rope** (la géométrie de broadcast rope dépend du padding 5-D) ; variante restreinte aux consommateurs élémentaires : idem. La réparation graph-side est un rabbit hole ; la vraie voie est le **re-export source** (repo PyTorch moonshine, attention eager — cf. docstring de la recette), qui retombe de toute façon sur le mur de quantization attention prouvé par E2 (émulateur 0,13 / module 0,16 sur ce build) → même décision externe qu'E2 (5.3.0 / forum) ; le rang-5 Keras est inclus comme 3e repro dans le rapport forum soumis (`fa44c2c`) | parse DFC passe ; HEF chargé sur le module |
| **E4** ✅ 2026-12-31 · Export Ultralytics | **YOLO custom compilé niveau 1 et tournant sur le module** : `yolov8n.hef` 4,9 MB (export tronqué cv2cv3 diff 4,2e-05 → parse 3 s → bias correction 5,5 min → compile 5m31s), sortie NMS on-chip `yolov8_nms_postprocess` [40080] (format plat zoo), sorties finies, **16,8 ms/inférence** ; `export_onnx.py ultralytics`, garde anti-niveau-0 (compile.sh + compile_sdk.py), NMS alls depuis le HAR parsé (couches conv productrices, tri descendant 80×80=stride 8) | compiler ses propres YOLO | `custom_models/export_onnx.py` ne sait que `timm` (L83) → ajouter le mode `ultralytics <weights.pt>` (troncature des nœuds `cv2`/`cv3`, NMS on-chip) ; garde anti-`optimization_level=0` dans `scripts/dfc/compile.sh` | un YOLO custom compilé niveau 1 tourne sur le module (`check_hef.py`) |
| **E5** ✅ 2026-12-31 · Multi-net `join()` | niveau 1 + normalisation par scope (ops nommés DANS les scopes existants — `norm_<scope>` créait des scopes → InvalidHNError) ; **A/B mesuré** : sync 238,8 vs 180,2 paires/s (**+32,5 %** en sync) mais async-32 475,4 vs 711,8 (2 HEF séparés gagnent en profond — le scheduler intercale) ; single seul 1367,6 fps ; le « +40,3 % » de l'audit ne vaut que le pattern sync · `multinet_join_l1.json` + `join_manifest_l1.json` | industrialiser les paires basse latence | `custom_models/tools/join_two_hars.py` en est à `optimization_level=0` (L19), sans normalisation par scope ; « +40,3 % » ⚠ sans artifact | niveau 1, normalisation par scope, gain mesuré dans `bench/results/multinet_join_l1.json` |
| **E6** ✅ 2026-12-31 · `/v1/rerank` | endpoint + worker op + `ugen300/rerank.py` (NpuReranker) + test mock ; nDCG mesuré via serveur : bm25 0,447 vs rerank 0,322 — **le cross-encoder ms-marco EN dégrade le FR** (enregistré tel quel) ; latence p50 753 ms/20 docs (~35 ms/doc), 1er appel 6,9 s (chargement paresseux) | RAG 100 % NPU via le serveur | `custom_models/_downloads/ms_marco_reranker/build/ms_marco_reranker.hef` (15 Mo), `bench/bench_rag_hybrid.py`, `l2_normalize` | endpoint + test mock ; nDCG mesuré |
| **E7** 🔴 VERDICT 2027-01-01 · GPU cloud DFC niveaux 2–4 | L1 89/128 → L2 GPU **0/128 on-module** (control L1 89/128 même session) ⚠ | **level 2 s'effondre sur le silicium** malgré des étages émulateur float propres (128/128) — même classe de divergence émulateur/silicium qu'E2 et L3 → **voie quantization-grade GPU FERMÉE sur DFC 5.5.0** (les niveaux 3/4 AdaRound reposent sur le même flow). Compile sur Colab T4 validée bout-en-bout pour 1,91 CU (procédure `scripts/e7_colab/README.md`, résultat `bench/results/e7_level2_verdict.json`) ; 4e donnée incluse dans le rapport forum soumis (`fa44c2c`, en attente modérateur) | re-essayer sur une image DFC 5.3/5.4 si jamais débloquée, ou après fix compilateur Hailo |

**Chaîne de compilation vision (validée ✔, `custom_models/README.md` §2)** :
`.venv/Scripts/python custom_models/export_onnx.py timm <nom> custom_models/_downloads/<nom> --check bench/assets/zidane.jpg`
→ `.venv/Scripts/python -I custom_models/make_calib.py custom_models/_downloads/coco_val2017/val2017 <json> <dossier> --n 1024 --test 128`
→ `bash custom_models/compile_in_docker.sh _downloads/<nom> --level 1` (parse 1 s, optimize ~211 s, compile ~15 s)
→ `.venv/Scripts/python custom_models/check_hef.py --hef <hef> --onnx <onnx> --images <dossier> --n 128`.

---

### 4.5 L — Compilateur LLM (R&D, haut risque)

**Où en est réellement le compilateur** ✔ (ses propres findings) : modèles cohérents sur le silicium seulement
jusqu'à `hidden ≤ 288` avec un cache de 128 tokens ; plus gros modèle ayant tourné : Qwen2.5-0.5B (`hidden=896`)
à cos préfill **0,858** ; tous les checkpoints `hidden ≥ 576` dégradés ; **cause racine inconnue** (« open, root
cause not found ») ; recette avancée `hailo-llm.alls` mesurée **moins bonne** que la défaut sur TinyStories
(0,936 / 7/16 vs 0,982 / 13/16). Aucun artefact LLM compilé ne se trouve sur ce PC → la référence est à reproduire.

| Ticket | But | Entrées réelles / commandes | Fin quand |
|---|---|---|---|
| **L0** ✅ 2026-12-31 (DoD partiel) · Référence TinyStories-25M reproduite dans **notre image 5.5.0** : s1→s6 tous EXIT=0 (`model.hef` 44 Mo, compile 2 min 53 s CPU) et **génération cohérente sur le module** (« Daisy, Daisy was excited… ») ; exact-token 4/16 vs 8/8 publié (5.3.0) · `custom_llm_tinystories_ref.json`, artefacts `_dl/llm_l0/` | `repos/hailo-10h-llm-compiler/pipeline/` : `s1_export_onnx.py` (`--model`, `--seq`, `--prefill-size`, `--calibset-size`, `--cosine-min`), `s2_parse_har.py`, `s3_surgery_and_resources.py`, `s4_optimize_kvcache.py` (`--recipe`, `--print-recipe`, `--optimization-level`, `--conv-precision a8_w4`, `--no-bias-correction`…), `s5_fix_convolutions.py`, `s6_compile_hef.py` (`--auto-spatial-reshapes`, `--include-base-scope`). Défauts `config.py` : `Mxode/TinyStories-LLaMA2-25M-256h-4l-GQA`, `SEQ=128`, `PREFILL_SIZE=32`. Dans `ugen300_dfc` (Python `/local/workspace/hailo_virtualenv/bin/python`, `DFC_WORKDIR` sous `/ugen300/_dl/`), s1 → s6. **Étape 0** : le pipeline est épinglé DFC **5.3.0** (`DFC_VERSION`), notre image est 5.5.0 → valider ou noter les écarts. Validation module : `python runtime/diagnostics/kv_greedy.py --hef <model.hef> --wte <wte.npy> --prompt-ids <PREFILL ids>` | `model.hef` + tokens identiques à HF (8/8), JSON `custom_llm_tinystories_ref.json` |
| **L1** ✅ 2026-12-31 (résultat décisif) · A/B des recettes sur notre 5.5.0 : **default = seul compilable** (Pearson 0,876 / top-1 0/16, cohérent — publié 5.3.0 : 0,982 / 13/16) ; **hailo-llm.alls ne compile pas** (kernel « 2 APUs but max allowed 1 » en s6) · `custom_llm_recipe_ab.json` | `s4 … --recipe ../recipes/<name>.alls` ; attendu (`repos/hailo-10h-llm-compiler/recipes/README.md` L46-51) : `default.alls` 0,982 13/16, `hailo-llm.alls` 0,936 7/16, sans ses 4 fonctions avancées 0,985 15/16, `set_input_mask_to_softmax()` seul 0,945 9/16 | même classement reproduit sur le module |
| **L2** 🔴 VERDICT 2027-01-01 · Recette Hailo sur checkpoint complet | **fermée analytiquement** : SmolLM2-135M (30 couches, go Arnaud), s1 float exact 1.000000 (57 s), mais **s2 refuse à son propre garde-fou** — le HAR float parsé diverge déjà (cos 0.964 < 0.99) AVANT quantization → la recette (s4) ne peut pas agir. Étend la loi L3 aux 30 couches ; les LLM réels (≥ 15 couches) ne compilent pas fidèlement sur DFC 5.5.0 (`bench/results/l2_smollm2_verdict.json`) | re-test sur image DFC 5.3/5.4 ou après fix compilateur |
| **L3** ✅ 2027-01-01 (résultat : le « seuil `hidden` » n'existe pas — c'est une accumulation par couche) · Bissection 288–576 par découpe | Llama-160M (MHA, `head_dim` 64) découpé le long de `hidden` (384/512/640) et de la profondeur (L1/L2/L4, `custom_models/tools/slice_hidden.py`), pipeline s1→s6, base-scope sur module (`bench/bench_l3_hidden_threshold.py`, `bench/results/l3_hidden_threshold.json`) : à 1 couche, `hidden` 384/512/640/**768** sont tous **exacts** en float SDK-native (1,000) — `hidden` n'est pas la variable ; la dérive **croît avec la profondeur** : float 1,000 (L1) → 0,99991 (L2) → 0,9967 (L4) → 0,973 (L12) ; module w4a8 cos pas-0 : 0,9959 (L1) → 0,9749 (L2) → 0,9603 (L12, argmax 0/16 — le run complet à L4 s2 avait refusé `COSINE_MIN`) ; à 2 couches l'argmax diverge déjà (1/16) — le « seuil » de Finding 16 est le point de divergence d'argmax atteint quand (erreur float par couche × profondeur × sensibilité du modèle) dépasse ~1-2 %, et `hidden` n'y était qu'un proxy (les checkpoints `hidden` ≤ 288 testés étaient aussi petits/profondément sensibles différemment) ; même famille que L0/L1/L3-E2 : **notre image 5.5.0 perd par couche bien plus que les chiffres publiés 5.3.0** | seuil précis noté |
| **L4** 🔴 VERDICT 2027-01-01 · 12 HEFs Gemma4-E2B précompilés | HEFs téléchargés (SHA256 OK) + tables hôtes 5,3 GB exportées (licence HF acceptée, Arnaud7513) ; **5/12 chunks configurent puis `HAILO_RESOURCE_EXHAUSTED(81)` à g15** — contextes/chunk 9→12, total ~118 requis vs plafond USB observé 46-57 → **E2B multi-chunk = PCIe-only** ; L5/L6-on-gemma/L7-on-gemma fermés par la même porte (`bench/results/l4_gemma4_e2b_usb_verdict.json`) | workaround = recompiler des chunks plus larges (DFC — HEFs propriétaires Hailo 5.4) |
| **L5** 🔴 FERMÉ PAR L4 (2027-01-02) · Où partent les 435 ms/token | passer de 2,3 à ~4 tok/s | bloqué en amont par L4 : les 12 chunks Gemma4-E2B ne configurent pas sur le dongle USB (`HAILO_RESOURCE_EXHAUSTED(81)` à `g15`) → piste PCIe-only ou après recompilation chunks plus larges | profil par étape ; gain mesuré |
| **L6** 🔴 FERMÉ PAR L4+L2 (2027-01-02) · Handoff préfill → tbt | supprimer le « prompt token par token » | bloqué en amont sur USB/DFC 5.5.0 par L4 (Gemma4-E2B PCIe-only) et L2 (DFC 5.5.0 fermé sur vrais LLMs ≥ 15 couches) ; `proto_tiny_4k.hef` vérifié mono-groupe (`['proto_tiny_4k']`, sans KV-cache ni paire `prefill`/`tbt`) ; le handoff préfill→tbt mono-groupe existe déjà nativement dans HailoRT sur tous les HEFs GenAI (`multi_group_kv.py --selftest` OK) | prompt de 96 tokens préfillé en un appel par bloc (multi-chunks) |
| **L7** 🔴 FERMÉ PAR L4+L2 (2027-01-02) · Contexte 4k / 8k puis 7B | casser le mur 2 048 | bloqué sur USB/DFC 5.5.0 par L4 (Gemma4 PCIe-only) et L2 (parse float diverge à 30 couches avant quantification sur DFC 5.5.0) ; présets `custom_models/llm_compiler/generated_presets/{qwen2_1.5b,ministral_3b}_4k_{comp,opt}.alls` et `bench/bench_genai_limits.py context-scaling` conservés pour un DFC 5.3/5.4 ou après fix compilateur Hailo | needle-in-a-haystack 100 % à 4k, puis 8k |

---

### 4.6 M — Fondations mesurées

| Ticket | But | Commande / entrée | Fin quand |
|---|---|---|---|
| **M1** ✅ 2027-01-01 (sur la box, campagne `2dfcdf5`) · img/s et tok/s — 10 min @ 600 MHz pinée, yolov8n + Llama3.2-1B co-résidents : dérive fps **-0,38 %** (212,9 → 212,1), temp max **36,9 °C**, tok/s LLM **10,12-10,14 stables** (réf. Windows ≈ 10,3), pas de signature CMA ; `power_measurement` **indisponible sur ce firmware USB** (erreur 13) → tok/s·W et img/s·W **non mesurables sur le lien USB actuel**, télémétrie seule (limitation matérielle notée, pas un échec du bench) | `soak_power.json` avec `power_w` |
| **M2** ✅ 2027-01-01 · Vitesse du lien USB — **10 Gbps CONFIRMÉS côté box** : lien négocié `10000 Mbit/s` (sysfs `7-1/speed`, `0b05:1d6f`, lsusb Bus 007) — la note « 10 Gbps » du README passe de ⚠ à ✔ ; (Windows restait à 5 Gbps constaté) | `usb_link.json`, `usb_tree.txt` |
| **M3** ✅ 2027-01-01 · Multi-process sous Linux — **`group_id=SHARED` fonctionne** : 1 proc **604,9 fps**, 2 procs ×544 fps, 4 procs ×420 fps (cumul **1 681 fps**) — là où Windows refusait le 2e process (HAILO_LIBUSB_FAILURE 98) ; NB runbook §8 : le test peut laisser le module figé (HAILO_OUT_OF_PHYSICAL_DEVICES) → reset par toggle `authorized` | `multiprocess_group_id_linux.json` |
| **M4** ✅ 2026-12-31 · Soak > 1 h | **90 min à 600 MHz : dérive fps 0,00 %** (218,4 → 218,4, plage 207,5–226,1), temp max 57,4 °C (plateau ~57 °C dès T+20 min, throttle ~75 °C jamais approché), DDR plate ~510 MB, 536 échantillons, , horloge restaurée | `bench/bench_soak_power.py --minutes 90 --restore-clock` avec `scripts/watchdog.py` en parallèle | température plate ou seuil de throttling (~75 °C) identifié |
| **M5** ✅ 2026-12-31 · Garde OOM | `_reserved_dram_mb = 282.0` (`ugen300/device.py` L102) sous-estime l'idle réel (351–511 Mo) | recalibrer, tailles de blobs KV (50,73 / 140 / 180 Mo) dans `KVCacheStore` | test unitaire de la garde avec les nouvelles valeurs |

---

### 4.7 P — Produit & 24/7

- **P1** ✅ 2026-12-31 · Mesuré sur les 10 LLM (4 schémas chacun, `bench/bench_json_prefilled.py` + `aggregate_json_prefilled.py` → `json_prefilled_summary.json`) : **first-pass 20 % → 88 % avec le retry warm-KV** (`generate_json`). Qwen3-1.7B meilleur en 1ᵉʳ passe (2/4), DeepSeek-R1 0/4 (modèle à thinking, attendu). Sonde `enable_thinking` sur R1 : le binding exige un **dict** (`{'enable_thinking': False}`), une string JSON est rejetée (`HailoRTInvalidArgumentException`) — bench corrigé ; la mesure complète reste à re-passer sur R1. Note : ces taux dépendent fortement du style de prompt (l'éval `genai_json_*` antérieure donnait 100 % à Qwen3-4B sur d'autres prompts).
- **P2** ✅ 2026-12-31 · `ugen300-0.1.0-py3-none-any.whl` (82 Ko) construit (`pip wheel . -w dist --no-deps`) et validé dans un venv neuf depuis un cwd neutre : import du paquet installé, stream mock, entrée CLI OK. ATTENTION : valider depuis un cwd hors du dépôt, sinon `import ugen300` prend le paquet source.
- **P3** 🔒 [H]+[W] M · Services au démarrage — **outillage créé et vérifié en dry-run (`e65d504`), exécution privilégiée en attente du feu vert d'Arnaud** :
  - Windows : `scripts/windows/install_service.ps1` (tâche planifiée `AtStartup` en `NT AUTHORITY\SYSTEM` / `Highest`, `ExecutionTimeLimit=PT0S`, `UGEN_API_KEY` lu depuis l'env Machine sans secret dans le XML, lance `scripts/serve_supervised.py` par défaut ; AST + `-DryRun` + `-Status` + `-Uninstall -DryRun` vérifiés sans UAC ; `NOT INSTALLED`) — rend aussi V7 possible sans UAC interactif ;
  - Linux : `scripts/linux/install_service.sh` (`--dry-run` et `--uninstall --dry-run` vérifiés, `bash -n` OK) sépare correctement `99-hailo-ugen300.rules` (udev → `/etc/udev/rules.d/`) et `50-ugen300.rules` (Polkit → `/etc/polkit-1/rules.d/`), installe `ugen300-server.service` avec `EnvironmentFile=-%h/.config/ugen300/server.env` et lance `preflight.sh` ; `scripts/linux/watchdog.sh` corrigé pour appeler `recover_ugen300.sh --non-interactive`. Reste : exécuter avec UAC Windows / `sudo` Ubuntu après accord.

---

## 5. Voies fermées (vérifiées — ne pas y perdre de temps)

> **État courant & plan de suite** : l'état courant du projet et le backlog actif vivent dans **[`docs/STATUS.md`](docs/STATUS.md)** (source de vérité unique). Les rapports d'audit historiques restent archivés dans [`docs/UGEN300-AUDIT-6.md`](docs/UGEN300-AUDIT-6.md), [`docs/UGEN300-AUDIT-7.md`](docs/UGEN300-AUDIT-7.md) et [`docs/UGEN300-AUDIT-8.md`](docs/UGEN300-AUDIT-8.md) (archives historiques `PERF_PLAN.md` et `REMAINING_WORKSTREAMS.md` supprimées après clôture).

| Voie | Verdict | Source |
|---|---|---|
| NNC au-dessus de 600 MHz | ✗ rejeté par le firmware (610 → 3 000 MHz) | README.md |
| Deux `generate()` simultanés sur un LLM | ✗ `HAILO_INVALID_OPERATION(6)`, objet LLM mort ensuite | `llm_concurrent_generate.json` |
| Vstreams sur l'USB | ✗ `HAILO_NOT_IMPLEMENTED` | `ugen300/vision.py` |
| `abort()` / `generate_from_embeddings` / `LLMGenerator` depuis le Python d'origine | ✗ absents du binding → voie N1-N2 | `pyhailort.py`, headers |
| `skip_thinking` (Hailo), `HAILO_logger_level`, `HAILO_RT_LOG_LEVEL` | ✗ n'existent pas (noms réels `HAILORT_CONSOLE_LOGGER_LEVEL`, `HAILORT_SYSLOG_LOGGER_LEVEL`) | grep |
| Accélérer `save_context` par un knob hôte | ✗ 7 configurations sans effet | `kv_knobs.json` |
| `power_measurement`, `set_throttling_state` sous Windows USB | ✗ erreurs 13 / 16 | README.md |
| Compiler un GenAI avec le DFC officiel | ✗ Hailo : « DFC supports only non-GenAI models » | forum 19368 |
| Whisper-Turbo en un seul HEF, ou queue 16–31 en HEF QuaRot 2-blocs | ✗ limites DFC / cos 0,049 | mémoire projet, `stt_whisper_turbo_quarot_2blk.json` |
| `efficientformer_l1.hef` | ✗ crashe le module | README.md |
| Recette `hailo-llm.alls` comme solution toute faite | ✗ mesurée moins bonne que la défaut sur TinyStories ; effet sur `hidden ≥ 576` jamais testé → L2 | `recipes/README.md` |
| Accélérer le décodage LLM côté hôte | ✗ **device-bound** : 99,4 ms/token p50 (p99 101), zéro dérive, CPU hôte 0,4-1,1 % du mur de décodage (profil 2027-01-02) | `llm_decode_profile.json` |
| Batch>1 du reranker cross-encoder | ✗ **crash parse DFC 5.5.0** : le b8 tracé depuis le graphe b1 identique tombe dans `fused_standalone_ew_add` (IndexError), b4 aussi (2 points de données 2027-01-02) ; exporter + script conservés pour un DFC futur | `custom_models/reranker/export_reranker_b8.py`, `scripts/dfc/compile_reranker_b8.sh` |
| Profondeur async au-delà de 16 (vision) / 8 (embedder u8) | ✗ plafonds plats : vision plateau 8-16 (`async_pipeline.json`) ; embedder 246-248 ch/s de depth 4 à 64 (e5 plat 21,2) | `embed_depth_sweep.json` |
| Interleave / batching des appels TDT Parakeet | ✗ **compute-bound** : interleave 2 chaînes = 884 vs 907 ms (2,5 %), tokens identiques → plafond NPU sériel du décodeur | `parakeet_tdt_interleave.json` |
| Hot-swap in-place d'un LLM vivant (`set_model`) | ✗ **fermé analytiquement** : `set_model` appartient à `LLMParams` (constructeur, `llm.hpp` L27-52), pas à `genai::LLM` — aucun hot-swap in-place dans l'API 5.5.0 ; le respawn (4,7–7,1 s) reste le seul chemin, la règle 2 interdisant le destroy propre sur USB | `PERF_PLAN.md` §G2 |
| Bloquer l'interpréteur pendant les transferts KV | ✗ corrigé : le binding reconstruit (G1/G3, 2027-01-02) libère le GIL pendant save/load — ticker 7 % → ~200 %, **save 720 → 304 ms, load 923 → 298 ms** ; hits KV −655 ms (`gil_genai.json`, `kv_deferred_build.json`) | wheel reconstruit `_dl/hailort-550/.../wheelout` |

---

## 6. Commandes de vérification systématique avant chaque commit

```powershell
# 1. Tests unitaires multi-OS (sans matériel) — 73 tests attendus
$env:MOCKUGEN = "1"
.venv\Scripts\python.exe -m unittest discover -s tests -v
Remove-Item Env:MOCKUGEN -ErrorAction SilentlyContinue

# 2. Santé du dongle USB en direct (Windows) — un seul process à la fois (règle 1)
$env:PATH = "C:\Program Files\HailoRT\bin;" + $env:PATH
.venv\Scripts\python.exe bench\preflight.py --probe     # doit finir par PREFLIGHT OK
.venv\Scripts\ugen300.exe doctor

# 3. Serveur en mock, sans matériel, pour développer un endpoint
$env:MOCKUGEN = "1"; .venv\Scripts\ugen300.exe serve --model mock-llm.hef --port 8471 --stt-backend mock
```

Convention de résultat : `model`, `status`, `host`, `hailo_rt`, `nnc_mhz`, `n` échantillons derrière chaque moyenne.

---

## Annexe A — Corrections apportées au document externe d'origine

| # | Affirmation d'origine | Verdict | Correction / source |
|---|---|---|---|
| 1 | « Lien USB-C **vérifié** 10 Gbps » | ⚠ | aucun artifact ; Windows n'expose pas la vitesse négociée ; chargement HEF mesuré 438 Mo/s → ≥ 5 Gbps. Trancher par `lsusb -t` (M2) |
| 2 | « `7 408,2 Mo` DRAM utilisable » | ✔ | `ram_total_mb` (5 JSON + re-mesure) |
| 3 | « `zlib-1` (−73 %) » | ⚠ | blob de taille fixe : −96 % à 81 tokens, −57 % à 1 683 (`kv_transfer_probe.json`) |
| 4 | « `squeezenet` 586 / 1 716 fps » | ✗ | le JSON cité dit 570,1 / 1 358,5 |
| 5 | « 300→600 MHz : +83 % LLM » | ✔ | TTFT 652 → 339 ms et décodage 5,76 → 10,54 tok/s ; 600 = plafond |
| 6 | « `33/33` tests » | ⟂ | 73 tests |
| 7 | « Linux : 4 procs = `1 681 fps` avec `group_id="SHARED"` » | ⚠ | aucun artifact ; Windows : rejeté (`multiprocess_group_id.json`). → M3 |
| 8 | « hot-swap `7,59 s` 0 fuite » | ⚠ | aucun JSON |
| 9 | « **Cause racine** `hidden ≥ 576` = recette de quantification » | ✗ | les findings disent « open, root cause not found » ; la quantification est le candidat non testé |
| 10 | « `_handle_tiling_conv` : ÷4 à ÷6 RAM KV » | ⚠ | introuvable ; expérience optionnelle non intégrée |
| 11 | « `lm_head_split` N=4 ou 8 » | ~ | N=4 par défaut, N=5 utilisé pour Qwen2.5-0.5B |
| 12 | « partir de `hailo-llm.alls` » comme solution | ✗ | mesurée moins bonne (0,936 vs 0,982) sur TinyStories ; jamais A/B sur `hidden ≥ 576` → L2 |
| 13 | référence `qwen2_1.5b_instruct_compilation.alls` pour la quantification | ✗ | fichier de placement ; la quantification est dans `custom_models/llm_compiler/reference/qwen2_1.5b_instruct.alls` |
| 14 | « le serveur ne sert pas encore l'audio, la vision, le VLM » | ⟂ | livrés (commit `2aa76da`) |
| 15 | WS-A « thread NPU + CPU **ORT/CT2** » dans un process | ✗ | ctranslate2 + VDevice = mort native (règle 12) → S1/S2 en deux process |
| 16 | WS-D « diagnostiquer le plafond 47–71 Mo/s » | ✔ fait | blob fixe, knobs sans effet → goulot firmware (`kv_knobs.json`) |
| 17 | « `join()` +40,3 % mesuré » | ⚠ | aucun artifact ; script encore au niveau 0 → E5 |
| 18 | « `skip_thinking=True` » (Hailo) | ✗ | n'existe pas ; `set_chat_template_kwargs({"enable_thinking"})` sans effet mesuré sur Qwen3-1.7B |
| 19 | « `host.json` optionnel », « `depth/2` » | précision | `host.json` obligatoire ; `bench_multinet.py` a une profondeur fixe 8 |
| 20 | « `Qwen3-1.7B = 4,90 tok/s` » | ✔ | 4,87 mesuré (`unlock_qwen3_think.json`) ; la prose dit encore « ~7,4 » |
| 21 | `scripts/configure_usb_power.ps1` | chemin | `scripts/windows/configure_usb_power.ps1` |
| 22 | `unlock_embed_minilm_l6_v2.json`, `unlock_embed_multilingual_e5_small.json`, `kv_snapshot_qwen3-4b.json` | noms faux | `unlock_embed_zero_pt.json`, `unlock_embed_cosine_verified.json`, `kv_snapshot_qwen3_4b.json` |
| 23 | `HAILO_logger_level`, `HAILO_RT_LOG_LEVEL` | ✗ | `HAILORT_CONSOLE_LOGGER_LEVEL`, `HAILORT_SYSLOG_LOGGER_LEVEL` |
| 24 | « auto-recovery via `scripts/restart_device.ps1` » | 🔒 | exige une élévation ; `watchdog.py` l'appelle sans → inopérant → V7 |
| 25 | « charger les non-GenAI avant le GenAI » | recommandation | l'inverse fonctionne ✔ |
| 26 | `bench\preflight.py --probe` en contrôle systématique | ✔ corrigé | faux `FAIL` sous `PYTHONUTF8=1` (sortie `powercfg` en code page OEM) — corrigé (`encoding="oem"`) |

## Annexe B — Mesures de la relecture du 31/12/2026 (Llama3.2-1B, 600 MHz, Windows)

| Mesure | Valeur | Fichier |
|---|---|---|
| DRAM totale / idle / après chargement | `7 408,2` / `511,0` / `1 418,1 Mo` (+907 Mo) | `kv_transfer_probe.json` |
| Chargement (`optimize_memory_on_device=True`) | `3,20 s` pour 1 402,4 Mo → `438 Mo/s` | idem |
| Préfill / décodage | `236` puis `275–277 tok/s` ; `10,19–10,22 tok/s`, TTFT `0,34–0,35 s` | idem |
| Contexte max | `2048` (`max_context_capacity()`) | `llm_concurrent_generate.json` |
| Blob `save_context()` | `50,73 Mo` quelle que soit la longueur (81 → 1 683 tokens) | `kv_transfer_probe.json` |
| Save / load | `0,68–0,79 s` (64–75 Mo/s) / `0,85–0,94 s` (54–60 Mo/s) | idem |
| `zlib-1` | −96 / −87 / −76 / −57 % à 83 / 467 / 931 / 1 683 tokens ; 0,09–0,65 s CPU | idem |
| Knobs `HAILO_*` (7 configurations) | aucune différence hors bruit | `kv_knobs.json` |
| `generate()` concurrent | `HAILO_INVALID_OPERATION(6)` ; objet LLM inutilisable ensuite ; module sain | `llm_concurrent_generate.json` |
