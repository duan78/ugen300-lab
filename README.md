# UGen300 USB (Hailo-10H) — bench, modèles et imports

Projet **module-first** : tout le calcul IA tourne sur le module ASUS UGen300 USB
(Hailo-10H, 8 Go LPDDR4X, bus-powered 2,5 W) ; la machine hôte n'est qu'un
périphérique d'I/O (config minimale : 4 Go RAM, port USB 3.0 5 Gbps, ex. Raspberry Pi 4).

## État de l'installation (17/12/2026)

| Élément | État |
|---|---|
| Pilote + runtime HailoRT 5.5.0 (Windows x64) | installé dans `C:\Program Files\HailoRT` |
| Firmware du module | 5.5.0 (provision ASUS obligatoire sur module neuf) |
| Python | `.venv` (3.12) ; `requirements.txt` figé à la racine, **2 profils** : INFERENCE (hôte minimal : hailort+numpy+opencv) et TOOLING (+torch/transformers/onnx/whisper) |
| Modèles | **226 `.hef` zoo** (`models/zoo_bench`), 24 vision (`models/vision`), 16 GenAI (`models/genai`), 1 extra, 4 communautaires (`models/community`) | — inventaire complet : `MODEL_INVENTORY.md` |
| Résultats | **331 JSON** + `REPORT.md`, `MASTER_UGEN300_REPORT.md`, `FRONTIER_REPORT.md`, `RECOMMENDATIONS.md` (fronts de Pareto auto, 134 modèles) dans `bench/results/` |
| Démos ASUS | clonées dans `repos/ugen300-demos` (non testées sous Python 3.12) |
| Docker | conteneur persistant `ugen300_dfc` (DFC 5.5.0) pour compiler les modèles vision custom |
| Garde-fous | `bench/preflight.py` (powercfg USB, service, présence module, sonde 2 ms), `bench/.LOCK` (1 processus max sur le module), `scripts/watchdog.py` (restart auto `pnputil` si wedge) |

Docs de travail : `JOURNAL.md` (chronologie), `AMELIORATIONS.md` (pistes par sujet),
`AUDIT_APPROFONDI.md` (recherches web + 20 challenges sourcés), `notes/memoire/` (faits vérifiés).

## Lancer le bench

```bat
cd C:\Users\Arnaud\Desktop\ugen300\bench
set PATH=C:\Program Files\HailoRT\bin;%PATH%
..\.venv\Scripts\python preflight.py --probe     REM check 5 s avant tout run
..\.venv\Scripts\python smoke.py                  REM smoke test 2 min
..\.venv\Scripts\python run_all.py                 REM bench complet
```

Options de `run_all.py` : `--only vision|llm|vlm|stt`, `--model <nom>`, `--quick`.
Résultats dans `bench/results/` (un JSON par modèle + rapports agrégés).

Règles runtime vérifiées (HailoRT 5.5.0, USB) :

- **Un seul processus** sur le module (2e → `HAILO_LIBUSB_FAILURE(98)` même avec
  `group_id` ; `multi_process_service` rejeté sur 10H) → le lock `bench/.LOCK` s'en charge.
- **Un seul LLM/VLM par VDevice** (2e GenAI → erreur 6), mais 1 GenAI + 1 STT + N modèles
  vision coexistent (combo 6,08 Go mesuré OK ; plafond DRAM ≈ 6,8 Go utiles).
- Async vision : `wait_for_async_ready()` avant chaque `run_async`, callback
  `completion_info=` — sinon wedge du module.
- Table de context-switch USB ≈ 64 contextes ; les HEF multi-contextes se comptent.

## Ce qui fonctionne, mesuré sur le module (16–17/12/2026)

| Usage | Modèle / méthode | Perf mesurée |
|---|---|---|
| Vision synchrone | YOLOv8s | 19 ms, 53 img/s (133 en lot de 8) |
| Vision **async pipeline** | n'importe quel .hef léger | **2,4–4,5× le synchrone** (squeezenet 515→1687 img/s, plateau à profondeur 4–16) — `bench/results/async_pipeline.json` |
| Multi-stream | queue async q16 | squeezenet 532→1330 img/s (`multistream_scaling.json`) |
| Détection précision | YOLOv8m / YOLOv11m | 49–50 mAP, 26–27 ms |
| Pose | YOLOv8s pose | 31 ms, 33 img/s |
| OCR | PaddleOCR v6 small | 44 img/s |
| Profondeur | Depth Anything v2 small | 58 img/s (224×224) |
| Embeddings texte (RAG) | all-MiniLM-L6-v2 | 164 img/s ; e5-small custom cos 0,9886 |
| LLM vitesse | Llama 3.2 1B | 10,2 tok/s, 1er token 0,35 s ; FR 44 % |
| LLM compromis FR | Gemma4-E2B | 5,8 tok/s ; FR 59 % |
| LLM qualité FR | Qwen3-4B | FR 88 % ; 2,1 tok/s (lent) ; JSON strict 6/6, 83 % au 1er essai + retry peu coûteux |
| VLM | Qwen3-VL-2B | TTFT 1,5 s, 5 tok/s ; Qwen3-VL-4B 100 % sur OCR/graphique/comptage (avec `optimize_memory_on_device=True`) |
| **STT anglais** | **Parakeet TDT 0.6B (6 HEF communauté)** | **9–11× temps réel, WER 0–2,6 %** — meilleur STT module (`stt_fluid_parakeet_tdt.json`) |
| STT français | Whisper-Medium | 19 % WER à 1× RT (seul correct en FR en 100 % module) ; **Parakeet FR : 10× RT mais WER 28–30 %** |
| **STT FR rapide (hybride)** | **Whisper-Small : b00_05 NPU + b6–11 CPU** | **WER FR 11–21 % à 3,4–4,9× RT** (encodeur 59 ms/10 s) — `stt_whisper_small_fr_npu.json` |
| VAD avant STT | **énergie pure (numpy)** | quasi gratuit (0,012 s), WER 27,1 % vs 31,1 % sans VAD (`vad_stt.json`) ; YAMNet on-NPU dispo mais cher (1,16 s) |
| RAG 100 % NPU | MiniLM/e5 + reranker + Qwen3-4B, 1 VDevice | mesuré ; sur corpus FR technique **BM25 seul meilleur NDCG@5 0,474**, rerank top-20 dégrade (0,313, 804 ms) — `rag_hybrid_ndcg.json` |
| **Voix de bout en bout** | `apps/voice_qa.py` : VAD énergie → Whisper-Small hybride → LLM | fr_30s : STT 23–25 s (~2× RT), réponse Qwen3-4B correcte en FR (1,9 tok/s) — `voice_qa.json` |
| **Coexistence LLM+vision** | LLM genai + yolov8s en parallèle | LLM 9,9 tok/s (plein pot), vision 0,6 img/s → **alterner, ne pas paralléliser** (`coexist_genai_stt_vision.json`) |
| Thermique | soak 15 min yolov8n | stable ~220 img/s, 46→50 °C (pas de throttling ; seuil ~75 °C) |
| Conso | module bus-powered | 2,5 W typ (16 TOPS/W INT4, 8 INT8) — wattmètre à faire |

Lois mesurées : **tok/s ≈ 15,4 Go/s ÷ taille du .hef** (LPDDR4X 17 Go/s peak, MAPE 18,7 %,
`bench/predict.py`) ; **USB ajoute 12–25 ms/appel synchrone** (cachable en async/batch) ;
contexte GenAI plafonné à 2 048 tokens dans les .hef officiels ; plafond ~3 B params INT4/8 Go.

## Mode sans NPU (host CPU seul — machine faible)

Tout ce qui tourne **sans le module** est mesuré dans `HOST_ONLY.md`
(`bench/bench_host_only.py`, `bench/results/host_only_{full,weak4}.json`) :
- **STT** : faster-whisper small int8 CPU → 2,3–4,7× RT, WER FR 18–19 % (medium : ~1–2× RT, FR 20 %)
- **LLM** : SmolLM2-135M en transformers CPU → 15–24 tok/s
- **RAG** : BM25 + MiniLM-L6 CPU (279–652 docs/s) ; VAD énergie 2–3 ms
- **Vision/VLM/LLM Hailo** : impossibles sans NPU (.hef = NPU uniquement)

## Compilation de modèles custom (hors zoo Hailo)

- **Vision** : chaîne DFC vérifiée (Docker `ugen300_dfc`) : `export_onnx.py` →
  `make_calib.py` (≥ 1024 images) → `compile_in_docker.sh` → `check_hef.py`.
  MobileNetV4-Conv-Small compilé : 3,6 Mo, 354 img/s. **Piège** : sans GPU le DFC passe au
  niveau 0 (44 % d'accord) ; forcer `--level 1` → 72 % (89/128) ; niveaux 2/3 (AdaRound)
  = GPU requis (cloud). Détails : `custom_models/README.md`.
- **LLM/VLM/Whisper GenAI** : pas d'outil public (forum Hailo 19368). Proto-compilateur
  interne validé (`custom_models/llm_compiler/`, `proto_tiny_4k.hef` cos 0,924,
  SmolLM2-135M cos 0,93, presets 4k). Voir aussi `l-nmch/hailo-10h-llm-compiler` (MIT).
- **Whisper large-v3-turbo sur le module** : encodeur 32 L en chunks de 10 s
  (`head_groups=4`), décodeur 4 blocs : **hybride NPU+CPU = 3,1–4,2× RT (WER EN 2,3–3,5 %,
  FR 14,3 %)** — c'est la config recommandée. Le 100 % HEF QuaRot est **bloqué** (17/12) :
  le sink ±280 du bloc 20 + l'INT8 per-tensor (seul mode possible sur Hailo-10H, pas de
  per-channel activations, a16 non supporté sur les résiduelles) détruit le bulk du flux
  (cos standardisé 0,2 → post-ln 0,05 → WER 100 %). Voir `custom_models/whisper_turbo/README.md`
  §3 et `JOURNAL.md`.
- **Whisper-Small fine-tuné FR** : LoRA r=16 sur FLEURS FR (3 193 clips) en cours
  (`custom_models/whisper_fr_finetune/`) → objectif WER FR < 19 % à > 1× RT, puis
  compilation en chunks HEF encodeur/décodeur.

## Si le module ne répond plus

Vérifier d'abord le réglage Windows **« Gestion de l'alimentation du lien USB 3 »**
(économie max = cause des blocages du 15/12 ; rester à 0 AC + batterie) :

```bat
powercfg /q SCHEME_CURRENT 2a737441-1930-4402-8d77-b2bebba308a3 d4e98f31-5ffe-4ce1-be31-1b38b384c009
```

Puis `pnputil /restart-device "USB\VID_0B05&PID_1D6F\HRT-USB-001"` (admin, ~5 s, sans
débrancher) — automatisé par `scripts/watchdog.py`. Le service `hailo_usb_service` doit
rester en automatique (il charge le firmware à chaque branchement, le module n'en garde
pas en mémoire). `bench/preflight.py --probe` fait le check santé en 5 s.

## Lancer une démo ASUS

```bat
cd C:\Users\Arnaud\Desktop\ugen300\repos\ugen300-demos
..\..\.venv\Scripts\python Y1\main.py --hef yolov8m.hef --source 0
```

## Reste à faire (voir `AMELIORATIONS.md` et `AUDIT_APPROFONDI.md`)

- **Whisper-Small hybride NPU+CPU** (b00_05 NPU INT8 + b6–11 CPU FP32) : WER FR 11–21 %
  à 3,4–4,9× RT — meilleure config FR rapide mesurée. Fine-tune FLEURS tenté (1–3 epochs
  LoRA) : pas de gain sur clips spontanés (voir `custom_models/whisper_fr_finetune/README.md`) ;
  Common Voice FR (gated) serait le bon dataset. Le 100 % HEF turbo QuaRot est abandonné
  (mur matériel INT8 per-tensor + sink, voir JOURNAL).
- Post forum Hailo : `.hef` Whisper large-v3-turbo /ministral-3 3B + logits/constrained output.
- GPU cloud pour DFC niveau 2/3 (précision custom ≥ 95 %).
- Demos ASUS sous Python 3.12 ; wattmètre (img/s/W) ; veille auto MODELS.rst / releases / ASUS.
