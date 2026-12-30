# MODEL_INVENTORY.md — Inventaire complet testé sur l'ASUS UGen300 (Hailo-10H)

État au 18/12/2026. Tout est mesuré sur le module (sauf mention [H] host-only).

## 1. Vision / NLP / audio — Hailo Model Zoo officiel v5.5.0

- **231 HEF téléchargés** dans `models/zoo_bench/` (+ 24 dans `models/vision/`),
  **250 résultats** dans `bench/results/vision_*.json`, **33/33 catégories couvertes**.
- Fronts de Pareto par usage : `bench/results/RECOMMENDATIONS.md` (250 modèles, régénéré).
- Async pipeline : 2,4–4,5× le synchrone (`async_pipeline.json`).

## 2. GenAI officiel (zoo genai v5.5.0)

- **17 HEF** dans `models/genai/` + `genai_extra/` : 10 LLM, 3 VLM, 4 Whisper.
- Résultats : `llm_*.json`, `fr_*.json`, `genai_*.json`, `vlm_*.json`, `stt_Whisper-*.json`.
- Llama3.2-3B (v5.1.1) en extra. Rien de plus au zoo officiel (vérifié 18/12, `MODELS.rst`).

## 3. Communautaires / custom (HF + compilés maison)

| Modèle | Source | Statut |
|---|---|---|
| Parakeet TDT 0.6B (6 HEF) | `ademasi/fluid-speech-pro-hailo10h` | ✅ testé : **EN 9–11× RT, WER 0–2,6 %** (meilleur STT module) ; **FR 10× RT mais WER 28–30 %** sur longs clips (fr_5s 0 %) — fenêtrage 30 s optimal (testé ÷2 : pire et plus lent) → FR non utilisable, garder Whisper (`stt_fluid_parakeet_tdt.json`, `_c2.json`) |
| Kokoro-82M encoder | `cstr/Kokoro-82M-encoder-hailo10h` | ✅ testé (`community_hefs.json`) |
| MiniLM-L6 ruvector | `cstr/all-MiniLM-L6-v2-hailo10h` | ✅ testé, cos 0,26 (cassé) |
| act_so101 vision | `legalaspro/act_so101_auto_v1_hailo10h` | ✅ testé |
| efficientnet_lite0 (UGen300) | `chibifire/hailo-ugen300-artifacts` | ✅ **4,03 ms** (`vision_chibifire_efficientnet_lite0.json`) |
| yolo11s KITTI | `yazan-j/edge-ai-yolo11s-hailo` | ❌ HEF hailo-8, incompatible 10H |
| YOLOE-26s | `Hanyu462/yoloe-hailo` | ❌ hailo-8 |
| weed zoo (yolov10/11 agri) | `MohamedAbdallah/hailo-ag-model-zoo-weed` | ❌ hailo-8/8L |
| whisper-it-multi | `mpeex/whisper-it-multi-hailo` | ❌ .hef hailo-8 uniquement |
| hailo-qwen/llama GGUF | `danbev/*` | ❌ GGUF, pas des .hef |
| MiniLM-L6 fixed, ms-marco reranker, ConvNeXt-Tiny v2, MobileNetV4, e5-small, SmolLM2-135M 4L, proto_tiny_4k | compilés maison DFC 5.5.0 | ✅ testés (`custom_*.json`) |
| Whisper turbo chunks (hybride + QuaRot) | compilé maison | ✅ hybride 3,1–4,2× RT ; 100 % HEF bloqué (mur INT8+sink) |
| Whisper-Small chunks (b00_05 NPU + b6-11 CPU) | compilé maison | ✅ **WER FR 11–21 % à 3,4–4,9× RT** (`stt_whisper_small_fr_npu.json`) |

Le tag HF `hailo-10h` ne contient que les 4 premiers — le reste a été trouvé par recherche
libre (`search=hailo`, `ugen300`). Aucun LLM 7B/8B .hef publié à ce jour.

## 4. Host-only (sans NPU) — `notes/HOST_ONLY.md`

faster-whisper small/medium int8 CPU, SmolLM2-135M (15–24 tok/s), MiniLM-L6 CPU,
`voice_qa.py --host-only` (2,7× RT E2E) — `bench/results/host_only_{full,weak4}.json`.

## 5. Non disponibles pour Hailo-10H (vérifié 18/12/2026)

LLM 7B/8B officiel ( compilable seulement via compilateur communautaire expérimental),
TTS complet (pas de décodeur HEF), diarization/speaker-verification, VLM 7B complet
(DRAM 8 Go), tout .hef hailo-8/8L ci-dessus, GGUF.
