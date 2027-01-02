# UGen300 — Current Project Status

> **Single source of truth** for architecture, routes, CLI, canonical counts/hashes, and active backlog.
> Verified automatically by `python bench/check_readme_numbers.py` (CI + local).
> Historical audit reports remain archived in [`PYHAILORT-5.5.0-DEEP-AUDIT.md`](PYHAILORT-5.5.0-DEEP-AUDIT.md), [`UGEN300-FULL-AUDIT.md`](UGEN300-FULL-AUDIT.md), [`UGEN300-AUDIT-5.md`](UGEN300-AUDIT-5.md), [`UGEN300-AUDIT-6.md`](UGEN300-AUDIT-6.md), [`UGEN300-AUDIT-7.md`](UGEN300-AUDIT-7.md), and [`UGEN300-AUDIT-8.md`](UGEN300-AUDIT-8.md).

---

## 1. Verified Snapshot (auto-checked by `bench/check_readme_numbers.py`)

| Metric | Verified value | Source |
|---|---|---|
| Benchmark JSON artifacts | **510 JSON** | `bench/results/*.json` |
| Local HEF catalog | **231 zoo** + **25 vision** + **16 GenAI** + **9 community** (**281 total**) | `models/*/*.hef` |
| YOLOv8s reference | **19 ms**, **52 img/s** sync, **130 in batches of 8** | `bench/results/vision_yolov8s.json` |
| SqueezeNet async pipeline | **589→1 371 img/s** (batch 8), **1 501** (batch 16) | `bench/results/async_pipeline.json` |
| Rebuilt `pyhailort 5.5.0` binding | `pyd_sha256=b6118e3a…` · wheel `bcecc07a…` · **14/14** checks · patch `docs/patches/pyhailort-5.5.0-ugen300.patch` (19 files) | `bench/validate_rebuilt_wheel.py` |
| Unit test suite (`MOCKUGEN=1`) | **328** discovered tests (hardware-free, Win + Linux CI) | `tests/` (`unittest discover`) |
| Firmware / runtime / NNC clock | HailoRT **5.5.0**, FW **5.5.0**, NNC **600 MHz** ceiling (`300 / 450 / 600`), USB **10 Gbps** (Linux) / 1 GenAI per `VDevice` | `docs/HAILORT-5.5.0-UPGRADE.md` |

---

## 2. Architecture Summary

```
HTTP / SSE / WebSocket clients
        │
┌───────▼──────────┐  JSON-lines + PayloadArena (96 MB SHM)   ┌──────────────────────────┐
│   Supervisor     │──────────────────────────────────────────▶│ NPU Worker subprocess    │
│ ugen300/server   │  RGB pre-decode + abort control pipe      │ LLM/VLM GenAI + Vision / │
│ auth, CORS, swap │  (Win HANDLE / Linux fd) + watchdog       │ OCR / Embed / Rerank /   │
│ single release   │◀──────────────────────────────────────────│ STT NPU encoder          │
└───────┬──────────┘  faulthandler + typed exit codes          └──────────────────────────┘
        │ JSON-lines + PayloadArena (VDevice-free process — rule 12: never CT2 + VDevice)
┌───────▼──────────┐
│ STT Worker proc  │  CTranslate2 INT8 / faster-whisper decode (never opens the USB device)
└──────────────────┘
```

- **Supervisor (`ugen300/server.py`)**: HTTP/1.1 keep-alive server, auth (`--api-key` / `UGEN_API_KEY`), CORS, model resolution & HEF-header swap validation, request cancellation, watchdog timeouts, Web dashboard. Children spawn with `-P` + explicit `PYTHONPATH`. HTTP parsing/validation lives in `ugen300/http_utils.py` and image decoding in `ugen300/image_utils.py`; `server.py` re-exports the historical helper names.
- **Shared-memory arena (`ugen300/ipc.py`)**: `PayloadArena` (default 96 MB, `--ipc-arena-mb`, disable with `UGEN_IPC_SHM=0`) carries large images/audio/embeddings by descriptor across Supervisor ↔ NPU worker ↔ STT worker with zero-copy views and automatic base64 fallback.
- **NPU worker**: isolated process owning the sole `UGenDevice` / `VDevice` (`bench/.LOCK`). Exits via `os._exit` on fatal HailoRT status and is respawned cleanly by the supervisor.
- **STT worker**: VDevice-free subprocess running CTranslate2 INT8 (or host `faster-whisper`) so rule 12 (never load CT2 in a process holding a `VDevice`) holds unconditionally.

---

## 3. HTTP & WebSocket Routes

| Method | Route | Role |
|---|---|---|
| `GET` | `/` (`/index.html`) | Built-in Web UI (chat, image upload, live telemetry, NNC clock, `<think>` view) |
| `GET` | `/health` | Liveness & worker health (`status`, `worker_alive`, `recover_count`, active model) |
| `GET` | `/metrics` | Prometheus exposition (`ugen300_queue_depth`, `ugen300_busy`, request counters) |
| `GET` | `/v1/models` | OpenAI-compatible model catalog listing |
| `GET` | `/v1/telemetry` | Live SoC telemetry (temp, NNC clock, DRAM, NPU util, `busy`, `inflight`, `queue_depth`, `worker_alive`) |
| `GET` | `/v1/kv/stats` | KV-cache store statistics (RAM hits/misses/bytes, disk entries) |
| `GET` | `/v1/vision/tasks` | Catalog of the 11 `/v1/vision/infer` tasks and restore/upscale presets |
| `WS` | `/v1/ws/live` | RFC 6455 WebSocket (binary `opcode=2` frames; alternating `chat`/`vlm`/`vision`/`embed`/`rerank`/`multimodal`/`stt`/`abort`) |
| `POST` | `/v1/chat/completions` | OpenAI chat completions (SSE streaming + non-stream, sampling, `tools`, `seed`, `response_format`, `enable_thinking`, `image_url` VLM) |
| `POST` | `/v1/completions` | OpenAI text completions |
| `POST` | `/v1/tokenize` | Token counter for `text` or `messages` (256 KiB cap → 413) |
| `POST` | `/v1/embeddings` | Zero-PyTorch NPU dense text embeddings (`all-MiniLM-L6-v2`, `e5-small`) |
| `POST` | `/v1/multimodal/embed` | SigLIP-2 768-D text + image multimodal embeddings (JSON, raw image, or multipart) |
| `POST` | `/v1/rerank` | Cross-encoder document reranking (`ms-marco` NPU reranker) |
| `POST` | `/v1/vision/infer` | Vision inference (JSON / raw `image/*` / multipart; 11 tasks: `detect`, `pose`, `face`, `segment`, `instance_seg`, `depth`, `ocr`, `restore`, `upscale`, `clip_embed`, `hand`) |
| `POST` | `/v1/vlm/analyze` | VLM image analysis with multi-image KV cache (JSON, raw image, or multipart) |
| `POST` | `/v1/vlm/followup` | Follow-up text question reusing hot-image VLM KV context |
| `POST` | `/v1/audio/transcriptions` | Speech-to-text (`json`/`text`/`srt`/`vtt`/`verbose_json`; `host`, `npu-ct2`, `npu-turbo-ct2`, `npu-hybrid`, `npu-genai`) |
| `POST` | `/v1/audio/translations` | Speech-to-English translation (same backends & output formats) |
| `POST` | `/v1/swap` | Hot-swap active GenAI model (with HEF header validation before respawn) |
| `POST` | `/v1/abort` | Abort / barge-in the active generation |
| `POST` | `/v1/clock` | Set Hailo-10H NNC clock frequency (`300`, `450`, or `600` MHz) |

---

## 4. CLI Commands (`ugen300`)

| Command | Role |
|---|---|
| `ugen300 doctor` | Show live SoC telemetry and discovered model counts |
| `ugen300 models` | List discovered `.hef` models (`--kind`, `--limit`) |
| `ugen300 models pull` | Download missing HEFs from `models/manifest.json` with SHA-256 verification |
| `ugen300 models manifest` | (Re)build `models/manifest.json` from local `models/` tree |
| `ugen300 serve` | Start the OpenAI-compatible HTTP/SSE/WS server + Web UI (`--model`, `--port`, `--kv-dir`, `--stt-backend`, `--api-key`, `--cors-origin`, `--ipc-arena-mb`) |
| `ugen300 bench-vision` | Benchmark a vision HEF with pooled bindings and async sliding window |
| `ugen300 bench-kv` | Benchmark native `save_context()` / `load_context()` KV speedup |
| `ugen300 inspect` | Zero-OOM HEF v0–v3 binary metadata inspector (no USB device needed) |
| `ugen300 clock` | Set NNC clock frequency (`300` / `450` / `600` MHz) |
| `ugen300 export-embed` | Export HuggingFace BERT/E5 static embedding tables to `.npz` |
| `ugen300 recover` | Non-elevated firmware reboot via `hailortcli fw-control reset --reset-type reboot` |
| `ugen300 transcribe` | Transcribe or translate an audio file (`--backend`, `--language`, `--task`, `--format`) |
| `ugen300 vision` | Run a vision task on an image (`--task`, `--hef`, `--preset`, `--score-thresh`, `--embed`) |
| `ugen300 vlm` | Analyze an image with a VLM HEF (`--max-tokens`, `--temperature`, `--stream`) |
| `ugen300 status` | Fetch `GET /v1/telemetry` from a running server (`--server`) |
| `ugen300 swap` | Hot-swap the active model on a running server (`model`, `--lora`, `--server`) |
| `ugen300 abort` | Abort the in-flight generation on a running server (`--server`) |

---

## 5. Current State & Audit-8 Tracker

The active remediation backlog comes from **[`UGEN300-AUDIT-8.md`](UGEN300-AUDIT-8.md)** (following [`UGEN300-AUDIT-5.md`](UGEN300-AUDIT-5.md), [`UGEN300-AUDIT-6.md`](UGEN300-AUDIT-6.md), and [`UGEN300-AUDIT-7.md`](UGEN300-AUDIT-7.md)). Status rows below are filled by the integration orchestrator once each lot is verified.

<!-- AUDIT8-STATUS -->
| Item | Statut | Preuve |
|---|---|---|
| **8-C01** Garde de contexte sans heuristique (`len//2` retiré, rendu / cache) | Fait | `test_8c01_short_prompt_is_counted_exactly_and_memoized` ; sonde module X (1998 jetons → 400 en 25 ms) et K (zh/ja/ko/emoji/base64 → 400 en 15 ms, compte exact) |
| **8-C02** `/v1/telemetry` sur VLM (`getattr`, sortie stdin uniquement sur fatal) | Fait | `test_8c05_telemetry_has_queue_depth_and_no_ipc_keys` ; sonde VL sur Qwen2-VL : 3 `/v1/telemetry` pendant les analyses, latence max 0,09 s, worker vivant |
| **8-C03** Validation v3 (`null`, entiers uint32, `frequency_penalty: 0.0`, 400 champs non supportés) | Fait | `test_8c03_*` (5 tests) ; sonde V2 : `null`→200, `10**400`→400, `frequency_penalty: 0.0`→200, `required_keys` / `json_schema.required` mal formés→400 |
| **8-C04** `KVCacheStore.open_buffer` (verrou hors `yield`, `OSError`, fichier vide, `.tmp`) | Fait | sonde KV : hit disque après redémarrage du serveur, promotion RAM (`disk_items: 1`) |
| **8-C05** Swap par contenu (retrait `smollm2_135m_4L`, `__prefill`+`__tbt`, check mock, respawn rollback) | Fait | sonde W : yolo/whisper/siglip/proto/smollm2 → 400 par contenu HEF en ≤ 0,09 s, worker intact, chat suivant 200 |
| **8-C06** Garde avant effet de bord (`stream`, `generate_json`, `summarize_long`, `VLMEngine`) | Fait | sonde X (frontière 1972 ok / 1998 refusé avant `clear_context`), sonde M (41 messages : 1 943 + 195 de template → 400) |
| **8-C07** Infra Windows (`serve_supervised` Job Object + `/health` + clé env, `--config`, CLI, watchdog) | Fait | `tests/test_audit8_infra.py` (38 tests) ; non exercé : redémarrage d'un vrai serveur coincé, Ctrl+C |
| **8-C08** Annulation non-stream / `/v1/completions` / VLM non-stream + reset `active_rid` | Fait | sonde D : déconnexion non-stream → NPU libre en 0,63 s, `recover_count` 0 (D1–D4) ; D5 (préfill) = mur |
| **8-C09** Parseur `tool_calls` partagé (`<\|python_tag\|>`, `parameters`→`arguments`, prose conservée) | Fait | `test_8f02_parse_tool_call_formats` (mock uniquement, pas de prompt outil sur le module) |
| **8-C10** STT (`language: auto`, `task` validé → 400, suppression `except TypeError`, doc translation→EN) | Partiel | `test_8c10_bad_task_rejected_for_every_backend`, `tests/test_audit8_stt_apps.py` (34) ; non testé sur le module (pas de backend hôte ici) |
| **8-C11** Routes (`_read_json` dict, `except Exception` VLM SSE, mappeur unique, `413`/`Content-Length`) | Fait | `test_8c03_json_list_root_and_bad_content_length_are_400`, `_413`, `top_n` ; sonde V2 |
| **8-C12** `_is_hailo_fatal` par nom de statut (table 99 codes, `device.py` synchronisé) | Partiel | classification par CODE (hailo_platform 5.5.0 n'expose aucun enum de statut, vérifié) ; table partagée `device.HAILO_RESPAWN_CODES` ; `test_8c12_*` |
| **8-C13** Preuves (validateur venv/meta/checks #11–#13, `bench_p04`, `check_readme_numbers` UTF-8) | Fait | `tests/test_audit8_bench_docs.py` (13) ; validateur et benches non exécutés sur le module (un seul processus NPU) |
| **8-C14** Divers serveur (`_public()`, `X-Request-Id`, `_stt_stderr_tail`, `_post_tile`, `chat_stream`, `queue_depth`) | Partiel | `X-Request-Id` sur `/metrics` et STT texte, `_stt_stderr_tail`, `queue_depth` chat + VLM ; multipart `image_raw` traité (8-O06) ; non traité : `_post_tile` (2e moitié) |
| **8-N01** Préfill non interruptible (mesure `abort()` pendant `write()`) | Fait | sonde D1–D4 : ≤ 0,63 s ; D5 : un préfill de 7 s n'est pas interrompu → respawn (`recover: 2`), mur documenté |
| **8-N02** Benchs discriminants (`bench_o08`, `bench_o05`, `audit7_metal_probe.py`) | Fait | `tests/test_audit8_bench_docs.py` ; benches non exécutés sur le module |
| **8-N03** STT hôte (respawn `faster-whisper`/`fw`, disjoncteur 3 échecs, `json.loads` protégé, délai borné) | Fait | `test_8n03_host_stt_circuit_breaker` (3 échecs → 60 s) ; mock uniquement |
| **8-N04** Packaging / CI (extra `hailo-platform`, `full` + torch/transformers, retrait `soundfile`, étapes CI) | Fait | `test_pyproject_toml_extras_and_no_soundfile`, `test_ci_workflow_steps_and_branches` |
| **8-N05** Docs (`docs/STATUS.md` référence unique, README + API/CLI + pointeurs) | Fait | `docs/STATUS.md` (cette table), README, `check_readme_numbers.py` |
| **8-N06** Apps et scripts (`--tag`, `voice_qa.py`, `npu_rag.py`, `recover_ugen300.sh`, mode `--server`) | Fait | `tests/test_audit8_stt_apps.py` ; apps non testées sur le module |
| **8-N07** Binding (B6-06…B6-10, B6-18, priorité B6-07 `m_vdevice` / `create()`) | Non traité | rebuild du binding hors périmètre de cette passe |
| **8-O01** Cache de compte de jetons par message | Fait | `test_8c01_*` (mémo 4 096 entrées) |
| **8-O02** Décodage VLM avec `max_dim` (`/4` avant arène) | Partiel | `vlm_stream` décode en `/8` avant l'arène (`max_dim=1024`) ; `vlm_analyze` non stream inchangé |
| **8-O03** Cache KV disque par défaut + préchauffage + promotion RAM | Fait | sonde KV : TTFT 1 693 → 338 ms après construction différée |
| **8-O04** Préfixe KV avec `tools` | Non traité | mur : `prefix_messages` + `tools` → `ValueError` explicite (8-N08/8-O04) |
| **8-O05** `/v1/tokenize` hors boucle stdin + plafond 256 Kio | Fait | sonde T : 3 MiB → 413 ; T2 : 15 ms ; `aux_exec` |
| **8-O06** Multipart `image_raw` sans base64 | Fait | `tests/test_server_raw_images.py` ; routes VLM/multimodal multipart vérifiées en HTTP mock, bytes bruts transmis à `image_raw` |
| **8-O07** LoRA (`lora_name`) pour éviter respawn 5–6 s | Non traité | — |
| **8-O08** Cascade de modèles (0,5 B routage + 1 B conversation) | Non traité | — |
| **8-O09** File (`queued`/`started` SSE + `queue_depth` VLM/completions/STT) | Partiel | événements `queued`/`started` + `queue_depth` chat/VLM ; commentaires SSE ; non étendu à completions/STT |
| **8-F01** Suite de conformité SDK OpenAI officiel | Non traité | suite de conformité SDK OpenAI officiel non exécutée |
| **8-F02** `usage` en streaming (`include_usage`) | Fait | `test_8f02_stream_chat_emits_done_and_usage` |
| **8-F03** `response_format: json_schema` | Fait | `response_format.json_schema` → `required_keys` (+ `required` mal formé → 400) |
| **8-F04** `tool_calls` en streaming | Fait | `delta.tool_calls` bufferisé (mock) |
| **8-F05** Clés admin / inférence (`/v1/swap`, `/v1/clock`, `/v1/abort`, `/metrics`) | Fait | `test_8f05_admin_key_guards_swap_and_metrics_need_api_key` |
| **8-F06** STT par requête (`prompt`/hotwords, `temperature`, VAD, `timestamp_granularities`, `language: auto` ct2) | Partiel | `language: auto` (tous décodeurs) ; hotwords/temperature/VAD/`timestamp_granularities` non traités |
| **8-F07** TTS Kokoro (`/v1/audio/speech`) | Non traité | TTS Kokoro |
| **8-F08** Vision (batch d'images, vidéo, `--tag` multimodal) | Non traité | seul `--tag` de `multimodal_search.py` corrigé |
