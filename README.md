# ugen300-lab — benchmarks, recipes and tooling for the ASUS UGen300 USB AI accelerator (Hailo-10H)

**Keywords:** ASUS UGen300 USB 8G · Hailo-10H NPU · 40 TOPS INT4 edge AI · USB AI accelerator ·
on-device LLM / VLM / STT / RAG benchmarks · HailoRT 5.5.0 · Whisper on NPU · GenAI HEF compilation.

**Module-first project:** all AI compute runs on the ASUS UGen300 USB module
(Hailo-10H, 8 GB LPDDR4X, bus-powered 2.5 W); the host is only an I/O device
(minimal config: 4 GB RAM, USB 3.0 5 Gbps port, e.g. Raspberry Pi 4).

Everything below was **measured on the module itself** (16–18/12/2026) unless marked [H] host-only.

## Install status (18/12/2026)

| Item | Status |
|---|---|
| HailoRT 5.5.0 driver + runtime (Windows x64) | installed in `C:\Program Files\HailoRT` |
| Module firmware | 5.5.0 (mandatory ASUS provisioning on a new module) |
| Python | `.venv` (3.12); `requirements.txt` pinned at the root, **2 profiles**: INFERENCE (minimal host: hailort+numpy+opencv) and TOOLING (+torch/transformers/onnx/whisper) |
| Models | **231 `.hef` zoo** (`models/zoo_bench`), 24 vision (`models/vision`), 17 GenAI (`models/genai`), 4 community (`models/community`) — full inventory: `MODEL_INVENTORY.md` |
| Results | **331 JSON** + `REPORT.md`, `MASTER_UGEN300_REPORT.md`, `FRONTIER_REPORT.md`, `RECOMMENDATIONS.md` (auto Pareto fronts, 134 models) in `bench/results/` |
| ASUS demos | cloned in `repos/ugen300-demos` (not tested under Python 3.12) |
| Docker | persistent container `ugen300_dfc` (DFC 5.5.0) to compile custom vision models |
| Guardrails | `bench/preflight.py` (powercfg USB, service, module presence, 2 ms probe), `bench/.LOCK` (max 1 process on the module), `scripts/watchdog.py` (auto-restart `pnputil` if wedged) |

Working docs: `JOURNAL.md` (timeline), `AMELIORATIONS.md` (improvement ideas by topic),
`AUDIT_APPROFONDI.md` (web research + 19 sourced challenges), `notes/memoire/` (verified facts).

## Running the bench

```bat
cd C:\Users\Arnaud\Desktop\ugen300\bench
set PATH=C:\Program Files\HailoRT\bin;%PATH%
..\.venv\Scripts\python preflight.py --probe     REM 5 s health check before any run
..\.venv\Scripts\python smoke.py                  REM 2 min smoke test
..\.venv\Scripts\python run_all.py                 REM full bench
```

`run_all.py` options: `--only vision|llm|vlm|stt`, `--model <name>`, `--quick`.
Results land in `bench/results/` (one JSON per model + aggregated reports).

Runtime rules verified on HailoRT 5.5.0 over USB:

- **One process only** on the module (a 2nd one → `HAILO_LIBUSB_FAILURE(98)` even with
  `group_id`; `multi_process_service` rejected on 10H) → `bench/.LOCK` enforces it.
- **One LLM/VLM per VDevice** (a 2nd GenAI → error 6), but 1 GenAI + 1 STT + N vision
  models coexist (combo 6.08 GB measured OK; DRAM ceiling ≈ 6.8 GB usable).
- Async vision: `wait_for_async_ready()` before each `run_async`, `completion_info=`
  callback — otherwise the module wedges.
- USB context-switch table ≈ 64 contexts; multi-context HEFs count against it.

## What works, measured on the module (16–18/12/2026)

| Use case | Model / method | Measured perf |
|---|---|---|
| Sync vision | YOLOv8s | 19 ms, 53 img/s (133 in batches of 8) |
| **Async vision pipeline** | any light .hef | **2.4–4.5× sync** (squeezenet 515→1687 img/s, plateau at depth 4–16) — `bench/results/async_pipeline.json` |
| Multi-stream | async queue q16 | squeezenet 532→1330 img/s (`multistream_scaling.json`) |
| Detection accuracy | YOLOv8m / YOLOv11m | 49–50 mAP, 26–27 ms |
| Pose | YOLOv8s pose | 31 ms, 33 img/s |
| OCR | PaddleOCR v6 small | 44 img/s |
| Depth | Depth Anything v2 small | 58 img/s (224×224) |
| Text embeddings (RAG) | all-MiniLM-L6-v2 | 164 img/s; custom e5-small cos 0.9886 |
| LLM speed | Llama 3.2 1B | 10.2 tok/s, first token 0.35 s; French 44 % |
| LLM French compromise | Gemma4-E2B | 5.8 tok/s; French 59 % |
| LLM French quality | Qwen3-4B | French 88 %; 2.1 tok/s (slow); strict JSON 6/6, 83 % first try + cheap retry |
| VLM | Qwen3-VL-2B | TTFT 1.5 s, 5 tok/s; Qwen3-VL-4B 100 % on OCR/charts/counting (with `optimize_memory_on_device=True`) |
| **STT English** | **Parakeet TDT 0.6B (6 community HEFs)** | **9–11× real time, WER 0–2.6 %** — best on-module STT (`stt_fluid_parakeet_tdt.json`) |
| STT French | Whisper-Medium | 19 % WER at 1× RT (only fully correct FR model at 100 % module); **Parakeet FR: 10× RT but WER 28–30 %** |
| **Fast FR STT (hybrid)** | **Whisper-Small: b00_05 on NPU + b6–11 on CPU** | **French WER 11–21 % at 3.4–4.9× RT** (encoder 59 ms/10 s) — `stt_whisper_small_fr_npu.json` |
| VAD before STT | **pure energy (numpy)** | nearly free (0.012 s), WER 27.1 % vs 31.1 % without VAD (`vad_stt.json`); on-NPU YAMNet available but expensive (1.16 s) |
| RAG 100 % NPU | MiniLM/e5 + reranker + Qwen3-4B, 1 VDevice | measured; on a French technical corpus **plain BM25 wins NDCG@5 0.474**, rerank top-20 degrades (0.313, 804 ms) — `rag_hybrid_ndcg.json` |
| **End-to-end voice** | `apps/voice_qa.py`: VAD energy → hybrid Whisper-Small → LLM | fr_30s: STT 23–25 s (~2× RT), correct French answer from Qwen3-4B (1.9 tok/s) — `voice_qa.json` |
| **LLM+vision coexistence** | GenAI LLM + yolov8s in parallel | LLM 9.9 tok/s (full speed), vision 0.6 img/s → **alternate, don't parallelize** (`coexist_genai_stt_vision.json`) |
| Thermal | 15 min soak yolov8n | stable ~220 img/s, 46→50 °C (no throttling; threshold ~75 °C) |
| Power | bus-powered module | 2.5 W typ (16 TOPS/W INT4, 8 INT8) — wattmeter TODO |

Measured laws: **tok/s ≈ 15.4 GB/s ÷ .hef size** (LPDDR4X 17 GB/s peak, MAPE 18.7 %,
`bench/predict.py`); **USB adds 12–25 ms/sync call** (cacheable in async/batch);
GenAI context capped at 2 048 tokens in official .hef; ceiling ~3 B params INT4 / 8 GB.

## Host-only mode (no NPU — weak machine)

Everything that runs **without the module** is measured in `HOST_ONLY.md`
(`bench/bench_host_only.py`, `bench/results/host_only_{full,weak4}.json`):
- **STT**: faster-whisper small int8 CPU → 2.3–4.7× RT, French WER 18–19 % (medium: ~1–2× RT, FR 20 %)
- **LLM**: SmolLM2-135M in transformers CPU → 15–24 tok/s
- **RAG**: BM25 + MiniLM-L6 CPU (279–652 docs/s); energy VAD 2–3 ms
- **Hailo vision/VLM/LLM**: impossible without the NPU (.hef = NPU only)

## Compiling custom models (outside the Hailo zoo)

- **Vision**: verified DFC chain (Docker `ugen300_dfc`): `export_onnx.py` →
  `make_calib.py` (≥ 1024 images) → `compile_in_docker.sh` → `check_hef.py`.
  MobileNetV4-Conv-Small compiled: 3.6 MB, 354 img/s. **Pitfall**: without a GPU the DFC
  drops to level 0 (44 % agreement); force `--level 1` → 72 % (89/128); levels 2/3
  (AdaRound) need a GPU (cloud). Details: `custom_models/README.md`.
- **LLM/VLM/Whisper GenAI**: no public tool (Hailo forum 19368). Internal proto-compiler
  validated (`custom_models/llm_compiler/`, `proto_tiny_4k.hef` cos 0.924,
  SmolLM2-135M cos 0.93, 4k presets). See also `l-nmch/hailo-10h-llm-compiler` (MIT).
- **Whisper large-v3-turbo on the module**: 32-layer encoder in 10 s chunks
  (`head_groups=4`), 4-block decoder: **hybrid NPU+CPU = 3.1–4.2× RT (EN WER 2.3–3.5 %,
  FR 14.3 %)** — recommended config. 100 % HEF QuaRot is **blocked** (17/12):
  the ±280 sink of block 20 + INT8 per-tensor (the only mode on Hailo-10H, no
  per-channel activations, a16 unsupported on residuals) destroys the stream bulk
  (standardized cos 0.2 → post-ln 0.05 → WER 100 %). See `custom_models/whisper_turbo/README.md`
  §3 and `JOURNAL.md`.
- **Whisper-Small French fine-tune**: LoRA r=16 on FLEURS FR (3 193 clips) in progress
  (`custom_models/whisper_fr_finetune/`) → goal French WER < 19 % at > 1× RT, then
  chunked HEF encoder/decoder compilation.

## If the module stops responding

First check the Windows setting **"USB 3 link power management"**
(maximum power saving = cause of the 15/12 hangs; stay at 0 on AC + battery):

```bat
powercfg /q SCHEME_CURRENT 2a737441-1930-4402-8d77-b2bebba308a3 d4e98f31-5ffe-4ce1-be31-1b38b384c009
```

Then `pnputil /restart-device "USB\VID_0B05&PID_1D6F\HRT-USB-001"` (admin, ~5 s, no
unplug) — automated by `scripts/watchdog.py`. The `hailo_usb_service` must stay on
Automatic (it loads the firmware at each plug; the module keeps none in memory).
`bench/preflight.py --probe` does the 5 s health check.

## Running an ASUS demo

```bat
cd C:\Users\Arnaud\Desktop\ugen300\repos\ugen300-demos
..\..\.venv\Scripts\python Y1\main.py --hef yolov8m.hef --source 0
```

## Roadmap (see `AMELIORATIONS.md` and `AUDIT_APPROFONDI.md`)

- **Hybrid NPU+CPU Whisper-Small** (b00_05 NPU INT8 + b6–11 CPU FP32): French WER 11–21 %
  at 3.4–4.9× RT — best measured fast-FR config. FLEURS fine-tune (1–3 LoRA epochs):
  no gain on spontaneous clips (see `custom_models/whisper_fr_finetune/README.md`);
  Common Voice FR (gated) would be the right dataset. 100 % HEF turbo QuaRot abandoned
  (INT8 per-tensor + sink hardware wall, see JOURNAL).
- Hailo forum post: Whisper large-v3-turbo / ministral-3 3B .hef + logits/constrained output.
- Cloud GPU for DFC level 2/3 (custom accuracy ≥ 95 %).
- ASUS demos under Python 3.12; wattmeter (img/s/W); watch MODELS.rst / releases / ASUS.
