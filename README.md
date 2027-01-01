<h1 align="center">ugen300-lab</h1>
<p align="center">
  <b>The most complete measured-on-device benchmark & toolkit for the ASUS UGen300 USB AI accelerator (Hailo-10H NPU)</b><br/>
  <sub>231+ HEF models benchmarked on the module · 453 result files · Pareto fronts · hybrid NPU+CPU recipes · custom HEF compilation · Ubuntu 24.04 support (HailoRT 5.5.0)</sub>
</p>

<p align="center">
  <a href="https://github.com/duan78/ugen300-lab"><img src="https://img.shields.io/badge/repo-ugen300--lab-blue?logo=github" alt="repo"/></a>
  <a href="https://github.com/duan78/ugen300-lab"><img src="https://img.shields.io/badge/visibility-public-brightgreen" alt="public"/></a>
  <img src="https://img.shields.io/badge/NPU-Hailo--10H-8A2BE2" alt="Hailo-10H"/>
  <img src="https://img.shields.io/badge/40_TOPS-INT4-8A2BE2" alt="40 TOPS INT4"/>
  <img src="https://img.shields.io/badge/HailoRT-5.5.0-8A2BE2" alt="HailoRT 5.5.0"/>
  <img src="https://img.shields.io/badge/edge-AI_on_USB_2.5W-8A2BE2" alt="bus-powered"/>
  <img src="https://img.shields.io/badge/bench-453_JSON_results-orange" alt="453 results"/>
</p>

<p align="center"><sub>
Keywords: <code>ASUS UGen300 USB 8G</code> · <code>Hailo-10H</code> · <code>USB AI accelerator</code> · <code>NPU benchmark</code> ·
<code>on-device LLM</code> · <code>VLM</code> · <code>Whisper STT</code> · <code>RAG on NPU</code> · <code>HEF</code> · <code>HailoRT</code> · <code>edge inference</code> · <code>DFC compiler</code>
</sub></p>

---

## TL;DR

The ASUS UGen300 USB dongle packs a **Hailo-10H NPU (40 TOPS INT4, 8 GB LPDDR4X, 2.5 W bus-powered)**.
Official docs stop at the model zoo — this repo goes all the way to **measured recipes**:

| 🏆 Headline result (measured on the module, 16–18/12/2026) | Value |
|---|---|
| Model zoo coverage | **231 zoo + 24 vision + 16 GenAI + 9 community HEFs (280 total)** · 453 result JSONs |
| Vision async pipeline speedup over sync | **2.4–4.5×** (squeezenet 589 → 1 501 img/s, batch 16) |
| English STT (Parakeet TDT 0.6B, 100 % on NPU) | **9–11× real time, WER 0–2.6 %** |
| **French STT, hybrid NPU+CPU (Whisper-Small chunks)** | **3.4–4.9× real time, WER 11–21 %** |
| LLM on-device | Llama 3.2 1B at **10.2 tok/s** (0.35 s first token); Qwen3-4B = 88 % French, strict JSON 6/6 |
| VLM | Qwen3-VL-4B **100 %** on OCR / charts / counting |
| End-to-end voice QA (VAD → STT → LLM, `apps/voice_qa.py`) | 30 s French audio answered correctly at **~2× real time** |
| Scaling law discovered | **tok/s ≈ 15.1 GB/s ÷ .hef size** (MAPE 17.9 %, at the nominal 600 MHz NNC clock); USB adds 12–25 ms/sync call (hidden by async/batch) |
| Guardrails that save the USB dongle | single-process lock, `preflight.py` 5 s health check, `watchdog.py` auto-`pnputil` restart, USB link power-management fix |

> Everything below was **measured on the module itself** unless marked **[H] host-only**.

## 🚀 UGen300-Reborn — Stock HailoRT vs Unlocked Performance *(and this is just the beginning)*

Beyond benchmarking, this repo now ships an installable Python SDK & OpenAI-compatible server (`ugen300`) that unlocks massive real-world gains over stock HailoRT / Model Zoo usage — all **measured live on the connected UGen300 (Hailo-10H, HailoRT 5.5.0, USB-C — link measured ≥ 5 Gbps from HEF upload throughput, the advertised 10 Gbps is unverified)**:

| Capability | Stock / Baseline | **`ugen300` Unlocked** | Gain |
|---|---|---|---|
| **Whisper-Small STT (EN/FR, zero-PyTorch)** | 3.4–4.9× RT at WER FR 11–21 % (HF decode) | **`25.0× RT` end-to-end HTTP** (`30.8×` EN 30s, `24.8×` FR 60s, WER `9.7 %` mean): NPU `b00_05` + **ORT INT8** tail (`3.7×` faster than PyTorch) + zero-copy SHM + CTranslate2 (`stt_server_npu_ort_ct2.json`) | **×5–7 real HTTP speed, 0 % PyTorch** |
| **Whisper-Large-v3-Turbo STT (zero-PyTorch)** | 3.0–4.2× RT (PyTorch tail, WER FR 14–32 %) | **`12.1× RT` end-to-end HTTP, `7.07 %` mean WER** (`0.0 %` EN/FR 5s, `14.8 %` FR 60s): NPU `b00_15` + ORT INT8 `b16–31` + fuzzy NFKD dedup + CT2 (`stt_server_npu_turbo_ct2.json`) | **×3–4 speed, best multilingual WER** |
| **LLM + STT single-VDevice coexistence** | `Qwen3-4B` + `Whisper-Small` combo | **`Qwen3-4B` + `Whisper-Medium` resident together: `7 045 / 7 408 MB` measured** via `optimize_memory_on_device=True` | bigger STT under the same LLM |
| **LLM DRAM footprint & load time** | `optimize_memory_on_device=False` era: load `5.5 s` (`kv_snapshot_llama32_1b.json`) | `True`: **`1 268 MB` used** (+916 over idle), **`3.2 s` load** (`Llama3.2-1B`, `unlock_llm_footprint.json`); `Qwen3-4B`: `5 631 MB` vs `6 236 MB` | **`-605 MB` on 4B · ×1.7 load** |
| **Long-context LLM TTFT (KV snapshots)** | `Qwen3-4B`: `19.90 s` · `Llama3.2-1B`: `4.69 s` | `Qwen3-4B`: **`5.38 s`** · `Llama3.2-1B`: **`1.49 s`** (`save/load_context` + zlib-1 disk store) | **×3.15–3.70** |
| **VLM follow-up question TTFT** | `Qwen3-VL-2B`: `1 463 ms` (re-encode image) | **`627 ms`** (hot image KV-cache) | **×2.33** |
| **RAG Embeddings & Reranker (0 % PyTorch)** | 13–16 chunks/s (~10 s torch init); rerank `6.9 s` load | `minilm_l6_v2`: **`183.4 chunks/s`** (`0.70 s` load, `cos=0.959`) · `e5-small`: **`cos=0.988`** · `NpuReranker`: **`0.4 s` load** (`37 ms/doc`, `zero_pt=True`) | **×11–17 faster** |
| **Vision hot-path (`ULTRA_PERF` + reused pool)** | `yolov8s` `52.9 fps` sync | `yolov8s`: **`163.2 fps` async16** · `squeezenet`: **`570 fps` sync / `1 358 fps` async16** (`unlock_clock_sweep.json`) | **×3.06** |
| **Multi-turn TTFT (incremental prefill)** | every turn re-prefills the whole history | continuing turns **skip clear+re-prefill** when the new messages extend the previous turn exactly (verified on module: `incremental_prefill: true`, correct answer, guard rejects wrong histories) | TTFT − prefill |
| **Native HailoRT features stock tools don't expose** | — | on-device **stop tokens** (measured: stop at "7" cut a 1→20 count to 19 tokens), **finish_reason** from `generation_status`, **usage** from `get_context_usage_size`, `/v1/…` server with watchdog IPC (unknown model → OpenAI 404 without killing the worker; stalled generation → 504 + respawn) | unlocked |
| **NNC clock knob (300 / 450 / 600 MHz)** | 600 MHz is the stock AND maximum: **firmware rejects everything above** (610→3000 MHz tried → `HAILO_INVALID_ARGUMENT`, verified 2026-12-31) | the knob is a **power lever**: 300 MHz = `5.63 tok/s` (−45 %) vs 10.28 tok/s at 600 MHz, settings persist across processes | save power, don't expect speed |
| **Native `abort()` barge-in & `pyhailort` rebuild** | No `abort()` in stock Python binding | Rebuilt `pyhailort 5.5.0` (MSVC 14.29) exposing `LLMGeneratorCompletion::abort()`, `POST /v1/abort`, Web UI Stop button & SSE disconnect kill: **`25.32 s → 1.82 s` (`−92.8 %`, KV intact)** (`native_abort.json`) | **instant voice/chat barge-in** |
| **Multimodal server & zero-copy IPC** | Text-only, base64 JSON IPC | `/v1/audio/transcriptions` (`npu-ct2`/`npu-turbo-ct2`), `/v1/vision/infer` (9 tasks), `/v1/vlm/analyze` + `/v1/vlm/followup`, `image_url`, `/v1/rerank`, RFC 6455 `/v1/ws/live`, single-writer `shared_memory` (**−97–98 %** micro-IPC, eliminated 5 s `ArenaFull` stall) | **full multimodal stack** |
| **OpenAI Server robustness** | in-process GenAI (release() wedges USB) | isolated worker + hot-swap by `os._exit` respawn, cross-platform abort pipe (Win + Linux), SSE `ThinkSplitter`, `/v1/embeddings`, raw-prefix JSON / R1 `<think>` bypass, `--api-key` | **no USB-wedging teardown** |
| **Zero-OOM HEF inspector & CI** | No tool, 10 bash-only tests | `ugen300 inspect <hef>` (v0–v3 header) · **`114` unit tests** (`MOCKUGEN=1`, Win+Linux CI) · `ugen300 models pull` (fixed URLs + sha256) | **Production-ready** |

```bash
pip install -e . --no-deps
ugen300 doctor                                            # live SoC RAM / temp / NNC clock
ugen300 inspect models/genai/Llama3.2-1B-Instruct.hef     # zero-OOM HEF v3 inspector
ugen300 serve --model Llama3.2-1B-Instruct --port 8470 --kv-dir _tmp/kv_cache
```

### And this is only the beginning — Next Frontiers
- **Custom LLM beyond the 2 048-token cap** via Docker DFC — research blocked on DFC `5.5.0`: `L3` proved there is no `hidden ≥ 576` threshold (`hidden=768` at 1 layer is exact, `cos 1.000` float / `0.996` w4a8), rather per-layer drift accumulates in DFC `5.5.0` (see [`docs/DRAFT-forum-report-dfc550.md`](docs/DRAFT-forum-report-dfc550.md) and [`FIRMWARE_AND_UNLOCK_ANALYSIS.md`](FIRMWARE_AND_UNLOCK_ANALYSIS.md)). Multi-chunk runtime is ready (`custom_models/llm_compiler/multi_group_kv.py`) — next unlock is testing **Gemma4-E2B** (12 precompiled DFC 5.4 HEFs) and/or a healthy DFC `5.3/5.4` image.
- **Ubuntu box validation (`M1–M3`)**: `bash scripts/linux/run_m1_m3.sh` (fixed: `mkdir -p`, `v5.5.0` S3 URL, sysfs USB speed) will measure `img/s·W` / `tok/s·W`, true `5 vs 10 Gbps` link speed, and Linux `group_id="SHARED"` multi-process scaling.
- **24/7 autonomous USB recovery (`V7`/`P3`)**: Windows SYSTEM service or elevated scheduled task + `systemd` validation on Linux.
- **Firmware & rootfs analysis**: full read-only breakdown (Secure Boot `lcs=5`, HD3SS3220 silent USB-C 300/450/600 MHz throttling, FunctionFS gadget, CMA heaps, KV `42–75 MB/s` ceiling) in [`FIRMWARE_AND_UNLOCK_ANALYSIS.md`](FIRMWARE_AND_UNLOCK_ANALYSIS.md); ticket roadmap in [`NEXT_WORKSTREAMS.md`](NEXT_WORKSTREAMS.md).

### Verified HailoRT 5.5.0 semantics the SDK builds on (2026-12-31, on module)
- **Stock NNC clock is 600 MHz** and is the firmware ceiling: `get_default_nominal_clock_frequency(NNC)=600`, op points {300, 450, 600}, any higher value rejected with `HAILO_INVALID_ARGUMENT` (610…3000 MHz tried). Clock settings persist across processes.
- **LLM context persists across `generate()` calls** until `clear_context()`; system/tools messages are **rejected on a used context** (`HAILO_INVALID_OPERATION`) — the SDK's resident-KV path reloads the exact prefix instead of continuing on a polluted context.
- Generation ends report a status (`LOGICAL_END_OF_GENERATION` / `MAX_TOKENS_REACHED` / `ABORTED`); a max-tokens cut appends the recovery token (e.g. `<|eot_id|>`) as one extra chunk; stop tokens appear in the emitted text — all scrubbed server-side.
- `Control.query_performance_stats` works on Windows too; `power_measurement` (13) and throttling-state (16) are unsupported on the USB firmware.
- **ctranslate2 natively crashes in a process with an open VDevice** (both load orders, Windows / HailoRT 5.5.0). The server therefore runs host STT (faster-whisper) in a dedicated process that never opens the device, and the in-worker `npu-hybrid` STT uses the torch (hf) decoder — the only decoder proven to coexist with GenAI inference.
- `/v1/vision/infer` `{hef, image_b64}` — non-GenAI vision engines (several coexist with the resident LLM), Hailo on-chip NMS decoded to pixel boxes.
- `/v1/vlm/analyze` `{image_b64, question, model?}` — VLM hot-swap (one GenAI per VDevice: swapping to a `-vl` HEF evicts the LLM; explicit 409 when the resident engine is not a VLM).
- `/v1/audio/transcriptions` (OpenAI-style multipart or JSON `audio_b64`) serves both backends; `npu-hybrid` is warmed up at worker start (`npu-hybrid-whisper-small:hf`, measured: blocks 0-5 on NPU 151 ms / 10 s window, decode 1.1 s, 5.3x RT with the LLM resident).

---

## What's inside

```
ugen300-lab/
├── bench/            # full benchmark harness (run_all.py, preflight, smoke, predict, …)
│   └── results/      # 459 JSON + REPORT.md, MASTER_UGEN300_REPORT.md,
│                     # FRONTIER_REPORT.md, RECOMMENDATIONS.md (auto Pareto fronts)
├── models/           # zoo_bench/ (231 HEF), vision/, genai/, community/
├── apps/             # voice_qa.py — end-to-end VAD → STT → LLM voice assistant
├── custom_models/    # DFC 5.5.0 Docker chain (vision), proto LLM compiler,
│                     # chunked Whisper turbo (hybrid + QuaRot blocked-proof)
├── scripts/          # watchdog.py (auto-restart wedged module), …
├── repos/            # cloned ASUS ugen300-demos
├── notes/            # archives : status docs (HOST_ONLY, AUDIT_APPROFONDI,
│                     # AMELIORATIONS, GENAI_BENCHMARK_STATUS) + reports/
├── MODEL_INVENTORY.md# full inventory incl. broken / hailo-8-only community HEFs
└── JOURNAL.md            # full timeline of experiments
```

> **Experimental, not measured**: `bench/advanced_cache.py`,
> `bench/advanced_optimizer.py`, `bench/batch_processor.py`,
> `bench/performance_monitor.py`, `bench/hardware_optimizer.py` have unit
> tests but **no measured results** in `bench/results/` — treat as
> aspirational until benchmarked on the module.

## Quick start (Windows, module plugged in)

```bat
cd C:\Users\Arnaud\Desktop\ugen300\bench
set PATH=C:\Program Files\HailoRT\bin;%PATH%
..\.venv\Scripts\python preflight.py --probe     REM 5 s health check before any run
..\.venv\Scripts\python smoke.py                  REM 2 min smoke test
..\.venv\Scripts\python run_all.py                 REM full bench
```

`run_all.py` options: `--only vision|llm|vlm|stt`, `--model <name>`, `--quick`.
Results land in `bench/results/` (one JSON per model + aggregated reports).

**No NPU / weak host?** Everything measurable without the module is in [HOST_ONLY.md](notes/HOST_ONLY.md)
(faster-whisper CPU 2.3–4.7× RT · SmolLM2-135M 15–24 tok/s · BM25+MiniLM RAG).

## Quick start (Ubuntu 24.04 / Linux, module plugged in)

**HailoRT 5.5.0 officiel requis** — le dernier package Linux public ASUS (5.3.0) ne charge pas les gros HEF GenAI (`HAILO_HEF_FILE_CORRUPTED(91)` / `HAILO_TIMEOUT(4)`). Procédures validées : [docs/HAILORT-5.5.0-UPGRADE.md](docs/HAILORT-5.5.0-UPGRADE.md) (stack 5.5.0) · [docs/UBUNTU.md](docs/UBUNTU.md) (base). TL;DR :

```bash
# debs officiels Hailo 5.5.0 : runtime + driver USB (firmware 5.5.0 inclus)
sudo dpkg -i hailort_5.5.0_amd64.deb hailort-usb-driver_5.5.0_amd64.deb
pkexec hailo_usb_loader fw-update        # flasher le firmware 5.5.0, rebrancher si demandé
sudo cp scripts/linux/99-hailo-ugen300.rules /etc/udev/rules.d/ && sudo udevadm control --reload-rules
scripts/linux/preflight.sh                # santé : USB, hailortcli scan, firmware, python
python3 -m unittest discover -s tests -v # tests (stdlib)
.venv/bin/python bench/run_all.py --quick # benches (wheel pyhailort 5.5.0, voir docs/HAILORT-5.5.0-UPGRADE.md)
```

Linux helpers in `scripts/linux/`: `preflight.sh` (USB + `hailortcli scan` + firmware + bindings),
`recover_ugen300.sh` (reset USB logiciel `usbreset` si le module se fige — équivalent Linux du
restart `pnputil` de `watchdog.py`), `watchdog.sh`, `usb_autosuspend_off.sh`, règle udev
`99-hailo-ugen300.rules`.

## Ubuntu campaign — parity with Windows (19/12/2026)

The full benchmark campaign was replayed on an Ubuntu 24.04 machine (NucBox M7 Ultra, 12 GB RAM) under **HailoRT 5.5.0 + pyhailort 5.5.0**, same HEFs, same methodology as the Windows runs:

| Metric | Result |
|---|---|
| Vision/zoo models measured on both OS | **249** — 223/249 within 5 %, **247/249 within 10 %**, mean \|diff\| **2.2 %** (fps_sync) |
| LLM decode throughput (10 models) | within **1 %** of Windows (e.g. Qwen3-4B: 2.12 vs 2.13 tok/s) |
| LLM French scores | often **exact** (Qwen3-4B: 0.8824 on both OS) |
| Integration Tool 5.5.0 (hardware tests) | **DDR test PASS** · **inference difference PASS** (thermal stress cut by run cap, PCIe N/A on USB) |
| 5.3.0 → 5.5.0 bonus | the post-GenAI module « wedge » (fw-update needed between models) **disappears** |

Full parity table (249 models): [docs/VISION-5.5.0-RERUN.md](docs/VISION-5.5.0-RERUN.md) · 5.5.0 upgrade procedure: [docs/HAILORT-5.5.0-UPGRADE.md](docs/HAILORT-5.5.0-UPGRADE.md).

**Known Linux limitations:** 3 HPP post-process HEFs (`yolov5n/s/m_seg_hpp`) are rejected at configure (`HAILO_INVALID_ARGUMENT`, HRPC level) — `yolov5n_seg_hpp` runs on Windows (35.8 fps); `efficientformer_l1.hef` is defective everywhere (crashes the module, USB disconnect, reproducible on both OS).

## Measured on the module — full results table

| Use case | Model / method | Measured perf |
|---|---|---|
| Sync vision | YOLOv8s | 19 ms, 52 img/s (130 in batches of 8) |
| **Async vision pipeline** | any light .hef | **2.4–4.5× sync** — `async_pipeline.json` |
| Multi-stream | async queue q16 | squeezenet 589→1 371 img/s (batch 8) |
| Detection accuracy | YOLOv8m / YOLOv11m | 49–50 mAP, 26–27 ms |
| Pose | YOLOv8s pose | 31 ms, 33 img/s |
| OCR | PaddleOCR v6 small | 44 img/s |
| Depth | Depth Anything v2 small | 58 img/s (224×224) |
| Text embeddings (RAG) | all-MiniLM-L6-v2 | 164 img/s; custom e5-small cos 0.9886 |
| LLM speed | Llama 3.2 1B | 10.2 tok/s, first token 0.35 s; French 44 % |
| LLM French compromise | Gemma4-E2B | 5.8 tok/s; French 59 % |
| LLM French quality | Qwen3-4B | French 88 %; 2.1 tok/s; strict JSON 6/6 |
| VLM | Qwen3-VL-2B / 4B | TTFT 1.5 s, 5 tok/s; 4B = 100 % OCR/charts/counting |
| **STT English** | **Parakeet TDT 0.6B (6 community HEFs)** | **9–11× RT, WER 0–2.6 %** |
| STT French | Whisper-Medium | 19 % WER at 1× RT (only fully correct FR model at 100 % NPU) |
| **Fast FR STT (hybrid)** | **Whisper-Small b00_05 NPU + b6–11 CPU** | **WER FR 11–21 % at 3.4–4.9× RT** — `stt_whisper_small_fr_npu.json` |
| **STT matrix (same 6 clips, same WER/xRT, 9 backends)** | `bench/bench_stt_matrix.py` → `bench/results/stt_matrix.json` (table also embedded as `markdown`) | `sm-npu-ct2` wins EN **and** FR: 25–35× RT at 0–3.5 % / 11.1–20.9 % |
| VAD before STT | pure energy (numpy) | ~free (0.012 s), WER 27.1 % vs 31.1 % without |
| RAG 100 % NPU | MiniLM/e5 + reranker + Qwen3-4B | on French technical corpus **plain BM25 wins NDCG@5 0.474** |
| **Voice E2E** | `apps/voice_qa.py` | 30 s FR audio: STT 23–25 s (~2× RT) + correct LLM answer |
| LLM+vision coexistence | GenAI + yolov8s parallel | LLM 9.9 tok/s full speed, vision 0.6 img/s → **alternate, don't parallelize** |
| Thermal | 15 min soak yolov8n | stable ~220 img/s, 46→50 °C (no throttling; ~75 °C threshold) |
| Power | bus-powered | 2.5 W typ (16 TOPS/W INT4) |

**Measured laws:** tok/s ≈ 15.4 GB/s ÷ .hef size (LPDDR4X 17 GB/s peak, MAPE 18.7 %, `bench/predict.py`) ·
USB adds 12–25 ms/sync call (cacheable in async/batch) · GenAI context capped at 2 048 tokens in official .hef ·
ceiling ≈ 3 B params INT4 / 8 GB DRAM (~6.8 GB usable).

## Runtime rules verified on HailoRT 5.5.0 over USB

- **One process only** on the module (2nd → `HAILO_LIBUSB_FAILURE(98)`; `multi_process_service` rejected on 10H) → `bench/.LOCK` enforces it.
- **One LLM/VLM per VDevice** (2nd GenAI → error 6), but **1 GenAI + 1 STT + N vision models coexist** (6.08 GB combo measured OK).
- Async vision: `wait_for_async_ready()` before each `run_async` + `completion_info=` callback — otherwise the module wedges.
- USB context-switch table ≈ 64 contexts; multi-context HEFs count against it.

## If the module stops responding

Check first the Windows **"USB 3 link power management"** setting (max power saving caused the hangs; keep 0 on AC + battery):

```bat
powercfg /q SCHEME_CURRENT 2a737441-1930-4402-8d77-b2bebba308a3 d4e98f31-5ffe-4ce1-be31-1b38b384c009
pnputil /restart-device "USB\VID_0B05&PID_1D6F\HRT-USB-001"   REM admin, ~5 s, no unplug
```

The `pnputil` restart is automated by `scripts/watchdog.py`; `hailo_usb_service` must stay Automatic
(it loads firmware at each plug). `bench/preflight.py --probe` = 5 s health check.

## Compiling your own models (HEF / DFC 5.5.0)

- **Vision**: verified chain in Docker container `ugen300_dfc` — `export_onnx.py` → `make_calib.py` (≥ 1024 images) → `compile_in_docker.sh` → `check_hef.py`. MobileNetV4-Conv-Small: 3.6 MB, 354 img/s. **Pitfall**: without a GPU the DFC silently drops to level 0 (44 % agreement); force `--level 1` → 72 %; levels 2/3 (AdaRound) need a cloud GPU. See `custom_models/README.md`.
- **LLM / VLM / Whisper GenAI**: no public compiler (Hailo forum 19368) — this repo ships a validated **proto-compiler** (`custom_models/llm_compiler/`, cos 0.92–0.93 on SmolLM2-135M, 4k context presets). See also `l-nmch/hailo-10h-llm-compiler` (MIT).
- **Whisper large-v3-turbo chunked**: 32-layer encoder in 10 s chunks → **hybrid NPU+CPU 3.1–4.2× RT (EN WER 2.3–3.5 %, FR 14.3 %)**. The 100 % HEF QuaRot path is **proven blocked** on Hailo-10H (INT8 per-tensor + block-20 sink → cos 0.2, WER 100 %) — see `custom_models/whisper_turbo/README.md` §3.
- **Whisper-Small French fine-tune**: LoRA r=16 on FLEURS FR in progress (`custom_models/whisper_fr_finetune/`); Common Voice FR is the better next dataset.

## Install status (18/12/2026)

| Item | Status |
|---|---|
| HailoRT 5.5.0 driver + runtime (Windows x64) | installed in `C:\Program Files\HailoRT` |
| HailoRT 5.5.0 driver + runtime (Ubuntu 24.04 x64) | official debs `hailort_5.5.0` + `hailort-usb-driver_5.5.0`, firmware 5.5.0 flashed, pyhailort 5.5.0 wheel in `.venv` |
| Module firmware | 5.5.0 (mandatory ASUS provisioning on a new module) |
| Python | `.venv` (3.12), pinned `requirements.txt`, 2 profiles: INFERENCE (host: hailort+numpy+opencv) / TOOLING (+torch/transformers/onnx/whisper) |
| Results | 459 JSON (Windows + Ubuntu 5.5.0 campaigns) + aggregated reports in `bench/results/` |
| Docker | persistent `ugen300_dfc` container (DFC 5.5.0) |

## Roadmap

- **Reliability first**: adopt the `ugen300-watchdog` pattern (child-process isolation + CPU fallback) — the UGen300 drops USB under sustained load, measured 29 kills/h by the community; monitor with `ugentop`. See [`docs/ROADMAP.md`](docs/ROADMAP.md).
- Whisper-Small FR fine-tune on Common Voice FR → target WER < 19 % at > 1× RT, then chunked HEF compile
- Hailo forum post: Whisper large-v3-turbo / ministral-3 3B .hef + constrained decoding
- Cloud GPU for DFC level 2/3 (custom accuracy ≥ 95 %)
- ASUS demos under Python 3.12 · wattmeter (img/s/W) · watch MODELS.rst / HailoRT / ASUS releases
- `big_512p` measured 29/12 (9.5 ms, grayscale/enhancement transform, corr 0.977 with input luminance); `yolo11s_kitti` is Hailo-8/8L-only — incompatible with the UGen300 (HAILO10H). Open question: Frigate detector plugin against a USB UGen300 (existing add-ons are PCIe/AI HAT+ only).

## External resources

External projects surveyed 29/12/2026 — what is proven vs open, with links:
**[`docs/EXTERNAL_RESOURCES.md`](docs/EXTERNAL_RESOURCES.md)** (full plan:
[`docs/ROADMAP.md`](docs/ROADMAP.md)).

- **Reliability**: `a96020183/ugen300-watchdog` (child-process isolation,
  687 622 calls / 0 lost, USB-C 1.5 A suspect) — the pattern adopted for
  `nest-detection/watchdog.py`; `realzombiegeek/ugentop` (stdlib monitor).
- **Detection**: `eulercodes/yolo2hef-detect` — source of the validated
  on-chip NMS parser (`parse_nms_by_class`).
- **LLM compile**: `l-nmch/hailo-10h-llm-compiler` (DFC 5.3.0) vs our DFC
  5.5.0 dissection; `hailocs/hailo-whisper` (HEF Whisper tiny/base).
- **Frigate**: `msorenss/hailo-frigate-standalone` is PCIe-only — USB
  UGen300 plugin still open (see roadmap).

Full details: [AUDIT_APPROFONDI.md](notes/AUDIT_APPROFONDI.md) (19 sourced challenges) · [AMELIORATIONS.md](notes/AMELIORATIONS.md) (16 tracks) · [JOURNAL.md](JOURNAL.md) · [MODEL_INVENTORY.md](MODEL_INVENTORY.md).

---

<p align="center"><sub>Made for the <b>ASUS UGen300 USB (Hailo-10H)</b> community — module-first: the NPU does the compute, the host just does I/O (minimal host: 4 GB RAM + USB 3.0, e.g. Raspberry Pi 4).</sub></p>
