<h1 align="center">ugen300-lab</h1>
<p align="center">
  <b>Turn the ASUS UGen300 (Hailo-10H, 40 TOPS INT4, 2.5 W USB) into a fast, rock-solid multimodal AI server.</b><br/>
  <sub>Custom-rebuilt <code>pyhailort 5.5.0</code> binding · zero-PyTorch OpenAI server · 281 HEFs benchmarked · 510 JSON artifacts · Windows & Ubuntu 24.04</sub>
</p>

<p align="center">
  <a href="https://github.com/duan78/ugen300-lab"><img src="https://img.shields.io/badge/repo-ugen300--lab-blue?logo=github" alt="repo"/></a>
  <a href="https://github.com/duan78/ugen300-lab"><img src="https://img.shields.io/badge/visibility-public-brightgreen" alt="public"/></a>
  <img src="https://img.shields.io/badge/NPU-Hailo--10H-8A2BE2" alt="Hailo-10H"/>
  <img src="https://img.shields.io/badge/40_TOPS-INT4-8A2BE2" alt="40 TOPS INT4"/>
  <img src="https://img.shields.io/badge/HailoRT-5.5.0_(rebuilt_binding)-8A2BE2" alt="HailoRT 5.5.0 rebuilt"/>
  <img src="https://img.shields.io/badge/edge-AI_on_USB_2.5W-8A2BE2" alt="bus-powered"/>
  <img src="https://img.shields.io/badge/bench-510_JSON_results-orange" alt="510 results"/>
  <img src="https://img.shields.io/badge/tests-328_passing-green" alt="328 tests"/>
</p>

<p align="center"><sub>
Current status, canonical counts &amp; active backlog: <a href="docs/STATUS.md"><b><code>docs/STATUS.md</code></b></a> ·
</sub></p>

<p align="center"><sub>
<b>Why not stock Hailo?</b> Stock stops at raw HEFs and a basic LLM wrapper — with frozen GIL transfers, 387 MB RAM spikes on KV load, no <code>abort()</code>, per-frame DMA allocations, and silent native crashes. <b>ugen300-lab</b> fixes the binding itself, eliminates PyTorch from every hot path, and ships measured, reproducible speedups.
</sub></p>

---

## TL;DR — Why developers pick `ugen300-lab` over stock

The ASUS UGen300 USB dongle packs a **Hailo-10H NPU (40 TOPS INT4, 8 GB LPDDR4X, 2.5 W bus-powered)**.
This repo ships **a custom-rebuilt `pyhailort 5.5.0` binding, a production OpenAI-compatible server, and 510 on-device benchmark artifacts** (Windows 11 + Ubuntu 24.04):

| 🏆 Headline result (measured on the module) | Value | Evidence |
|---|---|---|
| Model zoo coverage | **231 zoo + 25 vision + 16 GenAI + 9 community HEFs (281 total)** · **510 JSON** results | `bench/results/` |
| **Rebuilt `pyhailort` vision loop (DMA pool + `run_sync`)** | **`×4.3`** sync control (`9 → 39 runs / 0.6 s`) · **`+9.6 %`** `scrfd_10g` async8 (`195.3 → 214.0 fps`) | `gil_genai.json` · [`PYHAILORT-5.5.0-DEEP-AUDIT.md`](docs/PYHAILORT-5.5.0-DEEP-AUDIT.md) |
| **Rebuilt `pyhailort` KV context save / load** | LLM **`720 → 304–352 ms` / `923 → 296–313 ms`** (−58 %/−68 %, **0 MB** conversion spike) · VLM **`262 / 236 ms` (`0.0 MB` load peak)** | `gil_genai.json` · `validate_rebuilt_wheel.py` |
| **Parallel GenAI ∥ Vision IPC (`O1` + Lots H–K)** | **`43.0 ms` median** (`yolov8n` raw `image/png` + HTTP/1.1 keep-alive during LLM stream, **−17 %** vs `51.6 ms`) · **`0` errors** · **live telemetry** (`100 → 91.7 %` NNC, `37.4–37.7 °C`) | [`UGEN300-FULL-AUDIT.md`](docs/UGEN300-FULL-AUDIT.md) · `ac36352` |
| **GIL-free streaming, telemetry & callbacks** | `next_token` **`~25 % → 182–197 %`** GIL free · `query_performance_stats` **`20.7 % → 103.0 %`** · callback `TypeError` fixed (`0xC0000409`) | [`PYHAILORT-5.5.0-DEEP-AUDIT.md`](docs/PYHAILORT-5.5.0-DEEP-AUDIT.md) |
| **Mid-stream abort / barge-in** | **`25.32 s → 1.82 s` (−92.8 %)**, KV intact — stock Python binding has **no `abort()`** | `native_abort.json` |
| **Repeated system-prompt TTFT (recalibrated auto-prefix KV)** | **`695 → 340 ms` (`2.04×`)**; engages from **`450 / 600 / 600` chars** (was `1500 / 1200 / 1200`) | `auto_prefix_kv.json` · `auto_prefix_kv_calibration.json` |
| **Server wall-clock vs `hailo-ollama 0.5.1`** | Llama-1B cold **`12.8 s` vs `19.5 s`** (**`×1.5`**), Qwen2.5-1.5B **`18.5 s` vs `26.7 s`** (**`×1.4`**) | `vs_hailo_ollama_*.json` |
| **STT EN+FR (adaptive routing, zero-PyTorch)** | Whisper-Small **`24.0× RT`** (WER `9.7 %`) · Whisper-Large-v3-Turbo **`15.5× RT`** (WER `7.1 %`) | `stt_server_auto_small.json` · `stt_server_auto_turbo.json` |
| **Embeddings & Reranker (zero-PyTorch, native `UINT8`)** | MiniLM **`246.9 ch/s`** (`×15+` vs host PyTorch) · Reranker **`async8 + UINT8` `25.0 ms/doc`** (**`×1.44`** vs sync `f32`, `0.4 s` load) | `unlock_embed_zero_pt.json` · `rerank_async_unlock.json` |
| **OCR invoice** | **`246 ms` warm** — full-canvas v6 detection, **`×8.7`** vs sync-FLOAT32 | `ocr_full_det.json` |
| **Multimodal text→image search (SigLIP-2)** | Both towers on NPU: **top-1 `100 %` / top-5 `100 %`**, zero PyTorch | `siglip2_multimodal_search.json` |
| **12 min mixed-load endurance (LLM + Vision + STT)** | **459 requests, 0 errors, 0 disconnects, 600 MHz constant, 41.6 °C flat** | `thermal_endurance_600mhz.json` |
| **CI & stability** | **`328/328` unit tests passing** (`skipped=2`, `MOCKUGEN=1`), **14/14** rebuilt-wheel checks, **0 `ResourceWarning`**, **0 `BufferError`** | `tests/` · `validate_rebuilt_wheel.py` · [`docs/STATUS.md`](docs/STATUS.md) |

> Everything below was **measured on the module itself** unless marked **[H] host-only**.

---

## 🆚 What makes `ugen300` different from stock Hailo

Stock Hailo gives you the driver/runtime (HailoRT), a model zoo of precompiled HEFs, and `hailo-ollama` for basic LLM serving. What stock does **not** give you: a multimodal OpenAI server, speech pipelines, RAG, search, a binding you can interrupt, any stability tooling, or honest numbers for the USB form factor. This repo closes that gap — every gain below is **measured on the module** with the result JSON named.

### 1. Raw performance vs the stock stacks

| Workload | Stock path (measured) | **`ugen300`** | Gain | Result file |
|---|---|---|---|---|
| **LLM serving (wall-clock)** | `hailo-ollama 0.5.1`: Llama-1B cold `19.45 s`, Qwen2.5-1.5B cold `26.73 s` | OpenAI server: cold `12.77 s` / `18.53 s`, TTFT `354/377 ms`, 10.3 tok/s | **×1.5 faster cold start** | `vs_hailo_ollama_ollama.json` vs `vs_hailo_ollama_ugen300.json` |
| **Whisper-Small STT (EN+FR)** | HF/PyTorch decode hybrid: `3.4–4.9× RT`, WER FR 11–21 % | split pipeline: NPU `b00_05` + ORT INT8 tail + CTranslate2, **`25.0× RT`** best / **`24.0× RT`** adaptive default, WER `9.7 %` mean — **0 PyTorch in the hot path** | **×5–7** | `stt_server_npu_ort_ct2.json` · `stt_server_auto_small.json` |
| **Whisper-Large-v3-Turbo STT** | PyTorch-tail hybrid `3.0–4.2× RT` (community chunked HEFs) | NPU `b00_15` + ORT INT8 `b16–31` + CT2: **`15.5× RT` auto**, WER `7.07 %` mean, short clips batch-routed; host tails tuned (ORT `intra_op=8`, **−16 %** tail time) | **×3.7** | `stt_server_auto_turbo.json` · `host_stt_threads.json` |
| **RAG embeddings** | PyTorch/transformers on host: `13–16 chunks/s`, ~10 s init | NPU + npz tables, native UINT8: **`246.9 chunks/s`** (`×1.35` over FLOAT32, cos 1.0), `0.70 s` load — depth sweep **proves the ceiling** (flat 246–248 ch/s from depth 4 to 64) | **×15+** | `unlock_embed_zero_pt.json` · `embed_depth_sweep.json` |
| **Reranker** | HF torch load `6.9 s`, sync `f32` `35.9 ms/doc` | zero-PyTorch NPU body, **`0.4 s` load (`17×`)**, **`async8 + UINT8` `25.0 ms/doc` (`×1.44`**, bit-identical scores), preloaded first `/v1/rerank` **`163 ms`** | **×17 load, ×1.44 throughput** | `rerank_async_unlock.json` · `rerank_preload.json` |
| **OCR pipeline** | sync FLOAT32: `2 132 ms`/invoice | async + native UINT8 I/O: `967 ms`; **full-canvas v6 det: `246 ms` warm (`×4.0` vs tiled, 24 vs 17 regions)** | **×8.7 total** | `ocr_async_unlock.json` · `ocr_full_det.json` |
| **KV context save / load** | stock binding: `720 ms` / `923 ms` **with the interpreter frozen** and a `list(blob)` conversion peaking at **387 MB** for a 48 MB blob | rebuilt binding (`py::buffer` + GIL released + `py::bytes`): **`304–352 ms` / `296–313 ms`**, interpreter free, RAM spike gone; KV hits **`−655 ms`** end-to-end | **−58 %/−68 %** | `gil_genai.json` · `kv_deferred_build.json` |
| **Repeated system-prompt TTFT** | full re-prefill every request (`695 ms` TTFT) | **recalibrated auto-prefix** (**`450 / 600 / 600`** chars after G3+G1): TTFT **`340 ms` (`2.04×`)**; **deferred snapshot build** between requests: 2nd sighting **`−2.0 s`**, `UGEN_KV_DEFER=0` restores legacy | **×2.04 TTFT, −2.0 s** | `auto_prefix_kv.json` · `auto_prefix_kv_calibration.json` |
| **KV snapshot reload (long context)** | cold prefill: Qwen3-4B `19.90 s`, Llama-1B `4.69 s` | save/load_context + `KVCacheStore` (RAM + optional disk store / mmap) + the fast binding: **`5.38 s` / `1.49 s`** | **×3.2–3.7** | `kv_snapshot_llama32_1b.json` |
| **Image upscale (SPANF ×4, HTTP e2e)** | PNG base64 response: `262.6 ms`, 5.07 MB | `out_format=jpeg`: **`153.1 ms`, 0.74 MB** (NPU infer itself: 109.6 ms) | **×1.7 e2e, −85 % payload** | `upscale_http.json` |
| **VLM follow-up question** | re-encode the image every turn (`1 463 ms` TTFT) | hot-image KV reuse: **`627 ms`** | **×2.35** | `vlm_embeddings_cache.json` |
| **Vision hot loop** | sync API: yolov8s `52.9 fps`, squeezenet `570 fps` | async16 + pooled bindings: **`163.2 fps` / `1 358 fps`** | **×2.4–4.5** | `unlock_clock_sweep.json` · `async_pipeline.json` |
| **Vision serving, multi-process** | one process owns the module (Windows rule) | `ugen300.vision_shard` ×N on Linux (`group_id=SHARED`): K=1 serves **20.9 fps e2e HTTP** on Windows; Linux table on the box (M3 measured **×2.8 cumulative at K=4**) | up to **×2.8** aggregate | `vision_sharded.json` |

### 2. The rebuilt `pyhailort` binding — what stock cannot do

The stock `pyhailort 5.5.0` wheel is rebuilt from public sources (MSVC 14.29 + pybind11 2.13,
procedure in [`docs/HAILORT-5.5.0-UPGRADE.md`](docs/HAILORT-5.5.0-UPGRADE.md), full audit in
[`docs/PYHAILORT-5.5.0-DEEP-AUDIT.md`](docs/PYHAILORT-5.5.0-DEEP-AUDIT.md), reproducible patch in
[`docs/patches/pyhailort-5.5.0-ugen300.patch`](docs/patches/pyhailort-5.5.0-ugen300.patch) + Linux script
[`scripts/linux/build_pyhailort_wheel.sh`](scripts/linux/build_pyhailort_wheel.sh)); validated **14/14** in a
clean venv (`_dl/hailort-550/testvenv`) before touching `.venv`:

| Patch | Stock behaviour | **Rebuilt binding** | Measured |
|---|---|---|---|
| **P1 + P2** `DmaBufferPool` + direct `run_sync` | per-frame `VirtualAlloc`/`VirtualFree` DMA bounce + `run()` routed through `run_async()` + `Event` + callback thread | reusable DMA pool + direct sync fast path + `callback=None` bypass (**P3**) | control `run()` **`9 → 39 runs / 0.6 s` (`×4.3`)** · `scrfd_10g` async8 **`195.3 → 214.0 fps` (`+9.6 %`)** |
| **P4** GIL released across blocking calls | `0` `gil_scoped_release` in `device_api`, `llm_api`, `vlm_api`, `speech2text_api` | released on `query_performance_stats`, `Device` controls, `LLM`/`VLM` `save`/`load`/`clear`/`create`/`generate()`/`read_all`/`abort`, `Speech2Text`, `VDevice` | `query_performance_stats` **`20.7 % → 103.0 %`** GIL free · `save`/`load` **`~200 %`** |
| **R1–R6** Memory & callback safety | Python exception in `execute_callbacks()` → `std::terminate()` (`0xC0000409`); no `c_style` / post-`release()` checks; scalar `delete` in `OutputVStream::recv` | `try/catch` + `SignalGuard`, mutex + `is_alive` in `CallbacksQueue`, `c_style`/`strides`/`length` guards, `VALIDATE_NOT_NULL`, GIL-safe notifications, `BufferPtr` capsule | bad callback **survives with traceback** · post-`release()` throws `HailoRTStatusException` (no `0xC0000005`) |
| `abort()` (N2) | **absent** — barge-in means draining the whole generation | exposed on `LLMGeneratorCompletion`, wired to `POST /v1/abort` + Web UI Stop + SSE disconnect kill | **`25.32 s → 1.82 s` (−92.8 %)**, KV intact (`native_abort.json`) |
| **G3** `load_context(py::buffer)` | wrapper calls `list(blob)`: **50.7 M Python ints, 387 MB peak** (LLM) / ~1.4 GB (VLM) | MemoryView straight off `bytes` (LLM **and** VLM); `list` now **rejected** (`TypeError`) | LLM **`923 → 296–313 ms`** · VLM **`236 ms` (`0.0 MB` peak)** |
| **`save_context` → `py::bytes`** | `std::vector` → 50M-element list → `bytes` | direct `py::bytes` from `BufferPtr` (zero intermediate vector) | LLM **`720 → 304–352 ms`** · VLM **`262 ms` (1× blob peak)** |
| **L1 / L2 / L3** API polish | `VLM.generate_from_embeddings` unbound; `2×` timeout in `wait()`; `read_all` required `timeout_ms` | all fixed & exposed | verified on metal |
| **P10** GIL-free streaming (`next_token`) | every `read()` holds the GIL for the whole USB wait per token → interpreter **`~25 %`** free while generating | status + read fused into one call, native reads in **≤ 25 ms slices** under one GIL release, `abort()` mutex-serialised against the slices + bounded drain — a naive GIL release **races inside libhailort** (probe caught it 1/8: status stuck at `GENERATING`, LLM dead) | **`~25 % → ~195 %`** GIL free · **100/100** read‖abort cycles green, LLM healthy |
| **L6** silicon-latency counter | never bound | `_set_hw_latency_measurement_flags(MEASURE)` + `_get_hw_latency_measurement_ms()` → exact NPU vs USB/host split per HEF (cumulative since `configure()`: isolate a phase by difference) | `yolov8n` 15.28 ms sync = **2.43 ms silicon + 12.9 ms USB/host (84 %)** |
| **P5** zero-copy DMA arrays (`create_dma_array`) | every `set_buffer` bounces through a per-call aligned DMA buffer | page-aligned + page-padded numpy array owned by a hailo DMA `Buffer` (capsule), bound as is | **NEUTRAL on throughput** (the vision sync path is USB-protocol-bound, see L6) · RAM **`2× → 1×`** · bit-identical |
| **P7** AVX2 quantize / dequantize | numpy `*` `+` `rint` `clip` chains per frame | `_pyhailort.quantize_f32_to_u8/u16`, `dequantize_u8/u16_to_f32` (`out=`, scalar fallback, runtime cpuid check) | **bit-identical** · quantize **`297 → 9.4 µs` (`×32`)** · dequantize kernel **`77 → 9.9 µs` (`×7.8`)** (allocation of the output dominates the public call: `×2.0` → `out=` reuse) |
| **P6** verdict: no C++ `run_pipeline` | — | measured, not needed: the Python sliding window is device/USB-bound; the native one-call batch8 is **slower** (`−12…−28 %`, batch barrier) and never completes on 8 × 12.6 MB outputs | `pyhailort_phase2.json` |
| **L5** KV-cache API of `ConfiguredInferModel` on USB | only `update_cache_offset` bound | `init_cache` / `get_cache_buffers` / `update_cache_buffer` bound — **and measured**: `update_cache_offset` + `init_cache` work; `get_cache_buffers()` is **refused by the firmware** (`HAILO_COMMUNICATION_CLOSED`) and leaves the model unusable → bound with a warning, never call it on the UGen300 | `kv_cache_buffers_probe.json` |
| **P8** `save_context_buffer()` | `save_context()` copies the 48 MB blob into `py::bytes` | read-only uint8 view over the `BufferPtr` (capsule), accepted by `load_context()` | **`0.00 MB`** peak vs a 48 MB copy |
| **R7–R10** hardening (Lots D–G) | NMS decode unbounded; 9 `LLM`/`VLM` methods deref after `release()`; `ActivatedApp.__enter__` null deref under the scheduler; session `read(size)` unbounded | bounds-checked NMS (`ValueError`), status `6` raised, `__enter__` → `None`, 1 GiB cap + `nogil` | unit-tested + validator 14/14 |
| **C1–C3** post-Phase 3 fixes | final token dropped when `generation_status` flipped after `read()`; double `gil_scoped_release` in `session_api` / `network_group_api`; GCC `_xgetbv` failure without `-mxsave` | token returned before `!generating`, GIL released only around SDK I/O (`write_cache_buffer` zero-copy `py::buffer`), `__builtin_cpu_supports("avx2")` on GCC/Clang | `1-tok=2`, **`iter == read_all`** (`148/148`), Linux build script ready ([`UGEN300-FULL-AUDIT.md`](docs/UGEN300-FULL-AUDIT.md)) |

### 3. Capabilities stock Hailo doesn't ship

| Capability | Stock | **`ugen300`** |
|---|---|---|
| OpenAI-compatible server | none (hailo-ollama = generate only, zero duration metrics in 0.5.1) | HTTP/1.1 keep-alive + live multiplexed `/v1/telemetry`: `/v1/chat/completions` (+stream, `top_p`/`top_k`/`frequency_penalty`, tools, seed, JSON mode, `enable_thinking`, real SSE `VLMEngine.stream()`), `/v1/completions`, `/v1/tokenize`, `/v1/embeddings`, `/v1/multimodal/embed` (SigLIP-2 768-D), `/v1/rerank`, `/v1/audio/transcriptions` & `/v1/audio/translations` (`npu-genai` `Whisper-{Tiny..Medium}.hef`, `npu-ct2`/`npu-turbo-ct2`, `SRT`/`VTT`/`verbose_json`), `/v1/vision/infer` (raw `image/*` upload, 11 tasks, OCR v6 det+rec + CTC, presets `denoise`/`lowlight`/`upscale_x2`/`upscale_x4`), `GET /v1/vision/tasks`, `/v1/vlm/analyze` + `/v1/vlm/followup` (multi-image KV cache), `/v1/clock`, `/v1/swap`, `/v1/abort`, `/metrics`, `/v1/ws/live` (binary `opcode=2`, VLM/embed/rerank/multimodal/STT), Web UI (`<think>`, image upload, NNC clock) — see [API & CLI reference](#api--cli-reference) & [`docs/STATUS.md`](docs/STATUS.md) |
| Zero-copy host↔worker IPC | base64 JSON (25 MB payload ≈ 210 ms) | single-writer shared-memory arena: **`4.0 ms` (−98 %)**; flattened-buffer `put()` (×7.2 on a 4K frame) + `get_array()` zero-copy views, single-release ownership, attach-side `resource_tracker` fix (`ipc.py`) |
| Text→image search | none | `ugen300.multimodal.SigLIP2Embedder` (both towers on NPU, `dma_array` + AVX2 `quantize_f32_to_u16`): image 64.4 fps, text 29 ms/query, **top-1 100 %** (`siglip2_multimodal_search.json`) |
| Native HailoRT semantics exposed | undocumented/unusable from stock tools | on-device stop tokens, `finish_reason` from `generation_status`, `usage` from context size, NNC clock knob (300/450/600 MHz — 600 is the stock **ceiling**, firmware rejects 610–3000 MHz) |
| HEF tooling | bash-only | `ugen300 inspect <hef>` (zero-OOM v0–v3 inspector), `ugen300 models pull` (fixed URLs + sha256) |
| Adaptive STT routing | one fixed pipeline | `--stt-pipeline auto|on|off`: window-pipelined only where NPU encode is the slow half (turbo, >10 s), single batch encode+decode otherwise — best of both measured |
| Optional supervised serving | none | `scripts/serve_supervised.py`: auto-restart with backoff, non-elevated `hailortcli fw-control reset --reset-type reboot` recovery + whole-tree kill on Ctrl-C — **no elevation, no service install** |

### 4. Stability & robustness vs stock usage

| Failure mode of stock USB usage | Measured on this module | **`ugen300` guard** |
|---|---|---|
| USB crashes/hangs under load | root cause identified: **Windows "USB 3 Link Power Management"** at max power saving (→ `HAILO_COMMUNICATION_CLOSED(62)`, self-rebooting module, wedge until replug) | documented fix (LPM=0 AC+DC), `bench/preflight.py` checks it in 5 s (locale-proof parsing) |
| One process at a time | 2nd process → `HAILO_LIBUSB_FAILURE(98)` | `bench/.LOCK` enforced everywhere |
| Sustained load endurance | 12 min mixed HTTP load (LLM + Vision + STT): **459 req, 0 errors, 600 MHz constant, 41.6 °C flat**; 90 min vision soak: **0.00 % drift, 57.4 °C max** | `thermal_endurance_600mhz.json` · M4 soak |
| CTranslate2 next to the NPU | **CT2 crashes when a VDevice is open in the same process** (verified both load orders) | rule 12 enforced by architecture: encode in the VDevice-owning child, decode in a VDevice-free process; **`tests/test_import_order.py`** (AST) keeps `ort`/`ct2`/`faster_whisper` imports lazy and ordered — a future refactor fails CI instead of segfaulting |
| **Native death = silent exit** | `0xC0000409` / access violations leave **no traceback** | `faulthandler(all_threads)` armed at worker startup: the crash **leaves a thread stack on stderr**; the supervisor maps exit codes to typed causes (`0xC0000409 STATUS_STACK_BUFFER_OVERRUN (abort family)`, `0xC0000005 ACCESS_VIOLATION`, …) in the error payload |
| Worker crash takes the server down | in-process GenAI: `release()` wedges USB | isolated worker + hot-swap by `os._exit(0)` respawn; unknown model → OpenAI 404 **without** killing the worker; stalled generation → watchdog kill + 504 + respawn |
| OOM on big HEFs | idle DRAM misestimated → guards fire late or block valid loads | guard recalibrated to the measured idle ceiling + resident-KV accounting (50.7 MB Llama-1B blobs counted), and the **387 MB conversion spike is gone** (rebuilt binding) |
| Leftover orphans hold the device | TerminateProcess on the server alone leaves worker+STT children holding the module | whole-tree kill (`taskkill /T`) baked into every bench; abort control pipe (Win HANDLE / Linux fd) |
| Host RAM bloat | PyTorch/transformers resident in every path | **zero-PyTorch hot paths** (STT, embeddings, rerank, multimodal search, voice QA — `torch` absent from `sys.modules`, asserted) |
| Planted/shadowed modules in the CWD | workers inherit `sys.path[0]` → a stray `json.py` **is imported** (verified) | every child spawns with **`-P` + explicit PYTHONPATH**; the planted-module witness is no longer imported |
| Wrong KV prefix poisons answers | continuing on a dirty context diverges (5/6 in the needle test) | correctness guard: resident prefix reused only while the device context starts exactly at it; deferred snapshot build runs **between requests** with an inline fallback, `UGEN_KV_DEFER=0` restores legacy |
| Test coverage | none | **328 unit tests** (`skipped=2`, `MOCKUGEN=1`, hardware-free, Win+Linux), **14/14** rebuilt-wheel checks, **0 `ResourceWarning`**, **0 `BufferError`**, README & status numbers auto-checked by `bench/check_readme_numbers.py` |

### 5. Head-to-head: `ugen300 serve` vs `hailo-ollama 0.5.1` (same module, same HEFs)

| Model | Stack | Cold wall | Warm wall | TTFT | tok/s | RAM |
|---|---|---|---|---|---|---|
| Llama-3.2-1B | hailo-ollama | `19.45 s` | `12.91 s` | not reported | not reported | — |
| Llama-3.2-1B | **ugen300** | **`12.77 s`** | **`12.77 s`** | **`354 ms`** | **`10.3`** | 1 246 MB |
| Qwen2.5-1.5B | hailo-ollama | `26.73 s` | — | not reported | not reported | — |
| Qwen2.5-1.5B | **ugen300** | **`18.53 s`** | `18.52 s` | **`377 ms`** | `7.1` | — |

> ollama 0.5.1's `/api/generate` returns zero duration fields on this stack — wall-clock only comparison, EOS-bound token counts. Source: `vs_hailo_ollama_*.json`.

```bash
pip install -e . --no-deps
ugen300 doctor                                            # live SoC RAM / temp / NNC clock
ugen300 inspect models/genai/Llama3.2-1B-Instruct.hef     # zero-OOM HEF v3 inspector
ugen300 serve --model Llama3.2-1B-Instruct --port 8470 --kv-dir _tmp/kv_cache
```

### Proven walls — measured so nobody wastes time again

| Attempt | Verdict | Evidence |
|---|---|---|
| Faster LLM decode from the host | **device-bound**: 99.4 ms/token p50 (p99 101), zero drift, host CPU 0.4–1.1 % | `llm_decode_profile.json` |
| Freeing the GIL to speed up `abort()` | **no effect**: 201.0 ms direct = 201.1 ms threaded — the 200 ms is firmware/USB | `abort_latency_decomposed.json` |
| Async depth beyond 8–16 (vision) / 8 (embedder) | flat: embedder **246–248 ch/s from depth 4 to 64**; vision plateaus at depth 8–16 | `embed_depth_sweep.json` · `async_pipeline.json` |
| Interleaving Parakeet TDT decoder chains | **compute-bound**: 2-chain interleave saves 2.5 % (884 vs 907 ms), tokens identical → the 12.7× ceiling is real | `parakeet_tdt_interleave.json` |
| Batched reranker HEF (b8/b4) | **DFC 5.5.0 parser crash** (`fused_standalone_ew_add`), reproducible on clean exports | `docs/UGEN300-AUDIT-5.md` |
| In-place hot-swap via `LLM::set_model` | **does not exist**: `set_model` is a `LLMParams` constructor setter, not an `LLM` method — respawn stays the only swap path | `docs/UGEN300-AUDIT-5.md` |
| Removing the `run_async` output memcpy via host DMA | gated by Hailo's open ticket **HRT-15167** ("HW requires output buffers to be mmap-ed") | `infer_model_api.cpp` L296-345 |
| DFC 5.5.0 quantization-grade compile (LLM/Kokoro/Moonshine) | closed with 4+ datapoints (module cos collapses vs its own emulator) | [`FIRMWARE_AND_UNLOCK_ANALYSIS.md`](FIRMWARE_AND_UNLOCK_ANALYSIS.md) |

### Verified HailoRT 5.5.0 semantics the SDK builds on (on module)
- **Stock NNC clock is 600 MHz** and is the firmware ceiling: op points {300, 450, 600}, any higher value rejected (`610…3000 MHz` tried). Clock settings persist across processes.
- **LLM context persists across `generate()` calls** until `clear_context()`; system/tools messages are **rejected on a used context** — the SDK's resident-KV path reloads the exact prefix instead of continuing on a polluted context.
- Generation ends report a status (`LOGICAL_END_OF_GENERATION` / `MAX_TOKENS_REACHED` / `ABORTED`); stop tokens appear in the emitted text — scrubbed server-side.
- `Control.query_performance_stats` works on Windows too; `power_measurement` (13) and throttling-state (16) are unsupported on the USB firmware.
- **ctranslate2 natively crashes in a process with an open VDevice** (both load orders) — hence the split-process STT architecture.
- **onnxruntime must be imported before `hailo_platform`** on Windows (reverse order segfaults every `InferenceSession`) — enforced by `tests/test_import_order.py`.
- Hailo on-chip NMS output via ConfiguredInferModel is a FLAT `n_classes×501` vector (score LAST), decoded by `ugen300/postprocess._decode_flat_hailo_nms`.

---

## Architecture

```
HTTP / SSE / WS (OpenAI-style)
        │
┌───────▼────────┐  JSON-lines + shared-memory arena    ┌──────────────────┐
│  Supervisor     │─────────────────────────────────────▶│  NPU Worker      │
│  (server proc)  │   RGB pre-decode (opt, UGEN_Z2) +    │  LLM/VLM GenAI + │
│  hot-swap,      │   abort control pipe (Win HANDLE /   │  vision engines, │
│  zero-copy put, │    Linux fd), watchdog kill+respawn, │  STT encode,     │
│  JPEG decode    │◀─────────────────────────────────────│  rerank, OCR     │
└───────┬────────┘   faulthandler + typed exit codes    └──────────────────┘
        │ CT2 decode (VDevice-free proc — rule 12)
┌───────▼────────┐
│  STT process    │  CTranslate2 INT8, never opens the module
└────────────────┘   all children spawn with -P + PYTHONPATH (R3)
```

Worker internals: KV deferred snapshot build (background, `UGEN_KV_DEFER=0` = legacy), correctness-guarded
prefix reuse, incremental prefill on exact extensions, hot-image VLM reuse, lazy reranker preload
(`UGEN_PRELOAD_RERANK`).

## API & CLI reference

Full single-page reference & current state: **[`docs/STATUS.md`](docs/STATUS.md)**.

### HTTP & WebSocket routes

| Method | Route | Summary |
|---|---|---|
| `GET` | `/` (`/index.html`) | Built-in Web UI (chat, image upload, live telemetry, NNC clock, `<think>` view) |
| `GET` | `/health` | Liveness & worker health (`status`, `worker_alive`, `recover_count`) |
| `GET` | `/metrics` | Prometheus metrics (`ugen300_queue_depth`, `ugen300_busy`, request counters) |
| `GET` | `/v1/models` | OpenAI-compatible model catalog listing |
| `GET` | `/v1/telemetry` | Live SoC telemetry (temp, NNC clock, DRAM, NPU util, `busy`, `inflight`, `queue_depth`, `worker_alive`) |
| `GET` | `/v1/kv/stats` | KV-cache store statistics (RAM hits/misses/bytes, disk entries) |
| `GET` | `/v1/vision/tasks` | Catalog of the 11 `/v1/vision/infer` tasks and restore/upscale presets |
| `WS` | `/v1/ws/live` | RFC 6455 WebSocket (binary `opcode=2`; alternating `chat`/`vlm`/`vision`/`embed`/`rerank`/`multimodal`/`stt`/`abort`) |
| `POST` | `/v1/chat/completions` | OpenAI chat completions (SSE streaming + non-stream, sampling, `tools`, `seed`, `response_format`, `enable_thinking`, `image_url` VLM) |
| `POST` | `/v1/completions` | OpenAI text completions |
| `POST` | `/v1/tokenize` | Token count for raw `text` or `messages` (256 KiB cap → 413) |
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

### CLI commands (`ugen300`)

| Command | Summary |
|---|---|
| `ugen300 doctor` | Show live SoC telemetry and model counts |
| `ugen300 models` | List discovered `.hef` models (`--kind`, `--limit`) |
| `ugen300 models pull` | Download missing HEFs from `models/manifest.json` with SHA-256 verification |
| `ugen300 models manifest` | (Re)build `models/manifest.json` from local `models/` tree |
| `ugen300 serve` | Start OpenAI-compatible HTTP/SSE/WS server + Web UI (`--model`, `--port`, `--kv-dir`, `--stt-backend`, `--api-key`, `--cors-origin`, `--ipc-arena-mb`) |
| `ugen300 bench-vision` | Benchmark a vision HEF with pooled bindings + async sliding window |
| `ugen300 bench-kv` | Benchmark native `save_context()` / `load_context()` KV speedup |
| `ugen300 inspect` | Zero-OOM HEF v0–v3 binary metadata inspector (no USB device needed) |
| `ugen300 clock` | Set NNC clock frequency (`300` / `450` / `600` MHz) |
| `ugen300 export-embed` | Export HF BERT/E5 static embedding tables to `.npz` |
| `ugen300 recover` | Non-elevated firmware reboot via `hailortcli fw-control reset --reset-type reboot` |
| `ugen300 transcribe` | Transcribe or translate an audio file (`--backend`, `--language`, `--task`, `--format`) |
| `ugen300 vision` | Run a vision task on an image (`--task`, `--hef`, `--preset`, `--score-thresh`, `--embed`) |
| `ugen300 vlm` | Analyze an image with a VLM HEF (`--max-tokens`, `--temperature`, `--stream`) |
| `ugen300 status` | Fetch `GET /v1/telemetry` from a running server (`--server`) |
| `ugen300 swap` | Hot-swap the active model on a running server (`model`, `--lora`, `--server`) |
| `ugen300 abort` | Abort the in-flight generation on a running server (`--server`) |

## What's inside

```
ugen300-lab/
├── ugen300/          # the SDK + OpenAI server (worker, STT split, KV cache, arena IPC, vision shards)
├── bench/            # full benchmark harness (run_all.py, preflight, smoke, predict, …)
│   └── results/      # 510 JSON + REPORT.md, MASTER_UGEN300_REPORT.md,
│                     # FRONTIER_REPORT.md, RECOMMENDATIONS.md (auto Pareto fronts)
├── models/           # zoo_bench/ (231 HEF), vision/ (25), genai/ (16), community/ (9)
├── apps/             # voice_qa.py (VAD → zero-PyTorch STT → LLM), multimodal_search.py (SigLIP-2)
├── custom_models/    # DFC 5.5.0 Docker chain (vision), proto LLM compiler, SigLIP-2 tables,
│                     # chunked Whisper turbo (hybrid + QuaRot blocked-proof)
├── bench/repros/     # LOCAL-ONLY minimal repros of 2 native HailoRT 5.5.0 crashes (do not publish)
├── scripts/          # watchdog.py (auto-restart wedged module), serve_supervised.py, linux/ helpers
├── tests/            # 328 unit tests (MOCKUGEN=1) incl. import-order guard, arena views, full-audit, next-wave, audit-5/6/7/8 & rebuilt-binding acceptance
├── repos/            # cloned ASUS ugen300-demos
├── notes/            # archives: status docs + reports/
├── MODEL_INVENTORY.md# full inventory incl. broken / hailo-8-only community HEFs
├── docs/             # STATUS.md (current state), deep audits (PYHAILORT-5.5.0-DEEP-AUDIT, UGEN300-FULL-AUDIT, UGEN300-AUDIT-5..8), patches & guides
└── JOURNAL.md        # full timeline of experiments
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

**HailoRT 5.5.0 officiel requis** — le dernier package Linux public ASUS (5.3.0) ne charge pas les gros HEF GenAI (`HAILO_HEF_FILE_CORRUPTED(91)` / `HAILO_TIMEOUT(4)`). Procédures validées : [docs/HAILORT-5.5.0-UPGRADE.md](docs/HAILORT-5.5.0-UPGRADE.md) (stack 5.5.0 + rebuilt binding) · [docs/UBUNTU.md](docs/UBUNTU.md) (base). TL;DR :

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
`recover_ugen300.sh` (reset USB logiciel `usbreset`), `watchdog.sh`, `usb_autosuspend_off.sh`, règle udev
`99-hailo-ugen300.rules`. Linux specifics measured on the box: multi-process `group_id=SHARED` works
(×2.8 cumulative vision fps at 4 processes), USB link 10 Gbps confirmed, host CPU steps 20–30 % slower
than Windows on STT — tune with `UGEN_ORT_THREADS` (8 is the measured Windows optimum).

## Ubuntu campaign — parity with Windows (19/12/2026)

The full benchmark campaign was replayed on an Ubuntu 24.04 machine (NucBox M7 Ultra, 12 GB RAM) under **HailoRT 5.5.0 + pyhailort 5.5.0**, same HEFs, same methodology as the Windows runs:

| Metric | Result |
|---|---|
| Vision/zoo models measured on both OS | **249** — 223/249 within 5 %, **247/249 within 10 %**, mean \|diff\| **2.2 %** (fps_sync) |
| LLM decode throughput (10 models) | within **1 %** of Windows (e.g. Qwen3-4B: 2.12 vs 2.13 tok/s) |
| LLM French scores | often **exact** (Qwen3-4B: 0.8824 on both OS) |
| Integration Tool 5.5.0 (hardware tests) | **DDR test PASS** · **inference difference PASS** |
| 5.3.0 → 5.5.0 bonus | the post-GenAI module « wedge » **disappears** |

Full parity table: [docs/VISION-5.5.0-RERUN.md](docs/VISION-5.5.0-RERUN.md) · upgrade procedure: [docs/HAILORT-5.5.0-UPGRADE.md](docs/HAILORT-5.5.0-UPGRADE.md).

**Known Linux limitations:** 3 HPP post-process HEFs (`yolov5n/s/m_seg_hpp`) are rejected at configure — `yolov5n_seg_hpp` runs on Windows; `efficientformer_l1.hef` is defective everywhere.

## Measured on the module — full results table

| Use case | Model / method | Measured perf |
|---|---|---|
| Sync vision | YOLOv8s | 19 ms, 52 img/s (130 in batches of 8) |
| **Async vision pipeline** | any light .hef | **2.4–4.5× sync** — `async_pipeline.json` |
| Multi-stream | async queue q16 | squeezenet 589→1 371 img/s (batch 8), 1 501 (batch 16) |
| Detection accuracy | YOLOv8m / YOLOv11m | 49–50 mAP, 26–27 ms |
| Pose | YOLOv8s pose | 31 ms, 33 img/s |
| OCR | PaddleOCR v6 det full-canvas (544×960 native, zoo) + v5 rec UINT8 | **246 ms/invoice warm (×4.0 vs the tiled v5 det, 24 vs 17 regions)**; legacy tiled mode kept (`ocr_det=tiled`) |
| Multi-process vision serving | `python -m ugen300.vision_shard` ×N (Linux SHARED) | K=1 20.9 fps e2e HTTP (Windows); Linux table on the box (M3: ×2.8 cumulative at K=4) |
| Upscale | SPANF ×4 (512→2048) | 109.6 ms infer, 15 fps async4; HTTP e2e **153 ms** in JPEG |
| Depth | Depth Anything v2 small | 58 img/s (224×224) |
| Text embeddings (RAG) | all-MiniLM-L6-v2, native UINT8 | **247 chunks/s NPU** (+36 % vs FLOAT32, cos 1.0); custom e5-small cos 0.9886 |
| **Multimodal search** | SigLIP-2 b/32-256, both towers on NPU | **top-1 100 %**, image 64.4 fps, text 29 ms/query |
| LLM speed | Llama 3.2 1B | 10.3 tok/s, first token 0.35 s; French 44 %; decode **device-bound** (99.4 ms/token p50, host CPU 0.4–1.1 %) |
| LLM KV context | rebuilt binding + deferred build | **save `304–352 ms` / load `296–313 ms`** (−58 %/−68 % vs stock binding path), hits **−655 ms**, RAM spike −387 MB |
| LLM French compromise | Gemma4-E2B | 5.8 tok/s; French 59 % |
| LLM French quality | Qwen3-4B | French 88 %; 2.1 tok/s; strict JSON 6/6 |
| VLM | Qwen3-VL-2B / 4B | TTFT 1.5 s, 5 tok/s; 4B = 100 % OCR/charts/counting; follow-up TTFT **627 ms** |
| **STT English** | **Parakeet TDT 0.6B (6 community HEFs)** | **9–11× RT, WER 0–2.6 %** (decoder proven compute-bound — 12.7× is the ceiling) |
| **STT EN+FR served** | Whisper-Small zero-PyTorch split | **24.0× RT (WER 9.7 %)** adaptive / 25.0× best |
| **STT EN+FR served (large)** | Whisper-large-v3-turbo zero-PyTorch split | **15.5× RT (WER 7.1 %)** auto-routed |
| VAD before STT | pure energy (numpy) | ~free (0.012 s), WER 27.1 % vs 31.1 % without |
| RAG 100 % NPU | MiniLM/e5 + reranker + Qwen3-4B | on French technical corpus **plain BM25 wins NDCG@5 0.474** |
| **Voice E2E** | `apps/voice_qa.py` (zero-PyTorch) | 30 s audio → transcript + LLM answer, WER 8.7 % (en_30s) |
| LLM+vision coexistence | GenAI + yolov8s parallel | LLM 9.9 tok/s full speed, vision 0.6 img/s → **alternate, don't parallelize** |
| **Endurance** | 12 min mixed HTTP (chat + upscale + STT) | **459 req, 0 err, 600 MHz, 41.6 °C flat** |
| Thermal | 15 min soak yolov8n | stable ~220 img/s, 46→50 °C (no throttling; ~75 °C threshold) |
| Power | bus-powered | 2.5 W typ (16 TOPS/W INT4) |

**Measured laws:** tok/s ≈ 15.4 GB/s ÷ .hef size (LPDDR4X 17 GB/s peak, MAPE 18.7 %, `bench/predict.py`) ·
USB adds 12–25 ms/sync call (cacheable in async/batch) · GenAI context capped at 2 048 tokens in official .hef ·
ceiling ≈ 3 B params INT4 / 8 GB DRAM (~6.8 GB usable).

## Runtime rules verified on HailoRT 5.5.0 over USB

- **One process only** on the module (2nd → `HAILO_LIBUSB_FAILURE(98)`) → `bench/.LOCK` enforces it; Linux `group_id=SHARED` lifts this for vision shards.
- **One LLM/VLM per VDevice** (2nd GenAI → error 6), but **1 GenAI + 1 STT + N vision models coexist** (Qwen3-4B + Whisper-Medium: `7 045 / 7 408 MB` measured).
- Async vision: `wait_for_async_ready()` before each `run_async` + `completion_info=` callback — otherwise the module wedges.
- USB context-switch table ≈ 64 contexts; multi-context HEFs count against it (Gemma-4 multi-chunk needs ~118 → **PCIe-only**).

## If the module stops responding

Check first the Windows **"USB 3 link power management"** setting (max power saving caused the hangs; keep 0 on AC + battery):

```bat
powercfg /q SCHEME_CURRENT 2a737441-1930-4402-8d77-b2bebba308a3 d4e98f31-5ffe-4ce1-be31-1b38b384c009
pnputil /restart-device "USB\VID_0B05&PID_1D6F\HRT-USB-001"   REM admin, ~5 s, no unplug
```

The `pnputil` restart is automated by `scripts/watchdog.py` (non-elevated `hailortcli fw-control reset --reset-type reboot` first, OS fallback after); `hailo_usb_service` must stay Automatic
(it loads firmware at each plug). `bench/preflight.py --probe` = 5 s health check.
`ugen300 recover` triggers a non-elevated firmware reset directly; `scripts/serve_supervised.py` wraps the server with auto-restart + backoff and clean process-tree teardown on Ctrl-C.

## Compiling your own models (HEF / DFC 5.5.0)

- **Vision**: verified chain in Docker container `ugen300_dfc` — `export_onnx.py` → `make_calib.py` (≥ 1024 images) → `compile_in_docker.sh` → `check_hef.py`. MobileNetV4-Conv-Small: 3.6 MB, 354 img/s. **Pitfall**: without a GPU the DFC silently drops to level 0 (44 % agreement); force `--level 1` → 72 %; levels 2/3 (AdaRound) need a cloud GPU. See `custom_models/README.md`.
- **LLM / VLM / Whisper GenAI**: no public compiler (Hailo forum 19368) — this repo ships a validated **proto-compiler** (`custom_models/llm_compiler/`, cos 0.92–0.93 on SmolLM2-135M, 4k context presets).
- **SigLIP-2 towers without torch**: `custom_models/export_siglip2_tables.py` pulls only the needed tensors from the HuggingFace safetensors over ranged HTTP (interface facts: patch32 repo, Gemma-style tokenizer `pad=0/eos=1`, pad rows = pad-token embedding **without** position — validated at cos 0.97–1.00 vs HF).
- **Whisper large-v3-turbo chunked**: the zero-PyTorch split server above is the fastest validated path (15.5× RT). The 100 % HEF QuaRot path is **proven blocked** on Hailo-10H (cos 0.2, WER 100 %).
- **DFC 5.5.0 compiler wall (documented, repro classes)**: frozen-v4 Kokoro encoder (module cos 0.18 vs the compiler's own emulator 0.84), Keras rank-5 exports (Moonshine) unmappable, per-layer drift with no hidden threshold, level-2 GPU path collapses on-module (0/128) — **4 datapoints posted to the Hailo forum** (`arnaud_boyer`, pending moderation) and detailed in [`FIRMWARE_AND_UNLOCK_ANALYSIS.md`](FIRMWARE_AND_UNLOCK_ANALYSIS.md).

## Install status

Live state, canonical counts/hashes, and active backlog are tracked in **[`docs/STATUS.md`](docs/STATUS.md)** (verified by `bench/check_readme_numbers.py`).

| Item | Status |
|---|---|
| HailoRT 5.5.0 driver + runtime (Windows x64) | installed in `C:\Program Files\HailoRT`; **rebuilt `pyhailort` with `abort()` + G3 fast `load_context` + G1 GIL release + Lots D–G + C1–C3 + B-01/B6-03/B6-04/B6-05 fixes** (`pyd_sha256=b6118e3a…`, wheel `bcecc07a…`, validated **14/14**, see `bench/validate_rebuilt_wheel.py`, patch `docs/patches/pyhailort-5.5.0-ugen300.patch`, Linux script `scripts/linux/build_pyhailort_wheel.sh`) |
| HailoRT 5.5.0 driver + runtime (Ubuntu 24.04 x64) | official debs `hailort_5.5.0` + `hailort-usb-driver_5.5.0`, firmware 5.5.0 flashed |
| Module firmware | 5.5.0 (mandatory ASUS provisioning on a new module) |
| Python packaging (`pyproject.toml`) | `.venv` (3.12); minimal install `pip install -e .`, optional extras `[vision]`, `[embeddings]`, `[stt]`, `[export]`, `[full]` (incl. `torch`/`transformers`), and `[hailo-platform]` (documents the local rebuilt wheel — not on PyPI, kept out of `dependencies` so `pip install` stays portable; build locally via `scripts/linux/build_pyhailort_wheel.sh` or `scripts/windows/build_pyhailort_wheel.bat`) |
| Results | **510 JSON** (Windows + Ubuntu 5.5.0 campaigns, incl. the 2027-01-01/02 perf batches) + aggregated reports in `bench/results/` |
| Tests | **328 unit tests** (`skipped=2`, `MOCKUGEN=1`), **0 `ResourceWarning`**, **0 `BufferError`**, README & status numbers auto-checked (`bench/check_readme_numbers.py`) |
| Docker | persistent `ugen300_dfc` container (DFC 5.5.0) |

## Roadmap

**Current state & active backlog**: **[`docs/STATUS.md`](docs/STATUS.md)** (tracking [`docs/UGEN300-AUDIT-8.md`](docs/UGEN300-AUDIT-8.md)).
Historical audit archives: [`docs/PYHAILORT-5.5.0-DEEP-AUDIT.md`](docs/PYHAILORT-5.5.0-DEEP-AUDIT.md) ·
[`docs/UGEN300-FULL-AUDIT.md`](docs/UGEN300-FULL-AUDIT.md) ·
[`docs/UGEN300-AUDIT-5.md`](docs/UGEN300-AUDIT-5.md) ·
[`docs/UGEN300-AUDIT-6.md`](docs/UGEN300-AUDIT-6.md) ·
[`docs/UGEN300-AUDIT-7.md`](docs/UGEN300-AUDIT-7.md) ·
[`docs/UGEN300-AUDIT-8.md`](docs/UGEN300-AUDIT-8.md).

- **Non-elevated USB recovery**: shipped (`ugen300 recover` / `hailortcli fw-control reset --reset-type reboot`); optional boot-service installers (`scripts/windows/install_service.ps1` / `scripts/linux/ugen300-server.service`) remain opt-in.
- **Box-side validations** (when the module returns to Ubuntu): vision-shard serving table K=1/2/4, `UGEN_ORT_THREADS=8` on the box CPU, `paddle_ocr_v6_small_detection.hef` copy (zoo URL re-download works).
- **External unlocks**: forum reply (4 failures + 4 asks posted, pending moderation) or DFC > 5.5.0 — would reopen Kokoro cos > 0.90, the LLM compile path, batched rerank scoring.
- DeepSeek-R1 strict-JSON retry re-pass (P1) · OCR recognizer upgrade (v5 rec is the remaining quality bottleneck, same DFC chain as the det) · optional predictive KV prefetch (deferred build already covers the main case).
- ASUS demos under Python 3.12 · wattmeter (img/s/W — `power_measurement` unsupported on USB firmware) · watch MODELS.rst / HailoRT / ASUS releases.

## External resources

External projects surveyed 29/12/2026 — what is proven vs open, with links:
**[`docs/EXTERNAL_RESOURCES.md`](docs/EXTERNAL_RESOURCES.md)** (full plan:
[`docs/ROADMAP.md`](docs/ROADMAP.md)).

- **Reliability**: `a96020183/ugen300-watchdog` (child-process isolation) — the pattern behind
  `serve_supervised.py` + `watchdog.py`; `realzombiegeek/ugentop` (stdlib monitor).
- **Detection**: `eulercodes/yolo2hef-detect` — source of the validated on-chip NMS parser.
- **LLM compile**: `l-nmch/hailo-10h-llm-compiler` (DFC 5.3.0) vs our DFC 5.5.0 dissection;
  `hailocs/hailo-whisper` (HEF Whisper tiny/base).
- **Frigate**: `msorenss/hailo-frigate-standalone` is PCIe-only — USB UGen300 plugin still open.

Full details: [AUDIT_APPROFONDI.md](notes/AUDIT_APPROFONDI.md) · [AMELIORATIONS.md](notes/AMELIORATIONS.md) · [JOURNAL.md](JOURNAL.md) · [MODEL_INVENTORY.md](MODEL_INVENTORY.md).

---

<p align="center"><sub>Made for the <b>ASUS UGen300 USB (Hailo-10H)</b> community — module-first: the NPU does the compute, the host just does I/O (minimal host: 4 GB RAM + USB 3.0, e.g. Raspberry Pi 4).</sub></p>
