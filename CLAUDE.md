# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repo is

Benchmark lab and toolkit for the **ASUS UGen300 USB AI accelerator** (Hailo-10H NPU, 40 TOPS INT4, 8 GB LPDDR4X, bus-powered). It is an experiment lab, not a library: each `bench/*.py` script is a standalone measurement harness that writes one JSON to `bench/results/`, and the Markdown docs (`README.md`, `JOURNAL.md`, `docs/`) are the primary deliverables alongside the code. Docs and comments are a French/English mix; aggregated reports are mostly French.

Current platform: **Ubuntu 24.04, HailoRT 5.5.0** (merged into `main` on 2026-12-31; `ubuntu-support` no longer diverges). Windows parity was established earlier; see `docs/VISION-5.5.0-RERUN.md`. The module moves between the Ubuntu box and the Windows PC — verify where it is plugged before promising any on-device measurement.

## Commands

```bash
# Tests (stdlib unittest, no NPU required) — the only test suite
python3 -m unittest discover -s tests -v

# Health check before touching the module
scripts/linux/preflight.sh                     # Linux: USB, hailortcli scan, firmware, pyhailort, models
.venv/bin/python bench/preflight.py --probe    # Windows variant (powershell probes) + tiny real inference

# Full benchmark suite (module plugged in)
.venv/bin/python bench/run_all.py              # everything, one model per subprocess
.venv/bin/python bench/run_all.py --only vision|llm|vlm|stt --model <name> --quick

# Zoo sweep: bench_vision.py on every HEF in models/zoo_bench/ lacking a result JSON
.venv/bin/python bench/run_zoo_bench.py

# Single benchmark, direct invocation
.venv/bin/python bench/bench_vision.py models/zoo_bench/<model>.hef --frames 60 --warmup 10
```

Run benches with `.venv/bin/python` from the repo root. `bench/*.py` scripts import `bench_common` from their own directory (`run_all.py` spawns them as subprocesses with `cwd=bench`).

## Device constraints (learned the hard way — do not "fix" these)

The Hailo-10H over USB has unusual failure modes that the code works around deliberately:

- **One host process owns the module.** A second process kills the first (`HAILO_LIBUSB_FAILURE(98)`); `multi_process_service` is rejected on 10H. `bench_common.acquire_device_lock()` enforces this via `bench/.LOCK` (flock/msvcrt). Override only with `UGEN_NO_LOCK=1`.
- **Never release the VDevice.** HailoRT destructors can wedge the module on USB, so every benchmark ends with `bench_common.exit_now()` → `os._exit()`, skipping Python teardown. Objects are pinned in `_KEEP` so GC never collects them mid-run.
- **`get_vdevice()` must pass `VDeviceParams.default()`** (scheduling_algorithm=1, ROUND_ROBIN). The NONE default makes sessions die at open on this device.
- **One GenAI LLM/VLM per VDevice** (a second → error 6), but 1 GenAI + 1 STT + N vision models coexist fine (~6 GB combo measured).
- **Async vision requires** `wait_for_async_ready()` before each `run_async` plus a `completion_info=` callback, or the module wedges.
- **Don't call `hailortcli` from Python code paths** that also drive the device: its clean session close wedges the module (`bench_common.host_info()` deliberately skips it).
- **`HAILO_REQUEST_TIMEOUT_SECONDS=120`** must be set before VDevice creation (large GenAI HEFs take minutes in `configure()`); `bench_common` sets it at import.
- **Recovery when the module hangs**: Linux `scripts/linux/recover_ugen300.sh` (usbreset on `0b05:1d6f`); Windows `pnputil /restart-device` (automated by `scripts/watchdog.py`). Under HailoRT 5.3.0 a GenAI process required a firmware re-flash (`hailo_usb_loader fw-update`, ~3 min) between models — gone under 5.5.0.
- **HailoRT 5.5.0 is mandatory on Linux**: 5.3.0 fails to load large GenAI HEFs (`HAILO_HEF_FILE_CORRUPTED(91)` / `HAILO_TIMEOUT(4)`) despite intact files. pyhailort is not on PyPI — the wheel is built from hailort sources against the deb's `libhailort.so` (procedure: `docs/HAILORT-5.5.0-UPGRADE.md`).
- Known-bad HEF: `efficientformer_l1.hef` crashes the module (USB disconnect, reproducible both OS); `yolov5{n,s,m}_seg_hpp` are rejected at configure on Linux (Windows runs them).
- **HailoRT 5.5.0 GenAI semantics (verified on module 2026-12-31 — build on these, don't rediscover)**: the LLM context persists across `generate()` calls until `clear_context()`; system/tools messages on a used context raise `HAILO_INVALID_OPERATION`; generation ends carry a `generation_status` (`LOGICAL_END_OF_GENERATION`/`MAX_TOKENS_REACHED`/`ABORTED`), a max-tokens cut appends the recovery token as one extra chunk, and stop tokens appear in the emitted text (strip them). `set_stop_tokens` replaces the defaults — re-add `get_stop_tokens()`. `abort()` exists in C++ only, not in the Python binding. `run_async` reports failures ONLY through the callback's `completion_info.exception`; `job.wait()` does not raise.
- **ctranslate2 + open VDevice = native process death** (verified 2026-12-31, Windows, both load orders). Never load a CT2 model in a process that opened the device: host STT runs in the server's dedicated STT process, the in-worker npu-hybrid STT uses the torch decoder (`decoder="hf"`). torch itself coexists fine with GenAI.
- **NNC clock: 600 MHz is stock AND the firmware ceiling.** `get_default_nominal_clock_frequency(NNC)=600`, op points {300, 450, 600}; values above (tried up to 3000) raise `HAILO_INVALID_ARGUMENT` without applying. Settings persist across processes. Use the knob for power saving (300 MHz ≈ −45 % tok/s), never expecting extra speed. LLM decode scales linearly with the clock below 600 MHz.

## Architecture

**SDK layer** (`ugen300/`, installable, `pip install -e .`):
- `device.py` — singleton `UGenDevice`: cross-platform module lock, `VDeviceParams.default()`, `_KEEP` pinning, OOM guard (DRAM estimate per `optimize_memory_on_device`), telemetry, NNC clock knob, `exit_now()`. Honors `MOCKUGEN=1` for hardware-free CI.
- `llm.py` — `LLMEngine`/`VLMEngine`: `optimize_memory_on_device=True` default, correctness-guarded KV prefix cache (resident only while the context starts exactly at the prefix; reload from `KVCacheStore` otherwise — prevents cross-request bleed), incremental prefill for exact multi-turn continuations, native stop tokens, `finish_reason`/usage stats computed in `finally`, `ThinkSplitter`, `StopTokenFilter`, raw-prefix JSON/FIM/R1.
- `server.py` — OpenAI-compatible HTTP/SSE server: Supervisor + isolated worker subprocess; reader-thread IPC with per-line watchdog timeouts (`UGEN_FIRST_TOKEN_TIMEOUT_S`/`UGEN_LINE_STALL_TIMEOUT_S`); unknown model → OpenAI 404 without killing the worker; streamed deltas scrubbed of stop markers; optional `--api-key`/`--cors-origin`; Web dashboard.
- `vision.py` (pooled bindings, async sliding window with error capture), `embeddings.py` (zero-PyTorch NPU embedder), `hef.py` (zero-OOM header inspector), `postprocess.py` (YOLO NMS / CTC / tile blend), `stt.py` (energy VAD + CT2 Whisper decoder), `cli.py` (`ugen300 doctor|models|serve|bench-vision|bench-kv|inspect|clock|export-embed`).

**Harness layer** (`bench/`):
- `bench_common.py` — all shared state: process lock, VDevice singleton with retry, `save(name, rows)` / `fail(name, model, error)` JSON writers, `summarize()` stats, `host_info()`.
- One script per benchmark family: `bench_vision.py`, `bench_llm.py`/`bench_llm_fr.py` (French eval), `bench_vlm.py`, `bench_whisper*.py` (several hybrid NPU+CPU variants), `bench_async_pipeline.py`, `bench_rag_hybrid.py`, `bench_thermal_soak.py`, etc. Each accepts a HEF path and exits via `exit_now()`.
- **One model per process** is the orchestration rule (`run_all.py`, `run_zoo_bench.py`): a large HEF occupies most of the 8 GB device memory and the device is never explicitly released, so the parent spawns a fresh interpreter per model. Model kind is classified by path/name: `models/vision/` → vision; stem contains "whisper" → stt; "-vl" → vlm; else llm.
- Report generators: `build_master_report.py` (MASTER report), `recommend.py` (Pareto fronts / RECOMMENDATIONS), `predict.py` + `fit_scaling.py` (the tok/s ≈ 15.1 GB/s ÷ hef-size scaling law at 600 MHz).

**Results** (`bench/results/`): one JSON per model run (status ok/error), plus aggregated `REPORT.md`, `MASTER_UGEN300_REPORT.md`, `FRONTIER_REPORT.md`, `RECOMMENDATIONS.md`. Old 5.3.0-era results live in `_stale_530era/`. Failures are recorded as result JSONs (`fail()`), never aborting the suite.

**Apps** (`apps/`): `voice_qa.py` — end-to-end pipeline VAD (numpy energy) → hybrid Whisper STT (encoder chunks b00–05 on NPU INT8, b6–11 on CPU FP32) → GenAI LLM. `--host-only` mode runs entirely on CPU (see `HOST_ONLY.md`).

**Custom model compilation** (`custom_models/`): Docker DFC 5.5.0 chain for vision models (`export_onnx.py` → `make_calib.py` ≥1024 calib images → `compile_in_docker.sh` — force `--level 1` without a GPU, level 0 silently drops accuracy); `llm_compiler/` proto-compiler for GenAI (no public Hailo LLM compiler exists); `whisper_turbo/` chunked hybrid; `whisper_fr_finetune/` LoRA. DFC pitfall: accuracy needs `--level 1` minimum; levels 2/3 (AdaRound) require a GPU.

**Multi-chunk KV LLM** (`custom_models/llm_compiler/`): `har_cache_rewrite.py` (per-chunk cache_id offset + net rename in the HAR — DFC numbers ids from 0 in every HEF and the CacheManager collides), `multi_group_kv.py` (resident prefill/tbt groups; `update_cache_offset` is VDevice-global: one call per token on the first chunk only), recipe in `WISHLIST369_RECIPE.md` (ported from wishlist369/gemma4-hailo10h, MIT). 3-block chunks max: the DFC allocator crashes on 6-block groups.

**Long soak** (`bench/bench_soak_power.py`): pins NNC 600 MHz, samples fps/temp/DRAM every 10 s, detects the CMA-degradation signature (monotonic fps fall at flat temperature, forum thread 19218), uses on-chip `power_measurement()` on Linux only (Windows USB firmware returns error 13) for img/s·W.

**Linux helpers** (`scripts/linux/`): `preflight.sh`, `watchdog.sh`, `recover_ugen300.sh`, `usb_autosuspend_off.sh`, udev rules. `tests/test_ugen300_linux.py` validates these scripts (syntax, udev VID:PID `0b05:1d6f`, docs/scripts coherence) — keep scripts and `docs/UBUNTU.md` in sync when editing them.

**Models** (`models/`, gitignored, ~41 GB): `zoo_bench/` (231 HEF), `vision/`, `genai/`, `genai_extra/`, `community/`. A HEF only runs on-device; nothing else (ONNX/safetensors) loads on the NPU.

## Environment notes

- Python 3.12, `.venv` with two dependency profiles in `requirements.txt`: INFERENCE (numpy/opencv/tokenizers — the module does all compute) and TOOLING (+torch/transformers/whisper for host-side export/eval).
- Models, downloads (`_dl/`), clones (`repos/`), `*.bak` and `bench/.LOCK` are gitignored — never commit them.
- Convention to preserve: a benchmark that fails must record an error JSON (`fail()`) instead of crashing the sweep, and result JSONs carry model + host info + `summarize()` stats.
