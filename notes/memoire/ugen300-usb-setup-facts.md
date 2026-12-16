---
name: ugen300-usb-setup-facts
description: ASUS UGen300 USB (Hailo-10H) on Arnaud's Windows PC — crashes were
  caused by Windows "USB 3 Link Power Management"; no persistent firmware
  (hailo_usb_service loads it); GenAI models cannot be self-compiled; where
  Hailo's HEFs live; measured performance laws; API and tooling pitfalls
metadata:
  node_type: memory
  type: project
  originSessionId: sess_eaddaad9-11f7-4350-a270-ce153c8b26ad
---

Workspace `C:\Users\Arnaud\Desktop\ugen300` (bench in `bench/`, HEF models in `models/` — `vision/`, `genai/`, `genai_extra/` —, ASUS demos in `repos/ugen300-demos`, installers in `_dl/`). Installed 2026-12-15, full 26-model bench finished 2026-12-16; extra models and the French/Whisper-scaling probes added the same night (results in `bench/results/REPORT.md` — read that file for numbers, not this memory).

**Crash root cause (found 2026-12-15): Windows power setting "USB 3 Link Power Management" (`d4e98f31-5ffe-4ce1-be31-1b38b384c009`, USB subgroup `2a737441-1930-4402-8d77-b2bebba308a3`) was on "maximum power saving" (index 2).** Set to 0 (AC + DC) it is stable for hours. With it on: "Communication closed" (62) at first inference or HEF upload, module rebooting alone, wedge until replug. Machine = NUCBOX EVO-X2 (AMD USB 3.10 xHCI). USB selective suspend also at 0 (originally 1).
- **Why:** hours were lost on wrong theories (the service, firmware images, a model, the HailoRT version, `hailortcli identify`) that were all consequences of LPM.
- **How to apply:** if the module crashes again, check `powercfg /q SCHEME_CURRENT 2a737441-1930-4402-8d77-b2bebba308a3 d4e98f31-5ffe-4ce1-be31-1b38b384c009` first. Leave LPM off as long as Arnaud uses the module.
- **One process at a time on the module:** two bench processes together gave `HAILO_LIBUSB_FAILURE (98)` to the second and slowed the first. Queue runs with `bench/wait_bench_idle.sh` (no `pgrep` in Git Bash). Never kill processes by matching a pattern that is also in my own command line (I killed my own shell once that way).

**Device facts**
- No persistent firmware: after each plug it shows as `H10-DEV-001` ("UGen300 USB Loader") and the Windows service `hailo_usb_service` uploads the firmware from `C:\Windows\System32\drivers\hailo\hailo10h_usb\`; identity `HRT-USB-001` means firmware is loaded. The service must stay Automatic + running. The ASUS provision `.swu` must be in that folder (backup `...ORIG_5.5.0.swu` beside it). Module firmware build v1.13.0; 5.3.0 Linux tools refuse it. HailoRT 5.5.0 is the latest release (Dec 2026) and works although ASUS documents 5.3.2. UGen300-USB-8G = 8 GB variant.
- `pnputil /restart-device` on the module makes the service reload the firmware without a replug. `hailortcli run`/`benchmark` are unsupported ("use run2").

**Models: what can and cannot be added (verified 2026-12-16)**
- GenAI (LLM, VLM, Whisper) **cannot be self-compiled**: Hailo staff on the forum (thread 19368, May–Jun 2026): "For the time being, our Dataflow Compiler supports only non-GenAI models", no timeline. The community `l-nmch/hailo-10h-llm-compiler` is "highly experimental" and degrades on every real-size model (hidden ≥ 576). `hailocs/hailo-whisper` converts only tiny/base through an old flow.
- Hailo's GenAI supply = 15 HEFs on `https://dev-public.hailo.ai/v5.5.0/blob/<Name>.hef` (list: hailo_model_zoo_genai `docs/MODELS.rst`). No Mistral, no Whisper large/turbo (404). The v5.1.1 release still has `Llama3.2-3B-Instruct.hef` (withdrawn from the list in v5.2.0) — tried in `models/genai_extra/`.
- Vision: 249 pre-compiled hailo10h HEFs on `https://hailo-model-zoo.s3.eu-west-2.amazonaws.com/ModelZoo/Compiled/v5.5.0/hailo10h/<name>.hef` (tables: hailo_model_zoo `docs/public_models/HAILO10H/*.rst`, with PCIe FPS and accuracy; parsed copy in `_dl/genai_docs/mz10h_all.json`; zoo config templates in `custom_models/reference/`). Own vision models are compiled with the Dataflow Compiler, **installed and working since 2026-12-16**: Docker image `hailo_ai_sw_suite_2026-10:1` (DFC 5.5.0, from the Hailo Developer Zone behind Arnaud's login), persistent container `ugen300_dfc` (start: `scripts/wsl_dfc_start.sh` from WSL Ubuntu; it mounts the workspace at `/ugen300`, NOT `/local`, and installs the missing `torchmetrics` with `--no-deps`; run: `scripts/wsl_dfc_exec.sh scripts/dfc/<script>.sh [args]` — args must be inside the `bash -c "..."` string, wsl.exe drops trailing ones). Chain in `custom_models/`: `export_onnx.py` → `make_calib.py` (≥1024 calib images; COCO val2017 in `_downloads/coco_val2017`) → `compile_sdk.py` (SDK: parse, `load_model_script(alls)`, `optimize(calib)`, `compile()`) → `check_hef.py` on the module / `tools/verify_har.py` in the emulator (slow: ~20 min for 128 images on CPU). First model: MobileNetV4-Conv-Small, HEF 3.6 MB, 354 img/s. **Quantization pitfall: without a GPU DFC defaults to optimization level 0 ("accuracy won't be optimized") → only 44 % same-class as the float model; more calibration images change nothing (56/128); `model_optimization_flavor(optimization_level=1)` in the alls (`compile_sdk.py --level 1`) is honored without GPU and gives 89/128.** Levels (mo_config.py): 0 equalization, 1 + bias correction, 2 + fine-tune, 3/4 AdaRound.
- Mistral open weights that would fit 8 GB (Dec 2026): Ministral-3-3B-Instruct-2512 (3.85 B params incl. a 410 M vision tower, Apache-2.0), Ministral-3-8B, Mistral-7B-Instruct-v0.3. Mistral Small 4 is 119 B.
- Arnaud's stated wish (2026-12-16): find the ideal model per category (vision, VLM, LLM, STT) for this card; priorities Whisper large-v3-turbo and Mistral. Only Hailo can produce those → request on the Hailo forum. Also asked (2026-12-16) to publish everything on the private repo `https://github.com/duan78/ugen300` (code, results, notes/memoire, JOURNAL.md; never models, installers, Hailo manuals): push after each step.
- Arnaud's stated wish (2026-12-16): find the ideal model per category (vision, VLM, LLM, STT) for this card; priorities Whisper large-v3-turbo and Mistral. Only Hailo can produce those → request on the Hailo forum.
- Extra findings of 2026-12-16 (numbers in README/REPORT.md): French quality probe ranks Qwen3-4B far above the rest (88 %) vs ≤ 59 % for the 1–2 B models; Whisper-Medium is the only usable one in French (19 % WER) at 1× realtime; projected whisper-large-v3-turbo ≈ 2.6–2.9× realtime; Qwen3-VL-4B (6.5 GB HEF) drops the module's server unless created with `optimize_memory_on_device=True`; the withdrawn `Llama3.2-3B-Instruct` v5.1.1 HEF still loads on 5.5.0 but runs at 2.7 tok/s; YOLO26 brings no speed gain over USB.

**Measured laws (2026-12-16)**
- LLM decode is memory-bound: tok/s ≈ 14 GB/s ÷ HEF size in GB (12–19 on 8 models). Our figures match Hailo's published TPS within ~5%. Prefill ≈ 300 tok/s for 1.5 B models, 61 tok/s for Qwen3-4B.
- On USB a synchronous vision call costs the PCIe time plus 12–25 ms (more with big float32 outputs): light models are USB-bound (yolov8s 52 img/s sync vs 131 img/s in batch 8). Prefer batch ≥ 4 for throughput.
- Hailo's GenAI HEFs are limited to a 2048-token context.
- Whisper metric pitfalls: the French reference texts were written without accents (fold accents before WER); never compute WER for the translate task (output is English); digits vs spelled-out numbers inflate WER.

**Running the bench:** `cd bench; set PATH=C:\Program Files\HailoRT\bin;%PATH%; ..\.venv\Scripts\python run_all.py` (`--only vision|llm|vlm|stt|report`, `--model <substring>`, `--quick`). One process per model, hard exit `os._exit`, 4 s pause between models; a `bench/RESET` flag file enables a reset. Extra probes: `bench_llm_fr.py` (34 French multiple-choice questions), `bench_whisper_scaling.py` (encoder vs decoder cost), `bench_llm.py`, run one after another with `run_extra.sh` / `run_extra2.sh`. `bench_single_session.py` is superseded (still has the `temperature=0` bug).

**API pitfalls (HailoRT 5.5.0 Python)**
- Open `VDevice` with `_pyhailort.VDeviceParams.default()`.
- Multi-output models: `infer_model.output_names`, `infer_model.output(name)`, `bindings.output(name)` (`model.output()` raises "more than one output").
- GenAI `generate()` refuses `temperature=0` → pass `do_sample=False` alone.
- **Llama's chat template needs `content` as a plain string**; the typed list `[{"type":"text","text":...}]` gives `HAILO_INTERNAL_FAILURE (8)`. Other models take the list.
- `Speech2Text` exposes `tokenize` (token counts of a transcript).

**Tooling pitfalls:** `scripts/elev.sh` needed Scheduled Task `UGen300Runner` (deleted after the bench, as was `UGen300NightBench` and the usbipd sharing). `night_bench.ps1` and the reset/flash scripts are leftovers from the wrong theories. Patching files with inline python heredocs corrupts backslash paths → write the block to a file. The GUI `usb_fw_update.exe` is elevated, Computer Use cannot drive it (UIPI). Editing a shell script while bash is running it is unsafe → write a new script.

**Not done:** ASUS demos not tried under Python 3.12 (announced for 3.10); custom-model accuracy still only 70 % at level 1 (level 2 on CPU under test; else GPU / AdaRound); no useful custom model compiled yet. Git pitfall met here: never `git add -f` in this workspace (41 GB of models) — `.gitignore` is a denylist. Doc links in [[ugen300-hailo-doc-sources]]. Working style Arnaud asked for: [[monitor-long-runs-every-5-min]], [[verify-before-promising-unattended]].
