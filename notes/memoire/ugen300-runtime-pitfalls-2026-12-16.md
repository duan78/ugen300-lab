# UGen300 runtime pitfalls verified on 16/12/2026 (HailoRT 5.5.0, Windows 11, USB)

All measured on the real module; JSON evidence in `bench/results/`.

- **`run_async` callback signature**: pyhailort calls `callback(completion_info=...)` (keyword).
  A `lambda ci: None` raises inside the native thread and **aborts the process silently**
  (exit code 1, no traceback; `faulthandler` shows "Fatal Python error: Aborted").
  Use `lambda completion_info: None` or no callback.
- **Deep async**: call `cm.wait_for_async_ready(timeout_ms, frames_count=1)` before each
  `run_async`; submitting beyond the async queue (`get_async_queue_size()`) without it hung
  yolox_tiny at 64 in flight (30 s timeout, module wedged -> `pnputil` restart). With it,
  sliding-window async gives 2.4–4.5× the sync throughput; plateau reached at depth 4–8
  (`async_pipeline.json`).
- **Multi-process**: impossible on USB/Windows. 2nd process -> `HAILO_LIBUSB_FAILURE(98)`
  whatever `group_id` (UNIQUE or shared). `multi_process_service=True` is rejected on
  Hailo-10H (`HAILO_INVALID_OPERATION(6)`, hailort.log: "the service is needed only on
  Hailo-8/15, Hailo-10H supports multi-process without it"). Good news: the 1st process
  keeps running unharmed (550 fps). => keep ONE process (bench/.LOCK via
  `bench_common.acquire_device_lock()`), or a broker process for multi-app
  (`multiprocess_group_id.json`).
- **GenAI exclusivity**: only one LLM *or* VLM context per VDevice (2nd ->
  `HailoRTStatusException: 6`), but 1 LLM/VLM + 1 Speech2Text + N InferModels coexist
  (`dram_8gb_matrix.json`).
- **Temperature**: `vd.get_physical_devices()[0].control.get_chip_temperature()` works
  (ts0/ts1 °C) — keep a reference to the device list, otherwise "device has been released".
- **`VLM.generate(...)` needs `frames=[]`** for a text-only follow-up turn (TypeError otherwise).
- **USB restart** without admin: `scripts/restart_device.ps1` (`pnputil /restart-device`)
  recovers HAILO_TIMEOUT / COMMUNICATION_CLOSED wedges in ~5 s; `scripts/watchdog.py`
  automates it; `bench/preflight.py --probe` is the 5 s health check.
- **YAMNet as VAD**: features = log(mel64_HTK(|STFT 512/400/160|) + 0.001), decision =
  argmax ∈ speech classes OR Speech logit > 0 (a top-3 rule fires on silence, where Speech
  is 2nd).
