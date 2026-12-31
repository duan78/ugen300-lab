"""
bench_single_session.py - DEPRECATED: use run_all.py (one model per process).

Superseded on 2026-12-31. The in-process release() flow this script relies on contradicts the
"never release the VDevice" rule and it lagged behind the per-family benches (that is where the
old temperature=0 / Llama-typed-content bugs lived — both fixed here 2026-12-31, but the script
remains legacy). Schedulers (night_bench.ps1, on_replug.ps1) now call run_all.py, which also
spawns one interpreter per model, records failures as JSONs, and enforces per-kind timeouts.

Kept only as a fallback; new measurements must go through run_all.py.

Original doc:
On this host the UGen300 wedges whenever a HailoRT session is closed, so running one
process per model needs a physical replug between models. Here the VDevice is opened
once and never closed: every model is loaded, measured, then freed in-process
(ConfiguredInferModel.shutdown() / genai release()) and the next one is loaded.
A failed model is recorded and the run continues. Results: bench/results/*.json and
bench/results/REPORT.md (built by run_all.py).

Usage: python bench_single_session.py [--only vision stt vlm llm] [--model NAME] [--quick]
"""
import argparse
import time
import traceback
from pathlib import Path

import numpy as np

import bench_common as bc

import cv2
import wave

ap = argparse.ArgumentParser()
ap.add_argument("--only", nargs="*", default=["vision", "stt", "vlm", "llm"])
ap.add_argument("--model", help="substring filter on the model file name")
ap.add_argument("--quick", action="store_true")
a = ap.parse_args()

FRAMES = 30 if a.quick else 200
WARMUP = 5 if a.quick else 20
REPEAT = 1 if a.quick else 3
MAX_TOKENS = 64 if a.quick else 256


def record(name, row):
    bc.save(name, [row])


# ----------------------------------------------------------------------------- vision
def bench_vision(hef):
    from hailo_platform import FormatType
    name = hef.stem
    t0 = time.perf_counter()
    model = bc.get_vdevice().create_infer_model(str(hef))
    inp = model.input()
    for fmt in (FormatType.UINT8, FormatType.FLOAT32):
        try:
            inp.set_format_type(fmt)
            break
        except Exception:  # noqa: BLE001
            continue
    out = model.output()
    try:
        out.set_format_type(FormatType.FLOAT32)
    except Exception:  # noqa: BLE001
        pass
    in_shape = tuple(int(d) for d in inp.shape)
    out_shape = tuple(int(d) for d in out.shape)
    load_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    cfg = model.configure()
    configure_s = time.perf_counter() - t0

    src = np.random.default_rng(0).integers(0, 256, size=(1080, 1920, 3), dtype=np.uint8)
    frame = np.ascontiguousarray(cv2.resize(src, (in_shape[1], in_shape[0])).astype(np.uint8))
    out_buf = np.zeros(out_shape, dtype=np.float32)

    def infer():
        b = cfg.create_bindings()
        b.input().set_buffer(frame)
        b.output().set_buffer(out_buf)
        cfg.run([b], 10000)

    print(f"    {name}: model loaded and configured (input={in_shape}, output={out_shape})", flush=True)
    for i in range(WARMUP):
        infer()
    print(f"    {name}: {WARMUP} warm-up inferences OK", flush=True)
    latencies = []
    t_start = time.perf_counter()
    for i in range(FRAMES):
        t = time.perf_counter()
        infer()
        latencies.append((time.perf_counter() - t) * 1000.0)
        if (i + 1) % 50 == 0:
            print(f"    {name}: {i + 1}/{FRAMES} frames, {sum(latencies) / len(latencies):.2f} ms mean", flush=True)
    total = time.perf_counter() - t_start

    bindings = []
    for _ in range(8):
        b = cfg.create_bindings()
        b.input().set_buffer(frame)
        b.output().set_buffer(np.zeros(out_shape, dtype=np.float32))
        bindings.append(b)
    t = time.perf_counter()
    cfg.run(bindings, 30000)
    batch_fps = 8 / (time.perf_counter() - t)

    cfg.shutdown()
    row = {"model": name, "status": "ok", "size_mb": round(hef.stat().st_size / 1e6, 1),
           "input_shape": in_shape, "output_shape": out_shape, "load_s": load_s,
           "configure_s": configure_s, "frames": FRAMES, "latency_ms": bc.summarize(latencies),
           "fps_sync": FRAMES / total, "fps_batch8": batch_fps}
    record(f"vision_{name}", row)
    l = row["latency_ms"]
    print(f"{name}: input={in_shape} latency mean={l['mean']:.2f} ms p95={l['p95']:.2f} ms | "
          f"{row['fps_sync']:.1f} img/s | batch8 {batch_fps:.1f} img/s", flush=True)


# ----------------------------------------------------------------------------- text models
FILLER = ("The industrial monitoring system collects vibration, temperature and current data from "
          "every motor on the line. Each sample is timestamped and compared with a reference profile. "
          "When a deviation exceeds its threshold the operator receives an alert with the likely cause. ")
CASES = {
    "short": "List five renewable energy sources and explain one benefit of each.",
    "medium": "Summarise the following notes in five bullet points.\n\n" + FILLER * 6,
    "long": "Summarise the following notes in five bullet points.\n\n" + FILLER * 30,
}


def stream_case(engine, prompt, frames=None):
    engine.clear_context()
    t_start = time.perf_counter()
    t_first = None
    chunks = []
    # HailoRT generate() rejects temperature=0: greedy decoding is expressed by do_sample=False alone.
    kwargs = dict(prompt=prompt, max_generated_tokens=MAX_TOKENS, do_sample=False)
    if frames is not None:
        kwargs["frames"] = frames
    with engine.generate(**kwargs) as gen:
        for tok in gen:
            now = time.perf_counter()
            if t_first is None:
                t_first = now
            chunks.append(tok)
    t_end = time.perf_counter()
    n_out = len(chunks)
    decode_s = t_end - t_first
    return {
        "text_tokens": n_out, "output_tokens": n_out, "ttft_s": t_first - t_start,
        "prefill_tok_s": 0.0, "total_s": t_end - t_start,
        "decode_tok_s": (n_out - 1) / decode_s if n_out > 1 and decode_s > 0 else 0.0,
        "tok_s_end_to_end": n_out / (t_end - t_start),
        "answer": "".join(chunks).split("<|im_end|>")[0].strip(),
    }


def bench_llm(hef):
    from hailo_platform.genai import LLM
    name = hef.stem
    t0 = time.perf_counter()
    engine = LLM(bc.get_vdevice(), str(hef))
    load_s = time.perf_counter() - t0
    print(f"    {name}: model loaded in {load_s:.1f}s", flush=True)
    cases = []
    for case, text in CASES.items():
        n_in = len(engine.tokenize(text))
        # Llama's chat template needs `content` as a plain string; the typed list
        # [{"type":"text",...}] raises HAILO_INTERNAL_FAILURE(8) on it.
        if "llama" in name.lower():
            prompt = [{"role": "user", "content": text}]
        else:
            prompt = [{"role": "user", "content": [{"type": "text", "text": text}]}]
        runs = []
        for _ in range(REPEAT):
            r = stream_case(engine, prompt)
            r["input_tokens"] = n_in
            r["prefill_tok_s"] = n_in / r["ttft_s"] if r["ttft_s"] > 0 else 0.0
            runs.append(r)
        agg = {k: bc.summarize([x[k] for x in runs])["mean"] for k in runs[0] if k != "answer"}
        agg["runs"] = runs
        cases.append({"case": case, **agg})
        print(f"{name} [{case}] in={n_in} | prefill {agg['prefill_tok_s']:.0f} tok/s | TTFT "
              f"{agg['ttft_s'] * 1000:.0f} ms | decode {agg['decode_tok_s']:.1f} tok/s | "
              f"{agg['output_tokens']:.0f} tok", flush=True)
    try:
        max_ctx = engine.max_context_capacity()
    except Exception:  # noqa: BLE001
        max_ctx = None
    engine.release()
    record(f"llm_{name}", {"model": name, "status": "ok", "size_mb": round(hef.stat().st_size / 1e6, 1),
                           "load_s": load_s, "max_context": max_ctx,
                           "max_generated_tokens": MAX_TOKENS, "cases": cases})


def bench_vlm(hef, image):
    from hailo_platform.genai import VLM
    name = hef.stem
    img = cv2.imread(image)
    t0 = time.perf_counter()
    engine = VLM(bc.get_vdevice(), str(hef))
    load_s = time.perf_counter() - t0
    print(f"    {name}: model loaded in {load_s:.1f}s", flush=True)
    shape = engine.input_frame_shape()
    h, w = int(shape[0]), int(shape[1])
    frame = np.ascontiguousarray(cv2.resize(img, (w, h)))
    cases = []
    for case, text in (("caption", "Describe this image in detail."),
                       ("count", "How many people are in the image? Answer with one sentence.")):
        n_in = len(engine.tokenize(text))
        prompt = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
        runs = []
        for _ in range(REPEAT):
            r = stream_case(engine, prompt, frames=[frame])
            r["text_tokens"] = n_in
            runs.append(r)
        agg = {k: bc.summarize([x[k] for x in runs])["mean"] for k in runs[0] if k != "answer"}
        agg["runs"] = runs
        cases.append({"case": case, **agg})
        print(f"{name} [{case}] TTFT {agg['ttft_s'] * 1000:.0f} ms | decode {agg['decode_tok_s']:.1f} tok/s | "
              f"total {agg['total_s']:.2f} s", flush=True)
        print(f"    answer: {runs[0]['answer'][:160]}", flush=True)
    engine.release()
    record(f"vlm_{name}", {"model": name, "status": "ok", "size_mb": round(hef.stat().st_size / 1e6, 1),
                           "load_s": load_s, "frame_shape": [h, w, int(shape[2]) if len(shape) > 2 else 3],
                           "max_generated_tokens": MAX_TOKENS, "cases": cases})


# ----------------------------------------------------------------------------- speech
def load_wav(path):
    with wave.open(str(path), "rb") as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0


def word_error_rate(ref, hyp):
    r, h = ref.lower().split(), hyp.lower().split()
    d = np.arange(len(h) + 1)
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(prev + (r[i - 1] != h[j - 1]), d[j] + 1, d[j - 1] + 1)
            prev, d[j] = d[j], cur
    return d[len(h)] / max(1, len(r))


def normalise(text):
    return " ".join("".join(c for c in text.lower() if c.isalnum() or c in " '-").split())


def bench_stt(hef):
    from hailo_platform.genai import Speech2Text, Speech2TextTask
    name = hef.stem
    t0 = time.perf_counter()
    engine = Speech2Text(bc.get_vdevice(), str(hef))
    load_s = time.perf_counter() - t0
    print(f"    {name}: model loaded in {load_s:.1f}s", flush=True)
    rows = []
    wavs = sorted(bc.AUDIO.glob("*.wav"))
    if a.quick:
        wavs = [w for w in wavs if w.stem.endswith("5s")]
    for wav in wavs:
        ref_file = wav.with_suffix(".txt")
        lang_file = wav.with_suffix(".lang")
        language = lang_file.read_text().strip() if lang_file.exists() else None
        audio = load_wav(wav).astype("<f4")
        duration = len(audio) / 16000.0
        for task in (Speech2TextTask.TRANSCRIBE, Speech2TextTask.TRANSLATE):
            if task == Speech2TextTask.TRANSLATE and language != "fr":
                continue
            times, texts = [], []
            for _ in range(REPEAT):
                t = time.perf_counter()
                text = engine.generate_all_text(audio_data=audio, task=task, language=language)
                times.append(time.perf_counter() - t)
                texts.append(text)
            best = float(np.mean(times))
            wer = word_error_rate(normalise(ref_file.read_text(encoding="utf-8")), normalise(texts[-1]))
            rows.append({"audio": wav.stem, "language": language, "task": task.name.lower(),
                         "duration_s": duration, "process_s": bc.summarize(times),
                         "real_time_factor": best / duration, "speed_x_realtime": duration / best,
                         "wer": wer, "reference": ref_file.read_text(encoding="utf-8").strip(),
                         "transcript": texts[-1].strip()})
            print(f"{name} [{wav.stem}/{task.name.lower()}] {duration:.1f}s audio in {best:.2f}s "
                  f"({duration / best:.1f}x realtime) WER={wer:.1%}", flush=True)
    engine.release()
    record(f"stt_{name}", {"model": name, "status": "ok", "size_mb": round(hef.stat().st_size / 1e6, 1),
                           "load_s": load_s, "results": rows})


# ----------------------------------------------------------------------------- main loop
def plan():
    items = []
    for kind in ("vision", "stt", "vlm", "llm"):
        if kind not in a.only:
            continue
        folder = "vision" if kind == "vision" else "genai"
        for hef in sorted((bc.MODELS / folder).glob("*.hef")):
            if a.model and a.model.lower() not in hef.name.lower():
                continue
            if kind == "vlm" and "-vl" not in hef.stem.lower():
                continue
            if kind == "llm" and ("-vl" in hef.stem.lower() or "whisper" in hef.stem.lower()):
                continue
            if kind == "stt" and "whisper" not in hef.stem.lower():
                continue
            items.append((kind, hef))
    # Detection models first: every earlier run started with arcface_mobilefacenet and died
    # on it, so start with the models the ASUS demos use day to day.
    order = {"yolov8s": 0, "yolov8m": 1, "scrfd_10g": 2, "yolov8s_pose": 3}
    return sorted(items, key=lambda it: (order.get(it[1].stem, 9), it[0], it[1].stem))


todo = plan()
print(f"{len(todo)} model(s) in one session", flush=True)
image = str(bc.AUDIO.parent / "assets" / "zidane.jpg")
for kind, hef in todo:
    print(f"\n=== {kind}: {hef.name}", flush=True)
    t = time.time()
    try:
        {"vision": bench_vision, "llm": bench_llm,
         "vlm": lambda p: bench_vlm(p, image), "stt": bench_stt}[kind](hef)
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        bc.fail(kind, hef, e)
        if "Communication closed" in str(e) or "LIBUSB" in str(e):
            # The one and only session is gone: try to open a fresh one, else stop here.
            print("session lost - trying to reopen", flush=True)
            bc._VDEVICE = None
            try:
                bc.get_vdevice(retries=40, delay=3)
            except Exception as e2:  # noqa: BLE001
                print(f"cannot reopen the session ({e2}) - stopping with the results so far", flush=True)
                break
    print(f"=== done in {time.time() - t:.0f}s", flush=True)

print("\nALL DONE", flush=True)
bc.exit_now(0)
