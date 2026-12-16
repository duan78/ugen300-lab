"""
bench_whisper_turbo_cpu.py - whisper-large-v3-turbo on the HOST CPU (faster-whisper, INT8),
because the Hailo Dataflow Compiler cannot compile this encoder (attention tensors above the
tool's supported sizes) and Hailo provides no turbo HEF. This does NOT use the module.

Usage: python bench_whisper_turbo_cpu.py <model dir> <audio files...> [--cpu-threads 16]
Writes results/turbo_cpu.json (times, realtime factor, text).
"""
import argparse
import json
import re
import time
import unicodedata
from pathlib import Path


def normalise(text):
    """lower, accent-free, punctuation-free — same rules as the module Whisper bench."""
    text = unicodedata.normalize("NFD", text.lower())
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    return re.sub(r"[^a-z0-9 ]+", " ", text)


def word_error_rate(ref, hyp):
    r, h = ref.split(), hyp.split()
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev = d[0]
        d[0] = i
        for j in range(1, len(h) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev = cur
    return d[len(h)] / max(len(r), 1)

ap = argparse.ArgumentParser()
ap.add_argument("model_dir")
ap.add_argument("audios", nargs="+")
ap.add_argument("--cpu-threads", type=int, default=16)
ap.add_argument("--beam", type=int, default=1)
ap.add_argument("--out", default="results/turbo_cpu.json")
a = ap.parse_args()

from faster_whisper import WhisperModel
model = WhisperModel(a.model_dir, device="cpu", compute_type="int8",
                     cpu_threads=a.cpu_threads)

out = {"model": Path(a.model_dir).name, "device": "cpu int8",
       "cpu_threads": a.cpu_threads, "beam": a.beam, "clips": []}
for f in a.audios:
    ref_path = Path(f).with_suffix(".txt")
    ref = ref_path.read_text(encoding="utf-8") if ref_path.exists() else None
    t0 = time.time()
    segments, info = model.transcribe(str(f), language=None, beam_size=a.beam, vad_filter=False)
    texts = [s.text for s in segments]  # the generator runs here
    dur = time.time() - t0
    text = " ".join(texts).strip()
    wer = word_error_rate(normalise(text), normalise(ref)) if ref else None
    rec = {"audio": Path(f).name, "audio_s": round(info.duration, 2),
           "processing_s": round(dur, 2), "realtime_factor": round(info.duration / dur, 2),
           "language": info.language, "wer": None if wer is None else round(100 * wer, 1),
           "text": text[:220]}
    out["clips"].append(rec)
    print(rec, flush=True)

Path("results").mkdir(exist_ok=True)
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"saved {a.out}")
