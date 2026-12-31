"""bench_whisper_penalty.py - effect of repetition_penalty on Whisper-Medium (module):
fewer hallucinated repeats = fewer generated tokens = faster, and often a better WER.
Usage: python bench_whisper_penalty.py <hef> <wav...>"""
import argparse, json, sys, time, unicodedata, re, wave
from pathlib import Path
import numpy as np
from hailo_platform.genai import Speech2Text, Speech2TextTask
import bench_common as bc

def normalise(text):
    text = unicodedata.normalize("NFD", text.lower())
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    return re.sub(r"[^a-z0-9 ]+", " ", text)

def wer(ref, hyp):
    r, h = ref.split(), hyp.split()
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (r[i-1] != h[j-1]))
            prev = cur
    return d[len(h)] / max(len(r), 1)

ap = argparse.ArgumentParser()
ap.add_argument("hef"); ap.add_argument("wavs", nargs="+")
ap.add_argument("--penalties", default="1.0,1.2,1.4")
a = ap.parse_args()

stt = Speech2Text(bc.get_vdevice(), str(Path(a.hef).resolve()))
bc.keep(stt)
rows = []
for wav in a.wavs:
    p = Path(wav)
    with wave.open(str(p), "rb") as wf:
        audio = np.frombuffer(wf.readframes(-1), dtype=np.int16).astype(np.float32) / 32768.0
    dur = len(audio) / 16000.0
    ref = p.with_suffix(".txt").read_text(encoding="utf-8")
    for pen in (float(x) for x in a.penalties.split(",")):
        t = time.perf_counter()
        text = stt.generate_all_text(audio_data=audio.astype("<f4"),
                                     task=Speech2TextTask.TRANSCRIBE,
                                     language=p.name[:2], repetition_penalty=pen)
        dt = time.perf_counter() - t
        row = {"audio": p.name, "audio_s": round(dur, 1), "penalty": pen,
               "processing_s": round(dt, 2), "realtime": round(dur / dt, 2),
               "wer": round(100 * wer(normalise(ref), normalise(text)), 1),
               "chars": len(text)}
        rows.append(row)
        print(row, flush=True)
bc.RESULTS.mkdir(parents=True, exist_ok=True)
(bc.RESULTS / "whisper_penalty.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
bc.exit_now(0)
