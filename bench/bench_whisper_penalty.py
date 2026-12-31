"""bench_whisper_penalty.py - effect of repetition_penalty on Whisper-Medium (module):
fewer hallucinated repeats = fewer generated tokens = faster, and often a better WER.
Usage: python bench_whisper_penalty.py <hef> <wav...> [--penalties 1.0,1.2,1.4]
       [--clips en_5s,fr_30s]  (reference-clip shorthand: bench/audio/<clip>.wav)
       [--out bench/results/stt_matrix_run_module-small.json]  (rows keyed clip/x_rt/wer_pct)
"""
import argparse, json, sys, time, unicodedata, re, wave
from pathlib import Path
import numpy as np
from hailo_platform.genai import Speech2Text, Speech2TextTask
import bench_common as bc

def normalise(text):
    # canonical shared convention (bench_common): NFKD accent fold, lowercase
    return bc.normalize_text(text)

def wer(ref, hyp):
    # canonical shared WER (bench_common) so WERs are comparable across scripts
    return bc.wer(ref, hyp)

ap = argparse.ArgumentParser()
ap.add_argument("hef"); ap.add_argument("wavs", nargs="*")
ap.add_argument("--penalties", default="1.0,1.2,1.4")
ap.add_argument("--clips", default="", help="comma list of bench/audio clip stems to use as wavs")
ap.add_argument("--out", default="", help="extra output JSON with clip/x_rt/wer_pct rows (stt-matrix mode)")
a = ap.parse_args()

wavs = list(a.wavs)
if a.clips:
    wavs += [str(bc.AUDIO / f"{c.strip()}.wav") for c in a.clips.split(",") if c.strip()]
if not wavs:
    ap.error("no wavs given (positional or --clips)")

stt = Speech2Text(bc.get_vdevice(), str(Path(a.hef).resolve()))
bc.keep(stt)
rows = []
matrix_rows = []
for wav in wavs:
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
        if pen == float(a.penalties.split(",")[0]):
            matrix_rows.append({"clip": p.stem, "audio": p.name, "x_rt": row["realtime"], "wer_pct": row["wer"]})
        print(row, flush=True)
bc.RESULTS.mkdir(parents=True, exist_ok=True)
(bc.RESULTS / "whisper_penalty.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
if a.out:
    Path(a.out).write_text(json.dumps(matrix_rows, ensure_ascii=False, indent=1), encoding="utf-8")
bc.exit_now()
