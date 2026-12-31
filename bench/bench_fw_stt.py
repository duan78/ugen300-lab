"""bench_fw_stt.py - faster-whisper (CT2 INT8) on the host CPU, device-free (rule 12).

Never opens the VDevice: ctranslate2 natively crashes in a process with an open VDevice
(verified 2026-12-31), so this runner is invoked as its own subprocess by
bench_stt_matrix.py / run_all-style orchestration.
Usage: python bench_fw_stt.py <fw_ct2_dir> [--clips en_5s,fr_30s] [--out out.json] [--wavs a.wav ...]
Writes rows {clip, audio, x_rt, wer_pct} (stt-matrix schema) and exits via os._exit.
"""
import argparse
import json
import sys
import time
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import bench.bench_common as bc  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("wavs", nargs="*")
    ap.add_argument("--clips", default="")
    ap.add_argument("--language", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    wavs = list(a.wavs)
    if a.clips:
        wavs += [str(bc.AUDIO / f"{c.strip()}.wav") for c in a.clips.split(",") if c.strip()]
    if not wavs:
        ap.error("no wavs given")

    from faster_whisper import WhisperModel

    t0 = time.perf_counter()
    wm = WhisperModel(a.model, device="cpu", compute_type="int8", cpu_threads=16)
    load_s = time.perf_counter() - t0
    rows = []
    for wav in wavs:
        p = Path(wav)
        with wave.open(str(p), "rb") as wf:
            audio = np_from_wav(wf)
        dur = len(audio) / 16000.0
        ref = p.with_suffix(".txt").read_text(encoding="utf-8")
        t = time.perf_counter()
        segs, _info = wm.transcribe(audio, language=a.language or p.name[:2], beam_size=1, vad_filter=False)
        text = "".join(s.text for s in segs)
        dt = time.perf_counter() - t
        row = {"clip": p.stem, "audio": p.name, "audio_s": round(dur, 1),
               "x_rt": round(dur / max(dt, 1e-6), 2),
               "wer_pct": round(100 * bc.wer(ref, text), 1),
               "load_s": round(load_s, 2)}
        rows.append(row)
        print(row, flush=True)
    out = a.out or str(bc.RESULTS / "fw_stt.json")
    Path(out).write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    bc.exit_now()


def np_from_wav(wf):
    import numpy as np

    return np.frombuffer(wf.readframes(-1), dtype=np.int16).astype(np.float32) / 32768.0


if __name__ == "__main__":
    main()
