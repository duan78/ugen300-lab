"""
bench_whisper.py - transcription speed and accuracy for one Whisper .hef.

Usage: python bench_whisper.py <hef> [--repeat N] [--isolated]
Audio files are 16 kHz mono WAVs in bench/audio/, each with a matching .txt holding the
exact spoken text. Real-time factor = processing time / audio duration (lower is better).
Word error rate is computed against the reference text. Results go to bench/results/stt_<name>.json.

--isolated : run the whole bench in a child process (watchdog.run_isolated),
so a USB drop kills only the child and the run is retried instead of losing
the whole session. Default: run in-process (historical behaviour).
"""
import argparse
import time
import unicodedata
import wave
from pathlib import Path

import numpy as np

import bench_common as bc


def load_wav(path):
    with wave.open(str(path), "rb") as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1 and w.getsampwidth() == 2, path
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0


def word_error_rate(ref, hyp):
    """Levenshtein distance on normalised words, normalised by the reference length."""
    r, h = normalise(ref).split(), normalise(hyp).split()
    d = np.arange(len(h) + 1)
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(prev + (r[i - 1] != h[j - 1]), d[j] + 1, d[j - 1] + 1)
            prev, d[j] = d[j], cur
    return d[len(h)] / max(1, len(r))


def normalise(text):
    """Lower case, drop accents and punctuation: only the words count."""
    text = "".join(c for c in unicodedata.normalize("NFKD", text.lower()) if not unicodedata.combining(c))
    return " ".join("".join(c for c in text if c.isalnum() or c in " '-").split())


def bench_whisper_run(hef: str, repeat: int = 2) -> dict:
    """Run one Whisper bench and return the result row (no save, no exit).

    Isolated-friendly: safe to call from a child process (watchdog).
    """
    from hailo_platform.genai import Speech2Text, Speech2TextTask

    hef = str(Path(hef).resolve())
    name = Path(hef).stem

    t0 = time.perf_counter()
    stt = Speech2Text(bc.get_vdevice(), hef)
    bc.keep(stt)
    load_s = time.perf_counter() - t0

    rows = []
    for wav in sorted(bc.AUDIO.glob("*.wav")):
        ref_file = wav.with_suffix(".txt")
        if not ref_file.exists():
            continue
        lang = ref_file.with_suffix(".lang")
        language = lang.read_text().strip() if lang.exists() else None
        audio = load_wav(wav)
        duration = len(audio) / 16000.0
        for task in (Speech2TextTask.TRANSCRIBE, Speech2TextTask.TRANSLATE):
            if task == Speech2TextTask.TRANSLATE and language != "fr":
                continue  # translation is only meaningful for a non-English source
            times, wers, texts = [], [], []
            for _ in range(repeat):
                t = time.perf_counter()
                text = stt.generate_all_text(audio_data=audio.astype("<f4"), task=task, language=language)
                times.append(time.perf_counter() - t)
                texts.append(text)
            # the reference is in the source language: no word error rate for a translation
            wer = (None if task == Speech2TextTask.TRANSLATE
                   else word_error_rate(ref_file.read_text(encoding="utf-8"), texts[-1]))
            wers.append(wer)
            best = float(np.mean(times))
            rows.append({
                "audio": wav.stem,
                "language": language,
                "task": task.name.lower(),
                "duration_s": duration,
                "process_s": bc.summarize(times),
                "real_time_factor": best / duration,
                "speed_x_realtime": duration / best,
                "wer": wer,
                "reference": ref_file.read_text(encoding="utf-8").strip(),
                "transcript": texts[-1].strip(),
            })
            print(f"{name} [{wav.stem}/{task.name.lower()}] {duration:.1f}s audio in {best:.2f}s "
                  f"({duration / best:.1f}x realtime) "
                  + (f"WER={wer:.1%}" if wer is not None else "traduction"), flush=True)
            print(f"    heard: {texts[-1].strip()[:160]}", flush=True)

    return {
        "model": name,
        "status": "ok",
        "size_mb": round(Path(hef).stat().st_size / 1e6, 1),
        "load_s": load_s,
        "results": rows,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("hef")
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--isolated", action="store_true",
                        help="run the bench in an isolated child process (watchdog)")
    parser.add_argument("--timeout", type=float, default=600.0,
                        help="child timeout in seconds (isolated mode)")
    parser.add_argument("--retries", type=int, default=2,
                        help="child retries on USB drop (isolated mode)")
    args = parser.parse_args()

    try:
        if args.isolated:
            from watchdog import run_isolated
            row = run_isolated(bench_whisper_run, (args.hef, args.repeat),
                               timeout_s=args.timeout, max_retries=args.retries,
                               label=f"whisper-{Path(args.hef).stem}")
        else:
            row = bench_whisper_run(args.hef, args.repeat)
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        bc.fail("stt", args.hef, e)
        bc.exit_now(1)

    bc.save(f"stt_{row['model']}", [row])
    bc.exit_now(0)


if __name__ == "__main__":
    main()
