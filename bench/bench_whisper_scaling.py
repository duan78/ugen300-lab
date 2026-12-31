"""
bench_whisper_scaling.py - splits a Whisper model's processing time into an encoder part
(charged per 10 s audio window) and a decoder part (charged per generated token).

Usage: python bench_whisper_scaling.py <hef> [--repeat N]

Two measurements on one model:
  1. silent clips of 5 / 10 / 20 / 40 / 60 s: almost nothing to decode, so the time is
     the encoder work. The slope per 10 s window is the encoder cost, and the steps in
     the timings show the window granularity.
  2. eight English clips that each fit in one window (4 to 30 words): same encoder
     work, different amounts of text to decode. A line through the points gives the
     decoder cost per token (slope) and the cost of one window (intercept).
Silence is not clean: Whisper invents text for it, so the silent clips give a second,
pessimistic estimate of the encoder cost. The encoder/decoder split is what tells what a
model with another layer balance (e.g. whisper-large-v3-turbo: 32 encoder layers,
4 decoder layers) would cost here.
Results go to bench/results/scaling_<name>.json.
"""
import argparse
import json
import time
import wave
from pathlib import Path

import numpy as np

import bench_common as bc

parser = argparse.ArgumentParser()
parser.add_argument("hef")
parser.add_argument("--repeat", type=int, default=3)
args = parser.parse_args()
hef = str(Path(args.hef).resolve())
name = Path(hef).stem
HERE = Path(__file__).resolve().parent

# layer balance (encoder layers, decoder layers, d_model) of the OpenAI Whisper sizes,
# used to express the measured costs as "per unit of layer x d_model^2"
ARCH = {"tiny": (4, 4, 384), "base": (6, 6, 512), "small": (12, 12, 768),
        "medium": (24, 24, 1024), "large-v3-turbo": (32, 4, 1280)}


def load_wav(path):
    with wave.open(str(path), "rb") as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0


def save_wav(path, samples):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())


try:
    from hailo_platform.genai import Speech2Text, Speech2TextTask

    t0 = time.perf_counter()
    stt = Speech2Text(bc.get_vdevice(), hef)
    bc.keep(stt)
    load_s = time.perf_counter() - t0

    silence_dir = HERE / "audio_scaling"
    silence_dir.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)

    def run(audio, language):
        times, text = [], ""
        for _ in range(args.repeat):
            t = time.perf_counter()
            text = stt.generate_all_text(audio_data=audio.astype("<f4"), task=Speech2TextTask.TRANSCRIBE,
                                         language=language)
            times.append(time.perf_counter() - t)
        return float(np.median(times)), text.strip()

    # 1. encoder cost: near-silent noise (digital silence could be special-cased)
    silence = []
    for secs in (5, 10, 20, 40, 60):
        audio = rng.normal(0, 1e-4, size=secs * 16000).astype(np.float32)
        best, text = run(audio, "en")
        silence.append({"duration_s": secs, "windows": int(np.ceil(secs / 10)), "process_s": best, "text": text[:80]})
        print(f"{name} [silence {secs:2d}s] {best:6.2f}s  heard: '{text[:60]}'", flush=True)
    w = np.array([s["windows"] for s in silence], dtype=float)
    t = np.array([s["process_s"] for s in silence], dtype=float)
    enc_per_window = float(np.dot(w, t) / np.dot(w, w))  # least squares through the origin
    enc_resid = float(np.sqrt(np.mean((t - enc_per_window * w) ** 2)))

    # 2. decoder cost: one window, growing amounts of text
    speech = []
    for wav in sorted((HERE / "audio_scaling").glob("*.wav")):
        audio = load_wav(wav)
        best, text = run(audio, "en")
        n_tok = len(stt.tokenize(text)) if text else 0
        speech.append({"clip": wav.stem, "duration_s": len(audio) / 16000.0, "process_s": best,
                       "tokens": n_tok, "text": text[:120]})
        print(f"{name} [{wav.stem}] {best:6.2f}s  {n_tok:3d} tokens  heard: '{text[:60]}'", flush=True)
    # least-squares line through the one-window speech clips: T = window + tokens x token
    k = np.array([s["tokens"] for s in speech], dtype=float)
    y = np.array([s["process_s"] for s in speech], dtype=float)
    if len(speech) >= 2 and np.ptp(k) > 0:
        slope, intercept = np.polyfit(k, y, 1)
        dec_per_token, window_s = float(slope), float(intercept)
    else:
        dec_per_token, window_s = 0.0, float(np.median(y))

    key = name.split("-")[-1].lower()
    enc_layers, dec_layers, d = ARCH.get(key, (None, None, None))
    row = {"model": name, "status": "ok", "load_s": load_s,
           "encoder_layers": enc_layers, "decoder_layers": dec_layers, "d_model": d,
           "encoder_s_per_window": window_s, "decoder_s_per_token": dec_per_token,
           "encoder_s_per_window_silence": enc_per_window, "encoder_fit_rms_s": enc_resid,
           "silence": silence, "speech": speech}
    bc.save(f"scaling_{name}", [row])
    print(f"{name}: one 10 s window {window_s:.3f} s (silence clips say {enc_per_window:.3f} s, rms {enc_resid:.3f}) | "
          f"decoder {dec_per_token * 1000:.1f} ms per token", flush=True)
    bc.exit_now(0)
except Exception as e:  # noqa: BLE001
    import traceback
    traceback.print_exc()
    bc.fail("scaling", hef, e)
    bc.exit_now(1)
