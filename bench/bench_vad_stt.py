"""bench_vad_stt.py - VAD before Whisper, 100 % module (AMELIORATIONS §5 / AUDIT §12, P1).

A realistic "meeting" track is built from the FR reference clips with long gaps of
silence / low noise / music-like tones in between (where Whisper tends to hallucinate).
Three pipelines, all STT on the UGen300 (Whisper-Small and Whisper-Medium .hef):
  none   : whole track sent to Whisper
  energy : host energy VAD (numpy, ~free on a Pi-class host), speech segments only
  yamnet : NPU VAD with yamnet.hef (AudioSet "Speech" classes) on 0.96 s patches
Measures total time (VAD + STT), real-time factor, WER vs the concatenated references,
and the number of hallucinated characters outside speech.
"""
from __future__ import annotations

import collections
import json
import re
import sys
import time
import unicodedata
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import bench.bench_common as bc  # noqa: E402
from hailo_platform import FormatType  # noqa: E402
from hailo_platform.genai import Speech2Text, Speech2TextTask  # noqa: E402

SR = 16000


def load_wav(p: Path) -> np.ndarray:
    with wave.open(str(p), "rb") as w:
        a = np.frombuffer(w.readframes(-1), dtype=np.int16).astype(np.float32) / 32768.0
        nch = w.getnchannels()
    if nch > 1:
        a = a.reshape(-1, nch).mean(1)
    return a


def normalise(t: str) -> str:
    # canonical shared convention (bench_common): NFKD accent fold, lowercase
    return bc.normalize_text(t)


def wer(ref: str, hyp: str) -> float:
    r, h = normalise(ref).split(), normalise(hyp).split()
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev = cur
    return d[len(h)] / max(len(r), 1)


def build_track(lang: str):
    rng = np.random.default_rng(0)
    clips = [f"{lang}_30s", f"{lang}_5s", f"{lang}_60s"]
    parts, refs, truth = [], [], []
    gaps = [
        ("silence", 12.0, lambda n: np.zeros(n, np.float32)),
        ("noise", 15.0, lambda n: (0.004 * rng.standard_normal(n)).astype(np.float32)),
        ("hum", 10.0, lambda n: (0.02 * np.sin(2 * np.pi * 120 * np.arange(n) / SR)).astype(np.float32)),
    ]
    pos = 0
    for i, c in enumerate(clips):
        name, dur, gen = gaps[i]
        g = gen(int(dur * SR))
        parts.append(g)
        pos += len(g)
        a = load_wav(ROOT / "bench" / "audio" / f"{c}.wav")
        parts.append(a)
        truth.append((pos, pos + len(a)))
        pos += len(a)
        refs.append((ROOT / "bench" / "audio" / f"{c}.txt").read_text(encoding="utf-8").strip())
    tail = (0.004 * rng.standard_normal(int(8 * SR))).astype(np.float32)
    parts.append(tail)
    return np.concatenate(parts), " ".join(refs), truth


def energy_vad(x: np.ndarray, frame=320, thr_db=-42.0, min_speech=0.3, hang=0.4):
    n = len(x) // frame
    e = 10 * np.log10((x[: n * frame].reshape(n, frame) ** 2).mean(1) + 1e-12)
    rel = e - np.percentile(e, 99)
    # absolute floor too: on a constant-level track (pure silence, steady hum) the relative
    # test alone marks every frame "active"; true silence sits far below -60 dBFS
    on = (rel > thr_db) & (e > -60.0)
    return mask_to_segments(on, frame, min_speech, hang, total=len(x))


def mask_to_segments(on: np.ndarray, hop: int, min_speech: float, hang: float, pad: float = 0.25,
                     total: int | None = None):
    segs, start, last = [], None, -1
    hang_f = int(hang * SR / hop)
    for i, v in enumerate(on):
        if v:
            if start is None:
                start = i
            last = i
        elif start is not None and i - last > hang_f:
            segs.append((start, last + 1))
            start = None
    if start is not None:
        segs.append((start, last + 1))
    out = []
    for s, e in segs:
        if (e - s) * hop / SR >= min_speech:
            end = int(e * hop + pad * SR)
            out.append((max(0, int(s * hop - pad * SR)), min(end, total) if total else end))
    merged = []
    for s, e in out:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(e, merged[-1][1]))
        else:
            merged.append((s, e))
    return merged


class YamnetVAD:
    """yamnet.hef on the NPU: 96x64 log-mel patches (0.96 s), hop 0.48 s."""

    SPEECH = [0, 1, 2, 3]  # Speech, Child speech, Conversation, Narration (AudioSet ontology order)

    def __init__(self, vd):
        import librosa
        self.librosa = librosa
        m = vd.create_infer_model(str(ROOT / "models" / "zoo_bench" / "yamnet.hef"))
        m.input().set_format_type(FormatType.FLOAT32)
        m.output().set_format_type(FormatType.FLOAT32)
        self.cm = m.configure()
        bc.keep(m, self.cm)
        self.m = m
        self.mel_fb = librosa.filters.mel(sr=SR, n_fft=512, n_mels=64, fmin=125, fmax=7500, htk=True, norm=None)

    def logmel(self, x):
        # magnitude STFT -> 64 HTK mel bands -> log(+0.001) (YAMNet features, verified by diag_yamnet.py)
        S = np.abs(self.librosa.stft(x, n_fft=512, hop_length=160, win_length=400, center=False))
        return np.log(self.mel_fb @ S + 0.001).T.astype(np.float32)  # [frames, 64]

    def __call__(self, x):
        lm = self.logmel(x)
        hop = 48
        n = max(0, (len(lm) - 96) // hop + 1)
        flags, n_calls = [], 0
        if n:
            # sliding-window async: ASYNC_DEPTH patches in flight on per-slot bindings;
            # a slot is reused only after its previous job has been waited (DMA safety),
            # and async failures are captured via completion_info.exception
            depth = 8
            slots = []
            for _ in range(depth):
                out = np.empty(self.m.output().shape, np.float32)
                slots.append((self.cm.create_bindings(output_buffers={self.m.output().name: out}), out))
            jobs = collections.deque()
            errs: list[Exception] = []

            def cb(completion_info):
                if completion_info is not None and completion_info.exception is not None:
                    errs.append(completion_info.exception)

            for k in range(n):
                patch = np.ascontiguousarray(lm[k * hop: k * hop + 96].reshape(self.m.input().shape))
                slot, out = slots[n_calls % depth]
                slot.input().set_buffer(patch)
                self.cm.wait_for_async_ready(timeout_ms=10000)
                jobs.append((slot, out, self.cm.run_async([slot], cb)))
                n_calls += 1
                while len(jobs) >= depth:
                    _, out_j, job = jobs.popleft()
                    job.wait(10000)
                    if errs:
                        raise RuntimeError(f"yamnet async failed: {errs[0]}")
                    s = out_j.ravel()
                    flags.append(int(np.argmax(s)) in self.SPEECH or float(s[0]) > 0.0)
            while jobs:
                _, out_j, job = jobs.popleft()
                job.wait(10000)
                if errs:
                    raise RuntimeError(f"yamnet async failed: {errs[0]}")
                s = out_j.ravel()
                flags.append(int(np.argmax(s)) in self.SPEECH or float(s[0]) > 0.0)
        # one flag per 0.48 s hop -> frame mask at hop 0.48 s (7680 samples)
        segs = mask_to_segments(np.array(flags, bool), hop * 160, min_speech=0.5, hang=0.5, pad=0.3,
                                total=len(x))
        return segs, n_calls


def overlap_stats(segs, truth, total):
    def mask(ss):
        m = np.zeros(total, bool)
        for s, e in ss:
            m[s:min(e, total)] = True
        return m
    ms, mt = mask(segs), mask(truth)
    return {
        "kept_s": round(ms.sum() / SR, 1),
        "speech_recall": round((ms & mt).sum() / max(mt.sum(), 1), 3),
        "nonspeech_kept_s": round((ms & ~mt).sum() / SR, 1),
    }


def main():
    modes = ["none", "energy", "yamnet"]
    if "--modes" in sys.argv:
        modes = sys.argv[sys.argv.index("--modes") + 1].split(",")
    res_p = ROOT / "bench" / "results" / "vad_stt.json"
    prev = json.loads(res_p.read_text(encoding="utf-8")) if res_p.exists() else {}
    vd = bc.get_vdevice()
    res = {}
    try:
        yam = YamnetVAD(vd)
        for hef_name in ["Whisper-Small", "Whisper-Medium"]:
            stt = Speech2Text(vd, str(ROOT / "models" / "genai" / f"{hef_name}.hef"))
            bc.keep(stt)
            for lang in ["fr", "en"]:
                track, ref, truth = build_track(lang)
                dur = len(track) / SR
                row = dict(prev.get(f"{hef_name}_{lang}", {}))
                row.update({"track_s": round(dur, 1), "speech_s": round(sum(e - s for s, e in truth) / SR, 1)})
                for mode in modes:
                    t0 = time.perf_counter()
                    calls = 0
                    if mode == "none":
                        segs = [(0, len(track))]
                    elif mode == "energy":
                        segs = energy_vad(track)
                    else:
                        segs, calls = yam(track)
                    t_vad = time.perf_counter() - t0
                    texts = []
                    for s, e in segs:
                        seg = track[s:e]
                        if len(seg) < SR // 2:
                            continue
                        texts.append(stt.generate_all_text(audio_data=seg.astype("<f4"), task=Speech2TextTask.TRANSCRIBE,
                                                           language=lang, repetition_penalty=1.2))
                    tot = time.perf_counter() - t0
                    hyp = " ".join(t.strip() for t in texts)
                    row[mode] = {"segments": len(segs), "vad_s": round(t_vad, 3), "yamnet_calls": calls,
                                 "total_s": round(tot, 2), "x_realtime": round(dur / tot, 2),
                                 "wer": round(100 * wer(ref, hyp), 1), "hyp_words": len(normalise(hyp).split()),
                                 "ref_words": len(normalise(ref).split()), **overlap_stats(segs, truth, len(track)),
                                 "hyp_head": hyp[:160]}
                    print(f"[vad] {hef_name} {lang} {mode}: {row[mode]['total_s']}s ({row[mode]['x_realtime']}x RT) "
                          f"WER={row[mode]['wer']}% segs={len(segs)} kept={row[mode]['kept_s']}s "
                          f"recall={row[mode]['speech_recall']} nonspeech={row[mode]['nonspeech_kept_s']}s", flush=True)
                res[f"{hef_name}_{lang}"] = row
                prev.update(res)
                res_p.write_text(json.dumps(prev, indent=2, ensure_ascii=False), encoding="utf-8")
            stt.release()
    except Exception:  # noqa: BLE001
        import traceback
        traceback.print_exc()
    finally:
        bc.exit_now()


if __name__ == "__main__":
    main()
