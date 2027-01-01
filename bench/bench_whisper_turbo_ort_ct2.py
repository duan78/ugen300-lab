"""bench_whisper_turbo_ort_ct2.py - Zero-PyTorch Whisper-Large-v3-Turbo v4 benchmark.

Eliminates ALL torch/whisper imports:
  - faster_whisper pure-NumPy 128-mel FeatureExtractor (cos 1.0 vs openai-whisper)
  - ORT stem.onnx (cos 1.0)
  - UGen300 NPU b00_15 INT8 HEFs (run_stages subprocess -> rule 12 safe)
  - ORT tail_b16_19.int8.onnx + tail_b20_31.int8.onnx (cos 0.9994 across b20 sink, 4.1x faster)
  - ORT ln_post.onnx (cos 1.0)
  - CTranslate2 turbo INT8 decoder + silence-aware windows + fuzzy NFKD clause dedup.

Output: bench/results/stt_whisper_turbo_ort_ct2.json
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DL = ROOT / "custom_models" / "_downloads"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "custom_models" / "whisper_turbo"))
sys.path.insert(0, str(ROOT / "bench"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", default="en_5s,en_30s,en_60s,fr_5s,fr_30s,fr_60s")
    ap.add_argument("--rep", type=float, default=1.15)
    ap.add_argument("--max-tokens", type=int, default=224)
    ap.add_argument("--out", default=str(ROOT / "bench/results/stt_whisper_turbo_ort_ct2.json"))
    a = ap.parse_args()

    t_init0 = time.perf_counter()
    import numpy as np
    import onnxruntime as ort
    from faster_whisper.feature_extractor import FeatureExtractor
    import wave
    from whisper_turbo_quarot_eval2 import HEF_A, run_stages
    from ugen300.stt import CTranslate2WhisperDecoder, join_windows_dedup, split_audio_smart
    import bench.bench_common as bc
    def _load_wav(p):
        with wave.open(str(p), "rb") as w:
            return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0

    tdir = DL / "whisper_turbo_tail_onnx"
    fe = FeatureExtractor(feature_size=128, sampling_rate=16000, hop_length=160, chunk_length=30, n_fft=400)
    sess_stem = ort.InferenceSession(str(tdir / "stem.onnx"), providers=["CPUExecutionProvider"])
    tail_paths = [
        tdir / ("tail_b16_19.int8.onnx" if (tdir / "tail_b16_19.int8.onnx").exists() else "tail_b16_19.onnx"),
        tdir / ("tail_b20_31.int8.onnx" if (tdir / "tail_b20_31.int8.onnx").exists() else "tail_b20_31.onnx"),
    ]
    sess_tails = [ort.InferenceSession(str(p), providers=["CPUExecutionProvider"]) for p in tail_paths]
    sess_ln = ort.InferenceSession(str(tdir / "ln_post.onnx"), providers=["CPUExecutionProvider"])
    dec = CTranslate2WhisperDecoder(DL / "fw_turbo_ct2", compute_type="int8")
    init_s = time.perf_counter() - t_init0
    torch_loaded = "torch" in sys.modules or "transformers" in sys.modules or "whisper" in sys.modules
    print(f"[turbo-v4] init {init_s:.2f}s | tails={[p.name for p in tail_paths]} | torch_loaded={torch_loaded}", flush=True)

    rows = []
    tmp = Path(tempfile.mkdtemp(prefix="wturbo_v4_"))
    totals = {"stem": 0.0, "npu": 0.0, "tail": 0.0, "ln": 0.0, "dec": 0.0}
    for clip in [c.strip() for c in a.clips.split(",") if c.strip()]:
        wav_p = ROOT / "bench/audio" / f"{clip}.wav"
        ref = wav_p.with_suffix(".txt").read_text(encoding="utf-8")
        lang = wav_p.with_suffix(".lang").read_text().strip()
        audio = _load_wav(wav_p)
        dur = len(audio) / 16000.0
        segs = split_audio_smart(audio, max_sec=10.0)
        win_speech = [len(s) / 16000.0 for s in segs]

        t0 = time.perf_counter()
        X0 = []
        for seg in segs:
            padded = np.pad(seg, (0, max(0, 160000 - len(seg))))[:160000]
            mel = fe(padded)[:128, :1000].astype(np.float32)
            X0.append(sess_stem.run(["x0"], {"mel": mel[None]})[0][0])
        t_stem = time.perf_counter() - t0
        X0 = np.stack(X0)

        X16, st_r = run_stages(HEF_A, X0, tmp, "a")
        npu_s = float(np.sum(st_r["per_win_s"]))

        t0 = time.perf_counter()
        h = X16
        for s in sess_tails:
            h = np.concatenate([s.run(["y"], {"x": h[i:i + 1]})[0] for i in range(len(h))])
        tail_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        enc_out = np.concatenate([sess_ln.run(["y"], {"x": h[i:i + 1]})[0] for i in range(len(h))])
        ln_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        parts = []
        for i in range(len(enc_out)):
            budget = max(32, min(a.max_tokens, int(win_speech[i] * 13.0) + 8))
            parts.append(dec.decode(enc_out[i:i + 1].astype(np.float32), language=lang,
                                    max_length=budget, repetition_penalty=a.rep))
        dec_s = time.perf_counter() - t0
        hyp = join_windows_dedup(parts)
        tot = t_stem + npu_s + tail_s + ln_s + dec_s
        wer = 100.0 * bc.wer(ref, hyp)
        rows.append({
            "clip": clip, "audio_s": round(dur, 2), "windows": len(segs),
            "wer_pct": round(wer, 1), "x_rt": round(dur / tot, 2), "total_s": round(tot, 2),
            "stages_s": {"stem": round(t_stem, 2), "npu": round(npu_s, 2),
                         "tail": round(tail_s, 2), "ln": round(ln_s, 2), "dec": round(dec_s, 2)},
            "hyp": hyp,
        })
        for k, v in zip(totals, (t_stem, npu_s, tail_s, ln_s, dec_s)):
            totals[k] += v
        print(f"[turbo-v4] {clip}: WER {wer:.1f}%  {dur/tot:.2f}x RT | {hyp[:110]}", flush=True)

    out = {
        "model": "whisper-large-v3-turbo v4 zero-PyTorch (b00_15 NPU + ORT INT8 + fuzzy dedup + CT2)",
        "status": "ok", "hailo_rt": "5.5.0", "host": bc.host_info(),
        "torch_loaded": torch_loaded, "init_s": round(init_s, 2), "rep": a.rep,
        "tails": [p.name for p in tail_paths],
        "mean_wer": round(sum(r["wer_pct"] for r in rows) / len(rows), 2),
        "mean_x_rt": round(sum(r["x_rt"] for r in rows) / len(rows), 2),
        "totals_s": {k: round(v, 2) for k, v in totals.items()},
        "rows": rows,
    }
    Path(a.out).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[saved] {a.out} | mean WER={out['mean_wer']}% | mean xRT={out['mean_x_rt']}x", flush=True)


if __name__ == "__main__":
    main()
