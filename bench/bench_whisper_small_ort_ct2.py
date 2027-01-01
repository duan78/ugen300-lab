"""bench_whisper_small_ort_ct2.py - Zero-PyTorch Whisper-Small NPU+ORT INT8+CT2 benchmark.

Replaces BOTH the PyTorch stem AND PyTorch b6-b11 tail (70.8 ms/win) with:
  - faster_whisper pure-NumPy FeatureExtractor (cos 1.000000 vs HF WhisperProcessor)
  - ORT stem.onnx (3.1 ms/win, cos 1.000000)
  - UGen300 NPU b00_05 INT8 HEF (~39 ms/win, run in isolated subprocess -> rule 12 safe)
  - ORT tail_b06_11.int8.onnx (18.9 ms/win, cos 0.9944, 3.74x faster than torch FP32)
  - CTranslate2 INT8 decoder (StorageView) + silence-aware windows + per-window token budget
    + fuzzy NFKD clause dedup.

Zero torch/transformers imports!
Output: bench/results/stt_whisper_small_ort_ct2.json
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
    ap.add_argument("--ct2-dir", default=str(DL / "fw_small_ct2"))
    ap.add_argument("--ort-dir", default=str(DL / "whisper_small_ort"))
    ap.add_argument("--rep", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=224)
    ap.add_argument("--out", default=str(ROOT / "bench/results/stt_whisper_small_ort_ct2.json"))
    a = ap.parse_args()

    t_init0 = time.perf_counter()
    import numpy as np
    import onnxruntime as ort
    from faster_whisper.feature_extractor import FeatureExtractor
    # Use pure-NumPy split_audio_smart from ugen300.stt (avoids importing torch via whisper_turbo_hybrid)
    from ugen300.stt import CTranslate2WhisperDecoder, join_windows_dedup, split_audio_smart
    import wave
    def _load_wav(p):
        with wave.open(str(p), "rb") as w:
            return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    from whisper_turbo_quarot_eval2 import run_stages
    import bench.bench_common as bc

    ort_dir = Path(a.ort_dir)
    hef_raw = [DL / "whisper_small_enc_chunks/b00_05/build/wtsm_enc_b00_05.hef"]
    fe = FeatureExtractor(feature_size=80, sampling_rate=16000, hop_length=160, chunk_length=30, n_fft=400)
    sess_stem = ort.InferenceSession(str(ort_dir / "stem.onnx"), providers=["CPUExecutionProvider"])
    tail_p = ort_dir / "tail_b06_11.int8.onnx"
    if not tail_p.exists():
        tail_p = ort_dir / "tail_b06_11.onnx"
    sess_tail = ort.InferenceSession(str(tail_p), providers=["CPUExecutionProvider"])
    dec = CTranslate2WhisperDecoder(a.ct2_dir, compute_type="int8")
    init_s = time.perf_counter() - t_init0
    torch_loaded = "torch" in sys.modules or "transformers" in sys.modules
    print(f"[sm-ort-ct2] init {init_s:.2f}s | tail={tail_p.name} | torch_loaded={torch_loaded}", flush=True)

    clips, X0, owners, win_speech = [], [], [], []
    t_stem0 = time.perf_counter()
    for wav in sorted((ROOT / "bench/audio").glob("*.wav")):
        ref = wav.with_suffix(".txt")
        if not ref.exists():
            continue
        lang = wav.with_suffix(".lang").read_text().strip()
        audio = _load_wav(wav)
        segs = split_audio_smart(audio, max_sec=10.0)
        for seg in segs:
            win_speech.append(len(seg) / 16000.0)
            padded = np.pad(seg, (0, max(0, 160000 - len(seg))))[:160000]
            mel = fe(padded)[:80, :1000].astype(np.float32)
            x0 = sess_stem.run(["x0"], {"mel": mel[None]})[0][0]
            X0.append(x0)
            owners.append(len(clips))
        clips.append({"audio": wav.stem, "lang": lang, "dur": len(audio) / 16000.0,
                      "ref": ref.read_text(encoding="utf-8").strip(), "n": len(segs)})
    stem_ms = (time.perf_counter() - t_stem0) * 1000.0 / max(1, len(X0))
    X0 = np.stack(X0)

    tmp = Path(tempfile.mkdtemp(prefix="wtsm_ort_"))
    X6, st_r = run_stages(hef_raw, X0, tmp, "r", max_per_worker=4, dim=768)
    npu_ms = 1000.0 * float(np.mean(st_r["per_win_s"]))

    t_tail0 = time.perf_counter()
    enc_out = np.concatenate([sess_tail.run(["y"], {"x": X6[i:i + 1]})[0] for i in range(len(X6))])
    tail_ms = (time.perf_counter() - t_tail0) * 1000.0 / max(1, len(X6))
    enc_ms = stem_ms + npu_ms + tail_ms
    print(f"[sm-ort-ct2] per-window: stem {stem_ms:.1f}ms + npu {npu_ms:.1f}ms + tail {tail_ms:.1f}ms = {enc_ms:.1f}ms", flush=True)

    rows = []
    for ci, c in enumerate(clips):
        idx = [i for i, o in enumerate(owners) if o == ci]
        t = time.perf_counter()
        parts = []
        for i in idx:
            budget = max(32, min(a.max_tokens, int(win_speech[i] * 13.0) + 8))
            parts.append(dec.decode(enc_out[i:i + 1].astype(np.float32), language=c["lang"],
                                    max_length=budget, repetition_penalty=a.rep))
        hyp = join_windows_dedup(parts)
        dec_s = time.perf_counter() - t
        enc_s = len(idx) * enc_ms / 1000.0
        total = enc_s + dec_s
        wer = 100.0 * bc.wer(c["ref"], hyp)
        rows.append({
            "clip": c["audio"], "audio_s": round(c["dur"], 1), "windows": len(idx),
            "wer_pct": round(wer, 1), "x_rt": round(c["dur"] / total, 2),
            "enc_s": round(enc_s, 2), "dec_s": round(dec_s, 2), "hyp": hyp,
        })
        print(f"[sm-ort-ct2] {c['audio']}: WER {wer:.1f}%  {c['dur']/total:.2f}x RT (enc {enc_s:.2f}s dec {dec_s:.2f}s)", flush=True)

    out = {
        "model": "whisper-small zero-PyTorch (b00_05 NPU + ORT INT8 stem/tail + CT2)",
        "status": "ok", "hailo_rt": "5.5.0", "host": bc.host_info(),
        "torch_loaded": torch_loaded,
        "init_s": round(init_s, 2),
        "tail": tail_p.name,
        "stages_ms_per_win": {"stem": round(stem_ms, 1), "npu": round(npu_ms, 1), "tail": round(tail_ms, 1), "enc_total": round(enc_ms, 1)},
        "mean_wer": round(sum(r["wer_pct"] for r in rows) / len(rows), 2),
        "mean_x_rt": round(sum(r["x_rt"] for r in rows) / len(rows), 2),
        "clips": rows,
    }
    Path(a.out).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[saved] {a.out} | mean WER={out['mean_wer']}% | mean xRT={out['mean_x_rt']}x", flush=True)


if __name__ == "__main__":
    main()
