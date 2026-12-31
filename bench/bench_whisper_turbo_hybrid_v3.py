"""bench_whisper_turbo_hybrid_v3.py - S5 (NEXT_WORKSTREAMS): Whisper-large-v3-turbo with
b00_15 on the NPU + blocks 16-31 in ONNX Runtime INT8-dynamic (exported per zone from
large-v3-turbo.pt by export_turbo_tail_onnx.py; cos 0.9994 even across the b20 sink)
+ the CTranslate2 turbo decoder. The dead end this replaces: QuaRot 2-block HEFs for
b16-31 (cos 0.049).

Process layout (rule 12): this bench NEVER opens the VDevice — the NPU chunks run in
run_stages subprocesses, so ctranslate2 is legal in-process.

Usage: python bench/bench_whisper_turbo_hybrid_v3.py [--clips en_5s,...]
Output: bench/results/stt_whisper_turbo_hybrid_v3.json
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent / "custom_models" / "whisper_turbo"
ROOT = Path(__file__).resolve().parent.parent
DL = ROOT / "custom_models" / "_downloads"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

from whisper_turbo_quarot_eval2 import HEF_A, run_stages  # noqa: E402

TAIL_DIR = DL / "whisper_turbo_tail_onnx"
OUT = ROOT / "bench" / "results" / "stt_whisper_turbo_hybrid_v3.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", default="en_5s,en_30s,en_60s,fr_5s,fr_30s,fr_60s")
    ap.add_argument("--max-tokens", type=int, default=224)
    ap.add_argument("--rep", type=float, default=1.0, help="CT2 repetition_penalty")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()

    import numpy as np
    import torch
    import whisper

    torch.set_grad_enabled(False)
    from ugen300.stt import CTranslate2WhisperDecoder

    model = whisper.load_model(str(DL / "whisper_openai_pt" / "large-v3-turbo.pt"),
                               download_root=str(DL / "whisper_openai_pt"))
    # int8 tails if present, else fp32 (the exporter keeps them when cos >= 0.98)
    tail_paths = []
    for zone in ("b16_19", "b20_31"):
        p8 = TAIL_DIR / f"tail_{zone}.int8.onnx"
        pf = TAIL_DIR / f"tail_{zone}.onnx"
        tail_paths.append(p8 if p8.exists() else pf)
    import onnxruntime as ort

    sess = [ort.InferenceSession(str(p), providers=["CPUExecutionProvider"]) for p in tail_paths]
    dec = CTranslate2WhisperDecoder(DL / "fw_turbo_ct2", compute_type="int8")
    print(f"[s5] tails: {[p.name for p in tail_paths]}", flush=True)

    rows = []
    tmp = Path(tempfile.mkdtemp(prefix="wturbo_s5_"))
    totals = {"stem": 0.0, "npu": 0.0, "tail": 0.0, "ln": 0.0, "dec": 0.0}
    for clip in [c.strip() for c in a.clips.split(",") if c.strip()]:
        wav_p = ROOT / "bench" / "audio" / f"{clip}.wav"
        ref = wav_p.with_suffix(".txt").read_text(encoding="utf-8")
        lang = wav_p.with_suffix(".lang").read_text().strip()
        from whisper_turbo_hybrid import load_wav, split_audio_smart

        audio = load_wav(wav_p)
        dur = len(audio) / 16000.0
        segs = split_audio_smart(audio, max_sec=10.0)
        win_speech = [len(s) / 16000.0 for s in segs]
        X0, t_stem = [], 0.0
        t0 = time.perf_counter()
        for seg in segs:
            seg = np.pad(seg, (0, max(0, 160000 - len(seg))))[:160000]
            mel = whisper.log_mel_spectrogram(torch.from_numpy(seg), n_mels=128)[:, :1000]
            h = torch.nn.functional.gelu(model.encoder.conv1(mel.unsqueeze(0)))
            h = torch.nn.functional.gelu(model.encoder.conv2(h)).permute(0, 2, 1)
            h = h + model.encoder.positional_embedding[:500]
            X0.append(h[0].numpy())
        t_stem = time.perf_counter() - t0
        X0 = np.stack(X0)

        X16, st_r = run_stages(HEF_A, X0, tmp, "a")
        npu_s = float(np.sum(st_r["per_win_s"]))
        t0 = time.perf_counter()
        h16 = X16
        for s in sess:
            h16 = np.concatenate([s.run(["y"], {"x": h16[i:i + 1]})[0]
                                  for i in range(len(h16))])
        tail_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        enc_out = model.encoder.ln_post(torch.from_numpy(h16)).numpy()
        ln_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        texts = []
        for i in range(len(enc_out)):
            budget = max(32, min(a.max_tokens, int(win_speech[i] * 13.0) + 8))
            texts.append(dec.decode(enc_out[i:i + 1].astype(np.float32), language=lang,
                                    max_length=budget, repetition_penalty=a.rep))
        dec_s = time.perf_counter() - t0
        hyp = join_windows_dedup(texts)
        tot = t_stem + npu_s + tail_s + ln_s + dec_s
        wer = 100 * bc_wer(ref, hyp)
        rows.append({"clip": clip, "audio_s": round(dur, 2), "windows": len(segs),
                     "wer_pct": round(wer, 1), "x_rt": round(dur / tot, 2),
                     "total_s": round(tot, 2),
                     "stages_s": {"stem": round(t_stem, 2), "npu": round(npu_s, 2),
                                  "tail": round(tail_s, 2), "ln": round(ln_s, 2),
                                  "dec": round(dec_s, 2)},
                     "hyp": hyp[:200]})
        for k, v in zip(totals, (t_stem, npu_s, tail_s, ln_s, dec_s)):
            totals[k] += v
        print(f"[s5] {rows[-1]}", flush=True)

    import bench.bench_common as bc  # noqa: E402

    out = {
        "model": "whisper-large-v3-turbo hybrid v3 (b00_15 NPU + b16-31 ORT INT8 + CT2)",
        "status": "ok", "host": bc.host_info(), "tails": [p.name for p in tail_paths],
        "mean_wer": round(sum(r["wer_pct"] for r in rows) / len(rows), 2),
        "mean_x_rt": round(sum(r["x_rt"] for r in rows) / len(rows), 2),
        "totals_s": {k: round(v, 2) for k, v in totals.items()},
        "rows": rows,
        "note": "ORT INT8 dynamic survives the b20 sink (cos 0.9994): the QuaRot-HEF "
                "dead end for b16-31 is replaced by a 4x faster CPU tail.",
    }
    Path(a.out).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[saved] {a.out}", flush=True)


def join_windows_dedup(texts: list, max_words: int = 12) -> str:
    """Join per-window transcripts dropping the cross-window repetition: when a window
    re-decodes words already produced at the end of the previous one (sentence cut at a
    10 s boundary), keep the longest occurrence once."""
    words: list = []
    for t in texts:
        w = t.split()
        if not w:
            continue
        if words:
            best = 0
            for n in range(min(max_words, len(words), len(w)), 2, -1):
                if words[-n:] == w[:n]:
                    best = n
                    break
            w = w[best:]
        words.extend(w)
    return " ".join(words)


def bc_wer(ref, hyp):
    import sys as _sys

    if str(ROOT / "bench") not in _sys.path:
        _sys.path.insert(0, str(ROOT / "bench"))
    import bench.bench_common as bc

    return bc.wer(ref, hyp)


if __name__ == "__main__":
    main()
