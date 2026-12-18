"""whisper_small_npu_eval.py - fine-tuned Whisper-Small encoder on the UGen300 + CPU decode.

Pipeline per 10 s window (small: n_mels=80, d=768, 12 blocks):
  host stem (conv1/conv2 + pos) -> [b00_05 raw HEF] -> rotate -> [b6_6..b11_11 QuaRot HEFs]
  -> un-rotate -> host ln_post -> HF decoder (CPU) chunk by chunk.
Reports per-token standardized cos (the honest metric), post-ln cos, WER per clip, x RT.
Usage: python whisper_small_npu_eval.py [--model-dir .../whisper_small_fr_lora]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
DL = ROOT / "custom_models" / "_downloads"
sys.path.insert(0, str(HERE.parent / "whisper_turbo"))
from whisper_turbo_hybrid import load_wav, split_audio_smart, word_error_rate  # noqa: E402
from whisper_turbo_quarot_eval2 import run_stages  # noqa: E402

RAW = DL / "whisper_small_enc_chunks"
QR = DL / "whisper_small_enc_chunks_quarot"
HEF_RAW = [RAW / "b00_05/build/wtsm_enc_b00_05.hef"]
HEF_QR = [QR / f"b{b}_{b}/build/wtsm_encq_b{b}_{b}.hef" for b in range(6, 12)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=str(DL / "whisper_small_fr_lora"))
    ap.add_argument("--cpu-tail", action="store_true", help="blocks 6-11 en FP32 CPU au lieu des HEF QuaRot")
    a = ap.parse_args()
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    torch.set_grad_enabled(False)
    hf = WhisperForConditionalGeneration.from_pretrained(a.model_dir).float().eval()
    processor = WhisperProcessor.from_pretrained(a.model_dir)
    enc = hf.model.encoder
    Q = np.load(DL / "whisper_small_quarot_Q.npz")["Q"].astype(np.float32)

    missing = [str(h) for h in HEF_RAW + HEF_QR if not h.exists()]
    if missing:
        raise SystemExit(f"missing HEFs: {missing}")

    # rebuild Body wrappers for FP32 reference (same as exporter)
    sys.path.insert(0, str(HERE))
    from export_whisper_small_chunks import Body
    allblocks = Body(hf, 0, 12).eval()

    clips, X0, langs, owners = [], [], [], []
    for wav in sorted((ROOT / "bench/audio").glob("*.wav")):
        ref = wav.with_suffix(".txt")
        if not ref.exists():
            continue
        lang = wav.with_suffix(".lang").read_text().strip()
        audio = load_wav(wav)
        segs = split_audio_smart(audio, max_sec=10.0)
        clips.append({"audio": wav.stem, "lang": lang, "dur": len(audio) / 16000,
                      "ref": ref.read_text(encoding="utf-8").strip(), "n": len(segs)})
        for seg in segs:
            seg = np.pad(seg, (0, max(0, 160000 - len(seg))))[:160000]
            mel = processor.feature_extractor(seg, sampling_rate=16000, return_tensors="pt").input_features[0]
            h = F.gelu(enc.conv1(mel.unsqueeze(0)))
            h = F.gelu(enc.conv2(h))
            h = h.squeeze(0).permute(1, 0)[:500] + enc.embed_positions.weight[:500]
            X0.append(h.numpy())
            langs.append(lang)
            owners.append(len(clips) - 1)
    X0 = np.stack(X0)
    print(f"[sm-npu] {len(clips)} clips, {len(X0)} windows", flush=True)

    # FP32 reference (pre + post ln) via wrappers
    t = time.perf_counter()
    ref_pre, ref_enc = [], []
    h = torch.from_numpy(X0)
    for i in range(12):
        h = allblocks.blocks[i](h)
        if i == 11:
            ref_pre = h.numpy()
    for i in range(len(X0)):
        ref_enc.append(enc.layer_norm(torch.from_numpy(ref_pre[i:i + 1])).numpy()[0])
    ref_enc = np.stack(ref_enc)
    print(f"[sm-npu] FP32 ref in {time.perf_counter()-t:.1f}s", flush=True)

    tmp = Path(tempfile.mkdtemp(prefix="wtsm_"))
    X6, st_r = run_stages(HEF_RAW, X0, tmp, "r", max_per_worker=4, dim=768)
    if a.cpu_tail:
        h = torch.from_numpy(X6)
        for i in range(6, 12):
            h = allblocks.blocks[i](h)
        Y = h.numpy().astype(np.float32)
        st_q = {"per_win_s": [0.0] * len(X0)}
        print("[sm-npu] tail b6-11 en FP32 CPU", flush=True)
    else:
        X6r = ((X6 - X6.mean(-1, keepdims=True)) @ Q).astype(np.float32)
        Yr, st_q = run_stages(HEF_QR, X6r, tmp, "q", max_per_worker=6, dim=768)
        Y = (Yr @ Q.T).astype(np.float32)
    Yc = Y - Y.mean(-1, keepdims=True)
    refc = ref_pre - ref_pre.mean(-1, keepdims=True)
    cos_pre = [float(np.dot(Yc[i].ravel(), refc[i].ravel()) / (np.linalg.norm(Yc[i]) * np.linalg.norm(refc[i]) + 1e-12)) for i in range(len(Y))]
    # standardized (per-token) cos = honest metric
    Ys = Yc / (Yc.std(-1, keepdims=True) + 1e-6)
    refs = refc / (refc.std(-1, keepdims=True) + 1e-6)
    cos_std = [float(np.dot(Ys[i].ravel(), refs[i].ravel()) / (np.linalg.norm(Ys[i]) * np.linalg.norm(refs[i]) + 1e-12)) for i in range(len(Y))]
    enc_out = enc.layer_norm(torch.from_numpy(Y)).numpy()
    cos_post = [float(np.dot(enc_out[i].ravel(), ref_enc[i].ravel()) / (np.linalg.norm(enc_out[i]) * np.linalg.norm(ref_enc[i]) + 1e-12)) for i in range(len(enc_out))]
    enc_ms = 1000 * (np.mean(st_r["per_win_s"]) + np.mean(st_q["per_win_s"]))
    print(f"[sm-npu] cos pre-ln {np.mean(cos_pre):.3f} | cos_std {np.mean(cos_std):.3f} (min {np.min(cos_std):.3f}) | post-ln {np.mean(cos_post):.3f} | {enc_ms:.0f} ms/win", flush=True)

    rows = []
    for ci, c in enumerate(clips):
        idx = [i for i, o in enumerate(owners) if o == ci]
        t = time.perf_counter()
        hyp = []
        from transformers.modeling_outputs import BaseModelOutput
        for i in idx:
            inp = torch.from_numpy(enc_out[i:i + 1])
            gen = hf.generate(encoder_outputs=BaseModelOutput(last_hidden_state=inp), language=c["lang"], task="transcribe", max_new_tokens=224)
            hyp.append(processor.batch_decode(gen, skip_special_tokens=True)[0])
        hyp = " ".join(hyp)
        dec_s = time.perf_counter() - t
        enc_s = len(idx) * enc_ms / 1000
        w = word_error_rate(c["ref"], hyp)
        rows.append({"audio": c["audio"], "lang": c["lang"], "wer": round(w, 4),
                     "x_rt": round(c["dur"] / (enc_s + dec_s), 2), "hyp": hyp[:120]})
        print(f"[sm-npu] {c['audio']}: WER {w*100:.1f}%  {c['dur']/(enc_s+dec_s):.2f}x RT", flush=True)

    out = {"model": a.model_dir, "enc_ms_per_10s": round(enc_ms, 1), "cos_pre": round(float(np.mean(cos_pre)), 4),
           "cos_std": round(float(np.mean(cos_std)), 4), "cos_post": round(float(np.mean(cos_post)), 4),
           "mean_wer": round(float(np.mean([r["wer"] for r in rows])), 4), "clips": rows}
    p = ROOT / "bench/results/stt_whisper_small_fr_npu.json"
    p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[saved] {p}", flush=True)


if __name__ == "__main__":
    main()
