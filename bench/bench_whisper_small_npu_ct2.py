"""bench_whisper_small_npu_ct2.py - S1 (NEXT_WORKSTREAMS): Whisper-Small with the FULL encoder
on the NPU (b00_05 raw HEF + b6..b11 QuaRot HEFs, already compiled on disk) and the
CTranslate2 INT8 decoder, i.e. the quality of stt_whisper_small_fr_npu.json (WER FR 11-21 %)
at hybrid-v2 speed.

Process layout (rule 12 compliant): THIS process never opens the VDevice — the HEF chains run
in run_stages subprocesses, so ctranslate2 is legal here (the crash only happens with an open
VDevice in the same process). torch/transformers host the stem, the QuaRot rotation and ln_post.

Usage:
  python bench/bench_whisper_small_npu_ct2.py                       # OpenAI decoder (fw_small_ct2)
  python bench/bench_whisper_small_npu_ct2.py --ct2-dir <fw_small_fr_ct2>   # fine-tuned decoder
Output: bench/results/stt_whisper_small_npu_ct2.json (per clip: x_rt, wer_pct, hyp).
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent / "custom_models" / "whisper_fr_finetune"
ROOT = HERE.parent.parent
DL = ROOT / "custom_models" / "_downloads"
sys.path.insert(0, str(HERE.parent / "whisper_turbo"))
sys.path.insert(0, str(HERE))

from whisper_turbo_hybrid import load_wav, split_audio_smart  # noqa: E402
from whisper_turbo_quarot_eval2 import run_stages  # noqa: E402
from export_whisper_small_chunks import Body  # noqa: E402

RAW = DL / "whisper_small_enc_chunks"
QR = DL / "whisper_small_enc_chunks_quarot"
HEF_RAW = [RAW / "b00_05/build/wtsm_enc_b00_05.hef"]
HEF_QR = [QR / f"b{b}_{b}/build/wtsm_encq_b{b}_{b}.hef" for b in range(6, 12)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=str(DL / "whisper_small_fr_lora"))
    ap.add_argument("--ct2-dir", default=str(DL / "fw_small_ct2"))
    ap.add_argument("--max-tokens", type=int, default=224)
    ap.add_argument("--rep", type=float, default=1.15, help="CT2 repetition_penalty")
    ap.add_argument("--cpu-tail", action="store_true",
                    help="blocks 6-11 in torch FP32 instead of the QuaRot HEFs (isolates encoder vs decoder)")
    ap.add_argument("--fixed-10s", action="store_true",
                    help="fixed 10 s windows (hybrid-v2 style) instead of silence-aware split: "
                         "isolates the padded-short-window hallucination from the HEF chain")
    ap.add_argument("--out", default=str(ROOT / "bench/results/stt_whisper_small_npu_ct2.json"))
    a = ap.parse_args()

    import numpy as np
    import torch
    import torch.nn.functional as F

    torch.set_grad_enabled(False)
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    from transformers.modeling_outputs import BaseModelOutput  # noqa: F401 (parity with eval)
    sys.path.insert(0, str(ROOT))
    from ugen300.stt import CTranslate2WhisperDecoder

    missing = [str(h) for h in HEF_RAW + HEF_QR if not h.exists()]
    if missing:
        raise SystemExit(f"missing HEFs: {missing}")

    hf = WhisperForConditionalGeneration.from_pretrained(a.model_dir).float().eval()
    processor = WhisperProcessor.from_pretrained(a.model_dir)
    enc = hf.model.encoder
    Q = np.load(DL / "whisper_small_quarot_Q.npz")["Q"].astype(np.float32)
    allblocks = Body(hf, 0, 12).eval()

    t_load = time.perf_counter()
    dec = CTranslate2WhisperDecoder(a.ct2_dir, compute_type="int8")
    print(f"[sm-npu-ct2] decoder {Path(a.ct2_dir).name} in {time.perf_counter()-t_load:.1f}s", flush=True)

    # windows (split on silence, <=10 s, never mid-word)
    clips, X0, owners, win_speech = [], [], [], []
    for wav in sorted((ROOT / "bench/audio").glob("*.wav")):
        ref = wav.with_suffix(".txt")
        if not ref.exists():
            continue
        lang = wav.with_suffix(".lang").read_text().strip()
        audio = load_wav(wav)
        if a.fixed_10s:
            win = 160000
            segs = [audio[i:i + win] for i in range(0, len(audio), win)]
            segs = [np.pad(s, (0, win - len(s)))[:win] for s in segs if len(s) > 1600]
            seg_lens = [min(len(s), win) for s in segs]
        else:
            segs = split_audio_smart(audio, max_sec=10.0)
            seg_lens = [len(s) for s in segs]
        for seg, sl in zip(segs, seg_lens):
            win_speech.append(sl / 16000.0)
        clips.append({"audio": wav.stem, "lang": lang, "dur": len(audio) / 16000,
                      "ref": ref.read_text(encoding="utf-8").strip(), "n": len(segs)})
        for seg in segs:
            seg = np.pad(seg, (0, max(0, 160000 - len(seg))))[:160000]
            mel = processor.feature_extractor(seg, sampling_rate=16000, return_tensors="pt").input_features[0]
            h = F.gelu(enc.conv1(mel.unsqueeze(0)))
            h = F.gelu(enc.conv2(h))
            h = h.squeeze(0).permute(1, 0)[:500] + enc.embed_positions.weight[:500]
            X0.append(h.numpy())
            owners.append(len(clips) - 1)
    X0 = np.stack(X0)
    print(f"[sm-npu-ct2] {len(clips)} clips, {len(X0)} windows", flush=True)

    # encoder on the NPU: b00_05 raw -> rotate -> 6x QuaRot 1-block -> un-rotate -> ln_post
    tmp = Path(tempfile.mkdtemp(prefix="wtsm_ct2_"))
    X6, st_r = run_stages(HEF_RAW, X0, tmp, "r", max_per_worker=4, dim=768)
    if a.cpu_tail:
        h = torch.from_numpy(X6)
        for i in range(6, 12):
            h = allblocks.blocks[i](h)
        Y = h.numpy().astype(np.float32)
        enc_ms = 1000 * float(np.mean(st_r["per_win_s"]))
        print("[sm-npu-ct2] tail b6-11 in torch FP32 (isolation run)", flush=True)
    else:
        X6r = ((X6 - X6.mean(-1, keepdims=True)) @ Q).astype(np.float32)
        Yr, st_q = run_stages(HEF_QR, X6r, tmp, "q", max_per_worker=6, dim=768)
        Y = (Yr @ Q.T).astype(np.float32)
        enc_ms = 1000 * (float(np.mean(st_r["per_win_s"])) + float(np.mean(st_q["per_win_s"])))
    enc_out = enc.layer_norm(torch.from_numpy(Y)).numpy()
    if not a.cpu_tail:
        # chain fidelity vs the FP32 reference (torch tail on the same windows) — the
        # chunk report's fp32_fold_cos checks the float fold only, never INT8-on-module
        h = torch.from_numpy(X6)
        for i in range(6, 12):
            h = allblocks.blocks[i](h)
        Y_ref = h.numpy().astype(np.float32)
        Yc = Y - Y.mean(-1, keepdims=True)
        refc = Y_ref - Y_ref.mean(-1, keepdims=True)
        cos_pre = [float(np.dot(Yc[i].ravel(), refc[i].ravel()) /
                         (np.linalg.norm(Yc[i]) * np.linalg.norm(refc[i]) + 1e-12)) for i in range(len(Y))]
        Ys = Yc / (Yc.std(-1, keepdims=True) + 1e-6)
        refs_ = refc / (refc.std(-1, keepdims=True) + 1e-6)
        cos_std = [float(np.dot(Ys[i].ravel(), refs_[i].ravel()) /
                         (np.linalg.norm(Ys[i]) * np.linalg.norm(refs_[i]) + 1e-12)) for i in range(len(Y))]
        print(f"[sm-npu-ct2] QuaRot chain vs FP32 ref: cos {np.mean(cos_pre):.3f} | "
              f"cos_std {np.mean(cos_std):.3f} (min {np.min(cos_std):.3f})", flush=True)
    print(f"[sm-npu-ct2] encoder on NPU: {enc_ms:.0f} ms/window", flush=True)

    rows = []
    for ci, c in enumerate(clips):
        idx = [i for i, o in enumerate(owners) if o == ci]
        t = time.perf_counter()
        hyp = []
        for i in idx:
            # token budget from the window's real speech duration: the decoder otherwise
            # rambles over the zero-padded tail (the multi-window quality killer)
            budget = max(32, min(a.max_tokens, int(win_speech[i] * 13.0) + 8))
            hyp.append(dec.decode(enc_out[i:i + 1].astype(np.float32), language=c["lang"],
                                  max_length=budget, repetition_penalty=a.rep))
        hyp = " ".join(hyp)
        dec_s = time.perf_counter() - t
        enc_s = len(idx) * enc_ms / 1000
        total = enc_s + dec_s
        rows.append({"clip": c["audio"], "audio_s": round(c["dur"], 1), "windows": len(idx),
                     "x_rt": round(c["dur"] / total, 2),
                     "enc_s": round(enc_s, 2), "dec_s": round(dec_s, 2),
                     "hyp": hyp})  # FULL text: the WER below must see the complete transcript
    # WER with the shared convention (bench_common), after the loop to keep imports at top usable
    sys.path.insert(0, str(ROOT / "bench"))
    import bench.bench_common as bc  # noqa: E402

    for r, c in zip(rows, clips):
        r["wer_pct"] = round(100 * bc.wer(c["ref"], r["hyp"]), 1)
        r["hyp_head"] = r["hyp"][:160]
        print(f"[sm-npu-ct2] {r['clip']}: WER {r['wer_pct']}%  {r['x_rt']}x RT (enc {r['enc_s']}s dec {r['dec_s']}s)", flush=True)

    out = {
        "model": Path(a.model_dir).name, "decoder": Path(a.ct2_dir).name,
        "enc_ms_per_10s": round(enc_ms, 1), "mean_wer": round(sum(r["wer_pct"] for r in rows) / len(rows), 2),
        "mean_x_rt": round(sum(r["x_rt"] for r in rows) / len(rows), 2),
        "decoder_ms_per_window": round(1000 * sum(r["dec_s"] for r in rows) / sum(r["windows"] for r in rows), 1),
        "clips": rows,
        "note": "full NPU encoder (b00_05 + 6x QuaRot b6-b11) + CTranslate2 INT8 decoder; "
                "host torch stem/rotation/ln_post; no VDevice in this process (rule 12 safe)",
    }
    Path(a.out).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[saved] {a.out}", flush=True)


if __name__ == "__main__":
    main()
