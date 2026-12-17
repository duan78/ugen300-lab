"""whisper_turbo_fp16_eval.py - 100 % HEF encoder with FP16 2-block chunks (b16_17..b30_31).

Pipeline per 10 s window:
  host stem -> [b00_07 + b08_15 raw INT8 HEF] -> x16
  -> [8 FP16 chunks wturbo_encf_b{lo}_{hi}_a16_w16.hef, chained raw, NO rotation]
  -> host ln_post -> decoder (CPU PyTorch + 4 NPU decoder HEFs v2)
Reports post-ln cos (what the decoder sees), WER per clip, ms per 10 s window, x RT.
Usage: python whisper_turbo_fp16_eval.py [--precision a16_w8] [--fp32-stage-a]
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import whisper

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
DL = ROOT / "custom_models" / "_downloads"
sys.path.insert(0, str(HERE))
from whisper_turbo_hybrid import decode_cpu, load_wav, split_audio_smart, word_error_rate  # noqa: E402
from whisper_turbo_quarot_eval2 import run_stages, DEC_WORKER  # noqa: E402

RAW = DL / "whisper_turbo_enc_chunks"
FP16 = DL / "whisper_turbo_enc_chunks_fp16"
HEF_A = [RAW / "b00_07/build/wturbo_enc_b00_07.hef", RAW / "b08_15/build/wturbo_enc_b08_15.hef"]
CHUNKS = [f"b{lo}_{lo + 1}" for lo in range(16, 31, 2)]
DEC = [DL / f"whisper_turbo_dec_1blk_v2/b{i}/build/wturbo_dec_b{i}.hef" for i in range(4)]


def main():
    precision = "a16_w16"
    if "--precision" in sys.argv:
        precision = sys.argv[sys.argv.index("--precision") + 1]
    torch.set_grad_enabled(False)
    pt = whisper.load_model("large-v3-turbo", download_root=str(DL / "whisper_openai_pt")).float().eval()
    HEF_B = [FP16 / f"{t}/build/wturbo_encf_{t}_{precision}.hef" for t in CHUNKS]
    missing = [str(h) for h in HEF_B if not h.exists()]
    if missing:
        raise SystemExit(f"missing FP16 HEFs: {missing}")

    clips, X0, langs, owners = [], [], [], []
    for wav in sorted((ROOT / "bench/audio").glob("*.wav")):
        ref = wav.with_suffix(".txt")
        if not ref.exists():
            continue
        lang = wav.with_suffix(".lang").read_text().strip()
        audio = load_wav(wav)
        segs = split_audio_smart(audio, max_sec=10.0)
        clips.append({"audio": wav.stem, "lang": lang, "dur": len(audio) / 16000, "ref": ref.read_text(encoding="utf-8").strip(), "n": len(segs)})
        for seg in segs:
            seg = np.pad(seg, (0, max(0, 160000 - len(seg))))[:160000]
            mel = whisper.log_mel_spectrogram(seg, n_mels=128)[:, :1000].unsqueeze(0)
            h = F.gelu(pt.encoder.conv1(mel))
            h = F.gelu(pt.encoder.conv2(h)).permute(0, 2, 1) + pt.encoder.positional_embedding[:500]
            X0.append(h.numpy()[0])
            langs.append(lang)
            owners.append(len(clips) - 1)
    X0 = np.stack(X0)
    print(f"[fp16] {len(clips)} clips, {len(X0)} windows, precision={precision}", flush=True)

    t = time.perf_counter()
    ref_enc = []
    for i in range(len(X0)):
        h = torch.from_numpy(X0[i:i + 1])
        for b in pt.encoder.blocks:
            h = b(h)
        ref_enc.append(pt.encoder.ln_post(h).numpy()[0])
    ref_enc = np.stack(ref_enc)
    print(f"[fp16] FP32 reference encoder in {time.perf_counter() - t:.1f}s", flush=True)

    tmp = Path(tempfile.mkdtemp(prefix="wtf16_"))
    if "--fp32-stage-a" in sys.argv:
        X16 = []
        for i in range(len(X0)):
            h = torch.from_numpy(X0[i:i + 1])
            for b in pt.encoder.blocks[:16]:
                h = b(h)
            X16.append(h.numpy()[0])
        X16 = np.stack(X16)
        st_a = {"per_win_s": [0.0] * len(X0)}
        print("[fp16] stage A en FP32 torch", flush=True)
    else:
        X16, st_a = run_stages(HEF_A, X0, tmp, "a")
    Y, st_f = run_stages(HEF_B, X16, tmp, "f", max_per_worker=8)

    enc = pt.encoder.ln_post(torch.from_numpy(Y.astype(np.float32))).numpy()
    cos = [float(np.dot(enc[i].ravel(), ref_enc[i].ravel()) / (np.linalg.norm(enc[i]) * np.linalg.norm(ref_enc[i]) + 1e-12)) for i in range(len(enc))]
    enc_ms = 1000 * (np.mean(st_a["per_win_s"]) + np.mean(st_f["per_win_s"]))
    print(f"[fp16] POST-ln cos mean={np.mean(cos):.4f} min={np.min(cos):.4f} | {enc_ms:.1f} ms/win (10 s)", flush=True)

    worker = DEC_WORKER.replace("%HERE%", str(HERE)).replace("%EMB%", str(DL / "whisper_turbo_dec_10s/decoder_embeddings.npz")).replace("%PT%", str(DL / "whisper_openai_pt"))
    wp = tmp / "dec_worker.py"
    wp.write_text(worker, encoding="utf-8")
    (tmp / "langs.json").write_text(json.dumps(langs))
    np.save(tmp / "enc.npy", enc)
    p = subprocess.run([sys.executable, str(wp), str(tmp / "enc.npy"), str(tmp / "langs.json"),
                        ",".join(str(d) for d in DEC), str(tmp / "dec.json")],
                       capture_output=True, text=True, timeout=7200, cwd=str(ROOT))
    npu = json.loads((tmp / "dec.json").read_text(encoding="utf-8")) if "DEC_OK" in p.stdout else None
    if npu is None:
        print(f"[fp16] NPU decoder failed: {(p.stdout + p.stderr)[-300:]}", flush=True)

    rows = []
    for ci, c in enumerate(clips):
        idx = [i for i, o in enumerate(owners) if o == ci]
        t = time.perf_counter()
        hyp_cpu = " ".join(decode_cpu(pt, enc[i:i + 1], language=langs[i]) for i in idx)
        cpu_s = time.perf_counter() - t
        row = {"audio": c["audio"], "lang": c["lang"], "dur_s": round(c["dur"], 2), "windows": len(idx),
               "enc_cos_mean": round(float(np.mean([cos[i] for i in idx])), 4),
               "wer_cpu_dec": round(word_error_rate(c["ref"], hyp_cpu), 4)}
        enc_s = len(idx) * enc_ms / 1000
        if npu:
            hyp_npu = " ".join(npu[i]["text"] for i in idx if npu[i]["text"])
            dec_s = sum(npu[i]["s"] for i in idx)
            row.update({"wer_npu_dec": round(word_error_rate(c["ref"], hyp_npu), 4), "enc_npu_s": round(enc_s, 2),
                        "dec_npu_s": round(dec_s, 2), "x_realtime_100pct_hef": round(c["dur"] / (enc_s + dec_s), 2),
                        "hyp_npu": hyp_npu[:200]})
        rows.append(row)
        print(f"[fp16] {c['audio']}: cos={row['enc_cos_mean']} WER cpu={row['wer_cpu_dec']:.1%}"
              + (f" npu={row['wer_npu_dec']:.1%} ({row['x_realtime_100pct_hef']}x RT)" if npu else ""), flush=True)

    report = {"precision": precision, "chunks": CHUNKS, "encoder_cos_mean": round(float(np.mean(cos)), 4),
              "encoder_cos_min": round(float(np.min(cos)), 4), "enc_ms_per_10s_window": round(enc_ms, 1), "clips": rows}
    out = ROOT / f"bench/results/stt_whisper_turbo_fp16_{precision}.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[saved] {out}", flush=True)


if __name__ == "__main__":
    main()
