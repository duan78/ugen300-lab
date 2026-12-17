"""whisper_turbo_quarot_eval.py - raw vs QuaRot blocks 16-31 for Whisper large-v3-turbo on the UGen300.

Pipeline per 10 s window (all encoder blocks on the module, run as HEF pairs in
subprocesses because 4 chunks = 88 contexts > the ~64 USB context table):
  host stem (conv1/conv2/pos) -> [b00_07 + b08_15 raw]  -> x16
  RAW   : [b16_23 + b24_31 raw]                          -> y
  QUAROT: x16r = center(x16) @ Q -> [encq b16_23 + b24_31] -> y = y_r @ Q^T
  host ln_post -> decoder:
     cpu : 4-layer PyTorch decoder (isolates the encoder quality)
     npu : 4-layer decoder HEFs (whisper_turbo_dec_1blk_v2, 100 % module)
Reports encoder cosine vs the FP32 PyTorch encoder, WER per clip and timings.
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

RAW = DL / "whisper_turbo_enc_chunks"
QR = DL / "whisper_turbo_enc_chunks_quarot"
HEF_A = [RAW / "b00_07/build/wturbo_enc_b00_07.hef", RAW / "b08_15/build/wturbo_enc_b08_15.hef"]
HEF_B_RAW = [RAW / "b16_23/build/wturbo_enc_b16_23.hef", RAW / "b24_31/build/wturbo_enc_b24_31.hef"]
HEF_B_QR = [QR / "b16_23/build/wturbo_encq_b16_23.hef", QR / "b24_31/build/wturbo_encq_b24_31.hef"]
DEC = [DL / f"whisper_turbo_dec_1blk_v2/b{i}/build/wturbo_dec_b{i}.hef" for i in range(4)]

DEC_WORKER = r"""
import sys, json, time, numpy as np
sys.path.insert(0, r'%HERE%')
from whisper_turbo_pure_hef import PureHefWhisperTurbo
enc = np.load(sys.argv[1]); langs = json.loads(open(sys.argv[2]).read())
r = PureHefWhisperTurbo('', sys.argv[3], r'%EMB%', r'%PT%', dec_host_ln=True)
out = []
for i in range(enc.shape[0]):
    t = time.perf_counter(); txt, st = r.decode_chunk(enc[i:i+1], language=langs[i])
    out.append({'text': txt, 'steps': st, 's': time.perf_counter() - t})
open(sys.argv[4], 'w', encoding='utf-8').write(json.dumps(out, ensure_ascii=False))
print('DEC_OK', flush=True)
r.bc.exit_now(0)
"""


def run_pair(hefs, x, tmp: Path, tag: str):
    i, o, s = tmp / f"{tag}_in.npy", tmp / f"{tag}_out.npy", tmp / f"{tag}_stats.json"
    np.save(i, x.astype(np.float32))
    p = subprocess.run([sys.executable, str(HERE / "run_hef_pair_worker.py"), "--hefs", ",".join(str(h) for h in hefs),
                        "--in-npy", str(i), "--out-npy", str(o), "--stats-json", str(s)],
                       capture_output=True, text=True, timeout=3600, cwd=str(ROOT))
    if p.returncode != 0 or not o.exists():
        raise RuntimeError(f"{tag} pair worker failed: {(p.stdout + p.stderr)[-600:]}")
    print(p.stdout.strip().splitlines()[-1], flush=True)
    return np.load(o), json.loads(s.read_text())


def main():
    torch.set_grad_enabled(False)
    pt = whisper.load_model("large-v3-turbo", download_root=str(DL / "whisper_openai_pt")).float().eval()
    Q = np.load(DL / "whisper_turbo_quarot_b20" / "ref_b20.npz")["Q"].astype(np.float32)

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
    print(f"[eval] {len(clips)} clips, {len(X0)} windows", flush=True)

    t = time.perf_counter()
    ref_enc = []
    for i in range(len(X0)):
        h = torch.from_numpy(X0[i:i + 1])
        for b in pt.encoder.blocks:
            h = b(h)
        ref_enc.append(pt.encoder.ln_post(h).numpy()[0])
    ref_enc = np.stack(ref_enc)
    print(f"[eval] FP32 reference encoder on CPU in {time.perf_counter() - t:.1f}s", flush=True)

    tmp = Path(tempfile.mkdtemp(prefix="wtq_"))
    X16, st_a = run_pair(HEF_A, X0, tmp, "a")
    variants = {}
    Y_raw, st_raw = run_pair(HEF_B_RAW, X16, tmp, "braw")
    X16r = (X16 - X16.mean(-1, keepdims=True)) @ Q
    Yr, st_qr = run_pair(HEF_B_QR, X16r.astype(np.float32), tmp, "bqr")
    for name, Y, st in (("raw", Y_raw, st_raw), ("quarot", Yr @ Q.T, st_qr)):
        enc = pt.encoder.ln_post(torch.from_numpy(Y.astype(np.float32))).numpy()
        cos = [float(np.dot(enc[i].ravel(), ref_enc[i].ravel()) / (np.linalg.norm(enc[i]) * np.linalg.norm(ref_enc[i]) + 1e-12)) for i in range(len(enc))]
        variants[name] = {"enc": enc, "cos": cos, "enc_ms_per_win": 1000 * (np.mean(st_a["per_win_s"]) + np.mean(st["per_win_s"]))}
        print(f"[eval] {name}: encoder cos vs FP32 mean={np.mean(cos):.4f} min={np.min(cos):.4f} | {variants[name]['enc_ms_per_win']:.1f} ms/win", flush=True)

    # Decoders
    report = {"windows": len(X0), "variants": {}}
    worker = DEC_WORKER.replace("%HERE%", str(HERE)).replace("%EMB%", str(DL / "whisper_turbo_dec_10s/decoder_embeddings.npz")).replace("%PT%", str(DL / "whisper_openai_pt"))
    wp = tmp / "dec_worker.py"
    wp.write_text(worker, encoding="utf-8")
    (tmp / "langs.json").write_text(json.dumps(langs))
    for name, v in variants.items():
        cpu_txt, cpu_s = [], []
        for i in range(len(v["enc"])):
            t = time.perf_counter()
            cpu_txt.append(decode_cpu(pt, v["enc"][i:i + 1], language=langs[i]))
            cpu_s.append(time.perf_counter() - t)
        np.save(tmp / f"enc_{name}.npy", v["enc"])
        p = subprocess.run([sys.executable, str(wp), str(tmp / f"enc_{name}.npy"), str(tmp / "langs.json"),
                            ",".join(str(d) for d in DEC), str(tmp / f"dec_{name}.json")],
                           capture_output=True, text=True, timeout=3600, cwd=str(ROOT))
        npu = json.loads((tmp / f"dec_{name}.json").read_text(encoding="utf-8")) if "DEC_OK" in p.stdout else None
        if npu is None:
            print(f"[eval] NPU decoder failed for {name}: {(p.stdout + p.stderr)[-400:]}", flush=True)
        rows = []
        for ci, c in enumerate(clips):
            idx = [i for i, o in enumerate(owners) if o == ci]
            hyp_cpu = " ".join(cpu_txt[i] for i in idx if cpu_txt[i])
            row = {"audio": c["audio"], "lang": c["lang"], "dur_s": round(c["dur"], 2), "windows": len(idx),
                   "enc_cos_mean": round(float(np.mean([v["cos"][i] for i in idx])), 4),
                   "wer_cpu_dec": round(word_error_rate(c["ref"], hyp_cpu), 4)}
            enc_s = len(idx) * v["enc_ms_per_win"] / 1000
            if npu:
                hyp_npu = " ".join(npu[i]["text"] for i in idx if npu[i]["text"])
                dec_s = sum(npu[i]["s"] for i in idx)
                row.update({"wer_npu_dec": round(word_error_rate(c["ref"], hyp_npu), 4), "enc_npu_s": round(enc_s, 2),
                            "dec_npu_s": round(dec_s, 2), "x_realtime_100pct_hef": round(c["dur"] / (enc_s + dec_s), 2),
                            "hyp_npu": hyp_npu[:200]})
            rows.append(row)
            print(f"[eval] {name} {c['audio']}: cos={row['enc_cos_mean']} WER cpu-dec={row['wer_cpu_dec']:.1%}"
                  + (f" npu-dec={row['wer_npu_dec']:.1%} ({row['x_realtime_100pct_hef']}x RT)" if npu else ""), flush=True)
        report["variants"][name] = {"enc_cos_mean": round(float(np.mean(v["cos"])), 4), "enc_cos_min": round(float(np.min(v["cos"])), 4),
                                    "enc_ms_per_10s_window": round(v["enc_ms_per_win"], 1), "clips": rows}
    out = ROOT / "bench/results/stt_whisper_turbo_quarot.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[saved] {out}", flush=True)


if __name__ == "__main__":
    main()
