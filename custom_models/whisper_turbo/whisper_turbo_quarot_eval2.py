"""whisper_turbo_quarot_eval2.py - QuaRot 2-block chunks (b16_17..b30_31) on the UGen300.

Same protocol as whisper_turbo_quarot_eval.py, but the QuaRot half is 8 chunks of 2
blocks (an 8-block QuaRot chunk makes the DFC backend allocator hit the 1h watchdog;
2-block chunks compile in minutes). The 8 encq HEFs are chained in ONE worker process
(~4 contexts each = ~32 total, under the ~64 USB context table); if that exceeds the
table, the worker fails and we fall back to two groups of 4.

Pipeline per 10 s window:
  host stem -> [b00_07 + b08_15 raw HEF] -> x16
  QUAROT: x16r = center(x16) @ Q -> [encq b16_17 ... b30_31] -> y = y_r @ Q^T
  host ln_post -> decoder (CPU PyTorch and/or 4 NPU decoder HEFs v2)
Reports encoder cosine vs FP32, WER per clip, ms per 10 s window, x realtime 100 % HEF.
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
# 100 % QuaRot, 1 block per HEF: raw 1-block chunks compile badly (cos 0.12 on b16_16),
# QuaRot 1-block chunks are faithful (cos 0.996 on b20_20). Rotation starts at block 16.
CHUNKS = [f"b{b}_{b}" for b in range(16, 32)]
HEF_B_QR = [QR / f"{t}/build/wturbo_encq_{t}.hef" for t in CHUNKS]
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


def run_stages(hefs, x, tmp: Path, tag: str, max_per_worker: int = 8, dim: int = 1280):
    """Run a chain of HEFs on batch x in subprocesses of at most max_per_worker HEFs.

    NEVER submit more than ~8 HEFs to one worker: 16 HEFs = ~48-64 contexts, which
    overflows the USB context table, wedges the module ("Lost communication with the
    server") and leaves later workers reading garbage (cos 0.05 with no error)."""
    cur = x.astype(np.float32)
    all_per_win = []
    for gi in range(0, len(hefs), max_per_worker):
        grp = hefs[gi:gi + max_per_worker]
        i, o, s = tmp / f"{tag}_{gi}_in.npy", tmp / f"{tag}_{gi}_out.npy", tmp / f"{tag}_{gi}_stats.json"
        np.save(i, cur)
        p = subprocess.run([sys.executable, str(HERE / "run_hef_pair_worker.py"), "--hefs", ",".join(str(h) for h in grp),
                            "--in-npy", str(i), "--out-npy", str(o), "--stats-json", str(s), "--dim", str(dim)],
                           capture_output=True, text=True, timeout=7200, cwd=str(ROOT))
        if p.returncode != 0 or not o.exists():
            raise RuntimeError(f"{tag} group {gi} failed: {(p.stdout + p.stderr)[-400:]}")
        print(p.stdout.strip().splitlines()[-1], flush=True)
        st = json.loads(s.read_text())
        all_per_win += st["per_win_s"]
        cur = np.load(o)
    return cur, {"per_win_s": all_per_win}


def main():
    torch.set_grad_enabled(False)
    pt = whisper.load_model("large-v3-turbo", download_root=str(DL / "whisper_openai_pt")).float().eval()
    Q = np.load(DL / "whisper_turbo_quarot_b20" / "ref_b20.npz")["Q"].astype(np.float32)
    missing = [str(h) for h in HEF_B_QR if not h.exists()]
    if missing:
        raise SystemExit(f"missing HEFs (compile_quarot_1blk.sh en cours ?): {missing}")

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
    if "--use-calib" in sys.argv:
        # diagnostic : remplacer X0 (stem des wav) par la calibration b16_23 (deja post-stage-A)
        calib = np.load(DL / "whisper_turbo_enc_chunks" / "b16_23" / "calib_b16_23.npy").astype(np.float32)
        X0 = calib.reshape(calib.shape[0], 500, 1280)[:2]
        clips = clips[:1]
        owners = [0] * len(X0)
        langs = langs[:len(X0)]
    print(f"[eval2] {len(clips)} clips, {len(X0)} windows", flush=True)

    t = time.perf_counter()
    ref_enc = []
    for i in range(len(X0)):
        h = torch.from_numpy(X0[i:i + 1])
        for b in pt.encoder.blocks:
            h = b(h)
        ref_enc.append(pt.encoder.ln_post(h).numpy()[0])
    ref_enc = np.stack(ref_enc)
    print(f"[eval2] FP32 reference encoder in {time.perf_counter() - t:.1f}s", flush=True)

    tmp = Path(tempfile.mkdtemp(prefix="wtq2_"))
    if "--use-calib" in sys.argv:
        X16 = X0  # calib = deja post-stage-A (blocs 0-15)
        st_a = {"per_win_s": [0.0] * len(X0)}
        print("[eval2] entree = calib_b16_23 (post-stage-A)", flush=True)
    elif "--fp32-stage-a" in sys.argv:
        X16 = []
        for i in range(len(X0)):
            h = torch.from_numpy(X0[i:i + 1])
            for b in pt.encoder.blocks[:16]:
                h = b(h)
            X16.append(h.numpy()[0])
        X16 = np.stack(X16)
        st_a = {"per_win_s": [0.0] * len(X0)}
        print("[eval2] stage A en FP32 torch (16 blocs)", flush=True)
    else:
        X16, st_a = run_stages(HEF_A, X0, tmp, "a")
    X16r = ((X16 - X16.mean(-1, keepdims=True)) @ Q).astype(np.float32)
    Yr, st_qr = run_stages(HEF_B_QR, X16r, tmp, "bqr")
    Y = Yr @ Q.T
    Y = Y - Y.mean(-1, keepdims=True)  # le fold QuaRot suppose un flux centre avant ln_post

    # cos pre-ln_post (fidélité brute des chunks) + post-ln (ce que voit le décodeur)
    ref_pre = []
    for i in range(len(X0)):
        h = torch.from_numpy(X0[i:i + 1])
        for b in pt.encoder.blocks:
            h = b(h)
        ref_pre.append(h.numpy()[0])
    ref_pre = np.stack(ref_pre)
    Yc = Y - Y.mean(-1, keepdims=True)
    refc = ref_pre - ref_pre.mean(-1, keepdims=True)
    cos_pre = [float(np.dot(Yc[i].ravel(), refc[i].ravel()) / (np.linalg.norm(Yc[i]) * np.linalg.norm(refc[i]) + 1e-12)) for i in range(len(Y))]
    enc = pt.encoder.ln_post(torch.from_numpy(Y.astype(np.float32))).numpy()
    cos = [float(np.dot(enc[i].ravel(), ref_enc[i].ravel()) / (np.linalg.norm(enc[i]) * np.linalg.norm(ref_enc[i]) + 1e-12)) for i in range(len(enc))]
    enc_ms = 1000 * (np.mean(st_a["per_win_s"]) + np.mean(st_qr["per_win_s"]))
    print(f"[eval2] cos PRE-ln mean={np.mean(cos_pre):.4f} min={np.min(cos_pre):.4f} | POST-ln mean={np.mean(cos):.4f}", flush=True)
    print(f"[eval2] quarot-2blk: encoder cos mean={np.mean(cos):.4f} min={np.min(cos):.4f} | {enc_ms:.1f} ms/win (10 s)", flush=True)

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
        print(f"[eval2] NPU decoder failed: {(p.stdout + p.stderr)[-400:]}", flush=True)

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
        print(f"[eval2] {c['audio']}: cos={row['enc_cos_mean']} WER cpu={row['wer_cpu_dec']:.1%}"
              + (f" npu={row['wer_npu_dec']:.1%} ({row['x_realtime_100pct_hef']}x RT)" if npu else ""), flush=True)

    report = {"chunks": CHUNKS, "encoder_cos_mean": round(float(np.mean(cos)), 4), "encoder_cos_min": round(float(np.min(cos)), 4),
              "enc_ms_per_10s_window": round(enc_ms, 1), "clips": rows}
    out = ROOT / "bench/results/stt_whisper_turbo_quarot_2blk.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[saved] {out}", flush=True)


if __name__ == "__main__":
    main()
