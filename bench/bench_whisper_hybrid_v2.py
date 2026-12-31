"""bench_whisper_hybrid_v2.py - Fast Hybrid Whisper-Small (NPU b00_05 + CPU tail + CTranslate2 INT8 decoder).

Replaces the slow HF PyTorch FP32 decoder with `CTranslate2WhisperDecoder` (INT8 KV-cache via
StorageView accepting external NPU encoder outputs). Measures per-stage latency, total xRT, and WER
on en_5s/30s/60s and fr_5s/30s/60s.
"""
from __future__ import annotations

import json
import sys
import time
import unicodedata
import wave
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "custom_models" / "whisper_fr_finetune"))

from ugen300.device import exit_now, get_device  # noqa: E402
from ugen300.stt import CTranslate2WhisperDecoder  # noqa: E402
from export_whisper_small_chunks import Body  # noqa: E402

HEF_B00_05 = ROOT / "custom_models/_downloads/whisper_small_enc_chunks/b00_05/build/wtsm_enc_b00_05.hef"
CT2_DIR = ROOT / "custom_models/_downloads/fw_small_ct2"


def load_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0


def normalise(text: str) -> str:
    text = "".join(c for c in unicodedata.normalize("NFKD", text.lower()) if not unicodedata.combining(c))
    return " ".join("".join(c for c in text if c.isalnum() or c in " '-").split())


def wer(ref: str, hyp: str) -> float:
    r, h = normalise(ref).split(), normalise(hyp).split()
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(prev + (r[i - 1] != h[j - 1]), d[j] + 1, d[j - 1] + 1)
            prev, d[j] = d[j], cur
    return d[len(h)] / max(1, len(r))


def split_10s(audio: np.ndarray, sr: int = 16000) -> list[np.ndarray]:
    win = 10 * sr
    chunks = []
    for i in range(0, max(1, len(audio)), win):
        seg = audio[i : i + win]
        if len(seg) < win:
            seg = np.pad(seg, (0, win - len(seg)))
        chunks.append(seg)
    return chunks


def main() -> None:
    from hailo_platform import FormatType
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    torch.set_grad_enabled(False)
    dev = get_device()
    im = dev.vdevice.create_infer_model(str(HEF_B00_05))
    im.input().set_format_type(FormatType.UINT8)
    im.output().set_format_type(FormatType.FLOAT32)
    cm = im.configure()
    dev.keep(im, cm)
    in_buf = np.zeros(im.input().shape, dtype=np.uint8)
    out_buf = np.empty(im.output().shape, dtype=np.float32)
    qi = im.input().quant_infos[0]
    in_scale, in_zp = float(qi.qp_scale), float(qi.qp_zp)
    b = cm.create_bindings(input_buffers={im.input().name: in_buf}, output_buffers={im.output().name: out_buf})
    dev.keep(b, in_buf, out_buf)

    hf = WhisperForConditionalGeneration.from_pretrained("openai/whisper-small").float().eval()
    proc = WhisperProcessor.from_pretrained("openai/whisper-small")
    enc = hf.model.encoder
    blocks = Body(hf, 0, 12).eval()
    ct2_dec = CTranslate2WhisperDecoder(CT2_DIR, compute_type="int8")

    rows = []
    for wav in sorted((ROOT / "bench/audio").glob("*.wav")):
        audio = load_wav(wav)
        dur = len(audio) / 16000.0
        lang = wav.with_suffix(".lang").read_text().strip() if wav.with_suffix(".lang").exists() else "fr"
        ref = wav.with_suffix(".txt").read_text(encoding="utf-8").strip()
        wins = split_10s(audio)

        t_stem = t_npu = t_tail = t_dec = 0.0
        texts = []
        for w in wins:
            t0 = time.perf_counter()
            mel = proc.feature_extractor(w, sampling_rate=16000, return_tensors="pt").input_features[0]
            h = F.gelu(enc.conv1(mel.unsqueeze(0)))
            h = F.gelu(enc.conv2(h))
            x0 = (h.squeeze(0).permute(1, 0)[:500] + enc.embed_positions.weight[:500]).numpy()
            t_stem += time.perf_counter() - t0

            t0 = time.perf_counter()
            q = np.clip(np.round(x0 / in_scale + in_zp), 0, 255).astype(np.uint8)
            np.copyto(in_buf, q.reshape(in_buf.shape))
            cm.run([b], 10000)
            x6 = out_buf.reshape(1, 500, 768).copy()
            t_npu += time.perf_counter() - t0

            t0 = time.perf_counter()
            ht = torch.from_numpy(x6)
            for i in range(6, 12):
                ht = blocks.blocks[i](ht)
            enc_out = enc.layer_norm(ht).numpy().astype(np.float32)
            t_tail += time.perf_counter() - t0

            t0 = time.perf_counter()
            texts.append(ct2_dec.decode(enc_out, language=lang))
            t_dec += time.perf_counter() - t0

        hyp = " ".join(texts).strip()
        tot = t_stem + t_npu + t_tail + t_dec
        row = {
            "audio": wav.stem,
            "lang": lang,
            "dur_s": round(dur, 2),
            "total_s": round(tot, 2),
            "x_rt": round(dur / max(1e-6, tot), 2),
            "wer_pct": round(100.0 * wer(ref, hyp), 1),
            "stem_ms": round(t_stem * 1000, 1),
            "npu_ms": round(t_npu * 1000, 1),
            "tail_ms": round(t_tail * 1000, 1),
            "ct2_dec_ms": round(t_dec * 1000, 1),
            "hyp": hyp[:160],
        }
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)

    out_p = ROOT / "bench/results/unlock_whisper_small_hybrid_v2.json"
    out_p.write_text(json.dumps({"results": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[saved] {out_p}", flush=True)
    exit_now(0)


if __name__ == "__main__":
    main()
