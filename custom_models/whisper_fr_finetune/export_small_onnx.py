"""export_small_onnx.py - Export Whisper-Small encoder stem (conv1+conv2+pos_emb) and
tail (blocks 6-11 + layer_norm) to ONNX + ORT Dynamic INT8 (cos-gated against PyTorch).

Removes the PyTorch/Transformers dependency from the Whisper-Small NPU hybrid encoder
AND accelerates the b6-b11 CPU tail ~3-4x (same technique proven in S5 for Turbo).

Host-only (CPU): safe, never touches the UGen300 device.
Outputs under custom_models/_downloads/whisper_small_ort/:
  stem.onnx              ([1, 80, 1000] mel -> [1, 500, 768])
  tail_b06_11.onnx       ([1, 500, 768] -> [1, 500, 768])
  tail_b06_11.int8.onnx  (kept if cos >= 0.99 vs PyTorch FP32)
  export_report.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DL = ROOT / "custom_models" / "_downloads"
OUT = DL / "whisper_small_ort"
sys.path.insert(0, str(HERE.parent / "whisper_turbo"))


class WhisperStem(nn.Module):
    def __init__(self, enc):
        super().__init__()
        self.conv1 = enc.conv1
        self.conv2 = enc.conv2
        # register only the 500 frames matching a 10 s window
        self.register_buffer("pos", enc.embed_positions.weight[:500].detach().clone())

    def forward(self, mel):
        # mel: [1, 80, 1000]
        h = F.gelu(self.conv1(mel))
        h = F.gelu(self.conv2(h))
        return h.permute(0, 2, 1)[:, :500, :] + self.pos.unsqueeze(0)


class WhisperTail(nn.Module):
    def __init__(self, layers, ln):
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.ln = ln

    def forward(self, x):
        # x: [1, 500, 768]
        for layer in self.layers:
            out = layer(x, attention_mask=None, layer_head_mask=None)
            x = out[0] if isinstance(out, tuple) else out
        return self.ln(x)


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    af, bf = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_grad_enabled(False)
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    from whisper_turbo_hybrid import load_wav, split_audio_smart

    t0 = time.perf_counter()
    hf = WhisperForConditionalGeneration.from_pretrained("openai/whisper-small").float().eval()
    proc = WhisperProcessor.from_pretrained("openai/whisper-small")
    enc = hf.model.encoder
    print(f"[sm-ort] loaded openai/whisper-small in {time.perf_counter() - t0:.1f}s", flush=True)

    # Collect real mel windows (8 windows across EN/FR clips)
    mels = []
    for clip in ("en_5s", "fr_5s", "en_30s", "fr_30s", "en_60s", "fr_60s"):
        wav_p = ROOT / "bench" / "audio" / f"{clip}.wav"
        if not wav_p.exists():
            continue
        wav = load_wav(wav_p)
        for seg in split_audio_smart(wav, max_sec=10.0)[:2]:
            seg = np.pad(seg, (0, max(0, 160000 - len(seg))))[:160000]
            mel = proc.feature_extractor(seg, sampling_rate=16000, return_tensors="pt").input_features[0]
            mels.append(mel[:, :1000].numpy().astype(np.float32))
            if len(mels) >= 8:
                break
        if len(mels) >= 8:
            break
    print(f"[sm-ort] collected {len(mels)} real mel windows shape={mels[0].shape}", flush=True)

    # 1. Export Stem (keep FP32 — tiny & fast)
    stem = WhisperStem(enc).eval()
    stem_onnx = OUT / "stem.onnx"
    dummy_mel = torch.from_numpy(mels[0][None])
    torch.onnx.export(
        stem, dummy_mel, str(stem_onnx), opset_version=14,
        input_names=["mel"], output_names=["x0"], do_constant_folding=True,
    )
    sess_stem = ort.InferenceSession(str(stem_onnx), providers=["CPUExecutionProvider"])
    x0_refs = [stem(torch.from_numpy(m[None])).numpy() for m in mels]
    x0_orts = [sess_stem.run(["x0"], {"mel": m[None]})[0] for m in mels]
    stem_cos = float(np.mean([_cos(a, b) for a, b in zip(x0_refs, x0_orts)]))
    t = time.perf_counter()
    for _ in range(5):
        sess_stem.run(["x0"], {"mel": mels[0][None]})
    stem_ms = (time.perf_counter() - t) / 5 * 1000
    print(f"[sm-ort] stem.onnx cos={stem_cos:.6f} {stem_ms:.1f} ms/win", flush=True)

    # 2. Export Tail b6-11 + layer_norm
    # Produce realistic x6 by running blocks 0-5 in torch
    pre = nn.ModuleList(list(enc.layers[:6])).eval()
    x6s = []
    for x0 in x0_refs:
        h = torch.from_numpy(x0)
        for layer in pre:
            out = layer(h, attention_mask=None, layer_head_mask=None)
            h = out[0] if isinstance(out, tuple) else out
        x6s.append(h.numpy().astype(np.float32))

    tail = WhisperTail(list(enc.layers[6:12]), enc.layer_norm).eval()
    y_refs = [tail(torch.from_numpy(x)).numpy() for x in x6s]

    tail_onnx = OUT / "tail_b06_11.onnx"
    torch.onnx.export(
        tail, torch.from_numpy(x6s[0]), str(tail_onnx), opset_version=14,
        input_names=["x"], output_names=["y"], do_constant_folding=True,
    )
    sess_fp32 = ort.InferenceSession(str(tail_onnx), providers=["CPUExecutionProvider"])
    y_fp32 = [sess_fp32.run(["y"], {"x": x})[0] for x in x6s]
    fp32_cos = float(np.mean([_cos(a, b) for a, b in zip(y_refs, y_fp32)]))
    t = time.perf_counter()
    for _ in range(5):
        sess_fp32.run(["y"], {"x": x6s[0]})
    fp32_ms = (time.perf_counter() - t) / 5 * 1000
    t = time.perf_counter()
    for _ in range(5):
        tail(torch.from_numpy(x6s[0]))
    torch_ms = (time.perf_counter() - t) / 5 * 1000

    # INT8 Dynamic Quantization
    tail_int8 = OUT / "tail_b06_11.int8.onnx"
    quantize_dynamic(str(tail_onnx), str(tail_int8), weight_type=QuantType.QInt8)
    sess_int8 = ort.InferenceSession(str(tail_int8), providers=["CPUExecutionProvider"])
    y_int8 = [sess_int8.run(["y"], {"x": x})[0] for x in x6s]
    int8_cos = float(np.mean([_cos(a, b) for a, b in zip(y_refs, y_int8)]))
    t = time.perf_counter()
    for _ in range(5):
        sess_int8.run(["y"], {"x": x6s[0]})
    int8_ms = (time.perf_counter() - t) / 5 * 1000

    keep_int8 = int8_cos >= 0.99
    if not keep_int8:
        tail_int8.unlink(missing_ok=True)

    # Also verify pure-numpy mel parity against HF WhisperProcessor!
    from faster_whisper.feature_extractor import FeatureExtractor
    fw_fe = FeatureExtractor(feature_size=80, sampling_rate=16000, hop_length=160, chunk_length=30, n_fft=400)
    wav_sample = np.pad(split_audio_smart(load_wav(ROOT / "bench/audio/en_5s.wav"), max_sec=10.0)[0], (0, 160000))[:160000]
    mel_hf = proc.feature_extractor(wav_sample, sampling_rate=16000, return_tensors="pt").input_features[0][:, :1000].numpy()
    mel_fw = fw_fe(wav_sample)[:80, :1000]
    mel_max_diff = float(np.max(np.abs(mel_hf - mel_fw)))
    mel_cos = _cos(mel_hf, mel_fw)

    report = {
        "model": "openai/whisper-small",
        "stem": {"cos": round(stem_cos, 6), "ms": round(stem_ms, 2), "size_mb": round(stem_onnx.stat().st_size / 1e6, 2)},
        "tail_b06_11": {
            "torch_fp32_ms": round(torch_ms, 2),
            "ort_fp32_cos": round(fp32_cos, 6), "ort_fp32_ms": round(fp32_ms, 2),
            "ort_int8_cos": round(int8_cos, 6), "ort_int8_ms": round(int8_ms, 2),
            "keep_int8": keep_int8,
            "fp32_size_mb": round(tail_onnx.stat().st_size / 1e6, 2),
            "int8_size_mb": round(tail_int8.stat().st_size / 1e6, 2) if keep_int8 else None,
            "speedup_vs_torch": round(torch_ms / max(0.1, int8_ms if keep_int8 else fp32_ms), 2),
        },
        "fw_mel_parity": {"cos": round(mel_cos, 6), "max_abs_diff": round(mel_max_diff, 6)},
    }
    (OUT / "export_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
