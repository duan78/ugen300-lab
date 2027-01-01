"""export_turbo_stem_ln_onnx.py - Export Whisper-large-v3-turbo stem + ln_post to ONNX
so Whisper-Large-v3-Turbo hybrid v3 runs 100% zero-PyTorch (faster_whisper mel + ORT stem
+ b00_15 NPU + ORT INT8 b16_19/b20_31 + ORT ln_post + CT2 turbo decoder).

Host-only (CPU): safe, never touches the UGen300 device.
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
OUT = DL / "whisper_turbo_tail_onnx"
PT = DL / "whisper_openai_pt" / "large-v3-turbo.pt"
sys.path.insert(0, str(HERE))


class TurboStem(nn.Module):
    def __init__(self, enc):
        super().__init__()
        self.conv1 = enc.conv1
        self.conv2 = enc.conv2
        self.register_buffer("pos", enc.positional_embedding[:500].detach().clone())

    def forward(self, mel):
        # mel: [1, 128, 1000]
        h = F.gelu(self.conv1(mel))
        h = F.gelu(self.conv2(h)).permute(0, 2, 1)
        return h[:, :500, :] + self.pos.unsqueeze(0)


class TurboLnPost(nn.Module):
    def __init__(self, ln):
        super().__init__()
        self.ln = ln

    def forward(self, x):
        return self.ln(x)


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    af, bf = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_grad_enabled(False)
    import onnxruntime as ort
    import whisper
    from faster_whisper.feature_extractor import FeatureExtractor
    from whisper_turbo_hybrid import load_wav, split_audio_smart

    model = whisper.load_model(str(PT), download_root=str(DL / "whisper_openai_pt"))
    enc = model.encoder
    seg = np.pad(split_audio_smart(load_wav(ROOT / "bench/audio/en_5s.wav"), max_sec=10.0)[0], (0, 160000))[:160000]
    mel_t = whisper.log_mel_spectrogram(torch.from_numpy(seg), n_mels=128)[:, :1000].unsqueeze(0)

    stem = TurboStem(enc).eval()
    stem_onnx = OUT / "stem.onnx"
    torch.onnx.export(stem, mel_t, str(stem_onnx), opset_version=18, input_names=["mel"], output_names=["x0"], do_constant_folding=True)
    sess_stem = ort.InferenceSession(str(stem_onnx), providers=["CPUExecutionProvider"])
    ref_x0 = stem(mel_t).numpy()
    ort_x0 = sess_stem.run(["x0"], {"mel": mel_t.numpy()})[0]
    stem_cos = _cos(ref_x0, ort_x0)

    ln = TurboLnPost(enc.ln_post).eval()
    ln_onnx = OUT / "ln_post.onnx"
    dummy_y = torch.randn(1, 500, 1280)
    torch.onnx.export(ln, dummy_y, str(ln_onnx), opset_version=18, input_names=["x"], output_names=["y"], do_constant_folding=True)
    sess_ln = ort.InferenceSession(str(ln_onnx), providers=["CPUExecutionProvider"])
    ref_ln = ln(dummy_y).numpy()
    ort_ln = sess_ln.run(["y"], {"x": dummy_y.numpy()})[0]
    ln_cos = _cos(ref_ln, ort_ln)

    fw_fe = FeatureExtractor(feature_size=128, sampling_rate=16000, hop_length=160, chunk_length=30, n_fft=400)
    mel_fw = fw_fe(seg)[:128, :1000]
    mel_cos = _cos(mel_t[0].numpy(), mel_fw)
    mel_diff = float(np.max(np.abs(mel_t[0].numpy() - mel_fw)))

    rep = {
        "stem_cos": round(stem_cos, 6),
        "ln_cos": round(ln_cos, 6),
        "fw_mel_128_cos": round(mel_cos, 6),
        "fw_mel_128_max_diff": round(mel_diff, 6),
    }
    print(json.dumps(rep, indent=2), flush=True)
    (OUT / "stem_ln_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
