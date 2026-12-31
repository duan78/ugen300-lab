"""export_turbo_tail_onnx.py - S5: export the Whisper-large-v3-turbo encoder tail
(blocks 16-19 and 20-31) to ONNX from large-v3-turbo.pt, then try INT8 dynamic
quantization per zone with a cosine gate (FP32 fallback on the sink zone b20-31).

Host-only (CPU): no device, safe next to nothing. Outputs under
custom_models/_downloads/whisper_turbo_tail_onnx/:
  tail_b16_19.onnx / tail_b16_19.int8.onnx
  tail_b20_31.onnx / tail_b20_31.int8.onnx
plus tail_export_report.json (cos vs torch on real mel windows).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent               # custom_models/whisper_turbo
ROOT = HERE.parents[1]                               # repo root
DL = ROOT / "custom_models" / "_downloads"
sys.path.insert(0, str(HERE))

OUT = DL / "whisper_turbo_tail_onnx"
PT = DL / "whisper_openai_pt" / "large-v3-turbo.pt"


class Tail(nn.Module):
    def __init__(self, blocks):
        super().__init__()
        self.blocks = nn.ModuleList(blocks)

    def forward(self, x):
        for b in self.blocks:
            x = b(x)
        return x


def calib_windows(n: int = 8) -> np.ndarray:
    """Real encoder inputs: mel+stem of bench clips through the .pt stem."""
    import torch.nn.functional as F
    import whisper

    from whisper_turbo_hybrid import load_wav, split_audio_smart

    model = whisper.load_model(str(PT), download_root=str(DL / "whisper_openai_pt"))
    xs = []
    for clip in ("en_5s", "fr_5s", "en_30s", "fr_30s", "en_60s", "fr_60s"):
        wav = load_wav(ROOT / "bench" / "audio" / f"{clip}.wav")
        for seg in split_audio_smart(wav, max_sec=10.0)[:2]:
            seg = np.pad(seg, (0, max(0, 160000 - len(seg))))[:160000]
            mel = whisper.log_mel_spectrogram(torch.from_numpy(seg), n_mels=128)[:, :1000]
            with torch.no_grad():
                h = F.gelu(model.encoder.conv1(mel.unsqueeze(0)))
                h = F.gelu(model.encoder.conv2(h)).permute(0, 2, 1)
                h = h + model.encoder.positional_embedding[:500]
            xs.append(h[0].numpy())  # h is [1, 500, 1280]: drop the batch dim
            if len(xs) >= n:
                return np.stack(xs), model
    return np.stack(xs), model


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    import whisper

    t0 = time.perf_counter()
    model = whisper.load_model(str(PT), download_root=str(DL / "whisper_openai_pt"))
    print(f"[s5] model loaded in {time.perf_counter()-t0:.1f}s; "
          f"{len(model.encoder.blocks)} encoder blocks", flush=True)
    torch.set_grad_enabled(False)

    X, _ = calib_windows()
    print(f"[s5] calib: {X.shape}", flush=True)

    zones = {"b16_19": list(range(16, 20)), "b20_31": list(range(20, 32))}
    report: dict = {"zones": {}}

    enc_ref = {}
    for name, idx in zones.items():
        tail = Tail([model.encoder.blocks[i] for i in idx]).eval()
        x_in = torch.from_numpy(X)

        # torch reference + per-stage outputs (input of each zone for cos chains)
        with torch.no_grad():
            y_ref = tail(x_in).numpy()

        onnx_path = OUT / f"tail_{name}.onnx"
        torch.onnx.export(tail, x_in[:1], str(onnx_path), opset_version=13,
                          input_names=["x"], output_names=["y"],
                          do_constant_folding=True)
        print(f"[s5] exported {onnx_path.name}", flush=True)

        import onnxruntime as ort

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        y_ort = np.concatenate([sess.run(["y"], {"x": X[i:i + 1]})[0] for i in range(len(X))])
        cos = float(np.mean([abs(float(np.dot(y_ort[i].ravel(), y_ref[i].ravel()) /
                                       (np.linalg.norm(y_ort[i]) + 1e-9) /
                                       (np.linalg.norm(y_ref[i]) + 1e-9))) for i in range(len(X))]))
        # latency
        t = time.perf_counter()
        for _ in range(3):
            sess.run(["y"], {"x": X[:1]})
        ort_ms = (time.perf_counter() - t) / 3 * 1000
        t = time.perf_counter()
        for _ in range(3):
            tail(x_in[:1])
        torch_ms = (time.perf_counter() - t) / 3 * 1000

        # INT8 dynamic per zone
        int8_path = OUT / f"tail_{name}.int8.onnx"
        from onnxruntime.quantization import QuantType, quantize_dynamic

        quantize_dynamic(str(onnx_path), str(int8_path), weight_type=QuantType.QInt8)
        sess8 = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
        y_8 = np.concatenate([sess8.run(["y"], {"x": X[i:i + 1]})[0] for i in range(len(X))])
        cos8 = float(np.mean([abs(float(np.dot(y_8[i].ravel(), y_ref[i].ravel()) /
                                        (np.linalg.norm(y_8[i]) + 1e-9) /
                                        (np.linalg.norm(y_ref[i]) + 1e-9))) for i in range(len(X))]))
        t = time.perf_counter()
        for _ in range(3):
            sess8.run(["y"], {"x": X[:1]})
        ort8_ms = (time.perf_counter() - t) / 3 * 1000

        keep_int8 = cos8 >= 0.98
        report["zones"][name] = {
            "fp32_cos": round(cos, 5), "fp32_ms": round(ort_ms, 1),
            "int8_cos": round(cos8, 5), "int8_ms": round(ort8_ms, 1),
            "torch_ms": round(torch_ms, 1), "keep_int8": keep_int8,
        }
        if not keep_int8:
            int8_path.unlink()
            report["zones"][name]["note"] = "INT8 below cos gate 0.98 -> FP32 fallback (sink zone)"
        print(f"[s5] {name}: fp32 cos {cos:.4f} {ort_ms:.0f}ms | int8 cos {cos8:.4f} "
              f"{ort8_ms:.0f}ms | torch {torch_ms:.0f}ms | keep_int8={keep_int8}", flush=True)

    (OUT / "tail_export_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[saved] {OUT / 'tail_export_report.json'}", flush=True)


if __name__ == "__main__":
    main()
