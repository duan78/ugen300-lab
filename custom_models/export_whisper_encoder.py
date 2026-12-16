"""
export_whisper_encoder.py - Whisper encoder -> ONNX (float32, fixed shape, opset 13).

Whisper's encoder is a plain transformer graph (2 convolutions, attention, GELU), which is
the kind of model the Dataflow Compiler accepts; the decoder (autoregressive, KV cache) is
not. This is the "half compilable": encoder on the Hailo module, decoder on CPU.

Usage: python export_whisper_encoder.py <model dir> <out dir> [--conv2d]
  --conv2d  express the two stem convolutions in 2D ([1,80,1,3000] input), for when the
            compiler refuses rank-3 convolutions.
Writes <out dir>/whisper_turbo_encoder.onnx and a .json info file.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import WhisperModel

ap = argparse.ArgumentParser()
ap.add_argument("model_dir")
ap.add_argument("out_dir")
ap.add_argument("--conv2d", action="store_true")
ap.add_argument("--opset", type=int, default=13)
a = ap.parse_args()

model = WhisperModel.from_pretrained(a.model_dir, torch_dtype=torch.float32,
                                     attn_implementation="eager").eval()
enc = model.encoder
if a.conv2d:
    for name in ("conv1", "conv2"):
        c = getattr(enc, name)
        c2 = torch.nn.Conv2d(c.in_channels, c.out_channels, (1, c.kernel_size[0]),
                             (1, c.stride[0]), (0, c.padding[0]))
        c2.weight.data = c.weight.data.unsqueeze(2)
        c2.bias.data = c.bias.data
        setattr(enc, name, c2)


class Encoder(torch.nn.Module):
    """WhisperEncoder.forward, replicated so a rank-4 input also works (no pad needed:
    conv2 output length is already 1500 = max_source_positions)."""

    def __init__(self, e):
        super().__init__()
        self.e = e

    def forward(self, x):
        e = self.e
        h = F.gelu(e.conv1(x))
        h = F.gelu(e.conv2(h))
        h = h.permute(0, 2, 1) if h.dim() == 3 else h.squeeze(2)
        h = h + e.embed_positions.weight
        for layer in e.layers:
            h = layer(h, attention_mask=None)[0]
        return e.layer_norm(h)


enc_mod = Encoder(enc)
x = torch.randn(1, enc.conv1.in_channels, 1, 3000) if a.conv2d else torch.randn(1, enc.conv1.in_channels, 3000)
out = Path(a.out_dir)
out.mkdir(parents=True, exist_ok=True)
onnx = out / "whisper_turbo_encoder.onnx"
with torch.no_grad():
    torch.onnx.export(enc_mod, x, onnx, opset_version=a.opset,
                      input_names=["input"], output_names=["output"],
                      do_constant_folding=True)
info = {"file": onnx.name, "input_name": "input", "output_name": "output",
        "input_shape": list(x.shape), "conv2d": bool(a.conv2d),
        "encoder_layers": enc.config.encoder_layers, "d_model": enc.config.d_model}
(onnx.with_suffix(".json")).write_text(json.dumps(info), encoding="utf-8")

# float reference on one input, to compare with the ONNX file just written
import onnxruntime as ort
sess = ort.InferenceSession(str(onnx), providers=["CPUExecutionProvider"])
ref = model.encoder(x.float()).last_hidden_state.numpy()
got = sess.run(None, {"input": x.numpy()})[0]
print(f"exported {onnx.name} input {x.shape}, ONNX Runtime vs torch: "
      f"max abs diff {np.abs(got - ref).max():.2e}")
