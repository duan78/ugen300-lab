"""
export_whisper_encoder_openai.py - Whisper encoder (official OpenAI implementation) -> ONNX.

transformers 5.x fails at export (SDPA mask shapes); the openai-whisper package's encoder is
plain Conv1d/matmul/softmax and exports cleanly. Same weights (turbo .pt downloaded from
OpenAI's CDN). Input: log-mel spectrogram [1, 128, 3000] (128 mels, 30 s padded).

The Dataflow Compiler translates MultiHeadAttention as a whole recognized block and rejects
stray Transposes; OpenAI's custom attention (three separate projections) doesn't match its
pattern, so each block's attention is rebuilt with torch.nn.MultiheadAttention (packed
in_proj) with the same weights. --check compares against the original before exporting.

Usage: python export_whisper_encoder_openai.py <whisper download_root> <out dir>
       [--conv2d] [--check]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import whisper

ap = argparse.ArgumentParser()
ap.add_argument("download_root")
ap.add_argument("out_dir")
ap.add_argument("--opset", type=int, default=13)
ap.add_argument("--conv2d", action="store_true",
                help="express the stem convolutions in 2D (input [1,128,1,3000]); the DFC "
                     "rejects rank-3 convolutions (Invalid kernel shape for base_conv1)")
ap.add_argument("--mha", action="store_true",
                help="rebuild each attention block for the DFC (OpenAI's custom attention "
                     "leaves a stray Transpose the fuser cannot handle)")
ap.add_argument("--old", action="store_true",
                help="with --mha: write the attention in the exact op grammar of the zoo's "
                     "deit_tiny (opset 9, legacy exporter): packed qkv MatMul, Reshape, "
                     "Transpose, 3x Gather, Softmax; LayerNorm decomposed")
ap.add_argument("--hoststem", action="store_true",
                help="rank-3 input [1,1500,1280]: stem convs AND the transpose run on the host")
ap.add_argument("--poststem", action="store_true",
                help="compile from the post-stem point: input [1,1280,1,1500], the two stem "
                     "convolutions run on the host")
ap.add_argument("--blocks", type=int, default=0,
                help="keep only the first N attention blocks (for bisecting DFC failures)")
ap.add_argument("--check", action="store_true")
a = ap.parse_args()

model = whisper.load_model("large-v3-turbo", download_root=a.download_root).float().eval()
enc = model.encoder
# torch 2.15 runs nn.MultiheadAttention through a native fast path whose ONNX decomposition
# the DFC cannot calculate shapes for (IndexError in matmul._calc_output_shape); the classic
# eager path produces the standard BERT-like pattern
torch.backends.mha.set_fastpath_enabled(False)


class Block(torch.nn.Module):
    """ResidualAttentionBlock with its attention replaced by nn.MultiheadAttention."""

    def __init__(self, old):
        super().__init__()
        self.attn_ln = old.attn_ln
        self.mha = torch.nn.MultiheadAttention(old.attn.out.in_features,
                                               old.attn.n_head, batch_first=True)
        with torch.no_grad():
            # OpenAI's turbo attention has biases on q, v and out but not on k
            self.mha.in_proj_weight.copy_(torch.cat([old.attn.query.weight,
                                                     old.attn.key.weight,
                                                     old.attn.value.weight], 0))
            zero_k = torch.zeros_like(old.attn.query.bias)
            self.mha.in_proj_bias.copy_(torch.cat([old.attn.query.bias, zero_k,
                                                   old.attn.value.bias]))
            self.mha.out_proj.weight.copy_(old.attn.out.weight)
            self.mha.out_proj.bias.copy_(old.attn.out.bias)
        self.mlp = old.mlp
        self.mlp_ln = old.mlp_ln

    def forward(self, x):
        x = x + self.mha(self.attn_ln(x), self.attn_ln(x), self.attn_ln(x),
                         need_weights=False)[0]
        return x + self.mlp(self.mlp_ln(x))


class OldMHA(torch.nn.Module):
    """Attention in the op grammar the DFC fuser recognises, taken from the zoo's deit_tiny
    (ViT, compiles on hailo10h): packed qkv MatMul+Add, Reshape, Transpose, three Gathers for
    q/k/v, MatMul, Mul (scale), Softmax, MatMul, Transpose, Reshape, MatMul+Add."""

    def __init__(self, old):
        super().__init__()
        c = old.attn.out.in_features
        self.h = old.attn.n_head
        self.dk = c // self.h
        self.scale = self.dk ** -0.5
        self.wqkv = torch.nn.Parameter(torch.cat([old.attn.query.weight,
                                                  old.attn.key.weight,
                                                  old.attn.value.weight], 0).t().contiguous())
        self.bqkv = torch.nn.Parameter(torch.cat([old.attn.query.bias,
                                                  torch.zeros_like(old.attn.query.bias),
                                                  old.attn.value.bias]))
        self.wo = torch.nn.Parameter(old.attn.out.weight)
        self.bo = torch.nn.Parameter(old.attn.out.bias)

    def forward(self, x):
        b, t, c = x.shape
        qkv = torch.matmul(x, self.wqkv) + self.bqkv            # MatMul, Add
        qkv = qkv.reshape(b, t, 3, self.h, self.dk)             # Reshape
        qkv = qkv.permute(2, 0, 3, 1, 4)                        # Transpose
        q, k, v = qkv[0], qkv[1], qkv[2]                        # Gather x3
        att = torch.matmul(q, k.transpose(-1, -2)) * self.scale  # Transpose, MatMul, Mul
        att = torch.softmax(att, dim=-1)                        # Softmax
        y = torch.matmul(att, v)                                # MatMul
        y = y.transpose(1, 2).reshape(b, t, c)                  # Transpose, Reshape
        return torch.matmul(y, self.wo) + self.bo               # MatMul, Add


class OldBlock(torch.nn.Module):
    def __init__(self, old):
        super().__init__()
        self.ln1 = old.attn_ln
        self.attn = OldMHA(old)
        self.ln2 = old.mlp_ln
        self.fc1 = old.mlp[0]
        self.fc2 = old.mlp[2]

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))


class HostStem(torch.nn.Module):
    """Attention-only graph: the input is already [B,1500,1280] (convs and transpose run on
    the host), like the all_minilm text models whose input is rank-3."""

    def __init__(self, e):
        super().__init__()
        self.e = e

    def forward(self, x):
        h = (x + self.e.positional_embedding).to(x.dtype)
        for block in self.e.blocks:
            h = block(h)
        return self.e.ln_post(h)


class Encoder2D(torch.nn.Module):
    """WhisperEncoder.forward with the two stem Conv1d rewritten as Conv2d (kernel 1 x k).
    With poststem=True the convolutions are NOT part of the graph (they run on the host):
    the input is already [B,1280,1,1500]."""

    def __init__(self, e, poststem=False):
        super().__init__()
        self.e = e
        self.poststem = poststem
        if not poststem:
            for name in ("conv1", "conv2"):
                c = getattr(e, name)
                c2 = torch.nn.Conv2d(c.in_channels, c.out_channels, (1, c.kernel_size[0]),
                                     (1, c.stride[0]), (0, c.padding[0]))
                c2.weight.data = c.weight.data.unsqueeze(2)
                c2.bias.data = c.bias.data
                setattr(self, name, c2)

    def forward(self, x):
        if not self.poststem:
            h = torch.nn.functional.gelu(self.conv1(x))      # [B,1280,1,3000]
            h = torch.nn.functional.gelu(self.conv2(h))      # [B,1280,1,1500]
        else:
            h = x
        # exactly the MultiheadAttention input pattern of the DFC user guide 5.5.32:
        # flatten [b, c, h, w] -> [b, c, N] then permute -> [b, N, c]
        h = h.flatten(2)                                     # [B,1280,1500]
        h = h.permute(0, 2, 1)                               # [B,1500,1280]
        h = (h + self.e.positional_embedding).to(h.dtype)
        for block in self.e.blocks:
            h = block(h)
        return self.e.ln_post(h)


def rebuild_blocks(e):
    for i, blk in enumerate(e.blocks):
        e.blocks[i] = OldBlock(blk) if a.old else Block(blk)


if a.mha:
    rebuild_blocks(enc)
    if a.check:
        with torch.no_grad():
            x0 = torch.randn(1, enc.conv1.in_channels, 3000)
            ref = model.encoder(x0)
            got = enc(x0)
            d = (ref - got).abs().max().item()
            print(f"attention rebuild vs original encoder: max abs diff {d:.2e}")

if a.blocks:
    import copy
    enc.blocks = torch.nn.ModuleList(list(enc.blocks[: a.blocks]))
poststem = bool(a.poststem)
if a.hoststem:
    enc_export = HostStem(enc)
    x = torch.randn(1, 1500, enc.conv2.out_channels)
elif a.conv2d:
    enc_export = Encoder2D(enc, poststem=poststem)
    x = torch.randn(1, enc.conv2.out_channels if poststem else enc.conv1.in_channels,
                    1, 1500 if poststem else 3000)
else:
    enc_export = enc
    x = torch.randn(1, enc.conv1.in_channels, 3000)
out = Path(a.out_dir)
out.mkdir(parents=True, exist_ok=True)
onnx = out / "whisper_turbo_encoder.onnx"
with torch.no_grad():
    torch.onnx.export(enc_export, x, str(onnx), opset_version=9 if a.old else a.opset,
                      input_names=["input"], output_names=["output"],
                      do_constant_folding=True, dynamo=False)
info = {"file": onnx.name, "input_name": "input", "output_name": "output",
        "input_shape": list(x.shape), "impl": "openai-whisper", "conv2d": bool(a.conv2d),
        "mha": bool(a.mha), "old_grammar": bool(a.old), "poststem": poststem,
        "hoststem": bool(a.hoststem),
        "encoder_layers": len(enc.blocks), "d_model": enc.conv2.out_channels}
(onnx.with_suffix(".json")).write_text(json.dumps(info), encoding="utf-8")

import onnxruntime as ort
sess = ort.InferenceSession(str(onnx), providers=["CPUExecutionProvider"])
with torch.no_grad():
    ref = enc_export(x).numpy()
got = sess.run(None, {"input": x.numpy()})[0]
print(f"exported {onnx.name} input {x.shape}, ONNX Runtime vs torch: "
      f"max abs diff {np.abs(got - ref).max():.2e}")
