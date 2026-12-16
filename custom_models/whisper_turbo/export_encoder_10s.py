"""
export_encoder_10s.py - Export Whisper large-v3-turbo 10-second encoder to DFC-friendly ONNX.

Input (NCHW):  [1, 128, 1, 1000]  (128 log-mel bins, 10 seconds = 1000 frames)
Output:        [1, 500, 1280]     (500 audio frames x 1280 hidden dim)

Uses Conv2d (1x3) for the two stem convolutions and OldMHA (deit_tiny opset-9 grammar)
so Hailo Dataflow Compiler 5.5.0 parses all attention blocks cleanly.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import whisper


class OldMHA(torch.nn.Module):
    def __init__(self, old, head_groups=4):
        super().__init__()
        c = old.attn.out.in_features
        self.h = old.attn.n_head
        self.dk = c // self.h
        self.scale = self.dk ** -0.5
        self.head_groups = head_groups
        assert self.h % head_groups == 0
        self.h_per_g = self.h // head_groups
        self.c_per_g = self.h_per_g * self.dk
        # Split QKV per head group so each attention matmul has only (h_per_g * T) channels
        # instead of 20 * 500 = 10,000 channels (avoids Hailo Titan defuse failure).
        wq = old.attn.query.weight.chunk(head_groups, dim=0)
        wk = old.attn.key.weight.chunk(head_groups, dim=0)
        wv = old.attn.value.weight.chunk(head_groups, dim=0)
        bq = old.attn.query.bias.chunk(head_groups, dim=0)
        bk = torch.zeros_like(old.attn.query.bias).chunk(head_groups, dim=0)
        bv = old.attn.value.bias.chunk(head_groups, dim=0)
        self.wqkvs = torch.nn.ParameterList([
            torch.nn.Parameter(torch.cat([wq[g], wk[g], wv[g]], 0).t().contiguous())
            for g in range(head_groups)
        ])
        self.bqkvs = torch.nn.ParameterList([
            torch.nn.Parameter(torch.cat([bq[g], bk[g], bv[g]], 0).contiguous())
            for g in range(head_groups)
        ])
        self.wo = torch.nn.Parameter(old.attn.out.weight.t().contiguous())
        self.bo = torch.nn.Parameter(old.attn.out.bias)

    def forward(self, x):
        b, t, c = x.shape
        ys = []
        for g in range(self.head_groups):
            qkv = torch.matmul(x, self.wqkvs[g]) + self.bqkvs[g]
            qkv = qkv.reshape(b, t, 3, self.h_per_g, self.dk)
            qkv = qkv.permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
            att = torch.matmul(q, k.transpose(-1, -2)) * self.scale
            att = torch.softmax(att, dim=-1)
            y = torch.matmul(att, v).transpose(1, 2).reshape(b, t, self.c_per_g)
            ys.append(y)
        y_all = torch.cat(ys, dim=-1) if len(ys) > 1 else ys[0]
        return torch.matmul(y_all, self.wo) + self.bo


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


class Encoder10s(torch.nn.Module):
    def __init__(self, enc, n_frames=1000, n_blocks=0):
        super().__init__()
        self.n_ctx = n_frames // 2
        for name in ("conv1", "conv2"):
            c = getattr(enc, name)
            c2 = torch.nn.Conv2d(
                c.in_channels, c.out_channels, (1, c.kernel_size[0]),
                (1, c.stride[0]), (0, c.padding[0])
            )
            c2.weight.data = c.weight.data.unsqueeze(2).clone()
            c2.bias.data = c.bias.data.clone()
            setattr(self, name, c2)
        self.register_buffer("pos_emb", enc.positional_embedding[: self.n_ctx].clone())
        blocks = list(enc.blocks[:n_blocks]) if n_blocks else list(enc.blocks)
        self.blocks = torch.nn.ModuleList([OldBlock(b) for b in blocks])
        self.ln_post = enc.ln_post

    def forward(self, x):
        # x: [B, 128, 1, 1000]
        h = F.gelu(self.conv1(x))   # [B, 1280, 1, 1000]
        h = F.gelu(self.conv2(h))   # [B, 1280, 1, 500]
        h = h.flatten(2).permute(0, 2, 1)  # [B, 500, 1280]
        h = h + self.pos_emb
        for blk in self.blocks:
            h = blk(h)
        return self.ln_post(h)


class EncoderBody10s(torch.nn.Module):
    """Pure Transformer blocks only (stem conv1/conv2 + pos_emb + ln_post run on host in <3 ms)."""
    def __init__(self, enc, start_block=0, end_block=0):
        super().__init__()
        blocks = list(enc.blocks[start_block:end_block]) if end_block else list(enc.blocks[start_block:])
        self.blocks = torch.nn.ModuleList([OldBlock(b) for b in blocks])

    def forward(self, x):
        # x: [B, 500, 1280]
        h = x
        for blk in self.blocks:
            h = blk(h)
        return h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pt-dir", default="custom_models/_downloads/whisper_openai_pt")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--frames", type=int, default=1000, help="1000 = 10s, 3000 = 30s")
    ap.add_argument("--blocks", type=int, default=0, help="0 = all 32 blocks")
    ap.add_argument("--start-block", type=int, default=0, help="start block index (inclusive, body-only)")
    ap.add_argument("--end-block", type=int, default=0, help="end block index (exclusive, body-only; 0 = end)")
    ap.add_argument("--body-only", action="store_true", help="export only Transformer blocks (input [1,500,1280])")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()

    model = whisper.load_model("large-v3-turbo", download_root=a.pt_dir).float().eval()
    if a.body_only:
        end_b = a.end_block if a.end_block else a.blocks
        enc10 = EncoderBody10s(model.encoder, start_block=a.start_block, end_block=end_b).float().eval()
        x = torch.randn(1, a.frames // 2, 1280)
        if a.start_block or a.end_block:
            eb = end_b if end_b else len(model.encoder.blocks)
            tag = f"whisper_turbo_body_{a.frames // 100}s_b{a.start_block:02d}_{eb-1:02d}"
        else:
            tag = f"whisper_turbo_body_{a.frames // 100}s" + (f"_{a.blocks}blk" if a.blocks else "")
    else:
        enc10 = Encoder10s(model.encoder, n_frames=a.frames, n_blocks=a.blocks).float().eval()
        x = torch.randn(1, 128, 1, a.frames)
        tag = f"whisper_turbo_enc_{a.frames // 100}s" + (f"_{a.blocks}blk" if a.blocks else "")

    if a.check and a.blocks == 0 and not a.body_only:
        with torch.no_grad():
            x_ref = x.squeeze(2)
            r = F.gelu(model.encoder.conv1(x_ref))
            r = F.gelu(model.encoder.conv2(r)).permute(0, 2, 1)
            r = r + model.encoder.positional_embedding[: a.frames // 2]
            for b in model.encoder.blocks:
                r = b(r)
            ref = model.encoder.ln_post(r)
            got = enc10(x)
            diff = (ref - got).abs().max().item()
            print(f"[check] OldMHA vs original OpenAI encoder: max abs diff = {diff:.2e}")
            assert diff < 1e-4, f"Mismatch too large: {diff}"

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    onnx_path = out / f"{tag}.onnx"
    with torch.no_grad():
        torch.onnx.export(
            enc10, x, str(onnx_path),
            opset_version=9,
            input_names=["input"],
            output_names=["output"],
            do_constant_folding=True,
            dynamo=False,
        )
    info = {
        "file": onnx_path.name,
        "net_name": tag,
        "input_name": "input",
        "output_name": "output",
        "input_shape_nchw": list(x.shape),
        "input_shape_nhwc": [1, 1, a.frames // 2, 1280] if a.body_only else [1, 1, a.frames, 128],
        "output_shape": [1, a.frames // 2, 1280],
        "frames": a.frames,
        "blocks": len(enc10.blocks),
        "body_only": bool(a.body_only),
    }
    (out / f"{tag}.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        ref = enc10(x).numpy()
    got = sess.run(None, {"input": x.numpy()})[0]
    print(f"[export] {onnx_path} ({onnx_path.stat().st_size / 1e6:.1f} MB) | ORT diff = {np.abs(got - ref).max():.2e}")


if __name__ == "__main__":
    main()
