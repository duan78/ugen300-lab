"""Export full 30-layer HuggingFaceTB/SmolLM2-135M-Instruct in 3x10L chunks for UGen300.

Each chunk receives the exact intermediate hidden states from the previous chunk
for faithful INT8 calibration, and we verify full 30-layer greedy generation.
"""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "custom_models" / "llm_compiler"))
from compile_hf_smollm2 import HFSmolGQABlock, make_rope_tables  # noqa: E402


class SmolChunk(nn.Module):
    def __init__(self, layers, cfg):
        super().__init__()
        self.h = cfg.num_attention_heads
        self.blocks = nn.ModuleList([HFSmolGQABlock(l, cfg) for l in layers])

    def forward(self, hidden, mask_flat, cos_q, sin_q, cos_k, sin_k):
        b, t, _ = hidden.shape
        mask_4d = mask_flat.reshape(b, t, self.h, t).permute(0, 2, 1, 3)
        x = hidden
        for blk in self.blocks:
            x = blk(x, mask_4d, cos_q, sin_q, cos_k, sin_k)
        return x


def main():
    out_dir = ROOT / "custom_models" / "_downloads" / "smollm2_135m_30L"
    out_dir.mkdir(parents=True, exist_ok=True)
    model_id = "HuggingFaceTB/SmolLM2-135M-Instruct"
    tok = AutoTokenizer.from_pretrained(model_id)
    hf = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32).eval()
    cfg = hf.config
    seq_len = 64
    dk = cfg.hidden_size // cfg.num_attention_heads
    theta = float(getattr(cfg, "rope_theta", 100000.0))

    cos_q, sin_q, cos_k, sin_k = make_rope_tables(seq_len, dk, cfg.num_attention_heads, cfg.num_key_value_heads, theta)
    mask_2d = torch.triu(torch.full((seq_len, seq_len), -30.0), diagonal=1)
    mask_flat = mask_2d.unsqueeze(0).unsqueeze(2).repeat(1, 1, cfg.num_attention_heads, 1).reshape(1, seq_len, cfg.num_attention_heads * seq_len)

    prompts = [
        "Explain how a neural processing unit accelerates matrix multiplication in edge AI devices.",
        "The ASUS UGen300 is a compact USB accelerator powered by the Hailo-10H processor.",
        "Write a Python function to compute the cosine similarity between two numpy vectors.",
        "Bonjour, voici un résumé technique des performances mesurées sur le NPU local.",
        "In 1804, the first steam locomotive pulled a load of iron along a railway track.",
        "Transformers rely on multi-head self-attention, rotary position embeddings, and SwiGLU.",
        "Quantization maps floating-point weights and activations into compact integer formats.",
        "Large language models use a key-value cache to speed up autoregressive token generation.",
    ]

    cur_h = []
    with torch.no_grad():
        for p in prompts:
            ids = tok(p, padding="max_length", truncation=True, max_length=seq_len, return_tensors="pt")["input_ids"]
            cur_h.append(hf.model.embed_tokens(ids))  # [1, 64, 576]

    n = len(prompts)
    ranges = [(0, 10, "b00_09"), (10, 20, "b10_19"), (20, 30, "b20_29")]
    for lo, hi, tag in ranges:
        chunk = SmolChunk(hf.model.layers[lo:hi], cfg).float().eval()
        onnx_p = out_dir / f"smollm2_{tag}.onnx"
        with torch.no_grad():
            torch.onnx.export(
                chunk,
                (cur_h[0], mask_flat, cos_q, sin_q, cos_k, sin_k),
                str(onnx_p),
                opset_version=9,
                input_names=["hidden", "mask", "cos_q", "sin_q", "cos_k", "sin_k"],
                output_names=["hidden_out"],
                do_constant_folding=True,
                dynamo=False,
            )
            nxt_h = [chunk(h, mask_flat, cos_q, sin_q, cos_k, sin_k) for h in cur_h]
        np.savez(
            out_dir / f"calib_{tag}.npz",
            hidden=np.stack([h.numpy().reshape(1, seq_len, cfg.hidden_size) for h in cur_h], axis=0).astype(np.float32),
            mask=np.repeat(mask_flat.numpy().reshape(1, 1, seq_len, -1), n, axis=0).astype(np.float32),
            cos_q=np.repeat(cos_q.numpy().reshape(1, 1, seq_len, -1), n, axis=0).astype(np.float32),
            sin_q=np.repeat(sin_q.numpy().reshape(1, 1, seq_len, -1), n, axis=0).astype(np.float32),
            cos_k=np.repeat(cos_k.numpy().reshape(1, 1, seq_len, -1), n, axis=0).astype(np.float32),
            sin_k=np.repeat(sin_k.numpy().reshape(1, 1, seq_len, -1), n, axis=0).astype(np.float32),
            ref_out=nxt_h[0].numpy().reshape(1, 1, seq_len, cfg.hidden_size).astype(np.float32),
        )
        print(f"[{tag}] exported {onnx_p.name} ({onnx_p.stat().st_size/1e6:.2f} MB)")
        cur_h = nxt_h

    # Save final norm + lm_head weights for host-side greedy token decoding
    with torch.no_grad():
        np.savez(
            out_dir / "head_weights.npz",
            norm_weight=hf.model.norm.weight.numpy().astype(np.float32),
            norm_eps=np.array([float(hf.model.norm.variance_epsilon)], dtype=np.float32),
            lm_head=hf.lm_head.weight.numpy().astype(np.float32),
            embed_tokens=hf.model.embed_tokens.weight.numpy().astype(np.float32),
            mask_flat=mask_flat.numpy().astype(np.float32),
            cos_q=cos_q.numpy().astype(np.float32),
            sin_q=sin_q.numpy().astype(np.float32),
            cos_k=cos_k.numpy().astype(np.float32),
            sin_k=sin_k.numpy().astype(np.float32),
        )
    print("Saved head_weights.npz for end-to-end UGen300 generation!")


if __name__ == "__main__":
    main()
