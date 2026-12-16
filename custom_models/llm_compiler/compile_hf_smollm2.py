"""
compile_hf_smollm2.py - Export real pretrained HuggingFaceTB/SmolLM2-135M-Instruct
(4-layer GQA+RoPE+RMSNorm+SwiGLU slice, real trained weights!) to Hailo-10H DFC ONNX opset 9,
plus real token calibration & PyTorch FP32 reference for UGen300 verification.
"""
import math
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


class HFRMSNorm(nn.Module):
    def __init__(self, norm):
        super().__init__()
        self.weight = nn.Parameter(norm.weight.detach().clone())
        self.eps = float(norm.variance_epsilon)

    def forward(self, x):
        var = x.pow(2).mean(dim=-1, keepdim=True)
        return (x / torch.sqrt(var + self.eps)) * self.weight


def apply_rope_flat(x, cos, sin, n_heads, dk):
    b, t, c = x.shape
    xr = x.reshape(b, t, n_heads, dk)
    half = dk // 2
    rot = torch.cat([-xr[..., half:], xr[..., :half]], dim=-1).reshape(b, t, c)
    return x * cos + rot * sin


class HFSmolGQABlock(nn.Module):
    def __init__(self, layer, cfg):
        super().__init__()
        self.h = cfg.num_attention_heads
        self.h_kv = cfg.num_key_value_heads
        self.dk = cfg.hidden_size // self.h
        self.rep = self.h // self.h_kv
        self.scale = self.dk ** -0.5

        self.norm1 = HFRMSNorm(layer.input_layernorm)
        self.wq = nn.Linear(cfg.hidden_size, self.h * self.dk, bias=False)
        self.wk = nn.Linear(cfg.hidden_size, self.h_kv * self.dk, bias=False)
        self.wv = nn.Linear(cfg.hidden_size, self.h_kv * self.dk, bias=False)
        self.wo = nn.Linear(self.h * self.dk, cfg.hidden_size, bias=False)
        self.wq.weight.data.copy_(layer.self_attn.q_proj.weight.data)
        self.wk.weight.data.copy_(layer.self_attn.k_proj.weight.data)
        self.wv.weight.data.copy_(layer.self_attn.v_proj.weight.data)
        self.wo.weight.data.copy_(layer.self_attn.o_proj.weight.data)

        self.norm2 = HFRMSNorm(layer.post_attention_layernorm)
        self.w_gate = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.w_up = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.w_down = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)
        self.w_gate.weight.data.copy_(layer.mlp.gate_proj.weight.data)
        self.w_up.weight.data.copy_(layer.mlp.up_proj.weight.data)
        self.w_down.weight.data.copy_(layer.mlp.down_proj.weight.data)

    def forward(self, x, mask_4d, cos_q, sin_q, cos_k, sin_k):
        b, t, c = x.shape
        h = self.norm1(x)
        q_flat = apply_rope_flat(self.wq(h), cos_q, sin_q, self.h, self.dk)
        k_flat = apply_rope_flat(self.wk(h), cos_k, sin_k, self.h_kv, self.dk)
        v_flat = self.wv(h)

        q = q_flat.reshape(b, t, self.h, self.dk).permute(0, 2, 1, 3)
        k = k_flat.reshape(b, t, self.h_kv, self.dk).permute(0, 2, 1, 3)
        v = v_flat.reshape(b, t, self.h_kv, self.dk).permute(0, 2, 1, 3)
        if self.rep > 1:
            k = torch.cat([k] * self.rep, dim=1)
            v = torch.cat([v] * self.rep, dim=1)
        att = torch.matmul(q, k.transpose(-1, -2)) * self.scale + mask_4d
        att = torch.softmax(att, dim=-1)
        y = torch.matmul(att, v).transpose(1, 2).reshape(b, t, c)
        x = x + self.wo(y)
        h2 = self.norm2(x)
        return x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))


class HFSmolBody(nn.Module):
    def __init__(self, hf_model, n_layers=4):
        super().__init__()
        cfg = hf_model.config
        self.h = cfg.num_attention_heads
        self.blocks = nn.ModuleList([HFSmolGQABlock(hf_model.model.layers[i], cfg) for i in range(n_layers)])

    def forward(self, hidden, mask_flat, cos_q, sin_q, cos_k, sin_k):
        b, t, _ = hidden.shape
        mask_4d = mask_flat.reshape(b, t, self.h, t).permute(0, 2, 1, 3)
        x = hidden
        for blk in self.blocks:
            x = blk(x, mask_4d, cos_q, sin_q, cos_k, sin_k)
        return x


def make_rope_tables(seq_len, dk, n_heads, n_kv_heads, theta=100000.0):
    inv_freq = 1.0 / (theta ** (torch.arange(0, dk, 2, dtype=torch.float32) / dk))
    pos = torch.arange(seq_len, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)  # [T, dk]
    cos_1 = emb.cos()[None, :, None, :]  # [1, T, 1, dk]
    sin_1 = emb.sin()[None, :, None, :]
    cos_q = cos_1.repeat(1, 1, n_heads, 1).reshape(1, seq_len, n_heads * dk)
    sin_q = sin_1.repeat(1, 1, n_heads, 1).reshape(1, seq_len, n_heads * dk)
    cos_k = cos_1.repeat(1, 1, n_kv_heads, 1).reshape(1, seq_len, n_kv_heads * dk)
    sin_k = sin_1.repeat(1, 1, n_kv_heads, 1).reshape(1, seq_len, n_kv_heads * dk)
    return cos_q, sin_q, cos_k, sin_k


def main():
    t0 = time.time()
    out_dir = Path("custom_models/_downloads/smollm2_135m_4L")
    out_dir.mkdir(parents=True, exist_ok=True)
    model_id = "HuggingFaceTB/SmolLM2-135M-Instruct"
    tok = AutoTokenizer.from_pretrained(model_id)
    hf = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float32).eval()
    cfg = hf.config
    seq_len = 64
    n_layers = 4
    dk = cfg.hidden_size // cfg.num_attention_heads
    theta = float(getattr(cfg, "rope_theta", 100000.0))

    body = HFSmolBody(hf, n_layers=n_layers).float().eval()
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

    cal_h = []
    with torch.no_grad():
        for p in prompts:
            ids = tok(p, padding="max_length", truncation=True, max_length=seq_len, return_tensors="pt")["input_ids"]
            emb = hf.model.embed_tokens(ids)
            cal_h.append(emb.numpy().reshape(1, seq_len, cfg.hidden_size))
        ref_out = body(torch.from_numpy(cal_h[0]), mask_flat, cos_q, sin_q, cos_k, sin_k)

    onnx_path = out_dir / "smollm2_135m_4L.onnx"
    with torch.no_grad():
        torch.onnx.export(
            body,
            (torch.from_numpy(cal_h[0]), mask_flat, cos_q, sin_q, cos_k, sin_k),
            str(onnx_path),
            opset_version=9,
            input_names=["hidden", "mask", "cos_q", "sin_q", "cos_k", "sin_k"],
            output_names=["hidden_out"],
            do_constant_folding=True,
            dynamo=False,
        )

    n = len(cal_h)
    np.savez(
        out_dir / "calib_smol.npz",
        hidden=np.stack(cal_h, axis=0).astype(np.float32),
        mask=np.repeat(mask_flat.numpy().reshape(1, 1, seq_len, -1), n, axis=0).astype(np.float32),
        cos_q=np.repeat(cos_q.numpy().reshape(1, 1, seq_len, -1), n, axis=0).astype(np.float32),
        sin_q=np.repeat(sin_q.numpy().reshape(1, 1, seq_len, -1), n, axis=0).astype(np.float32),
        cos_k=np.repeat(cos_k.numpy().reshape(1, 1, seq_len, -1), n, axis=0).astype(np.float32),
        sin_k=np.repeat(sin_k.numpy().reshape(1, 1, seq_len, -1), n, axis=0).astype(np.float32),
        ref_out=ref_out.numpy().reshape(1, 1, seq_len, cfg.hidden_size).astype(np.float32),
    )
    print(f"[smollm2-export] wrote {onnx_path} ({onnx_path.stat().st_size/1e6:.2f} MB) in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
