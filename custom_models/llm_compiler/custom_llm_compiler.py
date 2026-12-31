"""
custom_llm_compiler.py - Prototype Custom Causal LLM Compiler for ASUS UGen300 (Hailo-10H).

Built from our dissection of Hailo DFC 5.5.0 internals:
  - qwen2_1.5b_instruct.alls & qwen2_1.5b_instruct_compilation.alls (mirror + spatial_reshape + defuse)
  - hailo_sdk_client/post_quantization/algorithms/duplicate_llm_to_network_groups.py
  - hailo_model_optimization/algorithms/quarot/quarot.py & saitama/
  - hailo_sdk_client/tools/layers/external_resources_utils.py

Supports any GQA + RoPE + RMSNorm + SwiGLU causal LLM (Qwen2/2.5/3, Llama 3, Mistral/Ministral, SmolLM2)
with configurable context length (cache_size = 512 / 2048 / 4096 / 8192) and optional sliding window.

Modes:
  1. export-onnx   : Exports a causal LLM (from HF model_id or custom tiny/medium config) into
                     Hailo's 6-input single-pass ONNX graph + calibration tensors + external resources.
  2. gen-alls      : Generates the programmatic optimization .alls (set_kv_cache_pair,
                     set_kv_cache_global_params, QuaROT/Saitama) and compilation .alls (mirror,
                     spatial_reshape, defuse).
  3. compile-dfc   : Runs inside ugen300_dfc to parse -> optimize -> DuplicateLLMToNetworkGroups
                     (__prefill + __tbt with KV-cache) -> compile -> .hef!
"""
import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class LLMArchConfig:
    name: str = "custom_llm"
    hidden_size: int = 256
    intermediate_size: int = 688
    num_layers: int = 2
    num_heads: int = 4
    num_kv_heads: int = 2
    vocab_size: int = 1024
    cache_size: int = 512
    prefill_size: int = 32
    sliding_cache_size: Optional[int] = None
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-6


# Predefined presets (including Ministral-3B / Qwen2.5-1.5B with 4096 context!)
PRESETS = {
    "proto_tiny": LLMArchConfig(
        name="proto_tiny_4k", hidden_size=128, intermediate_size=384, num_layers=2,
        num_heads=4, num_kv_heads=2, vocab_size=512, cache_size=256, prefill_size=32,
    ),
    "qwen2_1.5b_4k": LLMArchConfig(
        name="qwen2_1.5b_4k", hidden_size=1536, intermediate_size=8960, num_layers=28,
        num_heads=12, num_kv_heads=2, vocab_size=151936, cache_size=4096, prefill_size=96,
        rope_theta=1000000.0,
    ),
    "ministral_3b_4k": LLMArchConfig(
        name="ministral_3b_4k", hidden_size=3072, intermediate_size=9216, num_layers=26,
        num_heads=32, num_kv_heads=8, vocab_size=131072, cache_size=4096, prefill_size=64,
        sliding_cache_size=2048, rope_theta=1000000.0,
    ),
}


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        # DFC RMSNorm matcher expects Pow(x, 2) -> ReduceMean -> Add(eps) -> Sqrt -> Div -> Mul
        var = x.pow(2).mean(dim=-1, keepdim=True)
        return (x / torch.sqrt(var + self.eps)) * self.weight


def apply_rope_flat(x, cos, sin, n_heads, dk):
    # x, cos, sin: [B, T, n_heads * dk] -> matches Hailo Llama3.2/Qwen2 contract (zero broadcast!)
    b, t, c = x.shape
    xr = x.reshape(b, t, n_heads, dk)
    half = dk // 2
    rot = torch.cat([-xr[..., half:], xr[..., :half]], dim=-1).reshape(b, t, c)
    return x * cos + rot * sin


class CausalGQABlock(nn.Module):
    """Single GQA + RoPE + RMSNorm + SwiGLU block in DFC-friendly ONNX opset-9 grammar."""
    def __init__(self, cfg: LLMArchConfig):
        super().__init__()
        self.cfg = cfg
        self.h = cfg.num_heads
        self.h_kv = cfg.num_kv_heads
        self.dk = cfg.hidden_size // cfg.num_heads
        self.rep = self.h // self.h_kv
        self.scale = self.dk ** -0.5

        self.norm1 = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.wq = nn.Linear(cfg.hidden_size, self.h * self.dk, bias=False)
        self.wk = nn.Linear(cfg.hidden_size, self.h_kv * self.dk, bias=False)
        self.wv = nn.Linear(cfg.hidden_size, self.h_kv * self.dk, bias=False)
        self.wo = nn.Linear(self.h * self.dk, cfg.hidden_size, bias=False)

        self.norm2 = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.w_gate = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.w_up = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.w_down = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x, mask, cos_q, sin_q, cos_k, sin_k):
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

        mask_4d = mask.reshape(b, t, self.h, t).permute(0, 2, 1, 3)
        att = torch.matmul(q, k.transpose(-1, -2)) * self.scale + mask_4d
        att = torch.softmax(att, dim=-1)
        y = torch.matmul(att, v).transpose(1, 2).reshape(b, t, c)
        x = x + self.wo(y)

        h2 = self.norm2(x)
        mlp = self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        return x + mlp


class HailoCausalLLM(nn.Module):
    """Canonical 6-input Causal LLM matching Hailo-10H runtime contract."""
    def __init__(self, cfg: LLMArchConfig):
        super().__init__()
        self.cfg = cfg
        self.blocks = nn.ModuleList([CausalGQABlock(cfg) for _ in range(cfg.num_layers)])
        self.norm_f = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        # Split LM head into chunks <= 32768 like Hailo's Qwen2/Llama3 HEFs
        n_splits = max(1, math.ceil(cfg.vocab_size / 32768))
        chunk_sizes = [cfg.vocab_size // n_splits + (1 if i < cfg.vocab_size % n_splits else 0) for i in range(n_splits)]
        self.lm_heads = nn.ModuleList([nn.Linear(cfg.hidden_size, cs, bias=False) for cs in chunk_sizes])

    def forward(self, hidden, mask, cos_q, sin_q, cos_k, sin_k):
        h = hidden
        for blk in self.blocks:
            h = blk(h, mask, cos_q, sin_q, cos_k, sin_k)
        h = self.norm_f(h)
        if len(self.lm_heads) == 1:
            return self.lm_heads[0](h)
        return tuple(head(h) for head in self.lm_heads)


def generate_alls_scripts(cfg: LLMArchConfig, net_name: str, use_saitama=False,
                          use_quarot=False, compression_level=0, calibset_size=32,
                          compiler_optimization_level=1, use_cuda=False):
    """Generate programmatic optimization & compilation .alls scripts from our Qwen2 dissection.

    Recette alignée sur l-nmch/hailo-10h-llm-compiler, Finding 7 (validée sur
    matériel) : ew_add_fusing désactivé, bias_correction activé, adaround /
    finetune désactivés, calibset 32. `compression_level` et
    `compiler_optimization_level` restent paramétrables (défauts = historique
    de ce repo) : l-nmch valide compression_level=4 (poids INT4) ; tracebrief
    obtient 5 -> 3 contextes avec compiler_optimization_level=max.
    """
    # 1. Optimization .alls
    bc = "post_quantization_optimization(bias_correction, policy=enabled"
    if use_saitama:
        bc += ", use_saitama=True"
    if use_saitama and use_cuda:
        bc += ", device=cuda"
    bc += ")"
    opt_lines = [
        f"# Auto-generated Hailo-10H LLM Optimization Script for {cfg.name}",
        f"# Context: cache_size={cfg.cache_size}, prefill_size={cfg.prefill_size}",
        f"model_optimization_flavor(optimization_level=0, compression_level={compression_level})",
        "model_optimization_config(globals, multiproc_policy=disabled)",
        f"model_optimization_config(calibration, batch_size=1, calibset_size={calibset_size}{', use_saitama=True' if use_saitama else ''})",
        "pre_quantization_optimization(ew_add_fusing, policy=disabled)",
        "pre_quantization_optimization(layer_norm_decomposition, equalization=disabled, bit_decomposition_mode=uniform_precision)",
        "model_optimization_config(negative_exponent, layers={*}, rank=0)",
        # Finding 7 (l-nmch) : bias_correction améliore le cos (0,960 vs 0,93051
        # chez nous) ; adaround + finetune ensemble = catastrophe mesurée.
        bc,
        "post_quantization_optimization(adaround, policy=disabled)",
        "post_quantization_optimization(finetune, policy=disabled)",
    ]
    if use_quarot:
        opt_lines.append("pre_quantization_optimization(quarot, policy=enabled)")
    if cfg.sliding_cache_size:
        opt_lines.append(
            f"set_kv_cache_global_params(prefill_size={cfg.prefill_size}, cache_size={cfg.cache_size}, "
            f"sliding_prefill_size={cfg.prefill_size}, sliding_cache_size={cfg.sliding_cache_size})"
        )
    else:
        opt_lines.append(f"set_kv_cache_global_params(prefill_size={cfg.prefill_size}, cache_size={cfg.cache_size})")

    # 2. Compilation .alls blueprint (with mirror() + spatial_reshape + defuse scaling)
    # Compute 2D tile factors for prefill_size and (cache_size - prefill_size)
    pf_w = 8 if cfg.prefill_size % 8 == 0 else 4
    pf_h = cfg.prefill_size // pf_w
    kv_rem = cfg.cache_size - cfg.prefill_size
    kv_w = 8 if kv_rem % 8 == 0 else 4
    kv_h = kv_rem // kv_w

    # Scale defuse factors proportionally to hidden_size / intermediate_size (calibrated to Qwen2-1.5B)
    attn_defuse = max(1, math.ceil(cfg.hidden_size / 768))
    mlp_defuse = max(1, math.ceil(cfg.intermediate_size / 1280))

    comp_lines = [
        f"# Auto-generated Hailo-10H LLM Compilation Blueprint for {cfg.name}",
        f"# Derived from qwen2_1.5b_instruct_compilation.alls dissection",
        f"# Tile sizes: prefill={pf_h}x{pf_w} ({cfg.prefill_size}), kv_cache={kv_h}x{kv_w} ({kv_rem})",
        f"# Scaled splits: attn_defuse={attn_defuse}, mlp_defuse={mlp_defuse}, layers={cfg.num_layers}",
        "allocator_param(enable_fixer=max_adjcents, enable_auto_spatial_reshapes=False, disable_row_per_cut=True, "
        "enable_automatic_wgq=fast, enable_automatic_features_chunks=True, automatic_reshapes=disabled, "
        "enable_partial_row_buffers=disabled, splitter_timeout=300)",
        "spatial_reshape_flow_params(buffer_size_factor=4.0)",
        "compilation_param({*}, enable_nested_defuse=True)",
        "resources_param(max_apu_utilization=0.9, max_compute_16bit_utilization=1.0, max_compute_utilization=0.9, "
        "max_control_utilization=0.9, max_input_aligner_utilization=0.9, max_memory_utilization=0.85)",
        "hef_param(cfg_channel_count=3, dma_engine_count=3, enable_csm_crc=enabled, enable_ko=enabled, "
        "enable_lcu_from_sequencer=enabled, share_config=enabled)",
        "platform_param(hef_version=5)",
        # tracebrief : compiler_optimization_level=max lève le plafond de
        # ressources par contexte (60 % -> 100 %) : 5 -> 3 contextes,
        # +31 % batch 1 / +39 % batch 8, 0 détection différente.
        f"performance_param(compiler_optimization_level={compiler_optimization_level}, optimize_for_batch=1)",
        "context_switch_param(mode=enabled, toposort_mode=pushdown, slotter_chances=20, "
        "share_buckets_partition=True, auto_partition_to_buckets=True, berkitizer_min_size=100)",
        f"# Template mirror directives (once block0__ is scoped/placed, clones across all {cfg.num_layers - 1} remaining blocks):",
        f"# mirror({net_name}__prefill/block0__, [{', '.join(f'{net_name}__prefill/block{i}__' for i in range(1, cfg.num_layers))}])",
        f"# mirror({net_name}__tbt/block0__, [{', '.join(f'{net_name}__tbt/block{i}__' for i in range(1, cfg.num_layers))}])",
    ]
    return "\n".join(opt_lines) + "\n", "\n".join(comp_lines) + "\n"


def export_model(cfg: LLMArchConfig, out_dir: Path, seq_len: int):
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    model = HailoCausalLLM(cfg).float().eval()
    dk = cfg.hidden_size // cfg.num_heads

    hidden = torch.randn(1, seq_len, cfg.hidden_size)
    mask_2d = torch.triu(torch.full((seq_len, seq_len), -1e4), diagonal=1)
    mask = mask_2d.unsqueeze(0).unsqueeze(2).repeat(1, 1, cfg.num_heads, 1).reshape(1, seq_len, cfg.num_heads * seq_len)
    cos_q = torch.randn(1, seq_len, cfg.num_heads * dk)
    sin_q = torch.randn(1, seq_len, cfg.num_heads * dk)
    cos_k = torch.randn(1, seq_len, cfg.num_kv_heads * dk)
    sin_k = torch.randn(1, seq_len, cfg.num_kv_heads * dk)

    onnx_path = out_dir / f"{cfg.name}.onnx"
    n_outs = len(model.lm_heads)
    out_names = ["logits"] if n_outs == 1 else [f"logits_{i}" for i in range(n_outs)]
    with torch.no_grad():
        ref_out = model(hidden, mask, cos_q, sin_q, cos_k, sin_k)
        torch.onnx.export(
            model,
            (hidden, mask, cos_q, sin_q, cos_k, sin_k),
            str(onnx_path),
            opset_version=9,
            input_names=["hidden", "mask", "cos_q", "sin_q", "cos_k", "sin_k"],
            output_names=out_names,
            do_constant_folding=True,
            dynamo=False,
        )
    # Save PyTorch reference input/output for hardware numerical verification
    ref_logits = ref_out.numpy() if not isinstance(ref_out, tuple) else np.concatenate([o.numpy() for o in ref_out], axis=-1)
    np.savez(
        out_dir / "torch_ref.npz",
        hidden=hidden.numpy().reshape(1, 1, seq_len, cfg.hidden_size).astype(np.float32),
        mask=mask.numpy().reshape(1, 1, seq_len, cfg.num_heads * seq_len).astype(np.float32),
        cos_q=cos_q.numpy().reshape(1, 1, seq_len, cfg.num_heads * dk).astype(np.float32),
        sin_q=sin_q.numpy().reshape(1, 1, seq_len, cfg.num_heads * dk).astype(np.float32),
        cos_k=cos_k.numpy().reshape(1, 1, seq_len, cfg.num_kv_heads * dk).astype(np.float32),
        sin_k=sin_k.numpy().reshape(1, 1, seq_len, cfg.num_kv_heads * dk).astype(np.float32),
        logits=ref_logits.reshape(1, 1, seq_len, cfg.vocab_size).astype(np.float32),
    )
    # Save calibration set (NHWC format for DFC)
    np.savez(
        out_dir / "calib_llm.npz",
        hidden=np.random.randn(8, 1, seq_len, cfg.hidden_size).astype(np.float32) * 0.5,
        mask=np.repeat(mask.numpy().reshape(1, 1, seq_len, cfg.num_heads * seq_len), 8, axis=0).astype(np.float32),
        cos_q=np.repeat(cos_q.numpy().reshape(1, 1, seq_len, cfg.num_heads * dk), 8, axis=0).astype(np.float32),
        sin_q=np.repeat(sin_q.numpy().reshape(1, 1, seq_len, cfg.num_heads * dk), 8, axis=0).astype(np.float32),
        cos_k=np.repeat(cos_k.numpy().reshape(1, 1, seq_len, cfg.num_kv_heads * dk), 8, axis=0).astype(np.float32),
        sin_k=np.repeat(sin_k.numpy().reshape(1, 1, seq_len, cfg.num_kv_heads * dk), 8, axis=0).astype(np.float32),
    )
    opt_alls, comp_alls = generate_alls_scripts(cfg, cfg.name)
    (out_dir / f"{cfg.name}_opt.alls").write_text(opt_alls, encoding="utf-8")
    (out_dir / f"{cfg.name}_comp.alls").write_text(comp_alls, encoding="utf-8")
    (out_dir / "config.json").write_text(json.dumps({**asdict(cfg), "export_seq_len": seq_len}, indent=2), encoding="utf-8")
    print(f"[llm-export] wrote {onnx_path} ({onnx_path.stat().st_size / 1e6:.2f} MB) + .alls + calib_llm.npz")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["export-onnx", "gen-alls"])
    ap.add_argument("--preset", choices=list(PRESETS.keys()), default="proto_tiny")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seq-len", type=int, default=64)
    ap.add_argument("--cache-size", type=int, default=0)
    a = ap.parse_args()

    cfg = PRESETS[a.preset]
    if a.cache_size:
        cfg.cache_size = a.cache_size
    out = Path(a.out_dir)

    if a.cmd == "export-onnx":
        export_model(cfg, out, a.seq_len)
    elif a.cmd == "gen-alls":
        out.mkdir(parents=True, exist_ok=True)
        opt_alls, comp_alls = generate_alls_scripts(cfg, cfg.name, use_saitama=True, use_quarot=True)
        (out / f"{cfg.name}_opt.alls").write_text(opt_alls, encoding="utf-8")
        (out / f"{cfg.name}_comp.alls").write_text(comp_alls, encoding="utf-8")
        print(f"[gen-alls] wrote {out / (cfg.name + '_opt.alls')} and {out / (cfg.name + '_comp.alls')}")


if __name__ == "__main__":
    main()
