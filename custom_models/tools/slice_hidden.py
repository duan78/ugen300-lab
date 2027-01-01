"""slice_hidden.py - L3: build intermediate-`hidden` checkpoints by slicing a LLaMA one.

Finding 16 (hailo-10h-llm-compiler): base-scope generation is coherent for every
checkpoint at hidden<=288 and degenerate from hidden>=576 — no checkpoint on record
between. This tool narrows the bracket without hunting for a real checkpoint: it takes
a MHA LLaMA checkpoint (head_dim fixed) and keeps the first N heads + the matching
hidden rows/columns, giving a *valid* (weaker) network at hidden = N*head_dim.
Slicing a pre-norm transformer along hidden is exact: RMSNorm is per-position, RoPE
is per-head, so the kept coordinates form a consistent sub-network.

Usage: python -I custom_models/tools/slice_hidden.py --src <hf dir> --dst <hf dir> --hidden 384 [--layers 1]
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--hidden", type=int, required=True)
    ap.add_argument("--layers", type=int, default=None, help="keep only the first N layers (depth probe)")
    a = ap.parse_args()
    import torch
    from safetensors.torch import load_file, save_file

    src, dst = Path(a.src), Path(a.dst)
    cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
    H0, I0 = cfg["hidden_size"], cfg["intermediate_size"]
    nh0 = cfg["num_attention_heads"]
    hd = H0 // nh0
    H = a.hidden
    assert H <= H0 and H % hd == 0, f"hidden must be a multiple of head_dim {hd} and <= {H0}"
    nh = H // hd
    I = int(round(I0 * H / H0 / 8.0)) * 8
    st = load_file(str(src / "model.safetensors"))
    assert cfg.get("num_key_value_heads", nh0) == nh0, "MHA only (GQA slicing not handled)"
    out = {}
    for k, t in st.items():
        if a.layers is not None and ".layers." in k and int(k.split(".layers.")[1].split(".")[0]) >= a.layers:
            continue  # depth probe: drop the deeper blocks
        t = t.to(torch.float32)
        if k.endswith("rotary_emb.inv_freq"):
            continue  # non-persistent buffer, rebuilt by transformers from head_dim
        if k.endswith("embed_tokens.weight") or k == "lm_head.weight":
            out[k] = t[:, :H].clone()
        elif k.endswith("layernorm.weight") or k.endswith("norm.weight"):
            out[k] = t[:H].clone()
        elif k.endswith(("q_proj.weight", "k_proj.weight", "v_proj.weight")):
            out[k] = t[:H, :H].clone()  # first nh heads: rows AND cols
        elif k.endswith("o_proj.weight"):
            out[k] = t[:H, :H].clone()  # cols = concatenated heads, rows = hidden
        elif k.endswith(("gate_proj.weight", "up_proj.weight")):
            out[k] = t[:I, :H].clone()
        elif k.endswith("down_proj.weight"):
            out[k] = t[:H, :I].clone()
        else:
            raise SystemExit(f"unhandled tensor {k} {tuple(t.shape)}")
    if a.layers is not None:
        cfg["num_hidden_layers"] = a.layers
    cfg.update({"hidden_size": H, "intermediate_size": I, "num_attention_heads": nh,
                "num_key_value_heads": nh, "head_dim": hd})
    dst.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if not f.is_file():
            continue  # huggingface_hub leaves a .cache dir next to the snapshot
        if f.name in ("model.safetensors", "config.json", "trainer_state.json") or f.suffix == ".bin":
            continue
        shutil.copy2(f, dst / f.name)
    (dst / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    save_file(out, str(dst / "model.safetensors"), metadata={"format": "pt"})
    n = sum(t.numel() for t in out.values())
    print(f"sliced {src.name}: hidden {H0}->{H} (heads {nh0}->{nh}), intermediate {I0}->{I}, {n/1e6:.1f}M params -> {dst}")


if __name__ == "__main__":
    main()
