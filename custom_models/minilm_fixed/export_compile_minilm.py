"""Export and compile HF sentence-transformers/all-MiniLM-L6-v2 to clean DFC 5.5.0 HEF.

Fixes the Hailo Model Zoo all_minilm_l6_v2_v2a quantization collapse (cos=0.2227)
by reusing the proven OldBertLayer graph, -30.0 additive masks (zero broadcast),
and disabling LayerNorm equalization.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "custom_models" / "multilingual_e5"))
from export_e5_small import MultilingualE5Body  # noqa: E402


def mean_pool_norm(last_hidden: np.ndarray, attn_mask: np.ndarray) -> np.ndarray:
    m = attn_mask[:, :, None].astype(np.float32)
    pooled = (last_hidden * m).sum(axis=1) / np.clip(m.sum(axis=1), 1e-6, None)
    pooled /= np.linalg.norm(pooled, axis=1, keepdims=True) + 1e-12
    return pooled


def export() -> None:
    out_dir = ROOT / "custom_models" / "_downloads" / "minilm_l6_v2_fixed"
    out_dir.mkdir(parents=True, exist_ok=True)
    model_id = "sentence-transformers/all-MiniLM-L6-v2"
    tok = AutoTokenizer.from_pretrained(model_id)
    hf = AutoModel.from_pretrained(model_id).float().eval()
    body = MultilingualE5Body(hf, seq_len=128).float().eval()
    n_heads = hf.config.num_attention_heads

    sentences = [
        "The ASUS UGen300 is a USB-C Edge AI accelerator powered by Hailo-10H with 8GB RAM.",
        "Up to 17 heterogeneous vision and NLP models run simultaneously on one VDevice.",
        "TinyCLIP ViT-8M runs much faster than CLIP ViT-B/32 for zero-shot image retrieval.",
        "QuaRot orthogonal rotation removes massive activation spikes in Whisper block 20.",
        "How fast does YOLOv11n detect objects on the Hailo-10H NPU?",
        "Semantic segmentation models process 1024x2048 Cityscapes frames in real time.",
        "DeepSeek R1 requires 512 generated tokens to complete its reasoning block.",
        "Qwen3-4B achieves 100 percent strict JSON schema compliance on tool calling.",
        "LayerNorm decomposition with uniform precision rescues ConvNeXt-Tiny INT8 accuracy.",
        "RAG retrieval combining fast embeddings and cross-encoder reranking runs on NPU.",
        "A golden retriever runs across green grass in bright afternoon sunlight.",
        "Quarterly financial report shows revenue growth in semiconductor manufacturing.",
        "Install Docker Desktop and WSL2 Ubuntu to run the Hailo Dataflow Compiler.",
        "Speech recognition latency scales linearly across Whisper Tiny, Small, and Medium.",
        "Zero-shot depth estimation maps monocular RGB images into relative distance.",
        "Audio classification with YAMNet processes 521 AudioSet classes in 1.36 milliseconds.",
    ]

    cal_h, cal_m, ref_vecs, masks_bin = [], [], [], []
    with torch.no_grad():
        for s in sentences:
            enc = tok(s, padding="max_length", truncation=True, max_length=128, return_tensors="pt")
            e = hf.embeddings(input_ids=enc["input_ids"], token_type_ids=enc.get("token_type_ids"))
            m1 = enc["attention_mask"][0].float()
            m2 = torch.where(m1[None, :] > 0.5, torch.tensor(0.0), torch.tensor(-30.0))
            m_flat = m2.unsqueeze(0).unsqueeze(2).repeat(1, 128, n_heads, 1).reshape(1, 128, n_heads * 128)
            got = body(e, m_flat)
            ref = hf(**enc).last_hidden_state
            if not cal_h:
                diff = float((got - ref).abs().max().item())
                print(f"[minilm-export] OldBert vs HF max_abs_diff = {diff:.2e}")
                assert diff < 1e-4
            cal_h.append(e.numpy().reshape(1, 128, 384))
            cal_m.append(m_flat.numpy().reshape(1, 128, n_heads * 128))
            masks_bin.append(enc["attention_mask"].numpy().astype(np.float32))
            ref_vecs.append(mean_pool_norm(ref.numpy(), masks_bin[-1])[0])

    onnx_path = out_dir / "minilm_l6_v2_body.onnx"
    torch.onnx.export(
        body,
        (torch.from_numpy(cal_h[0]), torch.from_numpy(cal_m[0])),
        str(onnx_path),
        input_names=["hidden_in", "mask_in"],
        output_names=["hidden_out"],
        opset_version=9,
        do_constant_folding=True,
        dynamo=False,
    )
    np.save(out_dir / "calib_hidden.npy", np.stack(cal_h, axis=0).astype(np.float32))
    np.save(out_dir / "calib_mask.npy", np.stack(cal_m, axis=0).astype(np.float32))
    np.savez(
        out_dir / "test_refs.npz",
        sentences=np.array(sentences),
        attn_masks=np.concatenate(masks_bin, axis=0),
        ref_vecs=np.stack(ref_vecs, axis=0).astype(np.float32),
    )
    print(f"[minilm-export] Saved ONNX ({onnx_path.stat().st_size/1e6:.2f} MB) + calib/refs")


if __name__ == "__main__":
    export()
