"""export_whisper_small_chunks.py - export fine-tuned Whisper-Small encoder as DFC chunks.

Model: custom_models/_downloads/whisper_small_fr_lora (HF format, 12 blocks, d=768,
n_mels=80). Stem (conv1/conv2 + pos_emb) stays on host, as for turbo.

Chunk plan (sink at block 6, peak ~784 vs bulk ~4 -> dynamic range ~200:1):
  - b00_05 : ONE raw chunk (blocks 0-5, no sink yet, peak < 15) -> INT8 fine
  - b06_11 : QuaRot 1-block chunks (rotation spreads the sink over 768 channels:
    784/sqrt(768) ~ 28 -> INT8 resolution ~0.22 << bulk ~4 -> bulk preserved)
Calib: real 10 s windows from bench/audio/*.wav through the FP32 stem.

Outputs under custom_models/_downloads/whisper_small_enc_chunks[_quarot]/<tag>/:
  wtsm_enc_<tag>.onnx / wtsm_encq_<tag>.onnx  [1,500,768] -> [1,500,768] + calib_<tag>.npy
Usage: python export_whisper_small_chunks.py [--model-dir .../whisper_small_fr_lora]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
DL = ROOT / "custom_models" / "_downloads"
import sys
sys.path.insert(0, str(HERE.parent / "whisper_turbo"))
from export_encoder_10s import OldBlock  # noqa: E402
from whisper_turbo_hybrid import load_wav, split_audio_smart  # noqa: E402

D = 768


class Body(torch.nn.Module):
    def __init__(self, hf_model, lo, hi, quarot_Q=None):
        super().__init__()
        blocks = list(hf_model.model.encoder.layers[lo:hi])
        if quarot_Q is None:
            self.blocks = torch.nn.ModuleList([self._old(b) for b in blocks])
            self.rot = None
        else:
            self.blocks = torch.nn.ModuleList([self._qblock(b, quarot_Q) for b in blocks])
            self.rot = quarot_Q

    @staticmethod
    def _old(b):
        class B(torch.nn.Module):
            def __init__(self, blk):
                super().__init__()
                self.ln1 = blk.self_attn_layer_norm
                self.attn = _OldMHAHF(blk.self_attn)
                self.ln2 = blk.final_layer_norm
                self.fc1 = blk.fc1
                self.fc2 = blk.fc2

            def forward(self, x):
                x = x + self.attn(self.ln1(x))
                return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))
        return B(b)

    @staticmethod
    def _qblock(b, Q):
        from export_quarot_chunks import QuaRotBlock

        class Blk(torch.nn.Module):
            pass
        blk = Blk()
        blk.attn_ln = b.self_attn_layer_norm
        blk.mlp_ln = b.final_layer_norm
        att = Blk()
        att.n_head = b.self_attn.num_heads
        att.query = b.self_attn.q_proj
        att.key = b.self_attn.k_proj
        att.value = b.self_attn.v_proj
        att.out = b.self_attn.out_proj
        blk.attn = att
        blk.mlp = torch.nn.Sequential(b.fc1, torch.nn.GELU(), b.fc2)
        return QuaRotBlock(blk, Q)

    def forward(self, x):
        for b in self.blocks:
            x = b(x)
        return x


class _OldMHAHF(torch.nn.Module):
    def __init__(self, attn, head_groups=4):
        super().__init__()
        d = attn.embed_dim
        self.h = attn.num_heads
        self.dk = d // self.h
        self.scale = self.dk ** -0.5
        self.head_groups = head_groups
        assert self.h % head_groups == 0
        self.h_per_g = self.h // head_groups
        self.c_per_g = self.h_per_g * self.dk
        wq = attn.q_proj.weight.chunk(head_groups, 0)
        wk = attn.k_proj.weight.chunk(head_groups, 0)
        wv = attn.v_proj.weight.chunk(head_groups, 0)
        bq = attn.q_proj.bias.chunk(head_groups, 0) if attn.q_proj.bias is not None else [None] * head_groups
        bk = attn.k_proj.bias.chunk(head_groups, 0) if attn.k_proj.bias is not None else [None] * head_groups
        bv = attn.v_proj.bias.chunk(head_groups, 0) if attn.v_proj.bias is not None else [None] * head_groups
        bk = [torch.zeros_like(bq[0]) for _ in range(head_groups)]
        self.wqkvs = torch.nn.ParameterList([
            torch.nn.Parameter(torch.cat([wq[g], wk[g], wv[g]], 0).t().contiguous()) for g in range(head_groups)])
        self.bqkvs = torch.nn.ParameterList([
            torch.nn.Parameter(torch.cat([bq[g], bk[g], bv[g]], 0).contiguous()) for g in range(head_groups)])
        self.wo = torch.nn.Parameter(attn.out_proj.weight.t().contiguous())
        self.bo = torch.nn.Parameter(attn.out_proj.bias)

    def forward(self, x):
        b, t, c = x.shape
        ys = []
        for g in range(self.head_groups):
            qkv = torch.matmul(x, self.wqkvs[g]) + self.bqkvs[g]
            qkv = qkv.reshape(b, t, 3, self.h_per_g, self.dk).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
            att = torch.softmax(torch.matmul(q, k.transpose(-1, -2)) * self.scale, dim=-1)
            ys.append(torch.matmul(att, v).transpose(1, 2).reshape(b, t, self.c_per_g))
        y = torch.cat(ys, dim=-1)
        return torch.matmul(y, self.wo) + self.bo


def hadamard_like(d: int, seed: int = 0) -> np.ndarray:
    """Random orthogonal matrix (QR of gaussian); spreads outliers like Hadamard."""
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(d, d, generator=g)
    Q, _ = torch.linalg.qr(A)
    return Q.numpy().astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=str(DL / "whisper_small_fr_lora"))
    ap.add_argument("--n-calib", type=int, default=16)
    a = ap.parse_args()

    from transformers import WhisperForConditionalGeneration
    torch.set_grad_enabled(False)
    hf = WhisperForConditionalGeneration.from_pretrained(a.model_dir).float().eval()
    enc = hf.model.encoder

    # calib: real windows through FP32 stem
    wins = []
    for wav in sorted((ROOT / "bench/audio").glob("*.wav")):
        audio = load_wav(wav)
        for seg in split_audio_smart(audio, max_sec=10.0):
            seg = np.pad(seg, (0, max(0, 160000 - len(seg))))[:160000]
            mel = _logmel(seg)
            h = F.gelu(enc.conv1(mel))
            h = F.gelu(enc.conv2(h))
            h = h.squeeze(0).permute(1, 0)[:500] + enc.embed_positions.weight[:500]
            wins.append(h.numpy())
            if len(wins) >= a.n_calib:
                break
        if len(wins) >= a.n_calib:
            break
    X = np.stack(wins).astype(np.float32)  # [N,500,768]
    print(f"[small] calib {X.shape}, stem peak {np.abs(X).max():.2f}", flush=True)

    # per-block peaks to confirm the sink location
    allblocks = Body(hf, 0, 12).eval()
    h = torch.from_numpy(X[:2])
    for i, b in enumerate(allblocks.blocks):
        h = b(h)
        print(f"[small] block {i}: out peak {float(h.abs().max()):.1f}", flush=True)

    Q = hadamard_like(D)
    np.savez(DL / "whisper_small_quarot_Q.npz", Q=Q)

    raw_dir = DL / "whisper_small_enc_chunks"
    qr_dir = DL / "whisper_small_enc_chunks_quarot"
    report = {}

    # raw chunk b00_05
    tag = "b00_05"
    chunk = Body(hf, 0, 6).eval()
    ref = torch.from_numpy(X[:2])
    for i in range(6):
        ref = allblocks.blocks[i](ref)
    got = chunk(torch.from_numpy(X[:2]))
    diff = float(np.abs(got.numpy() - ref.numpy()).max())
    d = raw_dir / tag
    d.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(chunk, torch.from_numpy(X[:1]), str(d / f"wtsm_enc_{tag}.onnx"), opset_version=9,
                      input_names=["input"], output_names=["output"], do_constant_folding=True, dynamo=False)
    np.save(d / f"calib_{tag}.npy", X[:, None, :, :])
    report[tag] = {"kind": "raw", "diff": diff, "out_peak": float(np.abs(ref.numpy()).max())}
    print(f"[{tag}] raw chunk diff {diff:.2e} peak {report[tag]['out_peak']:.1f}", flush=True)

    # QuaRot 1-block chunks b06..b11
    Qt = torch.from_numpy(Q)
    h = torch.from_numpy(X)
    for i in range(6):
        h = allblocks.blocks[i](h)
    for lo in range(6, 12):
        x_lo = h.numpy()
        ref = allblocks.blocks[lo](torch.from_numpy(x_lo[:2])).numpy()
        chunk = Body(hf, lo, lo + 1, quarot_Q=Qt).eval()
        xr = ((x_lo[:2] - x_lo[:2].mean(-1, keepdims=True)) @ Q).astype(np.float32)
        got = (chunk(torch.from_numpy(xr)).numpy() @ Q.T)
        refc = ref - ref.mean(-1, keepdims=True)
        cos = float(np.dot(got.ravel(), refc.ravel()) / (np.linalg.norm(got) * np.linalg.norm(refc) + 1e-9))
        tag = f"b{lo}_{lo}"
        d = qr_dir / tag
        d.mkdir(parents=True, exist_ok=True)
        torch.onnx.export(chunk, torch.from_numpy(xr[:1]), str(d / f"wtsm_encq_{tag}.onnx"), opset_version=9,
                          input_names=["input"], output_names=["output"], do_constant_folding=True, dynamo=False)
        np.save(d / f"calib_{tag}.npy", ((x_lo - x_lo.mean(-1, keepdims=True)) @ Q).astype(np.float32)[:, None, :, :])
        report[tag] = {"kind": "quarot", "fp32_fold_cos": cos, "out_peak": float(np.abs(ref).max())}
        print(f"[{tag}] quarot FP32 fold cos {cos:.4f} peak {report[tag]['out_peak']:.1f}", flush=True)
        h = allblocks.blocks[lo](h)

    (DL / "whisper_small_chunks_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("[small] export done", flush=True)


def _logmel(seg: np.ndarray) -> torch.Tensor:
    import whisper
    mel = whisper.log_mel_spectrogram(seg, n_mels=80)[:, :1000]
    return mel.unsqueeze(0).float() if torch.is_tensor(mel) else torch.from_numpy(mel).unsqueeze(0).float()


if __name__ == "__main__":
    main()
