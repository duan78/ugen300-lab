"""export_quarot_chunks.py - QuaRot-folded Whisper large-v3-turbo encoder chunks (blocks 16-31).

Why: block 20 injects a massive-activation sink (+-278 on a few channels) that destroys
per-tensor INT8 (raw 8-block chunks give 54 % FR WER in 100 % HEF). The b20 A/B on the
UGen300 showed QuaRot restores cos 0.746 -> 0.990 at identical latency
(bench/results/custom_b20_quarot_ab.json). This script applies the same idea to the two
full 8-block chunks b16_23 and b24_31.

Exact (FP32-equivalent) folding, residual stream kept centered and rotated by Q (d x d):
  host:   x_r = (x - mean(x)) @ Q            (LayerNorm only sees centered x -> invariant)
  LN(x)@W^T + c  ==  RMS(x_r) @ (W diag(g) Q)^T + (W b + c)     (gamma/beta folded)
  write-back u -> u_r = u C Q  with C = I - 11^T/d (keeps the stream centered)
  host:   y = y_r @ Q^T  (ln_post / next LN are mean-invariant)
RMS(x) = x / sqrt(mean(x^2) + eps) is rotation invariant on a centered stream.

Outputs (per tag): ONNX, calib (rotated), and a FP32 check of the folded chunk vs the
original OpenAI blocks on real activations.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import whisper

ROOT = Path(__file__).resolve().parents[2]
DL = ROOT / "custom_models" / "_downloads"


def center_mat(d: int) -> torch.Tensor:
    return torch.eye(d) - torch.full((d, d), 1.0 / d)


class RMSNoGamma(torch.nn.Module):
    def __init__(self, eps: float):
        super().__init__()
        self.eps = eps

    def forward(self, x):
        var = x.pow(2).mean(dim=-1, keepdim=True)
        return x / torch.sqrt(var + self.eps)


class QuaRotMHA(torch.nn.Module):
    """Same opset-9 grammar as OldMHA (head_groups=4) with LN + rotation folded in."""

    def __init__(self, blk, Q: torch.Tensor, head_groups=4):
        super().__init__()
        att = blk.attn
        d = att.out.in_features
        self.h = att.n_head
        self.dk = d // self.h
        self.scale = self.dk ** -0.5
        self.head_groups = head_groups
        self.h_per_g = self.h // head_groups
        self.c_per_g = self.h_per_g * self.dk
        g, b = blk.attn_ln.weight.detach(), blk.attn_ln.bias.detach()

        def fold_in(W, c):  # Linear [out, in] fed by LN(x) -> fed by RMS(x_r)
            W2 = W @ torch.diag(g) @ Q
            c2 = W @ b + (c if c is not None else torch.zeros(W.shape[0]))
            return W2, c2

        wq, bq = fold_in(att.query.weight.detach(), att.query.bias.detach())
        wk, bk = fold_in(att.key.weight.detach(), None)
        wv, bv = fold_in(att.value.weight.detach(), att.value.bias.detach())
        wq_c, wk_c, wv_c = wq.chunk(head_groups, 0), wk.chunk(head_groups, 0), wv.chunk(head_groups, 0)
        bq_c, bk_c, bv_c = bq.chunk(head_groups, 0), bk.chunk(head_groups, 0), bv.chunk(head_groups, 0)
        self.wqkvs = torch.nn.ParameterList([
            torch.nn.Parameter(torch.cat([wq_c[i], wk_c[i], wv_c[i]], 0).t().contiguous()) for i in range(head_groups)
        ])
        self.bqkvs = torch.nn.ParameterList([
            torch.nn.Parameter(torch.cat([bq_c[i], bk_c[i], bv_c[i]], 0).contiguous()) for i in range(head_groups)
        ])
        CQ = center_mat(d) @ Q
        self.wo = torch.nn.Parameter((att.out.weight.detach().t() @ CQ).contiguous())  # [d_in, d]
        self.bo = torch.nn.Parameter(att.out.bias.detach() @ CQ)

    def forward(self, x):
        b, t, c = x.shape
        ys = []
        for gi in range(self.head_groups):
            qkv = torch.matmul(x, self.wqkvs[gi]) + self.bqkvs[gi]
            qkv = qkv.reshape(b, t, 3, self.h_per_g, self.dk).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
            att = torch.softmax(torch.matmul(q, k.transpose(-1, -2)) * self.scale, dim=-1)
            ys.append(torch.matmul(att, v).transpose(1, 2).reshape(b, t, self.c_per_g))
        y = torch.cat(ys, dim=-1)
        return torch.matmul(y, self.wo) + self.bo


class QuaRotBlock(torch.nn.Module):
    def __init__(self, blk, Q: torch.Tensor):
        super().__init__()
        d = Q.shape[0]
        self.n1 = RMSNoGamma(blk.attn_ln.eps)
        self.attn = QuaRotMHA(blk, Q)
        self.n2 = RMSNoGamma(blk.mlp_ln.eps)
        g, b = blk.mlp_ln.weight.detach(), blk.mlp_ln.bias.detach()
        fc1, fc2 = blk.mlp[0], blk.mlp[2]
        self.fc1 = torch.nn.Linear(fc1.in_features, fc1.out_features)
        self.fc1.weight.data = fc1.weight.detach() @ torch.diag(g) @ Q
        self.fc1.bias.data = fc1.weight.detach() @ b + fc1.bias.detach()
        CQ = center_mat(d) @ Q
        self.fc2 = torch.nn.Linear(fc2.in_features, fc2.out_features)
        self.fc2.weight.data = (fc2.weight.detach().t() @ CQ).t().contiguous()
        self.fc2.bias.data = fc2.bias.detach() @ CQ

    def forward(self, x):
        x = x + self.attn(self.n1(x))
        return x + self.fc2(F.gelu(self.fc1(self.n2(x))))


class QuaRotChunk(torch.nn.Module):
    def __init__(self, blocks, Q):
        super().__init__()
        self.blocks = torch.nn.ModuleList([QuaRotBlock(b, Q) for b in blocks])

    def forward(self, x):
        for b in self.blocks:
            x = b(x)
        return x


def rotate_in(x: np.ndarray, Q: np.ndarray) -> np.ndarray:
    xc = x - x.mean(axis=-1, keepdims=True)
    return (xc @ Q).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", default="")
    ap.add_argument("--lo", type=int, default=16)
    ap.add_argument("--hi", type=int, default=31)
    ap.add_argument("--chunk-size", type=int, default=2,
                    help="blocks per chunk; 8 explodes the backend allocator (>1h watchdog), 1-2 compile fine")
    ap.add_argument("--pt-dir", default=str(DL / "whisper_openai_pt"))
    a = ap.parse_args()
    tags = [t for t in a.tags.split(",") if t] or [
        f"b{lo}_{min(lo + a.chunk_size - 1, a.hi)}" for lo in range(a.lo, a.hi + 1, a.chunk_size)
    ]

    torch.set_grad_enabled(False)
    model = whisper.load_model("large-v3-turbo", download_root=a.pt_dir).float().eval()
    Q = np.load(DL / "whisper_turbo_quarot_b20" / "ref_b20.npz")["Q"].astype(np.float32)
    orth_err = float(np.abs(Q @ Q.T - np.eye(Q.shape[0])).max())
    print(f"[quarot] Q {Q.shape}, |QQ^T - I|max = {orth_err:.2e}")
    Qt = torch.from_numpy(Q)

    out_root = DL / "whisper_turbo_enc_chunks_quarot"
    report = {"Q_orthogonality_err": orth_err, "chunk_size": a.chunk_size, "chunks": {}}
    for tag in tags:
        lo, hi = (int(v) for v in tag[1:].split("_"))
        blocks = list(model.encoder.blocks[lo:hi + 1])
        chunk = QuaRotChunk(blocks, Qt).float().eval()

        # calibration = real activations entering block `lo`: start from the nearest saved raw
        # calib (inputs of block 16 or 24) and run the original FP32 blocks up to `lo`.
        start = 24 if lo >= 24 else 16
        src = "b24_31" if start == 24 else "b16_23"
        calib = np.load(DL / "whisper_turbo_enc_chunks" / src / f"calib_{src}.npy").astype(np.float32)
        x = calib.reshape(calib.shape[0], 500, 1280)
        if lo > start:
            h = torch.from_numpy(x)
            for b in model.encoder.blocks[start:lo]:
                h = torch.cat([b(h[i:i + 4]) for i in range(0, len(h), 4)])
            x = h.numpy()
        # FP32 equivalence check on 2 real windows
        x0 = torch.from_numpy(x[:2])
        ref = x0
        for b in blocks:
            ref = b(ref)
        got_r = chunk(torch.from_numpy(rotate_in(x[:2], Q)))
        got = got_r.numpy() @ Q.T
        refc = ref.numpy() - ref.numpy().mean(-1, keepdims=True)
        diff = float(np.abs(got - refc).max())
        raw_peak = float(np.abs(ref.numpy()).max())
        rot_peak = float(np.abs(got_r.numpy()).max())
        print(f"[{tag}] FP32 fold check max|diff| = {diff:.3e} | output peak raw {raw_peak:.1f} -> rotated {rot_peak:.1f}")

        # Per-block peaks inside the chunk (raw vs rotated residual stream)
        peaks = []
        hr, hq = x0, torch.from_numpy(rotate_in(x[:2], Q))
        for b_orig, b_q in zip(blocks, chunk.blocks):
            hr, hq = b_orig(hr), b_q(hq)
            peaks.append((round(float(hr.abs().max()), 1), round(float(hq.abs().max()), 1)))
        print(f"[{tag}] per-block peak (raw, rotated): {peaks}")

        d = out_root / tag
        d.mkdir(parents=True, exist_ok=True)
        onnx_p = d / f"wturbo_encq_{tag}.onnx"
        torch.onnx.export(chunk, torch.from_numpy(rotate_in(x[:1], Q)), str(onnx_p), opset_version=9,
                          input_names=["input"], output_names=["output"], do_constant_folding=True, dynamo=False)
        cal_r = rotate_in(x, Q).reshape(calib.shape)
        np.save(d / f"calib_{tag}.npy", cal_r)
        report["chunks"][tag] = {"fold_max_abs_diff": diff, "out_peak_raw": raw_peak, "out_peak_rot": rot_peak,
                                 "per_block_peaks_raw_rot": peaks, "onnx_mb": round(onnx_p.stat().st_size / 1e6, 1)}
        print(f"[{tag}] wrote {onnx_p} ({onnx_p.stat().st_size/1e6:.1f} MB) + rotated calib {cal_r.shape}")

    (out_root / "quarot_export_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
