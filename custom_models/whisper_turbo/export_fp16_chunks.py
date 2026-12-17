"""export_fp16_chunks.py - raw 2-block encoder chunks b16_17..b30_31 for FP16 compilation.

Why: the residual stream carries a +-280 sink from block 20 on, so per-tensor INT8
(resolution ~0.45 even after QuaRot) destroys the ~1-amplitude bulk (per-token cos 0.2,
post-ln cos 0.05, WER 100 %). FP16 activations (a16_w16) keep the bulk intact.
8 chunks x 2 blocks = 8 HEFs (~23 ms overhead each => ~190 ms/win vs 376 ms CPU FP32).

Per tag: real input activations (FP32 blocks from calib_b16_23) -> calib_<tag>.npy,
ONNX wturbo_encf_<tag>.onnx [1,500,1280] -> [1,500,1280], plus FP32 equivalence check.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import whisper

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
DL = ROOT / "custom_models" / "_downloads"
import sys
sys.path.insert(0, str(HERE))
from export_encoder_10s import EncoderBody10s  # noqa: E402

OUT = DL / "whisper_turbo_enc_chunks_fp16"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk-size", type=int, default=2)
    ap.add_argument("--lo", type=int, default=16)
    ap.add_argument("--hi", type=int, default=31)
    ap.add_argument("--pt-dir", default=str(DL / "whisper_openai_pt"))
    ap.add_argument("--tags", default="")
    a = ap.parse_args()
    tags = [t for t in a.tags.split(",") if t] or [
        f"b{lo}_{min(lo + a.chunk_size - 1, a.hi)}" for lo in range(a.lo, a.hi + 1, a.chunk_size)
    ]

    torch.set_grad_enabled(False)
    model = whisper.load_model("large-v3-turbo", download_root=a.pt_dir).float().eval()

    calib = np.load(DL / "whisper_turbo_enc_chunks" / "b16_23" / "calib_b16_23.npy").astype(np.float32)
    h = torch.from_numpy(calib.reshape(calib.shape[0], 500, 1280))
    # advance to block a.lo, saving each chunk input
    inputs = {}
    for b in range(a.lo, a.hi + 1):
        if (b - a.lo) % a.chunk_size == 0:
            inputs[b] = h.clone()
        h = model.encoder.blocks[b](h)

    report = {"chunk_size": a.chunk_size, "chunks": {}}
    for tag in tags:
        lo, hi = (int(v) for v in tag[1:].split("_"))
        x = inputs[lo].numpy()  # [N, 500, 1280] real input of block lo
        chunk = EncoderBody10s(model.encoder, start_block=lo, end_block=hi + 1).float().eval()

        # FP32 equivalence check on 2 windows
        x0 = torch.from_numpy(x[:2])
        ref = x0
        for b in model.encoder.blocks[lo:hi + 1]:
            ref = b(ref)
        got = chunk(x0)
        diff = float(np.abs(got.numpy() - ref.numpy()).max())
        peak = float(np.abs(ref.numpy()).max())
        print(f"[{tag}] FP32 check max|diff| = {diff:.3e} | out peak {peak:.1f} | in peak {np.abs(x[:2]).max():.1f}")

        d = OUT / tag
        d.mkdir(parents=True, exist_ok=True)
        onnx_p = d / f"wturbo_encf_{tag}.onnx"
        torch.onnx.export(chunk, x0[:1], str(onnx_p), opset_version=9,
                          input_names=["input"], output_names=["output"], do_constant_folding=True, dynamo=False)
        np.save(d / f"calib_{tag}.npy", x.astype(np.float32))
        report["chunks"][tag] = {"fold_max_abs_diff": diff, "out_peak": peak, "onnx_mb": round(onnx_p.stat().st_size / 1e6, 1)}
        print(f"[{tag}] wrote {onnx_p.name} ({onnx_p.stat().st_size/1e6:.1f} MB) + calib {x.shape}")

    (OUT / "fp16_export_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
