"""debug_chunk_std.py - per-chunk fidelity with the metric that matters downstream.

Raw raveled cosine is dominated by the +-280 sink channels of block 20, so it says
"cos 0.99" while the bulk of the residual stream is garbage (post-ln_post cos 0.05,
WER 100 %). This script measures, for EACH 1-block QuaRot chunk b16..b31 vs the FP32
block on real calib activations:
  - cos_raw : raveled cos of centered tensors (old, misleading metric)
  - cos_std : raveled cos AFTER per-token standardization (subtract mean / divide std,
              no gamma) = what the next LayerNorm sees
  - cos_bulk: raveled cos after masking the top-8 |value| channels per window (sink-free)
Usage: python debug_chunk_std.py [lo hi]   (default 16 31)
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import whisper

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
DL = ROOT / "custom_models" / "_downloads"
QR = DL / "whisper_turbo_enc_chunks_quarot"


def raveled_cos(a, b):
    return float(np.dot(a.ravel(), b.ravel()) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def main():
    lo0, hi0 = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (16, 31)
    torch.set_grad_enabled(False)
    pt = whisper.load_model("large-v3-turbo", download_root=str(DL / "whisper_openai_pt")).float().eval()
    Q = np.load(DL / "whisper_turbo_quarot_b20" / "ref_b20.npz")["Q"].astype(np.float32)

    calib = np.load(DL / "whisper_turbo_enc_chunks" / "b16_23" / "calib_b16_23.npy").astype(np.float32)
    x = calib.reshape(calib.shape[0], 500, 1280)[:2]  # 2 windows
    h = torch.from_numpy(x)
    tmp = Path(tempfile.mkdtemp(prefix="std_"))
    print(f"{'chunk':>7} | {'cos_raw':>8} | {'cos_std':>8} | {'cos_bulk':>8} | {'peak ref':>8} {'got':>6}")
    for lo in range(lo0, hi0 + 1):
        x_lo = h.numpy()  # input of block lo (FP32)
        ref = pt.encoder.blocks[lo](h).numpy()
        h = pt.encoder.blocks[lo](h)  # advance

        xr = ((x_lo - x_lo.mean(-1, keepdims=True)) @ Q).astype(np.float32)
        hef = QR / f"b{lo}_{lo}" / "build" / f"wturbo_encq_b{lo}_{lo}.hef"
        np.save(tmp / "in.npy", xr)
        p = subprocess.run([sys.executable, str(HERE / "run_hef_pair_worker.py"), "--hefs", str(hef),
                            "--in-npy", str(tmp / "in.npy"), "--out-npy", str(tmp / "out.npy")],
                           capture_output=True, text=True, timeout=600, cwd=str(ROOT))
        if p.returncode != 0:
            print(f"b{lo}_{lo}: worker failed: {(p.stdout + p.stderr)[-200:]}")
            continue
        y = (np.load(tmp / "out.npy") @ Q.T)

        refc = ref - ref.mean(-1, keepdims=True)
        yc = y - y.mean(-1, keepdims=True)
        # per-token standardization (what the next LN sees)
        refs = (refc / (refc.std(-1, keepdims=True) + 1e-6))
        ys = (yc / (yc.std(-1, keepdims=True) + 1e-6))
        # bulk: mask top-8 channels by |ref| per window
        mask = np.ones_like(refc, dtype=bool)
        for i in range(refc.shape[0]):
            top = np.argsort(-np.abs(refc[i]).max(0))[:8]
            mask[i, :, top] = False
        cos_raw = np.mean([raveled_cos(yc[i], refc[i]) for i in range(2)])
        cos_std = np.mean([raveled_cos(ys[i], refs[i]) for i in range(2)])
        cos_bulk = np.mean([raveled_cos(yc[i][mask[i]], refc[i][mask[i]]) for i in range(2)])
        print(f"b{lo}_{lo:>2} | {cos_raw:8.4f} | {cos_std:8.4f} | {cos_bulk:8.4f} | "
              f"{np.abs(refc).max():8.1f} {np.abs(yc).max():6.1f}", flush=True)


if __name__ == "__main__":
    main()
