"""debug_b20_deep.py - understand WHY b20 QuaRot HEF has cos_std 0.21 while cos_raw 0.99.

Runs ONLY the b20_20 encq HEF on the real FP32 input of block 20 and prints:
per-token cos (raw and standardized), which channels carry the +-280 peak in ref vs
got, per-token std ratio, and cos after removing the peak channels per token.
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


def main():
    torch.set_grad_enabled(False)
    pt = whisper.load_model("large-v3-turbo", download_root=str(DL / "whisper_openai_pt")).float().eval()
    Q = np.load(DL / "whisper_turbo_quarot_b20" / "ref_b20.npz")["Q"].astype(np.float32)

    calib = np.load(DL / "whisper_turbo_enc_chunks" / "b16_23" / "calib_b16_23.npy").astype(np.float32)
    x = calib.reshape(calib.shape[0], 500, 1280)[:2]
    h = torch.from_numpy(x)
    for b in pt.encoder.blocks[16:20]:
        h = b(h)
    x20 = h.numpy()
    ref = pt.encoder.blocks[20](h).numpy()

    xr = ((x20 - x20.mean(-1, keepdims=True)) @ Q).astype(np.float32)
    print(f"rotated input peak: {np.abs(xr).max():.1f} (raw input peak {np.abs(x20).max():.1f})")
    tmp = Path(tempfile.mkdtemp(prefix="b20deep_"))
    np.save(tmp / "in.npy", xr)
    hef = DL / "whisper_turbo_enc_chunks_quarot/b20_20/build/wturbo_encq_b20_20.hef"
    p = subprocess.run([sys.executable, str(HERE / "run_hef_pair_worker.py"), "--hefs", str(hef),
                        "--in-npy", str(tmp / "in.npy"), "--out-npy", str(tmp / "out.npy")],
                       capture_output=True, text=True, timeout=600, cwd=str(ROOT))
    if p.returncode != 0:
        print("worker failed:", (p.stdout + p.stderr)[-300:])
        return
    yr = np.load(tmp / "out.npy")
    print(f"rotated output peak: {np.abs(yr).max():.1f}")
    y = yr @ Q.T

    for i in range(2):
        r, g = ref[i], y[i]
        rc = r - r.mean(-1, keepdims=True)
        gc = g - g.mean(-1, keepdims=True)
        cos_raw = np.dot(rc.ravel(), gc.ravel()) / (np.linalg.norm(rc) * np.linalg.norm(gc))
        # per-token cos
        pt_cos = [np.dot(rc[t], gc[t]) / (np.linalg.norm(rc[t]) * np.linalg.norm(gc[t]) + 1e-9) for t in range(500)]
        pt_cos = np.array(pt_cos)
        # peak channels
        top_ref = np.argsort(-np.abs(rc).max(0))[:5]
        top_got = np.argsort(-np.abs(gc).max(0))[:5]
        # per-token std ratio
        std_r = rc.std(-1)
        std_g = gc.std(-1)
        # cos after masking top-2 channels per token
        mask = np.ones_like(rc, dtype=bool)
        for t in range(500):
            top = np.argsort(-np.abs(rc[t]))[:2]
            mask[t, top] = False
        cos_mask = np.dot(rc[mask], gc[mask]) / (np.linalg.norm(rc[mask]) * np.linalg.norm(gc[mask]) + 1e-9)
        # where is the peak? same token or not
        t_ref = np.unravel_index(np.argmax(np.abs(rc)), rc.shape)
        t_got = np.unravel_index(np.argmax(np.abs(gc)), gc.shape)
        print(f"win{i}: cos_raw={cos_raw:.4f} cos_mask_top2/tok={cos_mask:.4f}")
        print(f"  per-token cos: mean={pt_cos.mean():.3f} p10={np.percentile(pt_cos,10):.3f} min={pt_cos.min():.3f}")
        print(f"  peak ref at token/ch {t_ref} val {rc[t_ref]:.1f} | got at {t_got} val {gc[t_got]:.1f}")
        print(f"  top5 channels ref {top_ref} (vals {np.abs(rc[:,top_ref]).max(0).round(1)}) | got {top_got} (vals {np.abs(gc[:,top_got]).max(0).round(1)})")
        print(f"  std ratio got/ref: mean={np.mean(std_g/std_r):.3f} p10={np.percentile(std_g/std_r,10):.3f}")
        # cos restricted to the peak channel only, over tokens
        c = top_ref[0]
        cos_ch = np.dot(rc[:, c], gc[:, c]) / (np.linalg.norm(rc[:, c]) * np.linalg.norm(gc[:, c]) + 1e-9)
        print(f"  cos on peak channel {c} alone (over tokens): {cos_ch:.4f}")


if __name__ == "__main__":
    main()
