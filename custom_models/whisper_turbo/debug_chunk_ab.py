"""debug_chunk_ab.py - A/B one QuaRot 1-block chunk on the module vs FP32 block.

Isolates whether a 1-block encq HEF is faithful (cos ~1 expected) or broken (cos ~0),
independent of the 12-chunk chaining. Usage:
  python debug_chunk_ab.py b20_20
"""
import json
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
sys.path.insert(0, str(HERE))


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "b20_20"
    raw = "--raw" in sys.argv
    lo, hi = (int(v) for v in tag[1:].split("_"))
    torch.set_grad_enabled(False)
    pt = whisper.load_model("large-v3-turbo", download_root=str(DL / "whisper_openai_pt")).float().eval()
    Q = np.load(DL / "whisper_turbo_quarot_b20" / "ref_b20.npz")["Q"].astype(np.float32)

    # real input of block lo: activations entering it = output of blocks 0..lo-1 (FP32)
    src = DL / "whisper_turbo_enc_chunks" / ("b24_31" if lo >= 24 else "b16_23") / f"calib_{'b24_31' if lo >= 24 else 'b16_23'}.npy"
    calib = np.load(src).astype(np.float32)
    x = calib.reshape(calib.shape[0], 500, 1280)
    start = 24 if lo >= 24 else 16
    if lo > start:
        h = torch.from_numpy(x)
        for b in pt.encoder.blocks[start:lo]:
            h = torch.cat([b(h[i:i + 4]) for i in range(0, len(h), 4)])
        x = h.numpy()

    x0 = torch.from_numpy(x[:2])
    ref = x0
    for b in pt.encoder.blocks[lo:hi + 1]:
        ref = b(ref)
    ref = ref.numpy()

    if raw:
        xr = x[:2].astype(np.float32)
        hef = DL / "whisper_turbo_enc_chunks" / tag / "build" / f"wturbo_enc_{tag}.hef"
    else:
        xr = ((x[:2] - x[:2].mean(-1, keepdims=True)) @ Q).astype(np.float32)
        hef = DL / "whisper_turbo_enc_chunks_quarot" / tag / "build" / f"wturbo_encq_{tag}.hef"
    tmp = Path(tempfile.mkdtemp(prefix="dbg_"))
    np.save(tmp / "in.npy", xr)
    p = subprocess.run([sys.executable, str(HERE / "run_hef_pair_worker.py"), "--hefs", str(hef),
                        "--in-npy", str(tmp / "in.npy"), "--out-npy", str(tmp / "out.npy")],
                       capture_output=True, text=True, timeout=600, cwd=str(ROOT))
    if p.returncode != 0:
        print("worker failed:", (p.stdout + p.stderr)[-400:])
        return
    yr = np.load(tmp / "out.npy")
    y = yr if raw else yr @ Q.T
    refc = ref - ref.mean(-1, keepdims=True)
    for i in range(2):
        cos = float(np.dot(y[i].ravel(), refc[i].ravel()) / (np.linalg.norm(y[i]) * np.linalg.norm(refc[i]) + 1e-12))
        print(f"[{tag}] win{i}: cos vs FP32 block = {cos:.4f} | peak ref {np.abs(refc[i]).max():.1f} got {np.abs(y[i]).max():.1f}")
    print(p.stdout.strip().splitlines()[-1])


if __name__ == "__main__":
    main()
