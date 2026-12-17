"""debug_chain.py - cos of a CHAIN of QuaRot 1-block HEFs b{lo}..b{hi} vs FP32 blocks.

Finds where the chain breaks:  python debug_chain.py 16 17   (2 blocks)
                                 python debug_chunk.py 16 31   (all 16)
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
    lo, hi = int(sys.argv[1]), int(sys.argv[2])
    center = "--center" in sys.argv
    stage_a = "--stage-a" in sys.argv
    torch.set_grad_enabled(False)
    pt = whisper.load_model("large-v3-turbo", download_root=str(DL / "whisper_openai_pt")).float().eval()
    Q = np.load(DL / "whisper_turbo_quarot_b20" / "ref_b20.npz")["Q"].astype(np.float32)

    calib = np.load(DL / "whisper_turbo_enc_chunks" / "b16_23" / "calib_b16_23.npy").astype(np.float32)
    x = calib.reshape(calib.shape[0], 500, 1280)
    if stage_a:
        # run stage A (b00_07 + b08_15 raw HEFs) on the stem of the first 2 calib windows
        import whisper as _w
        import torch.nn.functional as F
        X0 = []
        for i in range(2):
            mel = _w.log_mel_spectrogram(torch.from_numpy(x[i] * 0 + 0).float())  # placeholder, replaced below
        # simpler: rebuild stem from the raw audio is complex; instead feed the calib through stage A worker
        tmp0 = Path(tempfile.mkdtemp(prefix="stageA_"))
        np.save(tmp0 / "in.npy", x[:2].astype(np.float32))
        hefsA = [DL / "whisper_turbo_enc_chunks" / t / "build" / f"wturbo_enc_{t}.hef" for t in ("b00_07", "b08_15")]
        p = subprocess.run([sys.executable, str(HERE / "run_hef_pair_worker.py"), "--hefs", ",".join(str(h) for h in hefsA),
                            "--in-npy", str(tmp0 / "in.npy"), "--out-npy", str(tmp0 / "out.npy")],
                           capture_output=True, text=True, timeout=600, cwd=str(ROOT))
        x_lo = np.load(tmp0 / "out.npy")
        print("[stageA]", p.stdout.strip().splitlines()[-1] if p.stdout else "fail")
    else:
        h = torch.from_numpy(x)
        for b in pt.encoder.blocks[16:lo]:
            h = torch.cat([b(h[i:i + 4]) for i in range(0, len(h), 4)])
        x_lo = h.numpy()[:2]

    ref = torch.from_numpy(x_lo)
    for b in pt.encoder.blocks[lo:hi + 1]:
        ref = b(ref)
    ref = ref.numpy()

    xr = ((x_lo - x_lo.mean(-1, keepdims=True)) @ Q).astype(np.float32)
    tmp = Path(tempfile.mkdtemp(prefix="chain_"))
    hefs = [DL / "whisper_turbo_enc_chunks_quarot" / f"b{b}_{b}" / "build" / f"wturbo_encq_b{b}_{b}.hef" for b in range(lo, hi + 1)]
    # split en groupes de 8 HEF max (16 HEF = ~48-64 contextes > table USB, wedge)
    cur = xr
    for gi in range(0, len(hefs), 8):
        grp = hefs[gi:gi + 8]
        np.save(tmp / "in.npy", cur)
        cmd = [sys.executable, str(HERE / "run_hef_pair_worker.py"), "--hefs", ",".join(str(h) for h in grp),
               "--in-npy", str(tmp / "in.npy"), "--out-npy", str(tmp / "out.npy")]
        if center:
            cmd.append("--center-between")
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=1800, cwd=str(ROOT))
        if p.returncode != 0:
            print(f"worker group {gi} failed:", (p.stdout + p.stderr)[-300:])
            return
        cur = np.load(tmp / "out.npy")
        print("  group", gi // 8, p.stdout.strip().splitlines()[-1], flush=True)
    y = (cur @ Q.T)
    refc = ref - ref.mean(-1, keepdims=True)
    postln = "--postln" in sys.argv
    if postln:
        y = pt.encoder.ln_post(torch.from_numpy(y)).numpy()
        refc = pt.encoder.ln_post(torch.from_numpy(ref)).numpy()
    for i in range(2):
        cos = float(np.dot(y[i].ravel(), refc[i].ravel()) / (np.linalg.norm(y[i]) * np.linalg.norm(refc[i]) + 1e-12))
        print(f"[chain b{lo}..b{hi}] win{i}: cos = {cos:.4f} | peak ref {np.abs(refc[i]).max():.1f} got {np.abs(y[i]).max():.1f}")
    print(p.stdout.strip().splitlines()[-1])


if __name__ == "__main__":
    main()
