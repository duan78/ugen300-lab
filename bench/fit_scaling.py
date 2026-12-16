"""fit_scaling.py - encoder/decoder cost split of the Whisper models, read from the lines
printed by bench_whisper_scaling.py in a run log, and written to results/scaling_<model>.json
(same content as the bench script saves). Usage: python fit_scaling.py <run_log>

Line T = window + tokens x token is fitted on the one-window speech clips, dropping
points far from the line (a clip on which the model repeats itself decodes far more
tokens than it reports).
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

ARCH = {"tiny": (4, 4, 384), "base": (6, 6, 512), "small": (12, 12, 768), "medium": (24, 24, 1024)}
text = open(sys.argv[1], encoding="utf-8", errors="replace").read()


def robust_line(k, y):
    keep = np.ones(len(k), bool)
    while keep.sum() > 3:
        slope, intercept = np.polyfit(k[keep], y[keep], 1)
        res = np.abs(y - (slope * k + intercept))
        others = np.median(res[keep][res[keep] < np.max(res[keep])]) if keep.sum() > 1 else 0
        worst = int(np.argmax(np.where(keep, res, -1)))
        if res[worst] > 3 * max(others, 0.02):
            keep[worst] = False
        else:
            break
    slope, intercept = np.polyfit(k[keep], y[keep], 1)
    return float(slope), float(intercept), keep


for key, (enc_layers, dec_layers, d) in ARCH.items():
    model = f"Whisper-{key.capitalize()}"
    rows = re.findall(rf"{model} \[(en_\w+)\]\s+([0-9.]+)s\s+(\d+) tokens", text)
    if len(rows) < 4:
        continue
    k = np.array([int(r[2]) for r in rows], float)
    y = np.array([float(r[1]) for r in rows], float)
    slope, intercept, keep = robust_line(k, y)
    sil = re.findall(rf"{model} \[silence\s+(\d+)s\]\s+([0-9.]+)s", text)
    w = np.array([np.ceil(int(s) / 10) for s, _ in sil], float)
    ts = np.array([float(t) for _, t in sil], float)
    e = float(np.polyfit(w, ts, 1)[0]) if np.ptp(w) > 0 else 0.0
    row = {"model": model, "status": "ok", "encoder_layers": enc_layers, "decoder_layers": dec_layers, "d_model": d,
           "encoder_s_per_window": intercept, "decoder_s_per_token": slope,
           "encoder_s_per_window_silence": e,
           "speech": [{"clip": r[0], "tokens": int(r[2]), "process_s": float(r[1]), "used": bool(u)}
                      for r, u in zip(rows, keep)],
           "silence": [{"duration_s": int(s), "windows": int(np.ceil(int(s) / 10)), "process_s": float(t)} for s, t in sil]}
    Path(f"results/scaling_{model}.json").write_text(json.dumps([row], indent=2), encoding="utf-8")
    print(f"{model:15s} clips kept {int(keep.sum())}/{len(k)} | one 10 s window {intercept:.3f} s | "
          f"decoder {slope * 1000:6.1f} ms/token | silence slope {e:.3f} s/window")
