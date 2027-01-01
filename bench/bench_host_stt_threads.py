"""bench_host_stt_threads.py - host-side STT CPU steps in isolation, thread-config sweep (perf 2027-01-02).

These host steps are what makes the Linux box ~20-30% slower than Windows on STT xRT
(ORT tail encode + CT2 decode, see REMAINING_WORKSTREAMS 4.1). This bench NEVER opens the
VDevice (rule 12) and sweeps:
  - ORT stem + int8 tail inference on fixed mel input, for intra_op thread configs
  - CT2 INT8 decode on a fixed encoder output, for intra thread configs
Env-config knobs added in ugen300 (UGEN_ORT_THREADS / UGEN_CT2_THREADS, 0 = library default).

Usage: python bench/bench_host_stt_threads.py [--reps 8]
Output: bench/results/host_stt_threads.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "bench" / "results"

ORT_DIR = ROOT / "custom_models/_downloads/whisper_small_ort"
CT2_DIR = ROOT / "custom_models/_downloads/fw_small_ct2"

MEL = np.random.randn(1, 80, 1000).astype(np.float32)  # one 10 s window (stem.onnx is the 10 s graph)
ENC = np.random.randn(1, 500, 768).astype(np.float32)  # encoder output fed to CT2


def ort_session(onnx_path: Path, threads: int):
    import onnxruntime as ort

    if threads <= 0:
        return ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    return ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])


def time_ort(reps: int, threads: int) -> dict:
    stem = ort_session(ORT_DIR / "stem.onnx", threads)
    tail = ort_session(ORT_DIR / "tail_b06_11.int8.onnx", threads)
    i_stem = stem.get_inputs()[0].name
    i_tail = tail.get_inputs()[0].name
    # warm-up
    stem.run(None, {i_stem: MEL})
    tail.run(None, {i_tail: np.random.randn(1, 500, 768).astype(np.float32)})
    t0 = time.perf_counter()
    for _ in range(reps):
        stem.run(None, {i_stem: MEL})
    stem_ms = (time.perf_counter() - t0) * 1000 / reps
    t_in = np.random.randn(1, 500, 768).astype(np.float32)
    t0 = time.perf_counter()
    for _ in range(reps):
        tail.run(None, {i_tail: t_in})
    tail_ms = (time.perf_counter() - t0) * 1000 / reps
    return {"threads": threads, "stem_ms": round(stem_ms, 1), "tail_ms": round(tail_ms, 1)}


def time_ct2(reps: int, threads: int) -> dict:
    import ctranslate2

    kwargs = {}
    if threads > 0:
        kwargs = {"intra_threads": threads, "inter_threads": 1}
    model = ctranslate2.models.Whisper(str(CT2_DIR), device="cpu", compute_type="int8", **kwargs)
    import ctranslate2 as ct2

    sv = ct2.StorageView.from_array(np.ascontiguousarray(ENC, dtype=np.float32))
    prompt = [50258, 50265, 50359, 50363]  # sot, fr, transcribe, notimestamps
    model.generate(sv, [prompt], max_length=16, beam_size=1)  # warm-up
    t0 = time.perf_counter()
    for _ in range(reps):
        model.generate(sv, [prompt], max_length=64, beam_size=1)
    ms = (time.perf_counter() - t0) * 1000 / reps
    return {"threads": threads, "decode_ms_64tok": round(ms, 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--threads", default="0,4,8,16,32")
    a = ap.parse_args()

    rows_ort, rows_ct2 = [], []
    for th in [int(x) for x in a.threads.split(",")]:
        rows_ort.append(time_ort(a.reps, th))
        print(f"[host-stt] ORT {rows_ort[-1]}", flush=True)
    for th in [int(x) for x in a.threads.split(",")]:
        rows_ct2.append(time_ct2(a.reps, th))
        print(f"[host-stt] CT2 {rows_ct2[-1]}", flush=True)

    best_ort = min(rows_ort, key=lambda r: r["stem_ms"] + r["tail_ms"])
    best_ct2 = min(rows_ct2, key=lambda r: r["decode_ms_64tok"])
    out = {
        "status": "ok",
        "ort_rows": rows_ort,
        "ct2_rows": rows_ct2,
        "best": {"ort_threads": best_ort["threads"], "ct2_threads": best_ct2["threads"]},
        "env": "UGEN_ORT_THREADS / UGEN_CT2_THREADS (0 = library default)",
    }
    RES.mkdir(exist_ok=True)
    (RES / "host_stt_threads.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out["best"], indent=2), flush=True)


if __name__ == "__main__":
    main()
