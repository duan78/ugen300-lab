"""bench_kokoro_e2_eval.py - E2: measure the compiled encoder HEF's cos on the module.

Feeds the 32 REAL misaki sequences (kokoro_calib.npy, the same ones used for
calibration) through: pre ONNX (CPU) -> encoder HEF (module) and compares against
the FP32 CPU reference (kokoro_enc_cpu.onnx). Reports cos mean/min/max over the 16
first samples (E2 done-criterion: cos_mean > 0.90) plus latency.
Usage: python bench/bench_kokoro_e2_eval.py --hef <path> [--n 16]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
# CRITICAL import order: onnxruntime BEFORE hailo_platform
import onnxruntime as ort  # noqa: E402

FULL_DIR = ROOT / "custom_models" / "_downloads" / "kokoro_full"
CALIB = FULL_DIR / "kokoro_calib.npy"
ENC_CPU = FULL_DIR / "kokoro_enc_cpu.onnx"
LN = "/encoder/bert/embeddings/LayerNorm/LayerNormalization_output_0"
MM = "/encoder/bert_encoder/MatMul_output_0"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hef", required=True)
    ap.add_argument("--n", type=int, default=16)
    a = ap.parse_args()

    hef = Path(a.hef)
    if not hef.exists():
        print(json.dumps({"status": "missing_hef", "hef": str(hef)}))
        sys.path.insert(0, str(ROOT / "bench"))
        import bench.bench_common as bc
        bc.exit_now(1)

    calib = np.load(CALIB).astype(np.float32)[: a.n]  # [n,128,128] real misaki sequences
    ref_sess = ort.InferenceSession(str(ENC_CPU), providers=["CPUExecutionProvider"])
    ids = np.zeros((1, 128), dtype=np.int64)

    sys.path.insert(0, str(ROOT / "bench"))
    import bench.bench_common as bc
    from hailo_platform import FormatType

    vd = bc.get_vdevice()
    m = vd.create_infer_model(str(hef))
    for i in m.inputs:
        i.set_format_type(FormatType.FLOAT32)
    for o in m.outputs:
        o.set_format_type(FormatType.FLOAT32)
    cm = m.configure()
    bc.keep(m, cm)
    b = cm.create_bindings()
    np_in = None
    for i in m.inputs:
        np_in = np.empty(i.shape, np.float32)
        b.input(i.name).set_buffer(np_in)
    out = np.empty(m.output().shape, np.float32)
    b.output(m.output().name).set_buffer(out)

    cos_list, lat = [], []
    for i in range(a.n):
        hidden = calib[i][None].astype(np.float32)  # [1,128,128]
        ref = ref_sess.run(None, {LN: hidden, "input_ids": ids})[0].reshape(-1)
        np_in[...] = hidden.reshape(np_in.shape)
        t0 = time.perf_counter()
        cm.run([b], 60000)
        lat.append((time.perf_counter() - t0) * 1e3)
        got = out.reshape(-1)
        cos_list.append(float(np.dot(ref, got) / (np.linalg.norm(ref) * np.linalg.norm(got))))
        print(f"[e2] sample {i}: cos={cos_list[-1]:.4f}", flush=True)

    res = {
        "hef": str(hef), "hef_mb": round(hef.stat().st_size / 1e6, 2),
        "samples": a.n, "calib": "real misaki sequences (EN+FR)",
        "cos_mean": round(float(np.mean(cos_list)), 4),
        "cos_min": round(float(np.min(cos_list)), 4),
        "cos_max": round(float(np.max(cos_list)), 4),
        "latency_ms_mean": round(float(np.mean(lat)), 2),
        "target_cos_mean": 0.90,
        "pass": bool(np.mean(cos_list) > 0.90),
    }
    print(json.dumps(res, indent=1), flush=True)
    (ROOT / "bench" / "results" / "kokoro_e2_eval.json").write_text(
        json.dumps(res, indent=2), encoding="utf-8")
    bc.exit_now()


if __name__ == "__main__":
    main()
