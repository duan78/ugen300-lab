"""bench_e4_module_check.py - E4 done-criterion: the custom truncated YOLO HEF runs on the module.

Loads build/yolov8n.hef (export_onnx.py ultralytics -> compile.sh --level 1), feeds one
uint8 frame, checks the 6 NMS-on-chip outputs (shapes + finiteness), reports latency.
check_hef.py cannot compare classes for this model: the truncated graph has no class-score
output (detection decode + NMS run on-chip).
Usage: python bench/bench_e4_module_check.py [--hef custom_models/_downloads/yolov8n_640/build/yolov8n.hef]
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
import bench.bench_common as bc  # noqa: E402
from hailo_platform import FormatType  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hef", default="custom_models/_downloads/yolov8n_640/build/yolov8n.hef")
    ap.add_argument("--iters", type=int, default=20)
    a = ap.parse_args()

    hef = ROOT / a.hef
    if not hef.exists():
        print(json.dumps({"status": "missing_hef", "hef": str(hef)}))
        bc.exit_now(1)
    vd = bc.get_vdevice()
    out: dict = {"hef": str(hef), "hef_mb": round(hef.stat().st_size / 1e6, 2)}
    try:
        m = vd.create_infer_model(str(hef))
        for i in m.inputs:
            i.set_format_type(FormatType.UINT8)
        for o in m.outputs:
            o.set_format_type(FormatType.FLOAT32)
        cm = m.configure()
        bc.keep(m, cm)
        b = cm.create_bindings()
        for i in m.inputs:
            b.input(i.name).set_buffer(np.random.randint(0, 255, i.shape, dtype=np.uint8))
        outs = {}
        for o in m.outputs:
            buf = np.empty(o.shape, np.float32)
            b.output(o.name).set_buffer(buf)
            outs[o.name] = buf
        t0 = time.perf_counter()
        cm.run([b], 60000)
        first_ms = (time.perf_counter() - t0) * 1e3
        lat = []
        for _ in range(a.iters):
            t = time.perf_counter()
            cm.run([b], 60000)
            lat.append((time.perf_counter() - t) * 1e3)
        finite = all(bool(np.isfinite(v).all()) for v in outs.values())
        out.update({
            "input_shapes": {i.name: list(i.shape) for i in m.inputs},
            "output_shapes": {k: list(v.shape) for k, v in outs.items()},
            "outputs_finite": finite,
            "first_infer_ms": round(first_ms, 1),
            "latency_ms_mean": round(float(np.mean(lat)), 2),
            "latency_ms_min": round(float(np.min(lat)), 2),
            "per_output_stats": {k: {"min": round(float(v.min()), 4), "max": round(float(v.max()), 4)}
                                 for k, v in outs.items()},
            "status": "ok" if finite else "bad_outputs",
        })
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        out["status"] = f"error: {type(e).__name__}: {e}"
    (ROOT / "bench" / "results" / "e4_custom_yolo_module.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "per_output_stats"}, indent=1))
    bc.exit_now()


if __name__ == "__main__":
    main()
