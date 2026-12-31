"""Probe big_512p — ONE inference to characterize an unknown model.

parse-hef: input UINT8 NHWC(512x512x4) -> output conv1 UINT8 NHWC(512x512x1),
compiler 5.3.0, single context. Purpose unknown (57 Ko). This probe loads it,
feeds a real image (RGB + alpha=255), runs ONE inference, saves the raw
output and reports latency + output statistics (to distinguish e.g. a
binary mask, a depth map, a grayscale enhance).

Run from bench/:  ../.venv/bin/python probe_big_512p.py
"""
import time
from pathlib import Path

import cv2
import numpy as np

import bench_common as bc

from hailo_platform import FormatType

HEF = Path(__file__).resolve().parent.parent / "models" / "community" / "big_512p.hef"
IMG = Path(__file__).resolve().parent / "assets" / "zidane.jpg"

t0 = time.perf_counter()
infer_model = bc.get_vdevice().create_infer_model(str(HEF))
bc.keep(infer_model)
print(f"[probe] model loaded in {time.perf_counter() - t0:.2f}s", flush=True)

input_name, input_shape = None, None
for nm in infer_model.input_names:
    stream = infer_model.input(nm)
    print(f"[probe] input {nm}: shape={tuple(int(d) for d in stream.shape)} "
          f"format={stream.format.type.name}", flush=True)
    try:
        stream.set_format_type(FormatType.UINT8)
    except Exception as e:  # noqa: BLE001
        print(f"[probe] set_format_type(UINT8) failed: {e}", flush=True)
    input_name, input_shape = nm, tuple(int(d) for d in stream.shape)

output_name, output_shape = None, None
for nm in infer_model.output_names:
    o = infer_model.output(nm)
    print(f"[probe] output {nm}: shape={tuple(int(d) for d in o.shape)} "
          f"format={o.format.type.name}", flush=True)
    output_name, output_shape = nm, tuple(int(d) for d in o.shape)

configured = infer_model.configure()
bc.keep(configured)

img = cv2.imread(str(IMG))
assert img is not None, f"cannot read {IMG}"
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
img = cv2.resize(img, (input_shape[1], input_shape[0]))
frame = np.dstack([img, np.full(img.shape[:2], 255, np.uint8)])
frame = np.ascontiguousarray(frame.astype(np.uint8))
print(f"[probe] frame: {frame.shape} dtype={frame.dtype}", flush=True)

bindings = configured.create_bindings()
bindings.input(input_name).set_buffer(frame)
out_buf = np.zeros(output_shape, dtype=np.uint8)
bindings.output(output_name).set_buffer(out_buf)

t0 = time.perf_counter()
configured.run([bindings], 30000)
print(f"[probe] ONE inference: {(time.perf_counter() - t0) * 1000:.1f} ms", flush=True)

np.save("/tmp/big_512p_raw_out.npy", out_buf)
print(f"[probe] raw output saved: shape={out_buf.shape} dtype={out_buf.dtype}", flush=True)
print(f"[probe] stats: min={out_buf.min()} max={out_buf.max()} "
      f"mean={out_buf.mean():.2f} std={out_buf.std():.2f}", flush=True)
uniq, counts = np.unique(out_buf, return_counts=True)
print(f"[probe] unique values: {len(uniq)}", flush=True)
print(f"[probe] most common values: "
      f"{sorted(zip(counts, uniq), reverse=True)[:8]}", flush=True)
print(f"[probe] fraction == 0: {(out_buf == 0).mean():.4f} | == 255: {(out_buf == 255).mean():.4f}", flush=True)
# Correlation with input luminance (grayscale-enhance clue)
lum = img.mean(axis=2)
print(f"[probe] corr(out, input luminance): {np.corrcoef(out_buf.astype(float).ravel(), lum.ravel())[0,1]:.4f}", flush=True)
print("[probe] DONE", flush=True)
