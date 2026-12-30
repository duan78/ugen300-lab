"""Probe yolov8n NMS output layout — ONE inference, read-only diagnostic.

Goal: determine the field order of the flat (40080,) FLOAT32 output of
yolov8n/yolov8_nms_postprocess (HAILO NMS BY CLASS) empirically, without
writing a parser from memory. Uses the bench_vision.py pattern:
uint8 input (0-255, HWC), float32 output only, single run().

Run from bench/:  ../.venv/bin/python probe_yolov8n_nms.py
"""
import time
from pathlib import Path

import cv2
import numpy as np

import bench_common as bc

from hailo_platform import FormatType

HEF = Path(__file__).resolve().parent.parent / "models" / "zoo_bench" / "yolov8n.hef"
IMG = Path(__file__).resolve().parent / "assets" / "zidane.jpg"

t0 = time.perf_counter()
infer_model = bc.get_vdevice().create_infer_model(str(HEF))
bc.keep(infer_model)
print(f"[probe] model loaded in {time.perf_counter() - t0:.2f}s", flush=True)

input_name = None
input_shape = None
for nm in infer_model.input_names:
    stream = infer_model.input(nm)
    shape = tuple(int(d) for d in stream.shape)
    print(f"[probe] input {nm}: shape={shape} format={stream.format.type.name}", flush=True)
    if len(shape) == 3 and shape[2] == 3:
        for fmt in (FormatType.UINT8, FormatType.FLOAT32):
            try:
                stream.set_format_type(fmt)
                print(f"[probe] input format set to {fmt}", flush=True)
                break
            except Exception as e:  # noqa: BLE001
                print(f"[probe] set_format_type({fmt}) failed: {e}", flush=True)
        input_name, input_shape = nm, shape

output_name = None
output_shape = None
for nm in infer_model.output_names:
    o = infer_model.output(nm)
    try:
        o.set_format_type(FormatType.FLOAT32)
    except Exception:  # noqa: BLE001
        pass
    print(f"[probe] output {nm}: shape={tuple(int(d) for d in o.shape)}", flush=True)
    output_name, output_shape = nm, tuple(int(d) for d in o.shape)

configured = infer_model.configure()
bc.keep(configured)

img = cv2.imread(str(IMG))
assert img is not None, f"cannot read {IMG}"
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
frame = np.ascontiguousarray(cv2.resize(img, (input_shape[1], input_shape[0])).astype(np.uint8))
print(f"[probe] frame: {frame.shape} dtype={frame.dtype}", flush=True)

bindings = configured.create_bindings()
bindings.input(input_name).set_buffer(frame)
out_buf = np.zeros(output_shape, dtype=np.float32)
bindings.output(output_name).set_buffer(out_buf)

t0 = time.perf_counter()
configured.run([bindings], 30000)
print(f"[probe] ONE inference: {(time.perf_counter() - t0) * 1000:.1f} ms", flush=True)

np.save("/tmp/yolov8n_raw_out.npy", out_buf)
print(f"[probe] raw output saved: shape={out_buf.shape} dtype={out_buf.dtype}", flush=True)

flat = out_buf.reshape(-1)
print(f"[probe] flat length: {len(flat)}  (40080 / 6 = {len(flat) // 6} groups of 6)", flush=True)
print(f"[probe] first 48 values:\n{np.array2string(flat[:48], precision=4, max_line_width=120)}", flush=True)

# Analyze: split into groups of 6, find non-zero groups
groups = flat.reshape(-1, 6)
nonzero = groups[np.any(groups != 0, axis=1)]
print(f"[probe] non-zero groups: {len(nonzero)} / {len(groups)}", flush=True)
for i, g in enumerate(nonzero[:8]):
    print(f"  group {i}: {np.array2string(g, precision=4)}", flush=True)

# Position-wise stats over non-zero groups (to guess field order)
if len(nonzero):
    print("[probe] position-wise min/max/mean over non-zero groups:")
    for p in range(6):
        col = nonzero[:, p]
        print(f"  pos {p}: min={col.min():.4f} max={col.max():.4f} mean={col.mean():.4f}", flush=True)
print("[probe] DONE", flush=True)
