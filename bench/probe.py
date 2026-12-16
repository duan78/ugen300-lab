"""
probe.py - isolates what breaks the UGen300 at inference.

Runs N inferences of one vision model in one session and prints progress, so the log
shows exactly how many inferences succeeded before a failure. Options toggle the
suspects: importing OpenCV first, random instead of zero input, output buffer reuse.

Usage: python probe.py [--cv2] [--random] [--reuse] [--n 300] [--hef NAME]
"""
import argparse
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--cv2", action="store_true", help="import cv2 before hailo_platform")
ap.add_argument("--random", action="store_true", help="random input instead of zeros")
ap.add_argument("--reuse", action="store_true", help="reuse one output buffer (as the bench does)")
ap.add_argument("--n", type=int, default=300)
ap.add_argument("--sleep", type=float, default=0.0, help="seconds between inferences")
ap.add_argument("--hef", default="arcface_mobilefacenet")
ap.add_argument("--performance", action="store_true", help="request PERFORMANCE power mode on the VDevice")
a = ap.parse_args()

if a.cv2:
    import cv2  # noqa: F401
import numpy as np
sys.path.insert(0, r"C:\Users\Arnaud\Desktop\ugen300\bench")
import bench_common as bc
from hailo_platform import FormatType

try:
    t0 = time.time()
    v = bc.get_vdevice(retries=40)
    print(f"open OK ({time.time()-t0:.1f}s)", flush=True)
    hef = str(bc.MODELS / "vision" / f"{a.hef}.hef")
    model = v.create_infer_model(hef)
    print("create_infer_model OK", flush=True)
    if a.performance:
        from hailo_platform import HailoPowerMode
        model.set_power_mode(HailoPowerMode.PERFORMANCE)
        print("power mode set: PERFORMANCE", flush=True)
    model.input().set_format_type(FormatType.UINT8)
    model.output().set_format_type(FormatType.FLOAT32)
    in_shape = tuple(int(d) for d in model.input().shape)
    out_shape = tuple(int(d) for d in model.output().shape)
    cfg = model.configure()
    print(f"configure OK input={in_shape} output={out_shape}", flush=True)
    if a.random:
        frame = np.random.default_rng(0).integers(0, 256, size=in_shape, dtype=np.uint8)
        frame = np.ascontiguousarray(frame)
    else:
        frame = np.zeros(in_shape, dtype=np.uint8)
    shared = np.zeros(out_shape, dtype=np.float32)
    t_start = time.time()
    ok = 0
    for i in range(a.n):
        b = cfg.create_bindings()
        b.input().set_buffer(frame)
        b.output().set_buffer(shared if a.reuse else np.zeros(out_shape, dtype=np.float32))
        t = time.time()
        cfg.run([b], 10000)
        ok += 1
        if a.sleep:
            time.sleep(a.sleep)
        if i < 5 or (i + 1) % 25 == 0:
            print(f"inference {i + 1}/{a.n} OK ({(time.time()-t)*1000:.2f} ms, {ok/(time.time()-t_start):.1f}/s)", flush=True)
    print(f"ALL {a.n} INFERENCES OK in {time.time()-t_start:.2f}s", flush=True)
except Exception as e:  # noqa: BLE001
    print(f"FAILED after {locals().get('ok', 0)} inferences: {type(e).__name__}: {e}", flush=True)
bc.exit_now(0)
