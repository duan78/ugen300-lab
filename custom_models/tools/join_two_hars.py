#!/usr/bin/env python3
"""Join two native HARs into ONE network group / ONE HEF, then quantize + compile
(AUDIT §4, challenge #6). Also compiles the model alone with the same recipe for a fair
A/B on the UGen300.

Models: mobilenetv4_conv_small parsed HAR twice (scopes mnv4a / mnv4b), 256x256x3.
"""
import os
import time

import numpy as np
from hailo_sdk_client import ClientRunner

B = "/ugen300/custom_models/_downloads/mobilenetv4_conv_small"
NATIVE = f"{B}/build/mobilenetv4_conv_small.e2400_r224_in1k_hailo_model.har"
OUT = "/ugen300/custom_models/_downloads/joined_mnv4x2"
os.makedirs(OUT, exist_ok=True)
calib = np.load(f"{B}/calib_set.npy", mmap_mode="r")[:64].astype(np.float32)
ALLS = "model_optimization_flavor(optimization_level=0, compression_level=0)\n"


def build_single(tag):
    p = f"{OUT}/single_{tag}.hef"
    if os.path.exists(p):
        return
    r = ClientRunner(hw_arch="hailo10h", har=NATIVE)
    r.load_model_script(ALLS)
    r.optimize(calib)
    h = r.compile()
    open(p, "wb").write(h)
    print(f"single {tag} -> {len(h)/1e6:.2f} MB", flush=True)


r1 = ClientRunner(hw_arch="hailo10h", har=NATIVE)
r2 = ClientRunner(hw_arch="hailo10h", har=NATIVE)
r1.join(r2, scope1_name="mnv4a", scope2_name="mnv4b")
hn = r1.get_hn_dict()
ins = sorted(k for k, v in hn["layers"].items() if v["type"] == "input_layer")
print("joined inputs:", ins, flush=True)
r1.load_model_script(ALLS)
t0 = time.time()
r1.optimize({ins[0]: calib, ins[1]: calib})
print(f"joined optimized in {time.time()-t0:.1f}s", flush=True)
t0 = time.time()
hef = r1.compile()
open(f"{OUT}/joined_mnv4x2.hef", "wb").write(hef)
print(f"JOINED COMPILED OK in {time.time()-t0:.1f}s -> {len(hef)/1e6:.2f} MB", flush=True)
build_single("a")
