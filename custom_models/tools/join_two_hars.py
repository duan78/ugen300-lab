#!/usr/bin/env python3
"""Join two native HARs into ONE network group / ONE HEF, then quantize + compile
(AUDIT §4, challenge #6; E5 NEXT_WORKSTREAMS: level 1 + per-scope normalization).

Models: mobilenetv4_conv_small parsed HAR twice (scopes mnv4a / mnv4b), 256x256x3.
E5 vs the earlier run: optimization_level=1 (bias correction) instead of 0, an explicit
per-scope normalization (the joined net has two input layers; a bare normalization()
command would leave scopes unwired), a manifest with timings/sizes, and the single-model
A/B built with the SAME recipe.

Runs INSIDE the compiler container (hailo_sdk_client only exists there):
  bash tools/join_two_hars.py [--level 1] [--calib-n 64] [--out joined_mnv4x2]
"""
import argparse
import json
import os
import time

import numpy as np
from hailo_sdk_client import ClientRunner

B = "/ugen300/custom_models/_downloads/mobilenetv4_conv_small"
NATIVE = f"{B}/build/mobilenetv4_conv_small.e2400_r224_in1k_hailo_model.har"
INFO = f"{B}/mobilenetv4_conv_small.e2400_r224_in1k.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", type=int, default=1,
                    help="optimization level (1 = equalization + bias correction; 0 refused "
                         "unless ALLOW_LEVEL0=1 — no bias correction, degraded accuracy)")
    ap.add_argument("--calib-n", type=int, default=64)
    ap.add_argument("--out", default="joined_mnv4x2")
    a = ap.parse_args()

    if a.level == 0 and os.environ.get("ALLOW_LEVEL0") != "1":
        raise SystemExit("REFUSED: optimization_level=0 has no bias correction "
                         "(E5); use --level 1 or ALLOW_LEVEL0=1.")

    out = f"/ugen300/custom_models/_downloads/{a.out}"
    os.makedirs(out, exist_ok=True)
    info = json.load(open(INFO))
    mean = [round(float(m) * 255, 3) if max(info["mean"]) <= 1 else float(m) for m in info["mean"]]
    std = [round(float(s) * 255, 3) if max(info["std"]) <= 1 else float(s) for s in info["std"]]
    calib = np.load(f"{B}/calib_set.npy", mmap_mode="r")[: a.calib_n].astype(np.float32)
    manifest = {"level": a.level, "calib_n": a.calib_n, "mean": mean, "std": std,
                "native_har": NATIVE}

    def alls_norm(scope_input=None):
        # the op name must live INSIDE an existing scope: naming it norm_<scope> creates
        # a new scope and InvalidHNError fires (mismatch net_params vs HN scopes)
        if scope_input and "/" in scope_input:
            op = scope_input.rsplit("/", 1)[0] + "/norm1"
            return f"{op} = normalization({mean}, {std}, {scope_input})"
        return f"norm1 = normalization({mean}, {std}" + (f", {scope_input})" if scope_input else ")")

    def build_single(tag):
        p = f"{out}/single_{tag}.hef"
        if os.path.exists(p):
            return
        r = ClientRunner(hw_arch="hailo10h", har=NATIVE)
        ins_s = sorted(k for k, v in r.get_hn_dict()["layers"].items() if v["type"] == "input_layer")
        r.load_model_script(alls_norm(ins_s[0]) + "\n"
                            f"model_optimization_flavor(optimization_level={a.level})\n")
        t0 = time.time()
        r.optimize(calib)
        t_opt = time.time() - t0
        t0 = time.time()
        h = r.compile()
        t_comp = time.time() - t0
        open(p, "wb").write(h)
        manifest[f"single_{tag}"] = {"hef_mb": round(len(h) / 1e6, 2), "optimize_s": round(t_opt, 1),
                                     "compile_s": round(t_comp, 1)}
        print(f"single {tag} -> {len(h)/1e6:.2f} MB (opt {t_opt:.0f}s, comp {t_comp:.0f}s)", flush=True)

    r1 = ClientRunner(hw_arch="hailo10h", har=NATIVE)
    r2 = ClientRunner(hw_arch="hailo10h", har=NATIVE)
    r1.join(r2, scope1_name="mnv4a", scope2_name="mnv4b")
    hn = r1.get_hn_dict()
    ins = sorted(k for k, v in hn["layers"].items() if v["type"] == "input_layer")
    print("joined inputs:", ins, flush=True)
    script = "\n".join([alls_norm(ins[0]), alls_norm(ins[1]),
                        f"model_optimization_flavor(optimization_level={a.level})"]) + "\n"
    print("alls:\n" + script, flush=True)
    r1.load_model_script(script)
    t0 = time.time()
    r1.optimize({ins[0]: calib, ins[1]: calib})
    t_opt = time.time() - t0
    print(f"joined optimized in {t_opt:.1f}s", flush=True)
    t0 = time.time()
    hef = r1.compile()
    t_comp = time.time() - t0
    open(f"{out}/joined_mnv4x2.hef", "wb").write(hef)
    print(f"JOINED COMPILED OK in {t_comp:.1f}s -> {len(hef)/1e6:.2f} MB", flush=True)
    manifest["joined"] = {"hef_mb": round(len(hef) / 1e6, 2), "optimize_s": round(t_opt, 1),
                          "compile_s": round(t_comp, 1), "inputs": ins}
    build_single("a")
    with open(f"{out}/join_manifest_l{a.level}.json", "w") as f:
        json.dump(manifest, f, indent=1)
    print("manifest:", f"{out}/join_manifest_l{a.level}.json", flush=True)


if __name__ == "__main__":
    main()
