"""
compile_encoder_10s.py - Compile Whisper 10s encoder ONNX -> HAR -> quantized HAR -> HEF in DFC 5.5.0.

Runs INSIDE ugen300_dfc container.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from hailo_sdk_client import ClientRunner


def timed(label, fn):
    t = time.time()
    out = fn()
    print(f"[compile] {label}: {time.time() - t:.1f} s", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--calib", required=True)
    ap.add_argument("--out", default="build")
    ap.add_argument("--opt-level", type=int, default=0)
    ap.add_argument("--comp-level", type=int, default=0)
    ap.add_argument("--calib-n", type=int, default=16)
    ap.add_argument("--skip-compile", action="store_true")
    a = ap.parse_args()

    folder = Path(a.model_dir)
    info = json.loads(next(folder.glob("whisper_turbo_enc_*.json")).read_text(encoding="utf-8"))
    onnx = folder / info["file"]
    net_name = info["net_name"]
    out = folder / a.out
    out.mkdir(parents=True, exist_ok=True)

    calib = np.load(a.calib)[: a.calib_n].astype(np.float32)
    print(f"[compile] {onnx.name} | NCHW={info['input_shape_nchw']} | calib={calib.shape} {calib.dtype}", flush=True)

    # Model script inspired by Hailo's ViT/DeiT recipes (deit_tiny.alls)
    alls_lines = [
        f"model_optimization_flavor(optimization_level={a.opt_level}, compression_level={a.comp_level})",
        "model_optimization_config(globals, multiproc_policy=disabled)",
        f"model_optimization_config(calibration, batch_size=2, calibset_size={len(calib)})",
        "pre_quantization_optimization(ew_add_fusing, policy=disabled)",
        "model_optimization_config(negative_exponent, layers={*}, rank=0)",
        "allocator_param(width_splitter_defuse=disabled, enable_auto_spatial_reshapes=False, automatic_reshapes=disabled)",
        "context_switch_param(mode=enabled)",
        "resources_param(strategy=greedy, max_compute_utilization=0.9, max_control_utilization=0.95, max_memory_utilization=0.95)",
    ]
    alls = "\n".join(alls_lines) + "\n"
    (out / f"{net_name}.alls").write_text(alls, encoding="utf-8")

    # 1. Parse
    har = out / f"{net_name}_hailo_model.har"
    runner = ClientRunner(hw_arch="hailo10h")
    timed("parse", lambda: runner.translate_onnx_model(
        str(onnx),
        net_name=net_name,
        net_input_shapes={"input": tuple(info["input_shape_nchw"])},
    ))
    runner.save_har(str(har))

    # Auto-defuse large conv layers (>1.5M weights or >=5120 channels) so each fits in SRAM
    hn = runner.get_hn_dict()
    defuse_lines = []
    for lname, linfo in hn["layers"].items():
        if linfo.get("type") == "conv":
            in_sh = linfo.get("input_shapes", [[0, 0, 0, 0]])[0]
            out_sh = linfo.get("output_shapes", [[0, 0, 0, 0]])[0]
            in_c, out_c = in_sh[-1], out_sh[-1]
            k = linfo.get("params", {}).get("kernel_shape", [1, 1])
            kw = (k[0] * k[1]) if isinstance(k, list) and len(k) >= 2 else 1
            if in_c * out_c * kw >= 4_000_000 or out_c >= 3840 or (in_sh[-2] >= 1000 and out_c >= 1280):
                n_sp = 4
                outs = ", ".join([f"{lname}_d{i}" for i in range(n_sp)] + [f"{lname}_dc"])
                defuse_lines.append(f"{outs} = defuse({lname}, {n_sp})")
    if defuse_lines:
        print(f"[compile] auto-defuse {len(defuse_lines)} large convs", flush=True)
    comp_alls = alls + "\n".join(defuse_lines) + "\n"
    (out / f"{net_name}_compile.alls").write_text(comp_alls, encoding="utf-8")

    # 2. Optimize (Quantize)
    runner = ClientRunner(har=str(har))
    runner.load_model_script(alls)
    timed("optimize", lambda: runner.optimize(calib))
    qhar = out / f"{net_name}_quantized.har"
    runner.save_har(str(qhar))

    if a.skip_compile:
        print("[compile] --skip-compile set, stopping after quantized HAR", flush=True)
        return

    # 3. Compile to HEF
    runner = ClientRunner(har=str(qhar))
    if defuse_lines:
        runner.load_model_script("\n".join(defuse_lines) + "\n")
    hef = timed("compile", lambda: runner.compile())
    hef_path = out / f"{net_name}.hef"
    hef_path.write_bytes(hef)
    print(f"[compile] SUCCESS: wrote {hef_path} ({len(hef) / 1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
