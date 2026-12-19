#!/usr/bin/env python3
"""Compile one 2-block Whisper-large-v3-turbo decoder body chunk inside ugen300_dfc."""
import os
import sys
import time
import numpy as np
from hailo_sdk_client import ClientRunner


def compile_dec_chunk(tag: str, folder: str = "whisper_turbo_dec_1blk", prec: str = "a8_w8"):
    root = f"/ugen300/custom_models/_downloads/{folder}/{tag}"
    build = f"{root}/build_{prec}" if prec != "a8_w8" else f"{root}/build"
    os.makedirs(build, exist_ok=True)
    onnx_path = f"{root}/wturbo_dec_{tag}.onnx"
    calib_path = f"{root}/calib_{tag}.npz"
    ns = f"wturbo_dec_{tag}"
    q_har = f"{build}/{ns}_q.har"
    hef_path = f"{build}/{ns}.hef"

    if os.path.exists(hef_path) and os.path.getsize(hef_path) > 10_000_000:
        print(f"[{tag}] already compiled: {hef_path} ({os.path.getsize(hef_path)/1e6:.2f} MB)")
        return

    if os.path.exists(q_har) and os.path.getsize(q_har) > 10_000_000:
        print(f"[{tag}] loading existing quantized HAR: {q_har}", flush=True)
        r = ClientRunner(hw_arch="hailo10h", har=q_har)
    else:
        t0 = time.time()
        r = ClientRunner(hw_arch="hailo10h")
        r.translate_onnx_model(onnx_path, ns)
        r.save_har(f"{build}/{ns}.har")
        hn0 = r.get_hn_dict()
        enc_in0 = tok_in0 = None
        for k, v in hn0["layers"].items():
            if v["type"] == "input_layer":
                if v["output_shapes"][0][2] == 500:
                    enc_in0 = k
                elif v["output_shapes"][0][2] == 64:
                    tok_in0 = k
        print(f"[{tag}] parsed in {time.time()-t0:.1f}s | enc_in={enc_in0}, tok_in={tok_in0}", flush=True)

        prec_line = f"quantization_param({{*}}, precision_mode={prec})" if prec != "a8_w8" else ""
        opt_alls = f"""
model_optimization_flavor(optimization_level=0, compression_level=0)
model_optimization_config(globals, multiproc_policy=disabled)
model_optimization_config(calibration, batch_size=1, calibset_size=12)
pre_quantization_optimization(ew_add_fusing, policy=disabled)
pre_quantization_optimization(layer_norm_decomposition, equalization=disabled, bit_decomposition_mode=uniform_precision)
model_optimization_config(negative_exponent, layers={{*}}, rank=0)
{prec_line}
"""
        r.load_model_script(opt_alls)
        cal = np.load(calib_path)
        calib_dict = {
            enc_in0: cal["enc_out"][:12].astype(np.float32),
            tok_in0: cal["tok_in"][:12].astype(np.float32),
        }
        t1 = time.time()
        r.optimize(calib_dict)
        r.save_har(q_har)
        print(f"[{tag}] optimized in {time.time()-t1:.1f}s", flush=True)

    # Read POST-optimization layer names
    hn = r.get_hn_dict()
    enc_in = None
    for k, v in hn["layers"].items():
        if v["type"] == "input_layer" and v["output_shapes"][0][2] == 500:
            enc_in = (k, v["output"])
    assert enc_in, "Missing enc_out input_layer"
    succs_str = ", ".join(enc_in[1])
    print(f"[{tag}] post-opt enc_in={enc_in[0]}, {len(enc_in[1])} succs", flush=True)

    comp_alls = f"""
allocator_param(enable_fixer=max_adjcents, enable_auto_spatial_reshapes=False, disable_row_per_cut=True, enable_automatic_wgq=fast, enable_automatic_features_chunks=True, automatic_reshapes=disabled, enable_partial_row_buffers=disabled, splitter_timeout=180)
spatial_reshape_flow_params(buffer_size_factor=4.0)
compilation_param({{*}}, enable_nested_defuse=True)
performance_param(compiler_optimization_level=0, optimize_for_batch=1)
resources_param(max_compute_16bit_utilization=0.8, max_compute_utilization=0.65, max_control_utilization=0.85, max_memory_utilization=0.55)
context_switch_param(mode=enabled, toposort_mode=pushdown, slotter_chances=20)
{ns}/in_sh = shortcut({enc_in[0]}, [{succs_str}])
{ns}/in_rgb = format_conversion({enc_in[0]}, {ns}/in_sh, tf_rgb_to_hailo_rgb, input_windows=[1, 1, 1], output_windows=[1, 1, 1])
{ns}/placeholder_in = format_conversion({enc_in[0]}, {ns}/in_rgb, spatial_reshape, 25, 20, collapse=True, input_windows=[1, 1, 1], output_windows=[1, 1, 1])
"""
    r.load_model_script(comp_alls)
    t2 = time.time()
    hef = r.compile()
    with open(hef_path, "wb") as f:
        f.write(hef)
    print(f"[{tag}] COMPILED OK in {time.time()-t2:.1f}s -> {hef_path} ({len(hef)/1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    compile_dec_chunk(
        sys.argv[1],
        sys.argv[2] if len(sys.argv) > 2 else "whisper_turbo_dec_1blk",
        sys.argv[3] if len(sys.argv) > 3 else "a8_w8",
    )
