#!/usr/bin/env python3
"""Compile Whisper-turbo block 20 raw vs QuaRot inside ugen300_dfc."""
import os
import sys
import time
import numpy as np
from hailo_sdk_client import ClientRunner


def compile_b20(mode: str):
    root = f"/ugen300/custom_models/_downloads/whisper_turbo_quarot_b20/{mode}"
    build = f"{root}/build"
    os.makedirs(build, exist_ok=True)
    onnx_path = f"{root}/wturbo_b20_{mode}.onnx"
    calib_path = f"{root}/calib_b20_{mode}.npy"
    ns = f"wturbo_b20_{mode}"
    hef_path = f"{build}/{ns}.hef"

    t0 = time.time()
    r = ClientRunner(hw_arch="hailo10h")
    r.translate_onnx_model(onnx_path, ns)
    r.save_har(f"{build}/{ns}.har")

    opt_alls = """
model_optimization_flavor(optimization_level=0, compression_level=0)
model_optimization_config(globals, multiproc_policy=disabled)
model_optimization_config(calibration, batch_size=1, calibset_size=16)
pre_quantization_optimization(ew_add_fusing, policy=disabled)
pre_quantization_optimization(layer_norm_decomposition, equalization=disabled, bit_decomposition_mode=uniform_precision)
model_optimization_config(negative_exponent, layers={*}, rank=0)
"""
    r.load_model_script(opt_alls)
    calib = np.load(calib_path).astype(np.float32)
    r.optimize(calib)
    q_har = f"{build}/{ns}_q.har"
    r.save_har(q_har)
    print(f"[b20-{mode}] optimized in {time.time()-t0:.1f}s", flush=True)

    hn = r.get_hn_dict()
    in_name = f"{ns}/input_layer1"
    out_name = f"{ns}/output_layer1"
    succs_str = ", ".join(hn["layers"][in_name]["output"])
    pred_str = hn["layers"][out_name]["input"][0]

    comp_alls = f"""
allocator_param(enable_fixer=max_adjcents, enable_auto_spatial_reshapes=False, disable_row_per_cut=True, enable_automatic_wgq=fast, enable_automatic_features_chunks=True, automatic_reshapes=disabled, enable_partial_row_buffers=disabled, splitter_timeout=180)
spatial_reshape_flow_params(buffer_size_factor=4.0)
compilation_param({{*}}, enable_nested_defuse=True)
performance_param(compiler_optimization_level=0, optimize_for_batch=1)
resources_param(max_compute_16bit_utilization=0.8, max_compute_utilization=0.65, max_control_utilization=0.85, max_memory_utilization=0.55)
context_switch_param(mode=enabled, toposort_mode=pushdown, slotter_chances=20)
{ns}/in_sh = shortcut({in_name}, [{succs_str}])
{ns}/in_rgb = format_conversion({in_name}, {ns}/in_sh, tf_rgb_to_hailo_rgb, input_windows=[1, 1, 1], output_windows=[1, 1, 1])
{ns}/placeholder_in = format_conversion({in_name}, {ns}/in_rgb, spatial_reshape, 25, 20, collapse=True, input_windows=[1, 1, 1], output_windows=[1, 1, 1])
{ns}/out_rgb = format_conversion({pred_str}, {out_name}, hailo_rgb_to_tf_rgb, input_windows=[1, 1, 1], output_windows=[1, 1, 1])
{ns}/placeholder_out = format_conversion({ns}/out_rgb, {out_name}, spatial_reshape, 1, 500, collapse=True, input_windows=[1, 1, 1], output_windows=[1, 1, 1])
"""
    r.load_model_script(comp_alls)
    t1 = time.time()
    hef = r.compile()
    with open(hef_path, "wb") as f:
        f.write(hef)
    print(f"[b20-{mode}] COMPILED OK in {time.time()-t1:.1f}s -> {hef_path} ({len(hef)/1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    compile_b20(sys.argv[1])
