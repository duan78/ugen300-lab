#!/usr/bin/env python3
"""Compile one Whisper-SMALL encoder chunk (raw wtsm_enc_ or QuaRot wtsm_encq_) in ugen300_dfc."""
import os
import sys
import time
import numpy as np
from hailo_sdk_client import ClientRunner


def compile_chunk(tag: str, kind: str = "raw"):
    base = "/ugen300/custom_models/_downloads/whisper_small_enc_chunks" + ("_quarot" if kind == "quarot" else "")
    root = f"{base}/{tag}"
    build = f"{root}/build"
    os.makedirs(build, exist_ok=True)
    prefix = "wtsm_encq" if kind == "quarot" else "wtsm_enc"
    onnx_path = f"{root}/{prefix}_{tag}.onnx"
    calib_path = f"{root}/calib_{tag}.npy"
    ns = f"{prefix}_{tag}"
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
        print(f"[{tag}] parsed in {time.time()-t0:.1f}s", flush=True)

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
        t1 = time.time()
        r.optimize(calib)
        r.save_har(q_har)
        print(f"[{tag}] optimized in {time.time()-t1:.1f}s", flush=True)

    # Read POST-optimization layer names (after layer_norm_decomposition / feature_splitter)
    hn = r.get_hn_dict()
    in_name = f"{ns}/input_layer1"
    out_name = f"{ns}/output_layer1"
    in_succs = hn["layers"][in_name]["output"]
    out_preds = hn["layers"][out_name]["input"]
    print(f"[{tag}] post-opt in_succs={in_succs} | out_preds={out_preds}", flush=True)

    succs_str = ", ".join(in_succs)
    pred_str = out_preds[0]

    # Exact proven compilation recipe from wturbo_body_1blk.hef (0.9966 cosine sim on UGen300)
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
    t2 = time.time()
    hef = r.compile()
    with open(hef_path, "wb") as f:
        f.write(hef)
    print(f"[{tag}] COMPILED OK in {time.time()-t2:.1f}s -> {hef_path} ({len(hef)/1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    kind = "quarot" if "--quarot" in sys.argv else "raw"
    for t in (a for a in sys.argv[1:] if not a.startswith("--")):
        compile_chunk(t, kind)
