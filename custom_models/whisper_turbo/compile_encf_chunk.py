#!/usr/bin/env python3
"""Compile one FP16 (or mixed-precision) raw encoder chunk inside ugen300_dfc.

Usage: python3 compile_encf_chunk.py b16_17 [b18_19 ...] [--precision a16_w16|a16_w8]
       python3 compile_encf_chunk.py --all            # all 8 chunks, default a16_w16

precision_mode=a16_w16 keeps activations in FP16: the +-280 sink of block 20 makes
per-tensor INT8 resolution (~0.45) coarser than the ~1-amplitude bulk -> per-token cos 0.2
and WER 100 %. FP16 activations fix that. a16_w8 = FP16 activations + INT8 weights (faster).
"""
import os
import sys
import time

import numpy as np
from hailo_sdk_client import ClientRunner

BASE = "/ugen300/custom_models/_downloads/whisper_turbo_enc_chunks_fp16"
ALL_TAGS = ["b16_17", "b18_19", "b20_21", "b22_23", "b24_25", "b26_27", "b28_29", "b30_31"]


def compile_chunk(tag: str, precision: str = "a16_w16"):
    root = f"{BASE}/{tag}"
    build = f"{root}/build"
    os.makedirs(build, exist_ok=True)
    ns = f"wturbo_encf_{tag}"
    q_har = f"{build}/{ns}_q_{precision}.har"
    hef_path = f"{build}/{ns}_{precision}.hef"

    if os.path.exists(hef_path) and os.path.getsize(hef_path) > 1_000_000:
        print(f"[{tag}] already compiled: {hef_path}", flush=True)
        return
    if os.path.exists(q_har) and os.path.getsize(q_har) > 1_000_000:
        r = ClientRunner(hw_arch="hailo10h", har=q_har)
    else:
        t0 = time.time()
        r = ClientRunner(hw_arch="hailo10h")
        r.translate_onnx_model(f"{root}/{ns}.onnx", ns)
        print(f"[{tag}] parsed in {time.time()-t0:.1f}s", flush=True)
        # a16 on LN layers crashes decompose_norm_layer_algo_v2 (3D slice bug) -> keep LN/softmax en a8.
        # a16 on attention matmuls risks the allocator wall -> on matmul/conv/add/mul/gelu only.
        qcmds = "\n".join([
            "quantization_param({*}, precision_mode=a8_w8)",
            f"quantization_param({{*matmul*}}, precision_mode={precision})",
            f"quantization_param({{*conv*}}, precision_mode={precision})",
            f"quantization_param({{*Add*}}, precision_mode={precision})",
            f"quantization_param({{*Mul*}}, precision_mode={precision})",
            f"quantization_param({{*gelu*}}, precision_mode={precision})",
        ])
        r.load_model_script(f"""
model_optimization_flavor(optimization_level=0, compression_level=0)
model_optimization_config(globals, multiproc_policy=disabled)
model_optimization_config(calibration, batch_size=1, calibset_size=16)
pre_quantization_optimization(ew_add_fusing, policy=disabled)
pre_quantization_optimization(layer_norm_decomposition, equalization=disabled, bit_decomposition_mode=uniform_precision)
model_optimization_config(negative_exponent, layers={{*}}, rank=0)
{qcmds}""")
        calib = np.load(f"{root}/calib_{tag}.npy").astype(np.float32)
        t1 = time.time()
        r.optimize(calib)
        r.save_har(q_har)
        print(f"[{tag}] optimized ({precision}) in {time.time()-t1:.1f}s", flush=True)

    hn = r.get_hn_dict()
    in_name, out_name = f"{ns}/input_layer1", f"{ns}/output_layer1"
    succs_str = ", ".join(hn["layers"][in_name]["output"])
    pred_str = hn["layers"][out_name]["input"][0]
    r.load_model_script(f"""
allocator_param(enable_fixer=max_adjcents, enable_auto_spatial_reshapes=False, disable_row_per_cut=True, enable_automatic_wgq=fast, enable_automatic_features_chunks=True, automatic_reshapes=disabled, enable_partial_row_buffers=disabled, splitter_timeout=180)
spatial_reshape_flow_params(buffer_size_factor=4.0)
compilation_param({{*}}, enable_nested_defuse=True)
performance_param(compiler_optimization_level=0, optimize_for_batch=1)
resources_param(max_compute_16bit_utilization=0.9, max_compute_utilization=0.75, max_control_utilization=0.85, max_memory_utilization=0.6)
context_switch_param(mode=disabled)
{ns}/in_sh = shortcut({in_name}, [{succs_str}])
{ns}/in_rgb = format_conversion({in_name}, {ns}/in_sh, tf_rgb_to_hailo_rgb, input_windows=[1, 1, 1], output_windows=[1, 1, 1])
{ns}/placeholder_in = format_conversion({in_name}, {ns}/in_rgb, spatial_reshape, 25, 20, collapse=True, input_windows=[1, 1, 1], output_windows=[1, 1, 1])
{ns}/out_rgb = format_conversion({pred_str}, {out_name}, hailo_rgb_to_tf_rgb, input_windows=[1, 1, 1], output_windows=[1, 1, 1])
{ns}/placeholder_out = format_conversion({ns}/out_rgb, {out_name}, spatial_reshape, 1, 500, collapse=True, input_windows=[1, 1, 1], output_windows=[1, 1, 1])
""")
    t2 = time.time()
    hef = r.compile()
    with open(hef_path, "wb") as f:
        f.write(hef)
    print(f"[{tag}] COMPILED OK ({precision}) in {time.time()-t2:.1f}s -> {hef_path} ({len(hef)/1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    precision = "a16_w16"
    if "--precision" in sys.argv:
        precision = sys.argv[sys.argv.index("--precision") + 1]
    tags = ALL_TAGS if "--all" in sys.argv else (args or ALL_TAGS)
    for t in tags:
        compile_chunk(t, precision)
