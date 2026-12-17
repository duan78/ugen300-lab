#!/usr/bin/env python3
"""Compile the QuaRot-folded Whisper turbo encoder chunks inside ugen300_dfc.

Same proven optimization + compilation recipe as compile_enc_chunk.py; only the input
graph (export_quarot_chunks.py) and calibration (rotated activations) differ.
Usage: python3 compile_encq_chunk.py b16_23 [b24_31 ...]
"""
import os
import sys
import time

import numpy as np
from hailo_sdk_client import ClientRunner

BASE = "/ugen300/custom_models/_downloads/whisper_turbo_enc_chunks_quarot"


def compile_chunk(tag: str, plain: bool = False):
    """plain=True: disable context-switch scheduling (small chunks fit in 1-2 contexts;
    mode=enabled on an 8-block QuaRot graph makes the backend allocator run >1h and hit
    the watchdog)."""
    root = f"{BASE}/{tag}"
    build = f"{root}/build"
    os.makedirs(build, exist_ok=True)
    ns = f"wturbo_encq_{tag}"
    q_har = f"{build}/{ns}_q.har"
    hef_path = f"{build}/{ns}.hef"
    if os.path.exists(hef_path) and os.path.getsize(hef_path) > 10_000_000:
        print(f"[{tag}] already compiled: {hef_path}", flush=True)
        return
    if os.path.exists(q_har) and os.path.getsize(q_har) > 10_000_000:
        r = ClientRunner(hw_arch="hailo10h", har=q_har)
    else:
        t0 = time.time()
        r = ClientRunner(hw_arch="hailo10h")
        r.translate_onnx_model(f"{root}/{ns}.onnx", ns)
        print(f"[{tag}] parsed in {time.time()-t0:.1f}s", flush=True)
        r.load_model_script("""
model_optimization_flavor(optimization_level=0, compression_level=0)
model_optimization_config(globals, multiproc_policy=disabled)
model_optimization_config(calibration, batch_size=1, calibset_size=16)
pre_quantization_optimization(ew_add_fusing, policy=disabled)
pre_quantization_optimization(layer_norm_decomposition, equalization=disabled, bit_decomposition_mode=uniform_precision)
model_optimization_config(negative_exponent, layers={*}, rank=0)
""")
        calib = np.load(f"{root}/calib_{tag}.npy").astype(np.float32)
        t1 = time.time()
        r.optimize(calib)
        r.save_har(q_har)
        print(f"[{tag}] optimized in {time.time()-t1:.1f}s", flush=True)

    hn = r.get_hn_dict()
    in_name, out_name = f"{ns}/input_layer1", f"{ns}/output_layer1"
    succs_str = ", ".join(hn["layers"][in_name]["output"])
    pred_str = hn["layers"][out_name]["input"][0]
    ctx_switch = ("context_switch_param(mode=disabled)" if plain
                  else "context_switch_param(mode=enabled, toposort_mode=pushdown, slotter_chances=20)")
    r.load_model_script(f"""
allocator_param(enable_fixer=max_adjcents, enable_auto_spatial_reshapes=False, disable_row_per_cut=True, enable_automatic_wgq=fast, enable_automatic_features_chunks=True, automatic_reshapes=disabled, enable_partial_row_buffers=disabled, splitter_timeout=180)
spatial_reshape_flow_params(buffer_size_factor=4.0)
compilation_param({{*}}, enable_nested_defuse=True)
performance_param(compiler_optimization_level=0, optimize_for_batch=1)
resources_param(max_compute_16bit_utilization=0.85, max_compute_utilization=0.75, max_control_utilization=0.9, max_memory_utilization=0.7)
{ctx_switch.replace("slotter_chances=20", "slotter_chances=5")}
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
    print(f"[{tag}] COMPILED OK in {time.time()-t2:.1f}s -> {hef_path} ({len(hef)/1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    plain = "--plain" in sys.argv
    for t in (a for a in sys.argv[1:] if not a.startswith("--")):
        compile_chunk(t, plain=plain)
