#!/usr/bin/env python3
"""Compile the monolithic 4-block decoder HEF from the existing quantized HAR.

wturbo_dec10s_q.har exists (quantization done) but no .hef was produced (allocator).
Try compilation with context_switch disabled + conservative resources.
Run inside ugen300_dfc: python3 compile_dec10s_hef.py
"""
import os
import time

from hailo_sdk_client import ClientRunner

ROOT = "/ugen300/custom_models/_downloads/whisper_turbo_dec_10s"
BUILD = f"{ROOT}/build"
NS = "wturbo_dec10s"
HEF = f"{BUILD}/wturbo_dec10s.hef"

if os.path.exists(HEF) and os.path.getsize(HEF) > 1_000_000:
    print(f"already compiled: {HEF}")
    raise SystemExit(0)

r = ClientRunner(hw_arch="hailo10h", har=f"{BUILD}/wturbo_dec10s_q.har")

alls = """
allocator_param(enable_fixer=max_adjcents, enable_auto_spatial_reshapes=False, disable_row_per_cut=True, enable_automatic_wgq=fast, enable_automatic_features_chunks=True, automatic_reshapes=disabled, enable_partial_row_buffers=disabled, splitter_timeout=300)
spatial_reshape_flow_params(buffer_size_factor=4.0)
compilation_param({*}, enable_nested_defuse=True)
performance_param(compiler_optimization_level=0, optimize_for_batch=1)
resources_param(max_compute_16bit_utilization=1.0, max_compute_utilization=0.95, max_control_utilization=0.95, max_memory_utilization=0.95)
context_switch_param(mode=enabled, toposort_mode=pushdown, slotter_chances=20)
"""
r.load_model_script(alls)
t = time.time()
hef = r.compile()
with open(HEF, "wb") as f:
    f.write(hef)
print(f"COMPILED OK in {time.time()-t:.1f}s -> {HEF} ({len(hef)/1e6:.2f} MB)", flush=True)
