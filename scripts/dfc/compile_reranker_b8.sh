#!/usr/bin/env bash
# compile_reranker_b8.sh - (inside the ugen300_dfc container) parse/optimize/compile the BATCHED
# ms-marco reranker. Inputs are token embeddings (no 0..255 normalization -> no normalization1).
# Usage: wsl_dfc_exec.sh scripts/dfc/compile_reranker_b8.sh [stem] [batch]
#   defaults: stem=ms_marco_reranker_b8 batch=8
set -e
cd /ugen300/custom_models
STEM="${1:-ms_marco_reranker_b8}"
BATCH="${2:-8}"
python3 - "$STEM" "$BATCH" <<'EOF'
import sys
import time
from pathlib import Path

import numpy as np
from hailo_sdk_client import ClientRunner

stem = sys.argv[1]
batch = int(sys.argv[2])
folder = Path("_downloads/ms_marco_reranker")
out = folder / "build"
out.mkdir(exist_ok=True)
onnx = folder / f"{stem}.onnx"


def timed(label, fn):
    t0 = time.time()
    r = fn()
    print(f"[{stem}] {label}: {time.time()-t0:.1f}s", flush=True)
    return r


runner = ClientRunner(hw_arch="hailo10h")
# one single graph output ("logits"): let the parser take the default end of the graph
# (explicit end_node_names=["logits"] fails to resolve /classifier/Add on the b8 export)
timed("parse", lambda: runner.translate_onnx_model(
    str(onnx), net_name=stem,
    start_node_names=["hidden"],
    net_input_shapes={"hidden": (batch, 128, 384)}))
har = out / f"{stem}_hailo_model.har"
runner.save_har(str(har))

alls = "model_optimization_flavor(optimization_level=1)\n"
(out / f"{stem}.alls").write_text(alls, encoding="utf-8")

calib = np.load(folder / "calib_reranker_b8.npz")
calib = {k: v[:batch] for k, v in calib.items()}
runner = ClientRunner(har=str(har))
runner.load_model_script(alls)
timed("optimize (quantization)", lambda: runner.optimize(calib))
quantized = out / f"{stem}_quantized.har"
runner.save_har(str(quantized))

runner = ClientRunner(har=str(quantized))
hef = timed("compile", lambda: runner.compile())
(out / f"{stem}.hef").write_bytes(hef)
print(f"[{stem}] wrote {out}/{stem}.hef ({len(hef)/1e6:.1f} MB)", flush=True)
EOF
