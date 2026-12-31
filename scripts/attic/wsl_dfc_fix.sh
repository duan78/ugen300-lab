#!/usr/bin/env bash
# wsl_dfc_fix.sh - the suite image misses the torchmetrics package that hailo_sdk_client imports.
# Starts a persistent compiler container with the workspace mounted and installs it.
set -uo pipefail
NAME=ugen300_dfc
docker rm -f "$NAME" >/dev/null 2>&1
docker run -d --name "$NAME" -v /mnt/c/Users/Arnaud/Desktop/ugen300:/local -w /local/custom_models \
  hailo_ai_sw_suite_2026-10:1 sleep infinity >/dev/null
docker exec "$NAME" bash -lc '
pip install --quiet torchmetrics 2>&1 | tail -2
python3 - <<PY
import inspect
from hailo_sdk_client import ClientRunner
for n in ("__init__", "translate_onnx_model", "load_model_script", "optimize", "compile", "save_har", "load_har"):
    f = getattr(ClientRunner, n, None)
    try: print(n, inspect.signature(f))
    except Exception as e: print(n, "?", e)
PY
' 2>&1 | grep -v "^\[info\]\|^\[.*Info" | tail -14
