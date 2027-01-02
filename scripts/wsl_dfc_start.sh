#!/usr/bin/env bash
# wsl_dfc_start.sh - (re)starts the persistent Hailo compiler container with the workspace mounted
# at /ugen300 (not under /local: the whole suite lives in /local/workspace inside the image).
set -euo pipefail
NAME=ugen300_dfc
# Workspace mount: derived from THIS script's location (converted to a WSL path by wslpath);
# override with UGEN300_ROOT=/mnt/<drive>/<path> on another machine (8-N06: no hard-coded path).
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=${UGEN300_ROOT:-$(wslpath "$SCRIPT_DIR/.." 2>/dev/null || echo "$SCRIPT_DIR/..")}
docker rm -f "$NAME" >/dev/null 2>&1 || true
docker run -d --name "$NAME" -v "$ROOT:/ugen300" -w /ugen300/custom_models \
  hailo_ai_sw_suite_2026-10:1 sleep infinity >/dev/null
docker exec "$NAME" bash -c 'export PATH=/local/workspace/hailo_virtualenv/bin:$PATH; which python3 pip; ls /local/workspace | tr "\n" " "; echo'
# the image lacks torchmetrics, which hailo_sdk_client imports; without dependencies, so pip
# does not replace the suite's PyTorch. Idempotent, so harmless to run again.
docker exec "$NAME" bash -c 'export PATH=/local/workspace/hailo_virtualenv/bin:$PATH; pip install -q --no-deps torchmetrics lightning-utilities 2>&1 | tail -1; python3 -c "import hailo_sdk_client; print(\"compiler SDK import OK\")" 2>&1 | tail -1'
