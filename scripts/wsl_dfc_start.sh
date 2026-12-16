#!/usr/bin/env bash
# wsl_dfc_start.sh - (re)starts the persistent Hailo compiler container with the workspace mounted
# at /ugen300 (not under /local: the whole suite lives in /local/workspace inside the image).
set -euo pipefail
NAME=ugen300_dfc
docker rm -f "$NAME" >/dev/null 2>&1 || true
docker run -d --name "$NAME" -v /mnt/c/Users/Arnaud/Desktop/ugen300:/ugen300 -w /ugen300/custom_models \
  hailo_ai_sw_suite_2026-10:1 sleep infinity >/dev/null
docker exec "$NAME" bash -c 'export PATH=/local/workspace/hailo_virtualenv/bin:$PATH; which python3 pip; ls /local/workspace | tr "\n" " "; echo'
