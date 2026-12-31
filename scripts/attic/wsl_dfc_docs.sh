#!/usr/bin/env bash
# wsl_dfc_docs.sh - copies the user guides bundled in the Hailo AI Software Suite image to the workspace.
set -euo pipefail
docker run --rm -v /mnt/c/Users/Arnaud/Desktop/ugen300/custom_models/_downloads/hailo_suite/doc:/out hailo_ai_sw_suite_2026-10:1 \
  bash -c 'cp /local/workspace/doc/*.pdf /out/ && ls -la /out'
