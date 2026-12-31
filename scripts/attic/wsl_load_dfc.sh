#!/usr/bin/env bash
# wsl_load_dfc.sh - loads the Hailo AI Software Suite Docker image (Dataflow Compiler) into
# Docker Desktop from the zip downloaded from the Hailo Developer Zone, without extracting
# the 8 GB tarball to disk. Run inside WSL Ubuntu.
set -euo pipefail
DIR=/mnt/c/Users/Arnaud/Desktop/ugen300/custom_models/_downloads/hailo_suite
cd "$DIR"
echo "start $(date +%T)"
python3 - "$DIR/hailo_ai_sw_suite_2026-10_docker.zip" hailo_ai_sw_suite_2026-10.tar.gz <<'PY' | docker load
import shutil, sys, zipfile
with zipfile.ZipFile(sys.argv[1]).open(sys.argv[2]) as src, sys.stdout.buffer.raw as dst:
    shutil.copyfileobj(src, dst, 4 * 1024 * 1024)
PY
echo "loaded $(date +%T)"
docker images --format '{{.Repository}}:{{.Tag}} {{.Size}}' | grep -i hailo
