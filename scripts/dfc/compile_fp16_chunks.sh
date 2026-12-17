#!/usr/bin/env bash
# compile_fp16_chunks.sh [a16_w16|a16_w8] - compile the 8 raw 2-block FP16 encoder chunks
# Run via wsl_dfc_exec.sh:
#   MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu -u arnaud -- bash -c "bash /mnt/c/Users/Arnaud/Desktop/ugen300/scripts/wsl_dfc_exec.sh scripts/dfc/compile_fp16_chunks.sh a16_w16"
set -u
cd /ugen300/custom_models/whisper_turbo
python3 compile_encf_chunk.py --all --precision "${1:-a16_w16}"
echo "FP16 CHUNKS DONE ($1)"
