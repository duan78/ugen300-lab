#!/usr/bin/env bash
# compile_enc_one.sh <tag> - compile ONE raw encoder chunk (whisper_turbo_enc_chunks/<tag>)
# inside ugen300_dfc. Run via wsl_dfc_exec.sh:
#   MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu -u arnaud -- bash -c "bash /mnt/c/Users/Arnaud/Desktop/ugen300/scripts/wsl_dfc_exec.sh scripts/dfc/compile_enc_one.sh b16_16"
set -u
cd /ugen300/custom_models/whisper_turbo
python3 compile_enc_chunk.py "$1"
