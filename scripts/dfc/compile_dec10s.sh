#!/usr/bin/env bash
# compile_dec10s.sh - compile monolithic decoder HEF from existing q.har
#   MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu -u arnaud -- bash -c "bash /mnt/c/Users/Arnaud/Desktop/ugen300/scripts/wsl_dfc_exec.sh scripts/dfc/compile_dec10s.sh"
set -u
cd /ugen300/custom_models/whisper_turbo
python3 compile_dec10s_hef.py
