#!/usr/bin/env bash
# compile_in_docker.sh - compiles a model folder with compile_sdk.py inside the Hailo compiler
# container (ugen300_dfc), then checks each step in the emulator. Run from Windows, Git Bash:
#   bash custom_models/compile_in_docker.sh _downloads/<nom> [arguments de compile_sdk.py, e.g. --level 1]
set -euo pipefail
FOLDER="${1:?usage: compile_in_docker.sh <model folder> [compile_sdk.py args, e.g. --level 1]}"; shift
W=/mnt/c/Users/Arnaud/Desktop/ugen300
# the compiler container is started (and its missing package installed) if it is not running
MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu -u arnaud -- bash -c \
  "[ \"\$(docker ps -q -f name=ugen300_dfc)\" ] || bash $W/scripts/wsl_dfc_start.sh" >&2
MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu -u arnaud -- bash -c "bash $W/scripts/wsl_dfc_exec.sh scripts/dfc/compile.sh $FOLDER $*"
echo "Then: copy the .hef to models/vision/, run bench/run_all.py --only vision --model <name>"
echo "      and custom_models/check_hef.py to measure the accuracy lost by quantification."
