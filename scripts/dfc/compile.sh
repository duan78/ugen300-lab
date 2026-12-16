# compile.sh - (inside the compiler container, through scripts/wsl_dfc_exec.sh) compile one
# model folder with compile_sdk.py, then check each step in the emulator with tools/verify_har.py.
# Usage: wsl_dfc_exec.sh scripts/dfc/compile.sh <model folder> [compile_sdk.py arguments]
cd /ugen300/custom_models
OUT=build
for a in "$@"; do [ "$prev" = "--out" ] && OUT="$a"; prev="$a"; done
python3 compile_sdk.py "$@" 2>&1 | grep -a -v "Calibration:" | grep -a -E "warning|\[compile\]|error|Error|Traceback|File " | cut -c1-260
