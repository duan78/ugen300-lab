# compile.sh - (inside the compiler container, through scripts/wsl_dfc_exec.sh) compile one
# model folder with compile_sdk.py, then check each step in the emulator with tools/verify_har.py.
# Usage: wsl_dfc_exec.sh scripts/dfc/compile.sh <model folder> [compile_sdk.py arguments]
cd /ugen300/custom_models
OUT=build
for a in "$@"; do [ "$prev" = "--out" ] && OUT="$a"; prev="$a"; done

# E4 guard: optimization_level=0 is "equalization only" — no bias correction, measured to
# wreck INT8 accuracy on detection heads. Level 1 is the enforced default; explicit 0 needs
# ALLOW_LEVEL0=1 in the environment.
LEVEL=""
prev=""
for a in "$@"; do
  [ "$prev" = "--level" ] && LEVEL="$a"
  prev="$a"
done
if [ "$LEVEL" = "0" ] && [ "$ALLOW_LEVEL0" != "1" ]; then
  echo "[compile] REFUSED: optimization_level=0 (equalization only, no bias correction) reliably" >&2
  echo "[compile] degrades INT8 accuracy. Use --level 1, or ALLOW_LEVEL0=1 to force it." >&2
  exit 2
fi
if [ -z "$LEVEL" ]; then
  set -- "$@" --level 1   # E4: bias correction on by default (the no-GPU compiler default is 0)
fi

python3 compile_sdk.py "$@" 2>&1 | grep -a -v "Calibration:" | grep -a -E "warning|\[compile\]|error|Error|Traceback|File " | cut -c1-260
