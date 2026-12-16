#!/usr/bin/env bash
# run_extra3.sh - after run_extra2.sh:
#   1. Qwen3-VL-4B again with client-side tokenization (its first load dropped the module's server)
#   2. Whisper encoder/decoder cost on the eight one-window clips, for the four Whisper models
#   3. report rebuilt
# Usage: bash run_extra3.sh   (log: run_extra3.log)
set -uo pipefail
cd "$(dirname "$0")"
export PATH="/c/Program Files/HailoRT/bin:$PATH"
PY=../.venv/Scripts/python
G=../models/genai
clean() { grep -av "HailoRT\] \[error\]"; }
run() { echo ">>> $* $(date +%T)"; "$@" 2>&1 | clean; echo "<<< exit=${PIPESTATUS[0]} $(date +%T)"; }

echo "=== waiting for run_extra2.sh $(date +%T)"
until grep -a -q "=== ALL DONE" run_extra2.log 2>/dev/null; do sleep 10; done

echo "=== 1. Qwen3-VL-4B with client-side tokenization $(date +%T)"
run "$PY" bench_vlm.py "$G/Qwen3-VL-4B-Instruct.hef" --optimize-memory --repeat 1
bash wait_bench_idle.sh

echo "=== 2. Whisper scaling, eight clips $(date +%T)"
for m in Whisper-Tiny Whisper-Base Whisper-Small Whisper-Medium; do run "$PY" bench_whisper_scaling.py "$G/$m.hef"; done

echo "=== 3. report $(date +%T)"
run "$PY" run_all.py --only report
echo "=== ALL DONE $(date +%T)"
