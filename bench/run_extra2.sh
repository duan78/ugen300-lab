#!/usr/bin/env bash
# run_extra2.sh - after run_extra.sh: the models that are not in the current Hailo list.
#   1. Llama3.2-3B-Instruct as published with v5.1.1 (withdrawn from the list in v5.2.0):
#      does it still load with HailoRT 5.5.0, and at what speed / French score?
#   2. speed bench of the function-calling Qwen2
#   3. report rebuilt
# Usage: bash run_extra2.sh   (log: run_extra2.log)
set -uo pipefail
cd "$(dirname "$0")"
export PATH="/c/Program Files/HailoRT/bin:$PATH"
PY=../.venv/Scripts/python
G=../models/genai
X=../models/genai_extra
clean() { grep -av "HailoRT\] \[error\]"; }
run() { echo ">>> $* $(date +%T)"; "$@" 2>&1 | clean; echo "<<< exit=${PIPESTATUS[0]} $(date +%T)"; }

echo "=== waiting for run_extra.sh $(date +%T)"
until grep -a -q "=== ALL DONE" run_extra.log 2>/dev/null; do sleep 10; done

echo "=== 1. Llama3.2-3B (v5.1.1 build) $(date +%T)"
if [ -s "$X/Llama3.2-3B-Instruct-v5.1.1.hef" ]; then
  run "$PY" bench_llm.py "$X/Llama3.2-3B-Instruct-v5.1.1.hef"
  run "$PY" bench_llm_fr.py "$X/Llama3.2-3B-Instruct-v5.1.1.hef"
else
  echo "Llama3.2-3B hef missing"
fi

echo "=== 2. Qwen2 function calling $(date +%T)"
run "$PY" run_all.py --only llm --model Function-Calling

echo "=== 3. report $(date +%T)"
run "$PY" run_all.py --only report
echo "=== ALL DONE $(date +%T)"
