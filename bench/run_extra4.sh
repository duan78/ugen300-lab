#!/usr/bin/env bash
# run_extra4.sh - after run_extra3.sh: the two extra vision models that have several inputs
# (open-vocabulary detection, sentence embeddings), now handled by bench_vision.py, then the
# stale error files are dropped if the retries succeeded, and the report is rebuilt.
# Usage: bash run_extra4.sh   (log: run_extra4.log)
set -uo pipefail
cd "$(dirname "$0")"
export PATH="/c/Program Files/HailoRT/bin:$PATH"
PY=../.venv/Scripts/python
clean() { grep -av "HailoRT\] \[error\]"; }
run() { echo ">>> $* $(date +%T)"; "$@" 2>&1 | clean; echo "<<< exit=${PIPESTATUS[0]} $(date +%T)"; }

echo "=== waiting for run_extra3.sh $(date +%T)"
until grep -a -q "=== ALL DONE" run_extra3.log 2>/dev/null; do sleep 10; done

echo "=== 1. Multi-input vision models $(date +%T)"
for m in yolo_world_v2s all_minilm_l6_v2_v2a; do run "$PY" run_all.py --only vision --model "$m"; done

echo "=== 2. Stale error files $(date +%T)"
[ -s results/vlm_Qwen3-VL-4B-Instruct.json ] && rm -f results/vlm.json && echo "removed results/vlm.json (Qwen3-VL-4B retry succeeded)"
if [ -s results/vision_yolo_world_v2s.json ] && [ -s results/vision_all_minilm_l6_v2_v2a.json ]; then rm -f results/vision.json; echo "removed results/vision.json"; fi

echo "=== 3. report $(date +%T)"
run "$PY" run_all.py --only report
echo "=== ALL DONE $(date +%T)"
