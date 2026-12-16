#!/usr/bin/env bash
# run_extra.sh - measurements that complete the main bench, run one after the other on the module:
#   1. Whisper-Medium again (its first run overlapped with another process) + encoder/decoder
#      cost split for tiny, base, small, medium
#   2. Qwen3-VL-4B (the largest VLM that fits the 8 GB module)
#   3. French multiple-choice probe for every LLM
#   4. ten extra pre-built vision models from the Hailo Model Zoo
#   5. report rebuilt
# Usage: bash run_extra.sh   (log: run_extra.log)
set -uo pipefail
cd "$(dirname "$0")"
export PATH="/c/Program Files/HailoRT/bin:$PATH"
PY=../.venv/Scripts/python
G=../models/genai
clean() { grep -av "HailoRT\] \[error\]"; }
run() { echo ">>> $* $(date +%T)"; "$@" 2>&1 | clean; echo "<<< exit=${PIPESTATUS[0]} $(date +%T)"; }

echo "=== waiting for the running bench $(date +%T)"
bash wait_bench_idle.sh
echo "=== 1. Whisper-Medium, then scaling $(date +%T)"
run "$PY" run_all.py --only stt --model Whisper-Medium
for m in Whisper-Tiny Whisper-Base Whisper-Small Whisper-Medium; do run "$PY" bench_whisper_scaling.py "$G/$m.hef"; done

echo "=== 2. Qwen3-VL-4B $(date +%T)"
for i in $(seq 1 720); do [ -s "$G/Qwen3-VL-4B-Instruct.hef" ] && break; sleep 5; done
run "$PY" run_all.py --only vlm --model Qwen3-VL-4B

echo "=== 3. French probe $(date +%T)"
for f in "$G"/*.hef; do
  n=$(basename "$f")
  case "$n" in *[Ww]hisper*|*-VL-*) continue;; esac
  run "$PY" bench_llm_fr.py "$f"
done

echo "=== 4. Vision extras $(date +%T)"
for m in yolo26n yolo26s yolo26m yolo_world_v2s depth_anything_v2_vits all_minilm_l6_v2_v2a paddle_ocr_v6_small_recognition siglip2_b_32_256_image_encoder yolo26s_seg spanf_x4; do
  run "$PY" run_all.py --only vision --model "$m"
done

echo "=== 5. report $(date +%T)"
run "$PY" run_all.py --only report
echo "=== ALL DONE $(date +%T)"
