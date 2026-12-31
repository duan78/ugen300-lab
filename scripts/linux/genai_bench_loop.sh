#!/bin/bash
# GenAI bench loop: one model at a time, fw-update reset between models.
cd "${UGEN300_LAB:-$HOME/ugen300-lab}" || exit 1
exec > /tmp/genai_loop.log 2>&1

MODELS=(
  "Whisper-Base"
  "Llama3.2-1B"
  "Whisper-Medium"
  "Qwen2-1.5B-Instruct.hef"
  "Qwen2.5-Coder"
  "DeepSeek"
  "Qwen2.5-1.5B"
  "Qwen3-1.7B"
  "Qwen2-VL"
  "Qwen3-VL-2B"
  "Gemma4"
  "Function-Calling"
  "Qwen3-4B"
  "Qwen3-VL-4B"
)

echo "LOOP_START $(date)"

echo "=== FW-RESET initial START $(date) ==="
pkexec hailo_usb_loader fw-update
echo "=== FW-RESET initial EXIT $? $(date) ==="
sleep 5

for m in "${MODELS[@]}"; do
  echo "$m" > /tmp/genai_current.txt
  echo "=== MODEL $m START $(date) ==="
  .venv/bin/python bench/run_all.py --only stt llm vlm --model "$m" --quick
  echo "=== MODEL $m EXIT $? $(date) ==="
  echo "=== FW-RESET START $(date) ==="
  pkexec hailo_usb_loader fw-update
  echo "=== FW-RESET EXIT $? $(date) ==="
  sleep 5
done

echo "DONE" > /tmp/genai_current.txt
echo "LOOP_DONE $(date)"
