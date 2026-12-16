#!/usr/bin/env bash
# Extra GenAI models (HailoRT 5.5.0 builds). Usage: download_models_extra.sh <models_dir>/genai
set -u
DEST="${1:?genai dir required}"; mkdir -p "$DEST"
GEN="https://dev-public.hailo.ai/v5.5.0/blob"
fail=0
for m in Whisper-Tiny Whisper-Small Qwen3-VL-2B-Instruct Qwen2-1.5B-Instruct DeepSeek-R1-Distill-Qwen-1.5B Gemma4-E2B-Instruct Qwen3-4B-Instruct-2507; do
  out="$DEST/$m.hef"
  if [ -s "$out" ]; then echo "SKIP  $m"; continue; fi
  echo "GET   $m"
  if curl -fL --retry 5 --retry-delay 5 -C - -o "$out.part" "$GEN/$m.hef" 2>/dev/null; then mv "$out.part" "$out"; echo "OK    $m ($(du -h "$out" | cut -f1))"; else echo "FAIL  $m"; rm -f "$out.part"; fail=1; fi
done
echo "DONE fail=$fail"; exit $fail
