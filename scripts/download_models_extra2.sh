#!/usr/bin/env bash
# Remaining Hailo GenAI v5.5.0 builds (listed in hailo_model_zoo_genai MODELS.rst, not in the ASUS package).
# Usage: download_models_extra2.sh <models_dir>/genai
set -u
DEST="${1:?genai dir required}"; mkdir -p "$DEST"
GEN="https://dev-public.hailo.ai/v5.5.0/blob"
fail=0
for m in Whisper-Medium Qwen3-VL-4B-Instruct Qwen2-1.5B-Instruct-Function-Calling-v1; do
  out="$DEST/$m.hef"
  if [ -s "$out" ]; then echo "SKIP  $m"; continue; fi
  echo "GET   $m $(date +%T)"
  if curl -fL --retry 5 --retry-delay 5 -C - -o "$out.part" "$GEN/$m.hef" 2>/dev/null; then mv "$out.part" "$out"; echo "OK    $m ($(du -h "$out" | cut -f1)) $(date +%T)"; else echo "FAIL  $m"; rm -f "$out.part"; fail=1; fi
done
echo "DONE fail=$fail $(date +%T)"; exit $fail
