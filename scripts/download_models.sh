#!/usr/bin/env bash
# Downloads every model used by the benchmark suite into MODELS_DIR.
# Usage: download_models.sh <models_dir>
set -u
DEST="${1:?models dir required}"
mkdir -p "$DEST/vision" "$DEST/genai"

ZOO53="https://hailo-model-zoo.s3.eu-west-2.amazonaws.com/ModelZoo/Compiled/v5.3.0/hailo10h"
ZOO54="https://hailo-model-zoo.s3.eu-west-2.amazonaws.com/ModelZoo/Compiled/v5.4.0/hailo10h"
GEN52="https://dev-public.hailo.ai/v5.2.0/blob"
GEN53="https://dev-public.hailo.ai/v5.3.0/blob"

fetch() { # fetch <url> <dest_path>
  local url="$1" out="$2"
  if [ -s "$out" ] && [ ! -f "$out.part" ]; then echo "SKIP  $out"; return 0; fi
  echo "GET   $url"
  if curl -fL --retry 5 --retry-delay 5 -C - -o "$out.part" "$url" 2>/dev/null; then
    mv "$out.part" "$out"; echo "OK    $out ($(du -h "$out" | cut -f1))"
  else
    echo "FAIL  $url"; rm -f "$out.part"; return 1
  fi
}

fail=0
# Vision
for m in yolov8m yolov8s yolov8s_pose yolov8m_pose yolov11m; do
  fetch "$ZOO53/$m.hef" "$DEST/vision/$m.hef" || fetch "$ZOO54/$m.hef" "$DEST/vision/$m.hef" || fail=1
done
for m in scrfd_10g arcface_mobilefacenet zero_dce dncnn_color_blind real_esrgan_x2 hand_landmark_lite \
         paddle_ocr_v5_mobile_detection paddle_ocr_v5_mobile_recognition; do
  fetch "$ZOO54/$m.hef" "$DEST/vision/$m.hef" || fetch "$ZOO53/$m.hef" "$DEST/vision/$m.hef" || fail=1
done
# GenAI: LLM
for m in Qwen2.5-1.5B-Instruct Qwen2-VL-2B-Instruct Whisper-Base; do
  fetch "$GEN52/$m.hef" "$DEST/genai/$m.hef" || fail=1
done
for m in Qwen3-1.7B-Instruct Llama3.2-1B-Instruct Qwen2.5-Coder-1.5B-Instruct; do
  fetch "$GEN53/$m.hef" "$DEST/genai/$m.hef" || fail=1
done
echo "DONE fail=$fail"
exit $fail
