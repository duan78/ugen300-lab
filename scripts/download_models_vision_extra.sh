#!/usr/bin/env bash
# Hailo Model Zoo builds for Hailo-10H (HailoRT 5.5.0) that are worth comparing with the ASUS set:
# newer YOLO generation, open-vocabulary detection, depth, sentence embeddings, OCR, image-text.
# Usage: download_models_vision_extra.sh <models_dir>/vision
set -u
DEST="${1:?vision dir required}"; mkdir -p "$DEST"
BASE="https://hailo-model-zoo.s3.eu-west-2.amazonaws.com/ModelZoo/Compiled/v5.5.0/hailo10h"
fail=0
for m in yolo26n yolo26s yolo26m yolo_world_v2s depth_anything_v2_vits all_minilm_l6_v2_v2a paddle_ocr_v6_small_recognition siglip2_b_32_256_image_encoder yolo26s_seg spanf_x4; do
  out="$DEST/$m.hef"
  if [ -s "$out" ]; then echo "SKIP  $m"; continue; fi
  if curl -fsL --retry 3 --max-time 900 -o "$out.part" "$BASE/$m.hef" 2>/dev/null; then mv "$out.part" "$out"; echo "OK    $m ($(du -h "$out" | cut -f1))"; else echo "FAIL  $m"; rm -f "$out.part"; fail=1; fi
done
echo "DONE fail=$fail"; exit $fail
