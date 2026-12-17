#!/usr/bin/env bash
# compile_sm_chunks.sh [--quarot] <tags...> | --all
set -u
cd /ugen300/custom_models/whisper_fr_finetune
if [ "${1:-}" = "--all" ]; then
  python3 compile_sm_chunk.py --quarot b6_6 b7_7 b8_8 b9_9 b10_10 b11_11
  python3 compile_sm_chunk.py b00_05
else
  python3 compile_sm_chunk.py "$@"
fi
echo "SM CHUNKS DONE"
