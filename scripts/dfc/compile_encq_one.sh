#!/usr/bin/env bash
# compile_encq_one.sh <tag> [--plain] - compile one chunk with the proven encq recipe
set -u
cd /ugen300/custom_models/whisper_turbo
python3 compile_encq_chunk.py "$@"
