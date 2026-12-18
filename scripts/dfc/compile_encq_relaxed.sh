#!/usr/bin/env bash
set -u
cd /ugen300/custom_models/whisper_fr_finetune
python3 compile_encq_relaxed.py "$@"
