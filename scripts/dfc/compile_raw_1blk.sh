#!/usr/bin/env bash
# compile_raw_1blk.sh - compile the raw 1-block encoder chunks b16_16..b19_19 (blocks 16-19
# have no activation outliers, so raw INT8 is fine; 2-block chunks compile badly, cos 0.12).
# Run via wsl_dfc_exec.sh:
#   MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu -u arnaud -- bash -c "bash /mnt/c/Users/Arnaud/Desktop/ugen300/scripts/wsl_dfc_exec.sh scripts/dfc/compile_raw_1blk.sh"
set -u
cd /ugen300/custom_models/whisper_turbo
for t in b16_16 b17_17 b18_18 b19_19; do
  echo "=== $t ==="
  python3 compile_enc_chunk.py "$t"
done
echo "RAW 1-BLOCK CHUNKS DONE"
