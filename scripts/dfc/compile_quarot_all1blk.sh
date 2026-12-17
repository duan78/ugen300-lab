#!/usr/bin/env bash
# compile_quarot_all1blk.sh - compile ALL QuaRot 1-block encoder chunks b16_16..b31_31
# (16 chunks; already-compiled ones are skipped by compile_encq_chunk.py).
# Blocks 16-19 have no outliers but raw 1-block chunks compile badly (cos 0.12) while
# QuaRot 1-block chunks are faithful (cos 0.996) -> QuaRot everywhere, 1 block per HEF.
# Run via wsl_dfc_exec.sh:
#   MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu -u arnaud -- bash -c "bash /mnt/c/Users/Arnaud/Desktop/ugen300/scripts/wsl_dfc_exec.sh scripts/dfc/compile_quarot_all1blk.sh"
set -u
cd /ugen300/custom_models/whisper_turbo
for b in $(seq 16 31); do
  echo "=== b${b}_${b} ==="
  python3 compile_encq_chunk.py "b${b}_${b}"
done
echo "ALL QUAROT 1-BLOCK CHUNKS DONE"
