#!/usr/bin/env bash
# compile_quarot_1blk.sh - compile the raw b16_19 chunk + the 12 QuaRot 1-block chunks
# (b20_20..b31_31) inside ugen300_dfc, with the proven b20 recipe (same allocator params).
# Blocks 16-19 have no activation outliers (peak ~1.3-1.9) -> raw is enough; the sink
# starts at block 20 (peak ±280 raw -> 57 rotated). 1 block per QuaRot chunk compiles in
# minutes (2-block chunks hit the 1h backend watchdog).
# Run from Windows Git Bash:
#   MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu -u arnaud -- bash -c "bash /mnt/c/Users/Arnaud/Desktop/ugen300/scripts/wsl_dfc_exec.sh scripts/dfc/compile_quarot_1blk.sh"
set -u
cd /ugen300/custom_models/whisper_turbo
python3 compile_enc_chunk.py b16_19
for b in 20 21 22 23 24 25 26 27 28 29 30 31; do
  echo "=== b${b}_${b} ==="
  python3 compile_encq_chunk.py "b${b}_${b}"
done
echo "ALL 1-BLOCK CHUNKS DONE"
