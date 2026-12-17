#!/usr/bin/env bash
# compile_quarot_chunks.sh - compile all QuaRot 2-block Whisper encoder chunks inside ugen300_dfc.
# Run from Windows Git Bash:
#   MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu -u arnaud -- bash -c "bash /mnt/c/Users/Arnaud/Desktop/ugen300/scripts/wsl_dfc_exec.sh scripts/dfc/compile_quarot_chunks.sh"
# --plain disables context-switch scheduling: an 8-block QuaRot chunk makes the backend
# allocator run >1h and hit the watchdog; 2-block chunks compile fine without it.
set -u
cd /ugen300/custom_models/whisper_turbo
for t in b16_17 b18_19 b20_21 b22_23 b24_25 b26_27 b28_29 b30_31; do
  echo "=== $t ==="
  python3 compile_encq_chunk.py "$t" --plain
done
echo "ALL QUAROT CHUNKS DONE"
