#!/usr/bin/env bash
# run_m1_m3.sh - M1+M2+M3 (NEXT_WORKSTREAMS.md) in one shot, on the Ubuntu box.
#
# Requires: the UGen300 plugged into THIS box, the repo at $UGEN300_LAB (default
# $HOME/ugen300-lab), the .venv ready (docs/UBUNTU.md), and the udev rules installed
# (scripts/linux/50-ugen300.rules) so the user can talk to the device.
#
#   M1  img/s-W + tok/s-W : bench_soak_power.py --llm (power_measurement works on Linux only)
#   M2  USB link speed    : lsusb -t (settles the "10 Gbps" claim)
#   M3  multi-process     : bench_multiprocess_linux.py (SHARED, 1/2/4 processes)
#
# Usage: bash scripts/linux/run_m1_m3.sh [--skip-m1] [--minutes 10]
set -uo pipefail
ROOT="${UGEN300_LAB:-$HOME/ugen300-lab}"
cd "$ROOT" || { echo "repo not found at $ROOT"; exit 1; }
PY=.venv/bin/python
[ -x "$PY" ] || { echo ".venv/bin/python missing (see docs/UBUNTU.md)"; exit 1; }
mkdir -p bench/results
MINUTES=10; SKIP_M1=0
while [ $# -gt 0 ]; do
  case "$1" in
    --skip-m1) SKIP_M1=1; shift ;;
    --minutes) MINUTES="$2"; shift 2 ;;
    *) echo "unknown arg $1"; exit 1 ;;
  esac
done

echo "== health =="
bash scripts/linux/preflight.sh || echo "preflight reports issues — continuing"

echo "== model preflight (M1/M3 need HEFs that git does NOT carry) =="
if [ ! -s models/genai/Llama3.2-1B-Instruct.hef ]; then
  echo "M1 SKIPPED: models/genai/Llama3.2-1B-Instruct.hef missing — run first:"
  echo "  bash scripts/download_models.sh models   # fetches Llama3.2-1B-Instruct into models/genai/"
  SKIP_M1=1
else
  echo "M1 model OK"
fi
if [ ! -s models/zoo_bench/squeezenet_v1.1.hef ]; then
  # M3 needs the zoo bench squeezenet; the full zoo_bench dir (231 HEF) is not in git.
  if curl -fL --retry 3 --retry-delay 5 -o models/zoo_bench/squeezenet_v1.1.hef.part       "https://hailo-model-zoo.s3.eu-west-2.amazonaws.com/ModelZoo/Compiled/v5.3.0/hailo10h/squeezenet_v1.1.hef" 2>/dev/null; then
    mkdir -p models/zoo_bench && mv models/zoo_bench/squeezenet_v1.1.hef.part models/zoo_bench/squeezenet_v1.1.hef
    echo "M3 model fetched (squeezenet_v1.1.hef)"
  else
    rm -f models/zoo_bench/squeezenet_v1.1.hef.part
    echo "M3 SKIPPED: models/zoo_bench/squeezenet_v1.1.hef missing and fetch failed (see docs/EXTERNAL_RESOURCES.md zoo_bench)"
    SKIP_M3=1
  fi
else
  echo "M3 model OK"
fi
SKIP_M3="${SKIP_M3:-0}"

echo "== M2: USB link speed (lsusb -t) =="
lsusb -t | tee bench/results/usb_tree.txt
# the UGen300 sits on bus 0b05:1d6f (loader) or 0b05:17ab (runtime); the matching
# "5000M / 10000M" line one level up is the negotiated link speed
"$PY" - <<'PYEOF' || true
import json, re
from pathlib import Path
txt = Path("bench/results/usb_tree.txt").read_text(encoding="utf-8", errors="replace")
lines = txt.splitlines()
speed = None
for i, line in enumerate(lines):
    if re.search(r"0b05:[0-9a-f]{4}", line, re.I):
        for j in range(i, max(-1, i - 6), -1):
            m = re.search(r"(\d+)M", lines[j])
            if m:
                speed = int(m.group(1))
                break
        break
out = {"usb_tree": txt, "ugen300_link_mbps": speed,
       "note": "speed is read from the nearest parent port line above the 0b05 device"}
Path("bench/results/usb_link.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print("M2:", out["ugen300_link_mbps"], "Mbit/s")
PYEOF

echo "== M3: multi-process SHARED =="
if [ "$SKIP_M3" -eq 0 ]; then
  "$PY" bench/bench_multiprocess_linux.py || echo "M3 failed (recorded if the bench wrote its JSON)"
else
  echo "M3 skipped (model missing)"
fi

if [ "$SKIP_M1" -eq 0 ]; then
  echo "== M1: power soak with the LLM (img/s-W + tok/s-W) =="
  "$PY" bench/bench_soak_power.py --llm models/genai/Llama3.2-1B-Instruct.hef \
      --minutes "$MINUTES" --sample-s 10 --clock 600 --restore-clock \
      || echo "M1 failed (see bench/results/soak_power.json)"
fi

echo "== done — results in bench/results/: usb_link.json, multiprocess_group_id_linux.json, soak_power.json =="
