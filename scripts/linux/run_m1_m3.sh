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
  mkdir -p models/zoo_bench
  if curl -fL --retry 3 --retry-delay 5 -o models/zoo_bench/squeezenet_v1.1.hef.part \
      "https://hailo-model-zoo.s3.eu-west-2.amazonaws.com/ModelZoo/Compiled/v5.5.0/hailo10h/squeezenet_v1.1.hef" 2>/dev/null; then
    mv models/zoo_bench/squeezenet_v1.1.hef.part models/zoo_bench/squeezenet_v1.1.hef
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

echo "== M2: USB link speed (sysfs + lsusb -t) =="
lsusb -t | tee bench/results/usb_tree.txt
# Read negotiated USB link speed directly from /sys/bus/usb/devices/*/speed for VID 0b05
# (lsusb -t does not print VID:PID pairs, only device numbers).
"$PY" - <<'PYEOF' || true
import json
from pathlib import Path
txt = Path("bench/results/usb_tree.txt").read_text(encoding="utf-8", errors="replace")
speed = None
usb_dev = None
for dev in sorted(Path("/sys/bus/usb/devices").glob("*")):
    vid_p = dev / "idVendor"
    if not vid_p.exists():
        continue
    if vid_p.read_text(encoding="utf-8", errors="ignore").strip().lower() == "0b05":
        pid = (dev / "idProduct").read_text(encoding="utf-8", errors="ignore").strip().lower() if (dev / "idProduct").exists() else ""
        spd_p = dev / "speed"
        if spd_p.exists():
            try:
                speed = int(float(spd_p.read_text(encoding="utf-8", errors="ignore").strip()))
                usb_dev = f"{dev.name} (0b05:{pid})"
                break
            except ValueError:
                pass
out = {"usb_tree": txt, "ugen300_usb_dev": usb_dev, "ugen300_link_mbps": speed,
       "note": "negotiated speed read from /sys/bus/usb/devices/*/speed for idVendor=0b05"}
Path("bench/results/usb_link.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print("M2:", out["ugen300_usb_dev"], out["ugen300_link_mbps"], "Mbit/s")
PYEOF

echo "== M3: multi-process SHARED =="
if [ "$SKIP_M3" -eq 0 ]; then
  "$PY" bench/bench_multiprocess_linux.py || echo "M3 failed (recorded if the bench wrote its JSON)"
else
  echo "M3 skipped (model missing)"
fi

if [ "$SKIP_M1" -eq 0 ]; then
  echo "== M1: power soak with the LLM (img/s-W + tok/s-W) =="
  # NB: bench_soak_power.py préfixe déjà models/genai/ à --llm (ne pas passer le chemin complet)
  "$PY" bench/bench_soak_power.py --llm Llama3.2-1B-Instruct.hef \
      --minutes "$MINUTES" --sample-s 10 --clock 600 --restore-clock \
      || echo "M1 failed (see bench/results/soak_power.json)"
fi

echo "== done — results in bench/results/: usb_link.json, multiprocess_group_id_linux.json, soak_power.json =="
