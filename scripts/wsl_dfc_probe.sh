#!/usr/bin/env bash
# wsl_dfc_probe.sh - how is the Hailo AI Software Suite image meant to be entered? (entrypoint, user, venv)
set -uo pipefail
IMG=hailo_ai_sw_suite_2026-10:1
docker run --rm "$IMG" bash -lc '
echo "--- .bashrc (hailo parts)"; grep -n -i -E "hailo|venv|source|alias|python" /home/hailo/.bashrc | head -20
echo "--- .bash.hailo (head)"; sed -n 1,60p /home/hailo/.bash.hailo 2>/dev/null | cut -c1-160
echo "--- doc"; ls /local/workspace/doc | head -30
echo "--- python3.12?"; ls -d /local/workspace/*venv* /local/workspace/*env* 2>/dev/null; ls /local/workspace/hailo_virtualenv/lib | head
echo "--- hailo cli"; hailo --help 2>&1 | head -25
' 2>&1 | cut -c1-220 | tail -90
