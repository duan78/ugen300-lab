#!/usr/bin/env bash
# wsl_dfc_exec.sh - runs a workspace shell script inside the persistent Hailo compiler container
# (ugen300_dfc), with the suite's Python virtual environment active. The workspace is /ugen300 there.
# Usage, from Git Bash. Arguments must be written INSIDE the quoted string: given after the
# closing quote, wsl.exe does not pass them on.
#   MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu -u arnaud -- bash -c "bash /mnt/c/Users/Arnaud/Desktop/ugen300/scripts/wsl_dfc_exec.sh scripts/dfc/compile.sh _downloads/<nom> --level 1"
script="$1"; shift
docker exec ugen300_dfc bash -c "export PATH=/local/workspace/hailo_virtualenv/bin:\$PATH; cd /ugen300/custom_models; bash /ugen300/$script $*"
