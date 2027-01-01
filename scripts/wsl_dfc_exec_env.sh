#!/usr/bin/env bash
# wsl_dfc_exec_env.sh - like wsl_dfc_exec.sh, but forwards the L3 pipeline knobs
# (SEQ, STEPS, COSINE_MIN) into the container when they are set in the caller's env.
# Usage: STEPS=s2 bash scripts/wsl_dfc_exec_env.sh scripts/dfc/llm_pipeline_l3.sh h768_L2
script="$1"; shift
fwd=()
for v in SEQ STEPS COSINE_MIN; do
    [ -n "${!v:-}" ] && fwd+=(-e "$v=${!v}")
done
MSYS_NO_PATHCONV=1 docker exec "${fwd[@]}" ugen300_dfc bash -c "export PATH=/local/workspace/hailo_virtualenv/bin:\$PATH; cd /ugen300/custom_models; bash /ugen300/$script $*"
