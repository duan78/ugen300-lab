#!/usr/bin/env bash
# llm_pipeline_l3.sh - L3: run the hailo-10h-llm-compiler pipeline on a checkpoint under
# /ugen300/_dl/llm_l3/hf_<name>, in workdir /ugen300/_dl/llm_l3/w_<name> (logs per step).
# Names: h<H> (hidden-sliced Llama-160M) or h<H>_L<N> (also truncated to N layers).
# Usage (inside ugen300_dfc, through wsl_dfc_exec.sh):
#   wsl_dfc_exec.sh scripts/dfc/llm_pipeline_l3.sh h384 h512 h640 h768
# Env: SEQ (64) - COSINE_MIN (0.999; the s1/s2 floor) - STEPS ("s6" = full pipeline,
#      or "s2" to stop after the SDK-native cosine probe whatever its value).
set -u
PY=/local/workspace/hailo_virtualenv/bin/python
PIPE=/ugen300/repos/hailo-10h-llm-compiler/pipeline
SEQ=${SEQ:-64}
COSINE_MIN=${COSINE_MIN:-0.999}
STEPS=${STEPS:-s6}
for NAME in "$@"; do
  W=/ugen300/_dl/llm_l3/w_$NAME
  mkdir -p "$W"
  export DFC_WORKDIR=$W
  echo "=== $NAME seq=$SEQ cosine_min=$COSINE_MIN workdir=$W"
  cd "$PIPE" || exit 1
  for s in s1_export_onnx s2_parse_har s3_surgery_and_resources s4_optimize_kvcache s5_fix_convolutions; do
    extra=()
    [ "$s" = s1_export_onnx ] && extra=(--model /ugen300/_dl/llm_l3/hf_$NAME --seq "$SEQ" --prefill-size 16 --calibset-size 8 --cosine-min "$COSINE_MIN")
    [ "$s" = s4_optimize_kvcache ] && extra=(--calibset-size 8)
    t0=$(date +%s)
    "$PY" "$s.py" "${extra[@]}" > "$W/$s.log" 2>&1
    rc=$?
    echo "  $s rc=$rc $(( $(date +%s) - t0 ))s $(grep -a 'cosine(HF' "$W/$s.log" | tail -n 1 | sed 's/^ *//')"
    if [ "$STEPS" = "${s%%_*}" ]; then break; fi
    [ $rc -ne 0 ] && { tail -n 3 "$W/$s.log"; break; }
  done
  [ "$STEPS" = s6 ] || continue
  [ -f "$W/convfixed.har" ] || { echo "$NAME ABORT before s6"; continue; }
  t0=$(date +%s)
  "$PY" s6_compile_hef.py --include-base-scope > "$W/s6_compile_hef.log" 2>&1
  rc=$?
  echo "  s6_compile_hef rc=$rc $(( $(date +%s) - t0 ))s $(ls -la "$W/model.hef" 2>/dev/null | awk '{print $5}') bytes"
  [ $rc -ne 0 ] && tail -n 5 "$W/s6_compile_hef.log"
done
echo "L3 PIPELINE DONE"
