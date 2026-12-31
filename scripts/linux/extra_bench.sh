#!/bin/bash
# extra_bench.sh - replay of ALL extra Windows benchmarks on Ubuntu.
# Waits for the genai loop to finish, then runs every bench script with
# firmware-reset between NPU-heavy steps. Log: /tmp/extra_bench.log
until grep -a -q "LOOP_DONE" /tmp/genai_loop.log 2>/dev/null; do sleep 15; done
cd "${UGEN300_LAB:-$HOME/ugen300-lab}" || exit 1
PY=.venv/bin/python
G=models/genai
X=models/genai_extra
A=bench/audio
R=bench/results
exec > /tmp/extra_bench.log 2>&1

reset() {
  echo "=== FW-RESET $(date +%T) ==="
  pkexec hailo_usb_loader fw-update
  echo "=== FW-RESET exit=$? $(date +%T) ==="
  sleep 5
}

run() { echo ">>> $* $(date +%T)"; "$@"; echo "<<< exit=$? $(date +%T)"; }

echo "=== EXTRA_START $(date) ==="

echo "=== PIP DEPS $(date +%T) ==="
$PY -m pip install --quiet torch --index-url https://download.pytorch.org/whl/cpu
$PY -m pip install --quiet transformers faster-whisper sentence-transformers

echo "=== 1. Whisper scaling x4 $(date +%T) ==="
for m in Whisper-Tiny Whisper-Base Whisper-Small Whisper-Medium; do
  run $PY bench/bench_whisper_scaling.py "$G/$m.hef"
  reset
done

echo "=== 2. French probe on every LLM $(date +%T) ==="
for f in "$G"/*.hef "$X"/*.hef; do
  n=$(basename "$f")
  case "$n" in
    *Whisper*|*-VL*) continue;;
  esac
  run $PY bench/bench_llm_fr.py "$f"
  reset
done

echo "=== 3. genai_extra Llama3.2-3B full LLM bench $(date +%T) ==="
run $PY bench/bench_llm.py "$X/Llama3.2-3B-Instruct-v5.1.1.hef"
reset

echo "=== 4. Whisper repetition penalty $(date +%T) ==="
run $PY bench/bench_whisper_penalty.py "$G/Whisper-Medium.hef" "$A/fr_60s.wav"
reset

echo "=== 5. VAD + STT $(date +%T) ==="
run $PY bench/bench_vad_stt.py
reset

echo "=== 6. Fluid Parakeet $(date +%T) ==="
run $PY bench/bench_fluid_parakeet.py
reset
run $PY bench/bench_fluid_parakeet_chunk.py
reset

echo "=== 7. Whisper turbo CPU (faster-whisper) $(date +%T) ==="
run $PY bench/bench_whisper_turbo_cpu.py whisper-large-v3-turbo "$A/en_30s.wav" "$A/fr_30s.wav"

echo "=== 8. Multimodel / multinet / multiprocess / multistream / async / coexist $(date +%T) ==="
run $PY bench/bench_multimodel_limits.py
reset
run $PY bench/bench_multinet.py
reset
run $PY bench/bench_multiprocess.py
reset
run $PY bench/bench_multistream.py
reset
run $PY bench/bench_async_pipeline.py
reset
run $PY bench/bench_coexist_genai.py
reset

echo "=== 9. 8GB matrix + thermal soak $(date +%T) ==="
run $PY bench/bench_8gb_matrix.py
reset
run $PY bench/bench_thermal_soak.py --minutes 15
reset

echo "=== 10. GenAI 100pct (coding + VLM + JSON) $(date +%T) ==="
run $PY bench/bench_genai_100pct.py
reset

echo "=== 11. JSON retry $(date +%T) ==="
run $PY bench/bench_json_retry.py "$G/Qwen3-1.7B-Instruct.hef" "$G/Gemma4-E2B-Instruct.hef" "$G/Qwen3-4B-Instruct-2507.hef" "$X/Llama3.2-3B-Instruct-v5.1.1.hef"
reset

echo "=== 12. GenAI limits $(date +%T) ==="
run $PY bench/bench_genai_limits.py context-scaling --hef "$G/Qwen2.5-1.5B-Instruct.hef" --save "$R/genai_ctx_qwen25_1.5b.json"
reset
run $PY bench/bench_genai_limits.py context-scaling --hef "$G/Qwen3-4B-Instruct-2507.hef" --save "$R/genai_ctx_qwen3_4b.json"
reset
run $PY bench/bench_genai_limits.py context-scaling --hef "$G/DeepSeek-R1-Distill-Qwen-1.5B.hef" --save "$R/genai_deepseek_r1_512.json"
reset
run $PY bench/bench_genai_limits.py json-tools --hef "$G/Gemma4-E2B-Instruct.hef" --save "$R/genai_json_gemma4_e2b.json"
reset
run $PY bench/bench_genai_limits.py json-tools --hef "$X/Llama3.2-3B-Instruct-v5.1.1.hef" --save "$R/genai_json_llama32_3b.json"
reset
run $PY bench/bench_genai_limits.py json-tools --hef "$G/Qwen3-4B-Instruct-2507.hef" --save "$R/genai_json_qwen3_4b.json"
reset
run $PY bench/bench_genai_limits.py vlm-deep --hef "$G/Qwen3-VL-2B-Instruct.hef" --save "$R/genai_vlm_qwen3_vl_2b.json"
reset
run $PY bench/bench_genai_limits.py vlm-deep --hef "$G/Qwen3-VL-4B-Instruct.hef" --save "$R/genai_vlm_qwen3_vl_4b.json"
reset
run $PY bench/bench_genai_limits.py vlm-deep --hef "$G/Qwen2-VL-2B-Instruct.hef" --save "$R/genai_vlm_3models_deep.json"
reset

echo "=== 13. Host-only CPU benches $(date +%T) ==="
run $PY bench/bench_host_only.py
run env OMP_NUM_THREADS=4 $PY bench/bench_host_only.py --tag weak4

echo "=== 14. RAG + voice apps $(date +%T) ==="
run $PY apps/npu_rag.py
reset
run $PY apps/voice_qa.py "$A/fr_30s.wav" "Resume cette reunion en 3 points."
reset

echo "=== 15. Predict + smoke + reports $(date +%T) ==="
run $PY bench/predict.py
run $PY bench/smoke.py
reset
run $PY bench/build_master_report.py
run $PY bench/recommend.py
run $PY bench/run_all.py --only report

echo "=== EXTRA_ALL_DONE $(date) ==="
