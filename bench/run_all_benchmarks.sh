#!/bin/bash
# UGen300 Comprehensive Benchmark Runner
# Runs all available benchmarks and saves results

set -e

cd "$(dirname "$0")/.."

echo "=== UGen300 COMPREHENSIVE BENCHMARK RUNNER ==="
echo "Date: $(date)"
echo ""

# Create results directory
mkdir -p bench/results

# Run LLM benchmarks on all available models
echo "=== RUNNING LLM BENCHMARKS ==="
for hef in models/genai/*.hef; do
    model_name=$(basename "$hef" .hef)
    echo "Benchmarking $model_name..."
    
    # Skip if already benchmarked (check for existing results)
    if [ -f "bench/results/llm_${model_name}.json" ]; then
        echo "  Skipping (already benchmarked)"
        continue
    fi
    
    # Run benchmark with timeout
    timeout 180 .venv/bin/python bench/bench_llm.py "$hef" --repeat 1 --max-tokens 128 || echo "  Failed or timed out"
    
    echo ""
done

# Run RAG benchmark
echo "=== RUNNING RAG HYBRID BENCHMARK ==="
timeout 300 .venv/bin/python bench/bench_rag_hybrid.py || echo "  Failed or timed out"
echo ""

# Run VAD STT benchmark
echo "=== RUNNING VAD STT BENCHMARK ==="
timeout 300 .venv/bin/python bench/bench_vad_stt.py --model whisper-small --lang fr || echo "  Failed or timed out"
echo ""

# Generate summary report
echo "=== GENERATING SUMMARY REPORT ==="
.venv/bin/python bench/generate_benchmark_summary.py || echo "  Summary generation failed"

echo ""
echo "=== BENCHMARK RUN COMPLETE ==="
echo "Results saved to bench/results/"
echo "Date: $(date)"
