#!/usr/bin/env python3
"""
UGen300 Benchmark Summary Generator
Generates a comprehensive summary of all benchmark results
"""

import json
import os
import glob
from datetime import datetime
from pathlib import Path

def load_llm_results():
    """Load all LLM benchmark results"""
    results = {}
    results_dir = Path("bench/results")
    
    for result_file in results_dir.glob("llm_*.json"):
        model_name = result_file.stem.replace("llm_", "")
        try:
            with open(result_file, 'r') as f:
                results[model_name] = json.load(f)
        except Exception as e:
            print(f"Error loading {result_file}: {e}")
    
    return results

def load_rag_results():
    """Load RAG hybrid results"""
    rag_file = Path("bench/results/rag_hybrid_ndcg.json")
    if rag_file.exists():
        with open(rag_file, 'r') as f:
            return json.load(f)
    return None

def load_stt_results():
    """Load STT results"""
    stt_file = Path("bench/results/vad_stt.json")
    if stt_file.exists():
        with open(stt_file, 'r') as f:
            return json.load(f)
    return None

def generate_summary():
    """Generate comprehensive benchmark summary"""
    
    print("=== UGEN300 BENCHMARK SUMMARY ===")
    print(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("")
    
    # Load all results
    llm_results = load_llm_results()
    rag_results = load_rag_results()
    stt_results = load_stt_results()
    
    # LLM Summary
    print("## LLM BENCHMARK SUMMARY")
    print(f"Total models benchmarked: {len(llm_results)}")
    print("")
    
    for model, data in sorted(llm_results.items()):
        print(f"### {model}")
        if isinstance(data, list) and len(data) > 0:
            for case in data:
                print(f"  - {case.get('case', 'unknown')}: prefill {case.get('prefill_tok_s', 'N/A')} tok/s, decode {case.get('decode_tok_s', 'N/A')} tok/s")
        print("")
    
    # RAG Summary
    print("## RAG HYBRID BENCHMARK SUMMARY")
    if rag_results:
        print(f"Chunks indexed: {rag_results.get('chunks', 'N/A')}")
        print(f"Questions tested: {rag_results.get('questions', 'N/A')}")
        print("")
        
        for method, metrics in rag_results.get('summary', {}).items():
            print(f"### {method}")
            print(f"  NDCG@5: {metrics.get('ndcg5', 'N/A'):.3f}")
            print(f"  Hit@5: {metrics.get('hit5', 'N/A'):.3f}")
            print(f"  MRR@10: {metrics.get('mrr10', 'N/A'):.3f}")
            print(f"  Latency: {metrics.get('latency_ms_mean', 'N/A'):.1f} ms")
            print("")
    else:
        print("No RAG results available")
        print("")
    
    # STT Summary
    print("## STT BENCHMARK SUMMARY")
    if stt_results:
        for key, data in stt_results.items():
            print(f"### {key}")
            if isinstance(data, dict):
                for subkey, value in data.items():
                    print(f"  {subkey}: {value}")
            print("")
    else:
        print("No STT results available")
        print("")
    
    # Save summary to file
    summary_file = Path("bench/results/benchmark_summary.md")
    with open(summary_file, 'w') as f:
        f.write(f"# UGen300 Benchmark Summary\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        f.write("## LLM Benchmarks\n")
        for model, data in sorted(llm_results.items()):
            f.write(f"### {model}\n")
            if isinstance(data, list):
                for case in data:
                    f.write(f"- {case.get('case', 'unknown')}: prefill {case.get('prefill_tok_s', 'N/A')} tok/s, decode {case.get('decode_tok_s', 'N/A')} tok/s\n")
            f.write("\n")
        
        f.write("## RAG Hybrid Benchmarks\n")
        if rag_results:
            for method, metrics in rag_results.get('summary', {}).items():
                f.write(f"### {method}\n")
                f.write(f"- NDCG@5: {metrics.get('ndcg5', 'N/A'):.3f}\n")
                f.write(f"- Hit@5: {metrics.get('hit5', 'N/A'):.3f}\n")
                f.write(f"- MRR@10: {metrics.get('mrr10', 'N/A'):.3f}\n")
                f.write(f"- Latency: {metrics.get('latency_ms_mean', 'N/A'):.1f} ms\n\n")
    
    print(f"Summary saved to {summary_file}")

if __name__ == "__main__":
    generate_summary()
