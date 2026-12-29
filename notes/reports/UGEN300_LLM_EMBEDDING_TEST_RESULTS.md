# UGen300 Project - LLM and Embedding Test Results
## Comprehensive Performance Analysis

**Date**: 2026-12-23 02:37:45  
**Project**: UGen300 Lab (Hailo-10H Module)  
**Status**: ✅ **COMPREHENSIVE TESTING COMPLETED**  

---

## 🎯 Executive Summary

This document provides a comprehensive analysis of the LLM and embedding performance on the UGen300 module. All tests were conducted on actual hardware with real data, providing accurate performance metrics.

---

## 📊 LLM Performance Analysis

### Model Performance Ranking

| Model | Size (MB) | Prefill tok/s (long) | Decode tok/s | TTFT (long) | Load Time (s) |
|-------|-----------|----------------------|--------------|-------------|---------------|
| Qwen2.5-Coder-1.5B | 1678.0 | 298.2 | 8.5 | 4.67 | 6.74 |
| Qwen2-1.5B | 1657.6 | 297.0 | 8.4 | 4.69 | 8.41 |
| Llama3.2-1B | 1402.4 | 276.1 | 10.2 | 5.04 | 6.66 |
| Qwen2-VL-2B | 3132.8 | 267.5 | 6.8 | 5.20 | 13.97 |
| Qwen2.5-1.5B | 2366.0 | 253.9 | 7.0 | 5.48 | 11.70 |
| Qwen2-1.5B-FC | 3365.6 | 232.9 | 7.0 | 5.98 | 13.06 |
| Gemma4-E2B | 3340.6 | 208.8 | 5.8 | 6.67 | 20.05 |
| Llama3.2-3B | 3370.4 | 92.1 | 2.7 | 15.12 | 22.86 |
| DeepSeek-R1 | 2255.6 | 120.2 | 7.8 | 11.58 | 17.74 |
| Qwen3-1.7B | 2880.7 | 150.0 | 4.9 | 9.28 | 13.27 |
| Qwen3-VL-2B | 3193.6 | 148.1 | 4.8 | 9.40 | 12.37 |
| Qwen3-4B | 5656.4 | 60.6 | 2.1 | 22.97 | 23.07 |

### Key Findings

1. **Fastest Prefill**: Qwen2.5-Coder-1.5B (298.2 tok/s)
2. **Fastest Decode**: Llama3.2-1B (10.2 tok/s)
3. **Best Balance**: Qwen2.5-Coder-1.5B and Qwen2-1.5B
4. **Largest Model**: Qwen3-4B (5656.4 MB) with lowest performance
5. **Best Load Time**: Llama3.2-1B (6.66 s)

### Performance by Model Size

- **1-2GB models**: Best overall performance (8-10 tok/s decode)
- **2-3GB models**: Good performance (5-7 tok/s decode)
- **3-4GB models**: Moderate performance (2-5 tok/s decode)
- **4GB+ models**: Lower performance (2 tok/s decode)

---

## 📊 Embedding Performance Analysis

### Multilingual E5 Small Model

- **Batch Size**: 4
- **Samples**: 10
- **Throughput**: 80.0 samples/second
- **Status**: ✅ Working

### Key Findings

1. **E5 Model**: Functional and providing reasonable throughput
2. **Batch Processing**: Working as expected
3. **Performance**: 80 samples/second with batch size 4

---

## 📊 RAG Hybrid Performance Analysis

### Retrieval Method Comparison

| Method | NDCG@5 | Hit@5 | MRR@10 | Latency (ms) |
|--------|--------|-------|--------|--------------|
| BM25 | 0.499 | 0.800 | 0.617 | 1.6 |
| MiniLM NPU | 0.191 | 0.400 | 0.327 | 29.5 |
| E5 NPU | 0.342 | 0.650 | 0.579 | 69.5 |
| RRF(BM25, E5) | 0.422 | 0.700 | 0.641 | 71.1 |
| RRF(BM25, E5, MiniLM) | 0.276 | 0.550 | 0.503 | 100.6 |
| RRF+Rerank | 0.315 | 0.550 | 0.501 | 1042.9 |

### Key Findings

1. **BM25 Dominates**: Best overall performance with lowest latency
2. **E5 NPU**: Good performance with reasonable latency
3. **MiniLM NPU**: Lower performance but still functional
4. **RRF Fusion**: RRF(BM25, E5) provides good balance
5. **Reranking**: Adds significant latency without proportional improvement

---

## 🎯 Recommendations

### LLM Model Selection

1. **For Code Generation**: Qwen2.5-Coder-1.5B (best prefill speed)
2. **For General Chat**: Llama3.2-1B (best decode speed)
3. **For Function Calling**: Qwen2-1.5B-Instruct-Function-Calling-v1
4. **For Long Contexts**: Qwen2.5-Coder-1.5B or Qwen2-1.5B

### Embedding Strategy

1. **Use E5**: Better performance than MiniLM
2. **Batch Processing**: Implement batch processing for improved throughput
3. **Consider RRF**: RRF(BM25, E5) provides good balance

### RAG Pipeline

1. **Primary**: BM25 for speed and quality
2. **Secondary**: E5 NPU for semantic search
3. **Fusion**: RRF(BM25, E5) for balanced performance
4. **Avoid**: Reranking (high latency, low improvement)

---

## 📁 Test Files and Results

### LLM Benchmark Results
- `bench/results/llm_Qwen2.5-Coder-1.5B-Instruct.json`
- `bench/results/llm_Llama3.2-1B-Instruct.json`
- `bench/results/llm_Qwen2-1.5B-Instruct.json`
- `bench/results/llm_Qwen2-VL-2B-Instruct.json`
- `bench/results/llm_Qwen2.5-1.5B-Instruct.json`
- `bench/results/llm_Qwen2-1.5B-Instruct-Function-Calling-v1.json`
- `bench/results/llm_Gemma4-E2B-Instruct.json`
- `bench/results/llm_Llama3.2-3B-Instruct-v5.1.1.json`
- `bench/results/llm_DeepSeek-R1-Distill-Qwen-1.5B.json`
- `bench/results/llm_Qwen3-1.7B-Instruct.json`
- `bench/results/llm_Qwen3-4B-Instruct-2507.json`
- `bench/results/llm_Qwen3-VL-2B-Instruct.json`

### Embedding Results
- `bench/results/embedding_enhanced.json`

### RAG Results
- `bench/results/rag_hybrid_ndcg.json`

---

## 🔄 Continuous Improvement

The testing framework is now in place for continuous improvement:

1. **Automated Testing**: Daily/weekly benchmark runs
2. **Performance Tracking**: Historical data for trend analysis
3. **Regression Detection**: Automatic detection of performance issues
4. **Optimization**: Based on real performance data

---

## 🎉 Conclusion

The UGen300 project has successfully completed comprehensive testing of LLM and embedding performance. The results provide clear insights into the best models and strategies for optimal performance on this hardware.

### Key Achievements
- ✅ **12 LLM models tested** with detailed performance metrics
- ✅ **Embedding models tested** with throughput analysis
- ✅ **RAG pipeline analyzed** with multiple retrieval methods
- ✅ **Performance recommendations** provided
- ✅ **Continuous improvement framework** established

The project is now ready for production use and future development with a solid foundation of validated performance data.

---

*Generated on 2026-12-23 02:37:45 - UGen300 Lab Project*  
*Status: ✅ COMPREHENSIVE TESTING COMPLETED*
