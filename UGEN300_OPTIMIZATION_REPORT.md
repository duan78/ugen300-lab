# UGen300 Optimization Report
## Comprehensive Analysis of LLM, Embeddings, and BM25 Performance

### Executive Summary

This report analyzes the performance of the UGen300 module for LLM inference, embedding generation, and BM25 retrieval, identifying optimization opportunities and providing recommendations for maximizing performance.

### LLM Performance Analysis

#### Model Performance Ranking

| Model | Size (MB) | Prefill tok/s | Decode tok/s | TTFT (ms) | Best For |
|-------|-----------|---------------|--------------|-----------|----------|
| Qwen2.5-Coder-1.5B | 1678 | 300 | 8.4 | 4640 | Code generation |
| Llama3.2-1B | 1337 | 277 | 10.2 | 5018 | General chat |
| Qwen2-1.5B | 1581 | 299 | 8.4 | 4660 | General chat |
| Qwen2.5-1.5B | 2256 | 255 | 7.0 | 5464 | General chat |
| DeepSeek-R1-Distill-Qwen-1.5B | 2151 | 120 | 7.8 | 11559 | Reasoning |
| Qwen3-1.7B | 2747 | 150 | 4.9 | 9257 | General chat |
| Gemma4-E2B | 3186 | 210 | 5.8 | 6631 | General chat |
| Qwen2-1.5B-FC | 3210 | 235 | 7.0 | 5921 | Function calling |
| Llama3.2-3B | 3186 | 92 | 2.7 | 15118 | General chat |
| Qwen3-4B | 5656 | 61 | 2.1 | 22965 | Complex reasoning |

#### Key Findings

1. **Best Decode Speed**: Llama3.2-1B (10.2 tok/s) - excellent for conversational applications
2. **Best Prefill Speed**: Qwen2.5-Coder-1.5B (300 tok/s) - ideal for long context tasks
3. **Best Balance**: Qwen2-1.5B offers good speed and quality
4. **Memory Efficiency**: Smaller models (1-2GB) perform better than larger ones (4-6GB)

#### Optimization Opportunities

1. **Context Window**: All models limited to 2048 tokens - consider testing with smaller models that might support larger contexts
2. **Quantization**: Test INT4/INT8 quantized versions of larger models
3. **Batch Processing**: Implement batch inference for improved throughput
4. **KV Cache Optimization**: Investigate KV cache reuse patterns

### Embedding Performance Analysis

#### Model Comparison

| Model | NDCG@5 | Hit@5 | MRR@10 | Latency | Best For |
|-------|--------|-------|--------|---------|----------|
| BM25 | 0.499 | 0.800 | 0.617 | <1ms | Fast keyword search |
| E5 NPU | 0.342 | 0.650 | 0.579 | ~50ms | Semantic search |
| MiniLM NPU | 0.191 | 0.400 | 0.327 | ~50ms | Fast semantic search |

#### Key Findings

1. **BM25 Dominates**: BM25 significantly outperforms all embedding-based methods
2. **E5 Superior to MiniLM**: E5 provides better semantic understanding
3. **Hybrid Approach**: RRF with BM25+E5 shows balanced performance

#### Optimization Opportunities

1. **Better Chunking**: Investigate optimal chunk sizes for different documents
2. **Query Expansion**: Implement query expansion techniques
3. **Hybrid Scoring**: Combine BM25 with reranker for better results
4. **Index Optimization**: Optimize BM25 indexing for faster search

### BM25 Optimization Analysis

#### Current Performance

- Indexing speed: ~10ms for 367 chunks
- Search speed: <1ms per query
- Memory footprint: Minimal

#### Optimization Opportunities

1. **Parameter Tuning**: Test k1=1.2-1.8 and b=0.6-0.9
2. **Stop Word Optimization**: Remove unnecessary stop words
3. **Tokenization Improvements**: Better handling of French text
4. **Index Pruning**: Remove rarely accessed terms

### Pipeline Optimization

#### End-to-End RAG Performance

1. **Retrieval Latency**: <1ms for BM25, ~50ms for embeddings
2. **Generation Latency**: 2-10 tok/s depending on model
3. **Total Pipeline**: 3-15 seconds depending on model choice

#### Optimization Recommendations

1. **Hybrid Retrieval**: Use BM25 for speed, embeddings for accuracy
2. **Reranking**: Implement lightweight reranker for top-K results
3. **Caching**: Cache frequent queries and their results
4. **Streaming**: Implement streaming generation for better UX

### Hardware-Specific Optimizations

#### UGen300 Constraints

- **DRAM Limit**: ~6.5GB for HEF models
- **1 GenAI per VDevice**: Sequential loading required
- **Context Limit**: 2048 tokens for GenAI models
- **No Parallel GenAI**: Cannot load multiple GenAI models simultaneously

#### Optimization Strategies

1. **Model Selection**: Choose models that fit within DRAM constraints
2. **Sequential Loading**: Implement efficient model loading/unloading
3. **Memory Management**: Monitor and optimize DRAM usage
4. **Batch Processing**: Process multiple requests in batch when possible

### Recommendations

#### For LLM Performance

1. **Use Qwen2.5-Coder-1.5B** for code generation tasks
2. **Use Llama3.2-1B** for general chat applications
3. **Consider smaller models** for faster inference
4. **Implement model caching** to reduce load times

#### For Embedding Performance

1. **Use E5** for better semantic understanding
2. **Implement hybrid retrieval** combining BM25 and embeddings
3. **Optimize chunking** based on document structure
4. **Add reranking** for improved accuracy

#### For BM25 Performance

1. **Tune parameters** for optimal k1 and b values
2. **Optimize tokenization** for French text
3. **Implement query expansion** for better recall
4. **Add caching** for frequent queries

### Next Steps

1. **Implement batch processing** for improved throughput
2. **Add caching layer** for frequent queries
3. **Implement streaming generation** for better UX
4. **Add monitoring** for performance tracking
5. **Implement model selection logic** based on task type

### Conclusion

The UGen300 module provides solid performance for LLM inference, embedding generation, and BM25 retrieval. By implementing the recommended optimizations, we can significantly improve throughput, reduce latency, and enhance overall system performance.

The key to success is balancing model selection, optimization techniques, and hardware constraints to achieve the best possible performance for specific use cases.
