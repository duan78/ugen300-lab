
import sys
import time
import numpy as np
from pathlib import Path

# Import the BM25 class from bench_rag_hybrid
sys.path.insert(0, str(Path(__file__).parent.parent))
import bench.bench_rag_hybrid as rag

def benchmark_bm25():
    chunks = rag.chunk_docs()
    texts = [c["text"] for c in chunks]
    
    # Index benchmark
    t0 = time.perf_counter()
    bm25 = rag.BM25(texts)
    index_time = time.perf_counter() - t0
    
    # Search benchmark
    queries = [
        "Comment fonctionne le module UGen300 ?",
        "Quelle est la latence de l'encodeur Whisper ?",
        "Combien de modèles hétérogènes peuvent résider simultanément ?",
        "Quelle similarité cosinus obtient MiniLM ?",
        "Pourquoi le bloc 20 de Whisper turbo détruit-il la quantification ?"
    ]
    
    search_times = []
    for q in queries:
        t0 = time.perf_counter()
        scores = bm25.scores(q)
        search_time = time.perf_counter() - t0
        search_times.append(search_time)
    
    print(f"BM25 Indexing time: {index_time*1000:.2f} ms")
    print(f"BM25 Search time: {np.mean(search_times)*1000:.2f} ms (avg)")
    print(f"BM25 Search time min: {min(search_times)*1000:.2f} ms")
    print(f"BM25 Search time max: {max(search_times)*1000:.2f} ms")
    
    return {
        "index_time_ms": index_time * 1000,
        "search_time_ms": np.mean(search_times) * 1000,
        "search_time_min_ms": min(search_times) * 1000,
        "search_time_max_ms": max(search_times) * 1000
    }

if __name__ == "__main__":
    benchmark_bm25()
