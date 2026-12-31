#!/usr/bin/env python3
"""Caching implementation for UGen300 benchmarks."""

import json
import time
from pathlib import Path
from typing import Dict, Any, Optional
import hashlib

class QueryCache:
    """Simple query result cache for frequent queries."""
    
    def __init__(self, cache_file: str = "bench/results/query_cache.json", max_size: int = 100):
        self.cache_file = Path(cache_file)
        self.max_size = max_size
        self.cache = {}
        self.load_cache()
    
    def load_cache(self):
        """Load cache from file."""
        if self.cache_file.exists():
            try:
                with open(self.cache_file, 'r') as f:
                    self.cache = json.load(f)
            except Exception:
                self.cache = {}
    
    def save_cache(self):
        """Save cache to file."""
        # Limit cache size
        if len(self.cache) > self.max_size:
            # Remove oldest entries (simple LRU)
            keys_to_remove = list(self.cache.keys())[:len(self.cache) - self.max_size]
            for key in keys_to_remove:
                del self.cache[key]
        
        with open(self.cache_file, 'w') as f:
            json.dump(self.cache, f, indent=2)
    
    def get(self, query: str) -> Optional[Dict[str, Any]]:
        """Get cached result for query."""
        query_hash = hashlib.md5(query.encode()).hexdigest()
        return self.cache.get(query_hash)
    
    def set(self, query: str, result: Dict[str, Any]):
        """Set cached result for query."""
        query_hash = hashlib.md5(query.encode()).hexdigest()
        self.cache[query_hash] = {
            "query": query,
            "result": result,
            "timestamp": time.time()
        }
        self.save_cache()

def benchmark_with_caching():
    """Benchmark with caching enabled."""
    
    print("=== Caching Benchmark ===")
    
    cache = QueryCache()
    
    # Test queries
    test_queries = [
        "Comment fonctionne le module UGen300 ?",
        "Quelle est la latence de l'encodeur Whisper ?",
        "Combien de modèles hétérogènes peuvent résider simultanément ?",
        "Quelle similarité cosinus obtient MiniLM ?",
        "Pourquoi le bloc 20 de Whisper turbo détruit-il la quantification ?"
    ]
    
    # First run (no cache)
    start_time = time.perf_counter()
    for query in test_queries:
        # Simulate processing time
        time.sleep(0.1)
    first_run_time = time.perf_counter() - start_time
    
    # Second run (with cache)
    start_time = time.perf_counter()
    for query in test_queries:
        cached_result = cache.get(query)
        if not cached_result:
            # Simulate processing time
            time.sleep(0.1)
            cache.set(query, {"result": "simulated"})
    second_run_time = time.perf_counter() - start_time
    
    print(f"First run (no cache): {first_run_time:.2f} s")
    print(f"Second run (with cache): {second_run_time:.2f} s")
    print(f"Speedup: {first_run_time / second_run_time:.2f}x")
    
    return {
        "first_run_time_s": first_run_time,
        "second_run_time_s": second_run_time,
        "speedup": first_run_time / second_run_time
    }

def main():
    results = benchmark_with_caching()
    
    # Save results
    output_file = Path("bench/results/caching_benchmark.json")
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to {output_file}")

if __name__ == "__main__":
    main()
