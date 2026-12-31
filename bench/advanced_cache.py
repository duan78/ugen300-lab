#!/usr/bin/env python3
"""Advanced caching for UGen300 with model reuse."""

import json
import time
from pathlib import Path
from typing import Dict, Any, Optional, List
import hashlib
import pickle

class AdvancedCache:
    """Advanced cache for UGen300 models and results."""
    
    def __init__(self, cache_dir: str = "bench/results/cache", max_size_mb: int = 100):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)
        self.max_size_mb = max_size_mb
        self.model_cache = {}
        self.result_cache = {}
        self.load_cache()
    
    def load_cache(self):
        """Load cache from disk."""
        model_cache_file = self.cache_dir / "model_cache.pkl"
        result_cache_file = self.cache_dir / "result_cache.pkl"
        
        if model_cache_file.exists():
            try:
                with open(model_cache_file, 'rb') as f:
                    self.model_cache = pickle.load(f)
            except Exception:
                self.model_cache = {}
        
        if result_cache_file.exists():
            try:
                with open(result_cache_file, 'rb') as f:
                    self.result_cache = pickle.load(f)
            except Exception:
                self.result_cache = {}
    
    def save_cache(self):
        """Save cache to disk."""
        model_cache_file = self.cache_dir / "model_cache.pkl"
        result_cache_file = self.cache_dir / "result_cache.pkl"
        
        with open(model_cache_file, 'wb') as f:
            pickle.dump(self.model_cache, f)
        
        with open(result_cache_file, 'wb') as f:
            pickle.dump(self.result_cache, f)
    
    def get_model(self, model_path: str) -> Optional[Any]:
        """Get cached model."""
        return self.model_cache.get(model_path)
    
    def set_model(self, model_path: str, model: Any):
        """Cache a model."""
        self.model_cache[model_path] = model
        self.save_cache()
    
    def get_result(self, query_hash: str) -> Optional[Dict[str, Any]]:
        """Get cached result."""
        return self.result_cache.get(query_hash)
    
    def set_result(self, query_hash: str, result: Dict[str, Any]):
        """Cache a result."""
        self.result_cache[query_hash] = {
            "result": result,
            "timestamp": time.time()
        }
        self.save_cache()
    
    def get_query_hash(self, query: str) -> str:
        """Get hash for query."""
        return hashlib.md5(query.encode()).hexdigest()
    
    def cleanup_cache(self):
        """Clean up cache if it exceeds size limit."""
        # Simple cleanup - remove oldest entries
        if len(self.result_cache) > 100:
            # Remove oldest 20% of entries
            sorted_keys = sorted(self.result_cache.keys(), 
                               key=lambda k: self.result_cache[k]["timestamp"])
            keys_to_remove = sorted_keys[:len(sorted_keys) // 5]
            for key in keys_to_remove:
                del self.result_cache[key]
        
        self.save_cache()

def benchmark_advanced_caching():
    """Benchmark advanced caching performance."""
    
    print("=== ADVANCED CACHING BENCHMARK ===")
    
    cache = AdvancedCache()
    
    # Test model caching
    start_time = time.perf_counter()
    
    # Simulate model loading (first time)
    model_path = "models/genai/Qwen2.5-Coder-1.5B-Instruct.hef"
    model = "simulated_model"  # In real implementation, this would be the actual model
    cache.set_model(model_path, model)
    
    first_load_time = time.perf_counter() - start_time
    
    # Test model caching (second time)
    start_time = time.perf_counter()
    cached_model = cache.get_model(model_path)
    second_load_time = time.perf_counter() - start_time
    
    print(f"First load time: {first_load_time:.4f} s")
    print(f"Second load time (cached): {second_load_time:.4f} s")
    print(f"Speedup: {first_load_time / second_load_time:.2f}x")
    
    # Test result caching
    start_time = time.perf_counter()
    
    # Simulate query processing (first time)
    query = "Comment fonctionne le module UGen300 ?"
    query_hash = cache.get_query_hash(query)
    result = {"answer": "simulated_answer"}
    cache.set_result(query_hash, result)
    
    first_query_time = time.perf_counter() - start_time
    
    # Test result caching (second time)
    start_time = time.perf_counter()
    cached_result = cache.get_result(query_hash)
    second_query_time = time.perf_counter() - start_time
    
    print(f"First query time: {first_query_time:.4f} s")
    print(f"Second query time (cached): {second_query_time:.4f} s")
    print(f"Speedup: {first_query_time / second_query_time:.2f}x")

if __name__ == "__main__":
    benchmark_advanced_caching()
