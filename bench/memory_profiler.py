#!/usr/bin/env python3
"""Memory profiling for UGen300 benchmarks."""

import time
import psutil
import numpy as np
from typing import Dict, Any, List
import json

class MemoryProfiler:
    """Memory profiler for UGen300 models."""
    
    def __init__(self):
        self.process = psutil.Process()
        self.memory_samples = []
        self.start_time = None
    
    def start_profiling(self):
        """Start memory profiling."""
        self.start_time = time.perf_counter()
        self.memory_samples = []
    
    def take_sample(self, label: str = ""):
        """Take a memory sample."""
        if self.start_time is None:
            raise RuntimeError("Profiling not started")
        
        elapsed_time = time.perf_counter() - self.start_time
        memory_info = self.process.memory_info()
        
        sample = {
            "time_s": elapsed_time,
            "label": label,
            "rss_mb": memory_info.rss / 1024 / 1024,
            "vms_mb": memory_info.vms / 1024 / 1024,
            "shared_mb": memory_info.shared / 1024 / 1024,
            "text_mb": memory_info.text / 1024 / 1024,
            "lib_mb": memory_info.lib / 1024 / 1024,
            "data_mb": memory_info.data / 1024 / 1024,
            "dirty_mb": memory_info.dirty / 1024 / 1024
        }
        
        self.memory_samples.append(sample)
        return sample
    
    def get_peak_memory(self) -> Dict[str, float]:
        """Get peak memory usage."""
        if not self.memory_samples:
            return {}
        
        peak_rss = max(sample["rss_mb"] for sample in self.memory_samples)
        peak_vms = max(sample["vms_mb"] for sample in self.memory_samples)
        
        return {
            "peak_rss_mb": peak_rss,
            "peak_vms_mb": peak_vms,
            "total_samples": len(self.memory_samples)
        }
    
    def get_memory_timeline(self) -> List[Dict[str, Any]]:
        """Get memory usage timeline."""
        return self.memory_samples
    
    def save_profile(self, filename: str):
        """Save memory profile to file."""
        profile_data = {
            "peak_memory": self.get_peak_memory(),
            "timeline": self.get_memory_timeline()
        }
        
        with open(filename, 'w') as f:
            json.dump(profile_data, f, indent=2)

def benchmark_memory_profiling():
    """Benchmark memory profiling performance."""
    
    print("=== MEMORY PROFILING BENCHMARK ===")
    
    profiler = MemoryProfiler()
    profiler.start_profiling()
    
    # Simulate model loading and inference
    for i in range(10):
        # Simulate model loading
        time.sleep(0.1)
        profiler.take_sample(f"Model load {i+1}")
        
        # Simulate inference
        time.sleep(0.05)
        profiler.take_sample(f"Inference {i+1}")
    
    peak_memory = profiler.get_peak_memory()
    print(f"Peak RSS: {peak_memory['peak_rss_mb']:.2f} MB")
    print(f"Peak VMS: {peak_memory['peak_vms_mb']:.2f} MB")
    
    # Save profile
    profiler.save_profile("bench/results/memory_profile.json")
    print("Memory profile saved to bench/results/memory_profile.json")

if __name__ == "__main__":
    benchmark_memory_profiling()
