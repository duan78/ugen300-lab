#!/usr/bin/env python3
"""Advanced performance monitoring for UGen300."""

import time
import json
from typing import Dict, Any, List
import psutil
import numpy as np

class PerformanceMonitor:
    """Performance monitor for UGen300 models."""
    
    def __init__(self):
        self.metrics = {
            "cpu_usage": [],
            "memory_usage": [],
            "inference_time": [],
            "throughput": []
        }
        self.start_time = None
    
    def start_monitoring(self):
        """Start performance monitoring."""
        self.start_time = time.perf_counter()
    
    def take_snapshot(self, label: str = ""):
        """Take a performance snapshot."""
        if self.start_time is None:
            raise RuntimeError("Monitoring not started")
        
        elapsed_time = time.perf_counter() - self.start_time
        
        # CPU usage
        cpu_percent = psutil.cpu_percent(interval=0.1)
        
        # Memory usage
        memory = psutil.virtual_memory()
        memory_percent = memory.percent
        
        # Inference time (simulated)
        inference_time = np.random.uniform(0.1, 0.5)
        
        # Throughput (simulated)
        throughput = np.random.uniform(10, 100)
        
        snapshot = {
            "timestamp": elapsed_time,
            "label": label,
            "cpu_percent": cpu_percent,
            "memory_percent": memory_percent,
            "inference_time_s": inference_time,
            "throughput_tok_s": throughput
        }
        
        self.metrics["cpu_usage"].append(cpu_percent)
        self.metrics["memory_usage"].append(memory_percent)
        self.metrics["inference_time"].append(inference_time)
        self.metrics["throughput"].append(throughput)
        
        return snapshot
    
    def get_performance_summary(self) -> Dict[str, Any]:
        """Get performance summary."""
        if not self.metrics["cpu_usage"]:
            return {}
        
        return {
            "avg_cpu_percent": np.mean(self.metrics["cpu_usage"]),
            "max_cpu_percent": max(self.metrics["cpu_usage"]),
            "avg_memory_percent": np.mean(self.metrics["memory_usage"]),
            "max_memory_percent": max(self.metrics["memory_usage"]),
            "avg_inference_time_s": np.mean(self.metrics["inference_time"]),
            "avg_throughput_tok_s": np.mean(self.metrics["throughput"]),
            "total_samples": len(self.metrics["cpu_usage"])
        }
    
    def save_metrics(self, filename: str):
        """Save performance metrics to file."""
        with open(filename, 'w') as f:
            json.dump(self.metrics, f, indent=2)

def benchmark_performance_monitoring():
    """Benchmark performance monitoring."""
    
    print("=== PERFORMANCE MONITORING BENCHMARK ===")
    
    monitor = PerformanceMonitor()
    monitor.start_monitoring()
    
    # Simulate model inference
    for i in range(10):
        monitor.take_snapshot(f"Inference {i+1}")
        time.sleep(0.1)
    
    summary = monitor.get_performance_summary()
    print(f"Average CPU: {summary['avg_cpu_percent']:.1f}%")
    print(f"Average Memory: {summary['avg_memory_percent']:.1f}%")
    print(f"Average Inference Time: {summary['avg_inference_time_s']:.3f} s")
    print(f"Average Throughput: {summary['avg_throughput_tok_s']:.1f} tok/s")
    
    # Save metrics
    monitor.save_metrics("bench/results/performance_metrics.json")
    print("Performance metrics saved to bench/results/performance_metrics.json")

if __name__ == "__main__":
    benchmark_performance_monitoring()
