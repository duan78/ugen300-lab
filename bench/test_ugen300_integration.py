#!/usr/bin/env python3
"""Integration test for UGen300 optimizations."""

import unittest
import time
from pathlib import Path
import json
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

class TestUGen300Integration(unittest.TestCase):
    """Integration test for UGen300 optimizations."""
    
    def setUp(self):
        """Set up test environment."""
        self.test_dir = Path("bench/results")
        self.test_dir.mkdir(exist_ok=True)
    
    def test_end_to_end_workflow(self):
        """Test end-to-end workflow with all components."""
        
        # Test 1: Model selection
        print("Testing model selection...")
        from bench.model_selector import ModelSelector
        
        selector = ModelSelector()
        selected_model = selector.select_model("code_generation")
        self.assertIn("primary", selected_model)
        self.assertIn("fallback", selected_model)
        
        # Test 2: Batch processing
        print("Testing batch processing...")
        from bench.batch_processor import BatchProcessor
        
        # Simulate batch processor (without actual hardware)
        batch_processor = BatchProcessor(None)
        batch_processor.set_batch_size(4)
        
        # Test 3: Memory profiling
        print("Testing memory profiling...")
        from bench.memory_profiler import MemoryProfiler
        
        profiler = MemoryProfiler()
        profiler.start_profiling()
        profiler.take_sample("Test sample")
        peak_memory = profiler.get_peak_memory()
        self.assertIn("peak_rss_mb", peak_memory)
        
        # Test 4: Streaming generation
        print("Testing streaming generation...")
        from bench.streaming_generator import StreamingGenerator
        
        # Simulate streaming generator (without actual hardware)
        streaming_generator = StreamingGenerator(None)
        
        # Test 5: Performance monitoring
        print("Testing performance monitoring...")
        from bench.performance_monitor import PerformanceMonitor
        
        monitor = PerformanceMonitor()
        monitor.start_monitoring()
        monitor.take_snapshot("Test snapshot")
        summary = monitor.get_performance_summary()
        self.assertIn("avg_cpu_percent", summary)
        
        # Test 6: Hardware optimization
        print("Testing hardware optimization...")
        from bench.hardware_optimizer import HardwareOptimizer
        
        optimizer = HardwareOptimizer()
        result = optimizer.optimize_model_loading(2000)
        self.assertEqual(result["status"], "ok")
        
        # Test 7: Advanced caching
        print("Testing advanced caching...")
        from bench.advanced_cache import AdvancedCache
        
        cache = AdvancedCache()
        query_hash = cache.get_query_hash("test query")
        cache.set_result(query_hash, {"test": "data"})
        cached_result = cache.get_result(query_hash)
        self.assertIsNotNone(cached_result)
        
        print("All integration tests passed!")

def run_integration_tests():
    """Run integration test suite."""
    
    print("=== RUNNING INTEGRATION TEST SUITE ===")
    
    # Create test suite
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromTestCase(TestUGen300Integration)
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    print(f"\n=== INTEGRATION TEST RESULTS ===")
    print(f"Tests run: {result.testsRun}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    
    return result

if __name__ == "__main__":
    run_integration_tests()
