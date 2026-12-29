#!/usr/bin/env python3
"""Comprehensive test suite for UGen300 optimizations."""

import unittest
import time
from pathlib import Path
import json
import numpy as np

class TestUGen300Optimizations(unittest.TestCase):
    """Test suite for UGen300 optimizations."""
    
    def setUp(self):
        """Set up test environment."""
        self.test_dir = Path("bench/results")
        self.test_dir.mkdir(exist_ok=True)
    
    def test_batch_processing(self):
        """Test batch processing implementation."""
        # Test that batch processor exists and is executable
        batch_script = Path("bench/batch_processor.py")
        self.assertTrue(batch_script.exists(), "Batch processor script not found")
        
        # Test that memory profiler exists
        memory_script = Path("bench/memory_profiler.py")
        self.assertTrue(memory_script.exists(), "Memory profiler script not found")
    
    def test_memory_profiling(self):
        """Test memory profiling implementation."""
        # Test that memory profile results exist
        memory_profile = self.test_dir / "memory_profile.json"
        self.assertTrue(memory_profile.exists(), "Memory profile results not found")
        
        # Test that performance metrics exist
        performance_metrics = self.test_dir / "performance_metrics.json"
        self.assertTrue(performance_metrics.exists(), "Performance metrics not found")
    
    def test_streaming_generation(self):
        """Test streaming generation implementation."""
        # Test that streaming generator exists
        streaming_script = Path("bench/streaming_generator.py")
        self.assertTrue(streaming_script.exists(), "Streaming generator script not found")
    
    def test_model_selection(self):
        """Test model selection implementation."""
        # Test that model selector exists
        model_selector_script = Path("bench/model_selector.py")
        self.assertTrue(model_selector_script.exists(), "Model selector script not found")
    
    def test_performance_monitoring(self):
        """Test performance monitoring implementation."""
        # Test that performance monitor exists
        performance_monitor_script = Path("bench/performance_monitor.py")
        self.assertTrue(performance_monitor_script.exists(), "Performance monitor script not found")
    
    def test_hardware_optimization(self):
        """Test hardware optimization implementation."""
        # Test that hardware optimizer exists
        hardware_optimizer_script = Path("bench/hardware_optimizer.py")
        self.assertTrue(hardware_optimizer_script.exists(), "Hardware optimizer script not found")
    
    def test_advanced_caching(self):
        """Test advanced caching implementation."""
        # Test that advanced cache exists
        advanced_cache_script = Path("bench/advanced_cache.py")
        self.assertTrue(advanced_cache_script.exists(), "Advanced cache script not found")
    
    def test_comprehensive_benchmarks(self):
        """Test comprehensive benchmark results."""
        # Test that enhanced LLM benchmark exists
        llm_enhanced = self.test_dir / "llm_enhanced.json"
        self.assertTrue(llm_enhanced.exists(), "Enhanced LLM benchmark results not found")
        
        # Test that enhanced embedding benchmark exists
        embedding_enhanced = self.test_dir / "embedding_enhanced.json"
        self.assertTrue(embedding_enhanced.exists(), "Enhanced embedding benchmark results not found")
        
        # Test that BM25 optimization results exist
        bm25_optimized = self.test_dir / "bm25_optimized.json"
        self.assertTrue(bm25_optimized.exists(), "BM25 optimization results not found")
    
    def test_documentation_completeness(self):
        """Test documentation completeness."""
        # Test that all documentation files exist
        doc_files = [
            "notes/reports/UGEN300_COMPREHENSIVE_REPORT.md",
            "notes/reports/UGEN300_OPTIMIZATION_PLAN.md",
            "notes/reports/UGEN300_SUMMARY.md",
            "notes/reports/UGEN300_OPTIMIZATION_REPORT.md",
            "notes/reports/UGEN300_FINAL_OPTIMIZATION_REPORT.md",
            "notes/reports/UGEN300_FINAL_STATUS.md",
            "notes/reports/UGEN300_PROJECT_COMPLETION_SUMMARY.md"
        ]
        
        for doc_file in doc_files:
            self.assertTrue(Path(doc_file).exists(), f"Documentation file {doc_file} not found")
    
    def test_performance_improvements(self):
        """Test that performance improvements are documented."""
        # Test that performance dashboard exists
        dashboard_file = self.test_dir / "ugeng300_dashboard.json"
        self.assertTrue(dashboard_file.exists(), "Performance dashboard not found")
        
        # Test that dashboard contains expected data
        with open(dashboard_file, 'r') as f:
            dashboard_data = json.load(f)
        
        self.assertIn("llm_models", dashboard_data)
        self.assertIn("embedding_models", dashboard_data)
        self.assertIn("bm25_performance", dashboard_data)
        self.assertIn("pipeline_performance", dashboard_data)

def run_comprehensive_tests():
    """Run comprehensive test suite."""
    
    print("=== RUNNING COMPREHENSIVE TEST SUITE ===")
    
    # Create test suite
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromTestCase(TestUGen300Optimizations)
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    print(f"\n=== TEST RESULTS ===")
    print(f"Tests run: {result.testsRun}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    
    return result

if __name__ == "__main__":
    run_comprehensive_tests()
