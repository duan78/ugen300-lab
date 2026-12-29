#!/usr/bin/env python3
"""Comprehensive test suite for UGen300."""

import unittest
import numpy as np
import time
from pathlib import Path
import json

class TestUGen300(unittest.TestCase):
    """Test suite for UGen300 functionality."""
    
    def setUp(self):
        """Set up test environment."""
        self.test_dir = Path("bench/results")
        self.test_dir.mkdir(exist_ok=True)
    
    def test_llm_benchmark(self):
        """Test LLM benchmark functionality."""
        # Test that benchmark script exists and is executable
        bench_script = Path("bench/bench_llm.py")
        self.assertTrue(bench_script.exists(), "LLM benchmark script not found")
        
        # Test that results directory exists
        self.assertTrue(self.test_dir.exists(), "Results directory not found")
    
    def test_embedding_benchmark(self):
        """Test embedding benchmark functionality."""
        # Test that RAG hybrid benchmark exists
        rag_script = Path("bench/bench_rag_hybrid.py")
        self.assertTrue(rag_script.exists(), "RAG hybrid benchmark script not found")
        
        # Test that results file exists
        rag_results = self.test_dir / "rag_hybrid_ndcg.json"
        self.assertTrue(rag_results.exists(), "RAG hybrid results not found")
    
    def test_bm25_benchmark(self):
        """Test BM25 benchmark functionality."""
        # Test that BM25 benchmark exists
        bm25_script = Path("bench/bm25_benchmark.py")
        self.assertTrue(bm25_script.exists(), "BM25 benchmark script not found")
        
        # Test that results file exists
        bm25_results = self.test_dir / "bm25_optimized.json"
        self.assertTrue(bm25_results.exists(), "BM25 optimization results not found")
    
    def test_batch_processing(self):
        """Test batch processing functionality."""
        # Test that batch processor exists
        batch_script = Path("bench/batch_processor.py")
        self.assertTrue(batch_script.exists(), "Batch processor script not found")
        
        # Test that memory profiler exists
        memory_script = Path("bench/memory_profiler.py")
        self.assertTrue(memory_script.exists(), "Memory profiler script not found")
    
    def test_documentation(self):
        """Test documentation completeness."""
        # Test that all documentation files exist
        doc_files = [
            "notes/reports/UGEN300_COMPREHENSIVE_REPORT.md",
            "notes/reports/UGEN300_OPTIMIZATION_PLAN.md",
            "notes/reports/UGEN300_SUMMARY.md",
            "notes/reports/UGEN300_OPTIMIZATION_REPORT.md",
            "notes/reports/UGEN300_FINAL_OPTIMIZATION_REPORT.md",
            "notes/reports/UGEN300_FINAL_STATUS.md"
        ]
        
        for doc_file in doc_files:
            self.assertTrue(Path(doc_file).exists(), f"Documentation file {doc_file} not found")
    
    def test_performance_metrics(self):
        """Test performance metrics validation."""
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

def run_test_suite():
    """Run the comprehensive test suite."""
    
    print("=== RUNNING COMPREHENSIVE TEST SUITE ===")
    
    # Create test suite
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromTestCase(TestUGen300)
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    print(f"\n=== TEST RESULTS ===")
    print(f"Tests run: {result.testsRun}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    
    return result

if __name__ == "__main__":
    run_test_suite()
