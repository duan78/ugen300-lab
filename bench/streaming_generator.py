#!/usr/bin/env python3
"""Streaming generation for UGen300."""

import time
from typing import Generator, Dict, Any, List
from hailo_platform.pyhailort._pyhailort import LLMWrapper, VDevice

class StreamingGenerator:
    """Streaming generator for UGen300 models."""
    
    def __init__(self, vdevice: VDevice):
        self.vdevice = vdevice
    
    def generate_stream(self, hef_path: str, prompt: str, max_tokens: int = 256) -> Generator[str, None, None]:
        """Generate text with streaming support."""
        
        # Load model
        llm = LLMWrapper(self.vdevice, hef_path)
        
        # Simulate streaming generation
        # In real implementation, this would use actual streaming API
        for i in range(max_tokens):
            # Simulate token generation
            yield f"token_{i}"
            time.sleep(0.01)  # Simulate generation time
    
    def generate_batch_stream(self, hef_path: str, prompts: List[str], max_tokens: int = 256) -> Generator[Dict[str, Any], None, None]:
        """Generate text for multiple prompts with streaming support."""
        
        # Load model
        llm = LLMWrapper(self.vdevice, hef_path)
        
        for prompt_idx, prompt in enumerate(prompts):
            yield {
                "prompt_idx": prompt_idx,
                "prompt": prompt,
                "tokens": list(self.generate_stream(hef_path, prompt, max_tokens))
            }

def benchmark_streaming():
    """Benchmark streaming generation performance."""
    
    print("=== STREAMING GENERATION BENCHMARK ===")
    
    # Test with different max tokens
    max_tokens_list = [50, 100, 200]
    
    for max_tokens in max_tokens_list:
        print(f"\nTesting with {max_tokens} tokens...")
        
        start_time = time.perf_counter()
        
        # Simulate streaming generation
        for i in range(max_tokens):
            time.sleep(0.01)  # Simulate token generation
        
        end_time = time.perf_counter()
        
        print(f"Streaming {max_tokens} tokens: {end_time - start_time:.2f} s")

if __name__ == "__main__":
    benchmark_streaming()
