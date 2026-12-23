
import numpy as np
import time
import json
import sys
from pathlib import Path
from typing import List, Dict, Any

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

import bench_common as bc

def bench_llm_batch(hef_path, batch_sizes=[1, 2, 4, 8], max_tokens=256, repeat=2):
    """
    Benchmark LLM with different batch sizes to measure optimization impact.
    
    Args:
        hef_path: Path to HEF model file
        batch_sizes: List of batch sizes to test
        max_tokens: Maximum tokens to generate
        repeat: Number of repetitions per test
    """
    print(f"=== LLM BATCH PROCESSING BENCHMARK ===")
    print(f"Model: {hef_path}")
    print(f"Batch sizes: {batch_sizes}")
    print(f"Max tokens: {max_tokens}")
    print(f"Repeat: {repeat}")
    print("")
    
    results = {}
    
    # Initialize VDevice using bench_common
    vdevice = bc.get_vdevice()
    
    for batch_size in batch_sizes:
        print(f"Testing batch size {batch_size}...")
        
        try:
            # Load LLM with batch configuration
            from hailo_platform.genai import LLM
            llm = LLM(vdevice, hef_path)
            
            # Generate batch of prompts
            prompts = []
            for i in range(batch_size):
                prompt = f"Write a short poem about artificial intelligence (batch {i})."
                prompts.append(prompt)
            
            # Time the batch generation
            start_time = time.time()
            
            for i in range(repeat):
                for prompt in prompts:
                    llm.generate(prompt, max_generated_tokens=max_tokens)
                llm.clear_context()
            
            end_time = time.time()
            
            total_time = end_time - start_time
            avg_time_per_batch = total_time / repeat
            
            print(f"  Batch {batch_size}: {avg_time_per_batch:.2f}s average time")
            print(f"  Throughput: {batch_size / avg_time_per_batch:.2f} samples/second")
            
            results[batch_size] = {
                "time_s": avg_time_per_batch,
                "throughput_samples_s": batch_size / avg_time_per_batch,
                "total_time_s": total_time
            }
            
            # Clean up
            llm.release()
            
        except Exception as e:
            print(f"  Error with batch {batch_size}: {e}")
            results[batch_size] = {"error": str(e)}
    
    return results

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python bench_llm_batch.py <hef_path> [batch_sizes...]")
        sys.exit(1)
    
    hef_path = sys.argv[1]
    batch_sizes = [1, 2, 4, 8]
    if len(sys.argv) > 2:
        batch_sizes = [int(x) for x in sys.argv[2:]]
    
    results = bench_llm_batch(hef_path, batch_sizes)
    
    # Save results
    output_file = f"llm_batch_results_{Path(hef_path).stem}.json"
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"Results saved to {output_file}")
