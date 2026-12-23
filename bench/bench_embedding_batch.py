
import numpy as np
import time
import json
import sys
from pathlib import Path
from typing import List, Dict, Any

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

import bench_common as bc

def bench_embedding_batch(hef_path, batch_sizes=[1, 2, 4, 8, 16], num_samples=20):
    """
    Benchmark embedding with different batch sizes to measure optimization impact.
    
    Args:
        hef_path: Path to HEF model file
        batch_sizes: List of batch sizes to test
        num_samples: Number of samples to process
    """
    print(f"=== EMBEDDING BATCH PROCESSING BENCHMARK ===")
    print(f"Model: {hef_path}")
    print(f"Batch sizes: {batch_sizes}")
    print(f"Samples: {num_samples}")
    print("")
    
    results = {}
    
    # Initialize VDevice using bench_common
    vdevice = bc.get_vdevice()
    
    for batch_size in batch_sizes:
        print(f"Testing batch size {batch_size}...")
        
        try:
            # Load embedding model
            from hailo_platform.genai import LLM
            model = LLM(vdevice, hef_path)
            
            # Generate batch of samples
            samples = []
            for i in range(num_samples):
                text = f"This is sample {i} for embedding testing."
                samples.append(text)
            
            # Process in batches
            batches = [samples[i:i+batch_size] for i in range(0, len(samples), batch_size)]
            
            # Time the batch processing
            start_time = time.time()
            
            for batch in batches:
                for sample in batch:
                    model.generate(sample)
                model.clear_context()
            
            end_time = time.time()
            
            total_time = end_time - start_time
            throughput = num_samples / total_time
            
            print(f"  Batch {batch_size}: {total_time:.2f}s total time")
            print(f"  Throughput: {throughput:.2f} samples/second")
            
            results[batch_size] = {
                "time_s": total_time,
                "throughput_samples_s": throughput,
                "num_batches": len(batches)
            }
            
            # Clean up
            model.release()
            
        except Exception as e:
            print(f"  Error with batch {batch_size}: {e}")
            results[batch_size] = {"error": str(e)}
    
    return results

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python bench_embedding_batch.py <hef_path> [batch_sizes...]")
        sys.exit(1)
    
    hef_path = sys.argv[1]
    batch_sizes = [1, 2, 4, 8, 16]
    if len(sys.argv) > 2:
        batch_sizes = [int(x) for x in sys.argv[2:]]
    
    results = bench_embedding_batch(hef_path, batch_sizes)
    
    # Save results
    output_file = f"embedding_batch_results_{Path(hef_path).stem}.json"
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"Results saved to {output_file}")
