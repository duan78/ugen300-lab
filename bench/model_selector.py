#!/usr/bin/env python3
"""Model selection logic for UGen300."""

from typing import Dict, Any, List
import json

class ModelSelector:
    """Model selector for UGen300 based on task type."""
    
    def __init__(self):
        self.model_registry = {
            "code_generation": {
                "primary": "Qwen2.5-Coder-1.5B-Instruct.hef",
                "fallback": "Qwen2.5-1.5B-Instruct.hef",
                "reason": "Best prefill speed for code tasks"
            },
            "general_chat": {
                "primary": "Llama3.2-1B-Instruct.hef",
                "fallback": "Qwen2-1.5B-Instruct.hef",
                "reason": "Best decode speed for conversational apps"
            },
            "function_calling": {
                "primary": "Qwen2-1.5B-Instruct-Function-Calling-v1.hef",
                "fallback": "Qwen2.5-1.5B-Instruct.hef",
                "reason": "Optimized for function calling"
            },
            "reasoning": {
                "primary": "DeepSeek-R1-Distill-Qwen-1.5B.hef",
                "fallback": "Qwen3-1.7B-Instruct.hef",
                "reason": "Best for reasoning tasks"
            },
            "multilingual": {
                "primary": "Gemma4-E2B-Instruct.hef",
                "fallback": "Qwen2.5-1.5B-Instruct.hef",
                "reason": "Good multilingual support"
            }
        }
    
    def select_model(self, task_type: str) -> Dict[str, Any]:
        """Select model based on task type."""
        
        if task_type not in self.model_registry:
            # Default to general chat model
            return self.model_registry["general_chat"]
        
        return self.model_registry[task_type]
    
    def get_model_performance(self, model_name: str) -> Dict[str, Any]:
        """Get performance metrics for a model."""
        
        # Load performance data from dashboard
        try:
            with open("bench/results/ugeng300_dashboard.json", 'r') as f:
                dashboard_data = json.load(f)
            
            if model_name in dashboard_data["llm_models"]:
                return dashboard_data["llm_models"][model_name]
        except Exception:
            pass
        
        return {}
    
    def get_optimal_model(self, task_type: str, performance_requirements: Dict[str, Any]) -> str:
        """Get optimal model based on task type and performance requirements."""
        
        selection = self.select_model(task_type)
        primary_model = selection["primary"]
        
        # Check if primary model meets performance requirements
        performance = self.get_model_performance(primary_model)
        
        if performance_requirements.get("min_decode_speed", 0) > performance.get("performance", {}).get("short", {}).get("decode_tok_s", 0):
            # Fallback to secondary model
            return selection["fallback"]
        
        return primary_model

def benchmark_model_selection():
    """Benchmark model selection logic."""
    
    print("=== MODEL SELECTION BENCHMARK ===")
    
    selector = ModelSelector()
    
    task_types = ["code_generation", "general_chat", "function_calling", "reasoning", "multilingual"]
    
    for task_type in task_types:
        selection = selector.select_model(task_type)
        print(f"{task_type}: {selection['primary']} ({selection['reason']})")

if __name__ == "__main__":
    benchmark_model_selection()
