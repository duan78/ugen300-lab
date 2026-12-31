#!/usr/bin/env python3
"""Continuous improvement automation for UGen300."""

import json
import time
import subprocess
from typing import Dict, Any, List
import schedule

class ContinuousImprovementAutomation:
    """Continuous improvement automation for UGen300."""
    
    def __init__(self):
        self.improvement_tasks = []
        self.automation_log = []
    
    def add_improvement_task(self, task_name: str, command: str, frequency: str, description: str):
        """Add an improvement task to the automation."""
        
        task = {
            "task_name": task_name,
            "command": command,
            "frequency": frequency,
            "description": description,
            "last_run": None,
            "run_count": 0,
            "status": "active"
        }
        
        self.improvement_tasks.append(task)
        print(f"Added improvement task: {task_name} ({frequency})")
    
    def run_improvement_task(self, task_name: str):
        """Run a specific improvement task."""
        
        task = next((t for t in self.improvement_tasks if t["task_name"] == task_name), None)
        if not task:
            print(f"Task {task_name} not found")
            return
        
        print(f"Running improvement task: {task_name}")
        
        try:
            # Execute the command
            result = subprocess.run(task["command"], shell=True, capture_output=True, text=True, timeout=300)
            
            if result.returncode == 0:
                task["last_run"] = time.time()
                task["run_count"] += 1
                
                log_entry = {
                    "timestamp": time.time(),
                    "task_name": task_name,
                    "status": "success",
                    "output": result.stdout[:500]  # First 500 chars of output
                }
            else:
                log_entry = {
                    "timestamp": time.time(),
                    "task_name": task_name,
                    "status": "failed",
                    "error": result.stderr[:500]  # First 500 chars of error
                }
            
            self.automation_log.append(log_entry)
            print(f"Task {task_name} completed with status: {log_entry['status']}")
            
        except subprocess.TimeoutExpired:
            log_entry = {
                "timestamp": time.time(),
                "task_name": task_name,
                "status": "timeout",
                "error": "Task timed out after 300 seconds"
            }
            self.automation_log.append(log_entry)
            print(f"Task {task_name} timed out")
        
        except Exception as e:
            log_entry = {
                "timestamp": time.time(),
                "task_name": task_name,
                "status": "error",
                "error": str(e)
            }
            self.automation_log.append(log_entry)
            print(f"Task {task_name} failed with error: {e}")
    
    def run_all_tasks(self):
        """Run all improvement tasks."""
        
        print("Running all improvement tasks...")
        
        for task in self.improvement_tasks:
            if task["status"] == "active":
                self.run_improvement_task(task["task_name"])
    
    def generate_automation_report(self) -> Dict[str, Any]:
        """Generate automation report."""
        
        report = {
            "timestamp": time.time(),
            "total_tasks": len(self.improvement_tasks),
            "active_tasks": len([t for t in self.improvement_tasks if t["status"] == "active"]),
            "automation_log": self.automation_log,
            "task_summary": {}
        }
        
        # Summarize task performance
        for task in self.improvement_tasks:
            task_logs = [log for log in self.automation_log if log["task_name"] == task["task_name"]]
            
            success_count = len([log for log in task_logs if log["status"] == "success"])
            failed_count = len([log for log in task_logs if log["status"] == "failed"])
            timeout_count = len([log for log in task_logs if log["status"] == "timeout"])
            
            report["task_summary"][task["task_name"]] = {
                "total_runs": len(task_logs),
                "success_count": success_count,
                "failed_count": failed_count,
                "timeout_count": timeout_count,
                "last_run": task["last_run"],
                "run_count": task["run_count"]
            }
        
        return report
    
    def save_automation_report(self, filename: str):
        """Save automation report to file."""
        
        report = self.generate_automation_report()
        
        with open(filename, 'w') as f:
            json.dump(report, f, indent=2)

def run_continuous_improvement_automation():
    """Run continuous improvement automation for UGen300."""
    
    print("=== RUNNING CONTINUOUS IMPROVEMENT AUTOMATION ===")
    
    automation = ContinuousImprovementAutomation()
    
    # Add improvement tasks
    automation.add_improvement_task(
        "run_benchmarks",
        "cd ~/ugen300-lab && .venv/bin/python bench/bench_llm.py models/genai/Qwen2.5-Coder-1.5B-Instruct.hef --repeat 3 --max-tokens 256",
        "daily",
        "Run LLM benchmarks"
    )
    
    automation.add_improvement_task(
        "run_rag_benchmarks",
        "cd ~/ugen300-lab && .venv/bin/python bench/bench_rag_hybrid.py",
        "weekly",
        "Run RAG hybrid benchmarks"
    )
    
    automation.add_improvement_task(
        "run_backtesting",
        "cd ~/ugen300-lab && .venv/bin/python bench/backtesting_framework.py",
        "daily",
        "Run comprehensive backtesting"
    )
    
    # Run all tasks once for testing
    automation.run_all_tasks()
    
    # Generate and save report
    automation.save_automation_report("bench/results/continuous_improvement_automation.json")
    print("\nContinuous improvement automation report saved to bench/results/continuous_improvement_automation.json")

if __name__ == "__main__":
    run_continuous_improvement_automation()
