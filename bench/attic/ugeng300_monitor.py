#!/usr/bin/env python3
"""
UGen300 Real-Time Monitoring Dashboard
Provides real-time monitoring of UGen300 performance and status
"""

import json
import time
import os
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List
import threading

class UGen300Monitor:
    """Real-time monitoring for UGen300 module"""
    
    def __init__(self):
        self.project_dir = Path("/home/mini/ugen300-lab")
        self.results_dir = self.project_dir / "bench" / "results"
        self.status_file = self.results_dir / "monitoring_status.json"
        self.monitoring_active = False
        self.monitor_thread = None
    
    def check_module_status(self) -> Dict[str, Any]:
        """Check current module status"""
        status = {
            "timestamp": datetime.now().isoformat(),
            "module_connected": False,
            "usb_device": None,
            "available_models": [],
            "recent_benchmarks": []
        }
        
        try:
            # Check USB device
            result = subprocess.run(
                ["lsusb", "-d", "1b6f:0b05"],
                capture_output=True,
                text=True,
                timeout=5
            )
            
            if result.returncode == 0 and result.stdout:
                status["module_connected"] = True
                status["usb_device"] = result.stdout.strip()
            
            # Check available models
            models_dir = self.project_dir / "models" / "genai"
            if models_dir.exists():
                hefs = list(models_dir.glob("*.hef"))
                status["available_models"] = [h.name for h in hefs]
            
            # Check recent benchmark results
            recent_files = sorted(self.results_dir.glob("*.json"), key=os.path.getmtime, reverse=True)[:10]
            status["recent_benchmarks"] = [f.name for f in recent_files]
            
        except Exception as e:
            status["error"] = str(e)
        
        return status
    
    def get_benchmark_summary(self) -> Dict[str, Any]:
        """Get summary of recent benchmark results"""
        summary = {
            "timestamp": datetime.now().isoformat(),
            "llm_models_tested": 0,
            "rag_methods_tested": 0,
            "stt_models_tested": 0,
            "best_performance": {}
        }
        
        try:
            # Count LLM models
            llm_files = list(self.results_dir.glob("llm_*.json"))
            summary["llm_models_tested"] = len(llm_files)
            
            # Count RAG methods
            rag_files = list(self.results_dir.glob("*rag*.json"))
            summary["rag_methods_tested"] = len(rag_files)
            
            # Count STT models
            stt_files = list(self.results_dir.glob("*stt*.json")) + list(self.results_dir.glob("*vad*.json"))
            summary["stt_models_tested"] = len(stt_files)
            
        except Exception as e:
            summary["error"] = str(e)
        
        return summary
    
    def start_monitoring(self, interval_seconds: int = 30):
        """Start continuous monitoring"""
        if self.monitoring_active:
            return
        
        self.monitoring_active = True
        self.monitor_thread = threading.Thread(target=self._monitoring_loop, args=(interval_seconds,), daemon=True)
        self.monitor_thread.start()
        print(f"Monitoring started with {interval_seconds}s interval")
    
    def stop_monitoring(self):
        """Stop continuous monitoring"""
        self.monitoring_active = False
        if self.monitor_thread:
            self.monitor_thread.join()
        print("Monitoring stopped")
    
    def _monitoring_loop(self, interval_seconds: int):
        """Monitoring loop"""
        while self.monitoring_active:
            status = self.check_module_status()
            summary = self.get_benchmark_summary()
            
            # Save status
            with open(self.status_file, 'w') as f:
                json.dump({
                    "module_status": status,
                    "benchmark_summary": summary,
                    "monitoring_active": self.monitoring_active
                }, f, indent=2)
            
            time.sleep(interval_seconds)
    
    def generate_dashboard_html(self) -> str:
        """Generate HTML dashboard"""
        
        status = self.check_module_status()
        summary = self.get_benchmark_summary()
        
        html = f"""
<!DOCTYPE html>
<html>
<head>
    <title>UGen300 Monitoring Dashboard</title>
    <meta charset="utf-8">
    <style>
        body {{ font-family: Arial, sans-serif; margin: 20px; }}
        .status-card {{ background: #f5f5f5; padding: 15px; margin: 10px 0; border-radius: 5px; }}
        .status-ok {{ background: #d4edda; }}
        .status-error {{ background: #f8d7da; }}
        .metric {{ display: inline-block; margin: 5px 10px; }}
        .metric-value {{ font-weight: bold; font-size: 1.2em; }}
        table {{ border-collapse: collapse; width: 100%; }}
        th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
        th {{ background-color: #f2f2f2; }}
    </style>
</head>
<body>
    <h1>UGen300 Monitoring Dashboard</h1>
    <p>Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
    
    <div class="status-card {'status-ok' if status.get('module_connected') else 'status-error'}">
        <h2>Module Status</h2>
        <p><strong>Connected:</strong> {'Yes' if status.get('module_connected') else 'No'}</p>
        <p><strong>USB Device:</strong> {status.get('usb_device', 'N/A')}</p>
        <p><strong>Available Models:</strong> {len(status.get('available_models', []))}</p>
    </div>
    
    <div class="status-card">
        <h2>Benchmark Summary</h2>
        <div class="metric">
            <span>LLM Models Tested:</span>
            <span class="metric-value">{summary.get('llm_models_tested', 0)}</span>
        </div>
        <div class="metric">
            <span>RAG Methods Tested:</span>
            <span class="metric-value">{summary.get('rag_methods_tested', 0)}</span>
        </div>
        <div class="metric">
            <span>STT Models Tested:</span>
            <span class="metric-value">{summary.get('stt_models_tested', 0)}</span>
        </div>
    </div>
    
    <div class="status-card">
        <h2>Recent Benchmarks</h2>
        <ul>
            {"".join(f"<li>{f}</li>" for f in status.get('recent_benchmarks', []))}
        </ul>
    </div>
    
    <div class="status-card">
        <h2>Available Models</h2>
        <table>
            <tr><th>Model</th><th>Type</th></tr>
            {"".join(f"<tr><td>{m}</td><td>{'LLM' if 'Whisper' not in m else 'STT'}</td></tr>" for m in status.get('available_models', []))}
        </table>
    </div>
</body>
</html>
"""
        return html

def main():
    """Main function"""
    monitor = UGen300Monitor()
    
    # Generate dashboard
    html = monitor.generate_dashboard_html()
    dashboard_file = monitor.results_dir / "dashboard.html"
    with open(dashboard_file, 'w') as f:
        f.write(html)
    
    print(f"Dashboard generated: {dashboard_file}")
    
    # Start monitoring if requested
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "--monitor":
        monitor.start_monitoring()
        print("Press Ctrl+C to stop monitoring")
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            monitor.stop_monitoring()

if __name__ == "__main__":
    main()
