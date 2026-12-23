#!/usr/bin/env python3
"""
UGen300 Automated Benchmark Scheduler
Schedules and runs benchmarks automatically
"""

import json
import time
import subprocess
import schedule
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Any, List
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('/home/mini/ugen300-lab/bench/results/automation.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class UGen300Scheduler:
    """Scheduler for UGen300 automated benchmarks"""
    
    def __init__(self):
        self.project_dir = Path("/home/mini/ugen300-lab")
        self.results_dir = self.project_dir / "bench" / "results"
        self.schedules = {}
        self.last_run = {}
    
    def run_llm_benchmarks(self):
        """Run LLM benchmarks"""
        logger.info("Starting LLM benchmarks...")
        
        try:
            # Run the benchmark runner script
            result = subprocess.run(
                [str(self.project_dir / "bench" / "run_all_benchmarks.sh")],
                cwd=self.project_dir,
                capture_output=True,
                text=True,
                timeout=1800  # 30 minutes
            )
            
            if result.returncode == 0:
                logger.info("LLM benchmarks completed successfully")
            else:
                logger.error(f"LLM benchmarks failed: {result.stderr}")
                
        except subprocess.TimeoutExpired:
            logger.error("LLM benchmarks timed out")
        except Exception as e:
            logger.error(f"LLM benchmarks error: {e}")
    
    def run_rag_benchmarks(self):
        """Run RAG benchmarks"""
        logger.info("Starting RAG benchmarks...")
        
        try:
            result = subprocess.run(
                ["python", "bench/bench_rag_hybrid.py"],
                cwd=self.project_dir,
                capture_output=True,
                text=True,
                timeout=600  # 10 minutes
            )
            
            if result.returncode == 0:
                logger.info("RAG benchmarks completed successfully")
            else:
                logger.error(f"RAG benchmarks failed: {result.stderr}")
                
        except subprocess.TimeoutExpired:
            logger.error("RAG benchmarks timed out")
        except Exception as e:
            logger.error(f"RAG benchmarks error: {e}")
    
    def run_stt_benchmarks(self):
        """Run STT benchmarks"""
        logger.info("Starting STT benchmarks...")
        
        try:
            result = subprocess.run(
                ["python", "bench/bench_vad_stt.py", "--model", "whisper-small", "--lang", "fr"],
                cwd=self.project_dir,
                capture_output=True,
                text=True,
                timeout=600  # 10 minutes
            )
            
            if result.returncode == 0:
                logger.info("STT benchmarks completed successfully")
            else:
                logger.error(f"STT benchmarks failed: {result.stderr}")
                
        except subprocess.TimeoutExpired:
            logger.error("STT benchmarks timed out")
        except Exception as e:
            logger.error(f"STT benchmarks error: {e}")
    
    def schedule_daily_benchmarks(self):
        """Schedule daily benchmarks"""
        schedule.every().day.at("02:00").do(self.run_llm_benchmarks)
        schedule.every().day.at("03:00").do(self.run_rag_benchmarks)
        schedule.every().day.at("04:00").do(self.run_stt_benchmarks)
        logger.info("Daily benchmarks scheduled")
    
    def schedule_weekly_benchmarks(self):
        """Schedule weekly benchmarks"""
        schedule.every().monday.at("01:00").do(self.run_llm_benchmarks)
        schedule.every().thursday.at("01:00").do(self.run_rag_benchmarks)
        logger.info("Weekly benchmarks scheduled")
    
    def run_scheduler(self):
        """Run the scheduler"""
        logger.info("Starting UGen300 scheduler...")
        
        # Schedule benchmarks
        self.schedule_daily_benchmarks()
        self.schedule_weekly_benchmarks()
        
        # Run scheduler
        while True:
            schedule.run_pending()
            time.sleep(60)  # Check every minute

def main():
    """Main function"""
    scheduler = UGen300Scheduler()
    
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "--once":
        # Run benchmarks once
        scheduler.run_llm_benchmarks()
        scheduler.run_rag_benchmarks()
        scheduler.run_stt_benchmarks()
    else:
        # Run scheduler
        scheduler.run_scheduler()

if __name__ == "__main__":
    main()
