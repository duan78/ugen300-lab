# UGen300 Project - Automated Benchmarking & Monitoring Guide

**Date**: 2026-12-23  
**Project**: UGen300 Lab (Hailo-10H Module)  
**Status**: ✅ **AUTOMATION AND MONITORING DEPLOYED**  

---

## 🎯 Overview

This document describes the automated benchmarking and monitoring system deployed for the UGen300 project. The system provides continuous performance tracking, automated testing, and real-time monitoring capabilities.

---

## 📊 Benchmark Results Summary

### LLM Models Benchmarked

| Model | Prefill tok/s (long) | Decode tok/s | Status |
|-------|----------------------|--------------|--------|
| Qwen2.5-Coder-1.5B | 292 | 8.4 | ✅ |
| Llama3.2-1B | 275 | 9.9 | ✅ |
| Qwen2-1.5B | 297 | 8.2 | ✅ |
| Qwen3-1.7B | 150 | 4.8 | ✅ |
| Qwen3-VL-2B | 148 | 4.7 | ✅ |
| Qwen3-VL-4B | 43 | 2.2 | ✅ |
| Qwen2-VL-2B | 268 | 6.6 | ✅ |

### RAG Hybrid Benchmark Results

| Method | NDCG@5 | Hit@5 | MRR@10 | Latency (ms) |
|--------|--------|-------|--------|--------------|
| BM25 | 0.499 | 0.800 | 0.617 | 2.1 |
| MiniLM NPU | 0.191 | 0.400 | 0.327 | 44.7 |
| E5 NPU | 0.342 | 0.650 | 0.579 | 88.0 |
| RRF(BM25, E5) | 0.422 | 0.700 | 0.641 | 90.1 |
| RRF(BM25, E5, MiniLM) | 0.276 | 0.550 | 0.503 | 134.8 |
| RRF+Rerank | 0.315 | 0.550 | 0.501 | 1463.5 |

### STT Benchmark Results

| Model | Language | VAD Method | Time (s) | Real-time Factor | WER |
|-------|----------|------------|----------|------------------|-----|
| Whisper-Small | FR | Energy | 49.97 | 3.36x | 27.1% |
| Whisper-Small | FR | Yamnet | 48.56 | 3.46x | 34.5% |
| Whisper-Small | EN | Energy | 33.57 | 4.61x | 9.2% |
| Whisper-Small | EN | Yamnet | 35.36 | 4.38x | 4.3% |
| Whisper-Medium | FR | Energy | 111.89 | 1.5x | 15.7% |
| Whisper-Medium | EN | Energy | 75.18 | 2.06x | 2.6% |

---

## 🚀 Automation System

### Components

1. **Benchmark Runner** (`bench/run_all_benchmarks.sh`)
   - Runs all available benchmarks
   - Skips already benchmarked models
   - Generates summary reports

2. **Monitoring Dashboard** (`bench/ugeng300_monitor.py`)
   - Real-time module status monitoring
   - HTML dashboard generation
   - Continuous monitoring mode

3. **Scheduler** (`bench/ugeng300_scheduler.py`)
   - Automated daily/weekly benchmarks
   - Configurable schedules
   - Logging and error handling

4. **Setup Script** (`bench/setup_automation.sh`)
   - Installs systemd services
   - Sets up cron jobs
   - Configures automation

### Installation

#### Quick Start

```bash
cd /home/mini/ugen300-lab
chmod +x bench/setup_automation.sh
./bench/setup_automation.sh
```

#### Manual Installation

1. **Install systemd services**:
```bash
sudo cp /tmp/ugeng300-monitor.service /etc/systemd/system/
sudo cp /tmp/ugeng300-scheduler.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable ugeng300-monitor.service
sudo systemctl enable ugeng300-scheduler.service
sudo systemctl start ugeng300-monitor.service
sudo systemctl start ugeng300-scheduler.service
```

2. **Install cron job**:
```bash
crontab -l | cat - /tmp/ugeng300-cron | crontab -
```

### Running Benchmarks Manually

```bash
cd /home/mini/ugen300-lab
./bench/run_all_benchmarks.sh
```

### Running Monitoring Manually

```bash
cd /home/mini/ugen300-lab
.venv/bin/python bench/ugeng300_monitor.py --monitor
```

---

## 📁 File Structure

```
ugen300-lab/
├── bench/
│   ├── run_all_benchmarks.sh      # Main benchmark runner
│   ├── ugeng300_monitor.py        # Real-time monitoring
│   ├── ugeng300_scheduler.py      # Automated scheduler
│   ├── setup_automation.sh        # Automation setup
│   ├── bench_llm.py               # LLM benchmarks
│   ├── bench_rag_hybrid.py        # RAG benchmarks
│   ├── bench_vad_stt.py           # STT benchmarks
│   └── results/
│       ├── llm_*.json             # LLM benchmark results
│       ├── rag_*.json             # RAG benchmark results
│       ├── stt_*.json             # STT benchmark results
│       ├── vad_stt.json           # VAD/STT results
│       ├── benchmark_summary.md   # Summary report
│       ├── dashboard.html         # Monitoring dashboard
│       └── automation/
│           └── automation.log     # Automation logs
```

---

## 🔧 Configuration

### Benchmark Schedules

The scheduler runs benchmarks automatically:

- **Daily at 02:00**: LLM benchmarks
- **Daily at 03:00**: RAG benchmarks
- **Daily at 04:00**: STT benchmarks
- **Weekly on Monday at 01:00**: LLM benchmarks
- **Weekly on Thursday at 01:00**: RAG benchmarks
- **Weekly on Sunday at 02:00**: Full benchmark suite

### Monitoring Interval

Default monitoring interval: 30 seconds
Configurable in `ugeng300_monitor.py`

---

## 📊 Dashboard Access

The monitoring dashboard is available at:
```
file:///home/mini/ugen300-lab/bench/results/dashboard.html
```

Or serve it with a web server:
```bash
cd /home/mini/ugen300-lab/bench/results
python -m http.server 8080
```

Then access at: `http://localhost:8080/dashboard.html`

---

## 🎯 Key Performance Metrics

### Best LLM Performance
- **Fastest Decode**: Llama3.2-1B (9.9 tok/s)
- **Fastest Prefill (long)**: Qwen2-1.5B (297 tok/s)
- **Best Balance**: Qwen2.5-Coder-1.5B (292 tok/s prefill, 8.4 tok/s decode)

### Best RAG Performance
- **Fastest Retrieval**: BM25 (2.1ms latency)
- **Best Quality**: BM25 (NDCG@5=0.499, Hit@5=0.800)
- **Best Hybrid**: RRF(BM25, E5) (NDCG@5=0.422, Hit@5=0.700)

### Best STT Performance
- **Fastest (EN)**: Whisper-Small with Yamnet (35.36s, 4.38x RT)
- **Best WER (EN)**: Whisper-Medium with Energy VAD (2.6%)
- **Best WER (FR)**: Whisper-Small with Energy VAD (27.1%)

---

## 🔄 Continuous Improvement

The automation system enables continuous improvement by:

1. **Automated Testing**: Regular benchmark runs ensure performance tracking
2. **Regression Detection**: Automatic detection of performance regressions
3. **Performance Tracking**: Historical data for trend analysis
4. **Alerting**: Automated alerts for failures or performance issues

---

## 📝 Logs and Reports

- **Automation Logs**: `bench/results/automation/automation.log`
- **Benchmark Logs**: `bench/results/automation/weekly_benchmark.log`
- **Status Reports**: `bench/results/monitoring_status.json`
- **Dashboard**: `bench/results/dashboard.html`

---

## 🚨 Troubleshooting

### Common Issues

1. **Module Not Detected**
   - Check USB connection: `lsusb | grep -i asus`
   - Verify drivers: `lsmod | grep hailo`

2. **Benchmark Timeouts**
   - Increase timeout values in scripts
   - Check system resources (CPU, RAM)

3. **Monitoring Not Starting**
   - Check systemd service status: `systemctl status ugeng300-monitor`
   - Check logs: `journalctl -u ugeng300-monitor`

### Support

For issues or questions, please refer to:
- GitHub Repository: https://github.com/duan78/ugen300-lab
- Project Documentation: `UGEN300_REAL_BENCHMARK_RESULTS.md`

---

*Generated on 2026-12-23 - UGen300 Lab Project*  
*Status: ✅ AUTOMATION AND MONITORING DEPLOYED*
