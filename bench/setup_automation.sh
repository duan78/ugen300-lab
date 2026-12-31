#!/bin/bash
# UGen300 Automation Setup Script
# Sets up automated benchmarking and monitoring

set -e

cd "$(dirname "$0")/.."

echo "=== UGEN300 AUTOMATION SETUP ==="
echo "Date: $(date)"
echo ""

# Create necessary directories
mkdir -p bench/results/automation

# Make scripts executable
chmod +x bench/run_all_benchmarks.sh
chmod +x bench/attic/ugeng300_monitor.py
chmod +x bench/attic/ugeng300_scheduler.py

# Create systemd service for monitoring
cat > /tmp/ugeng300-monitor.service << 'EOF'
[Unit]
Description=UGen300 Monitoring Service
After=network.target

[Service]
Type=simple
User=mini
WorkingDirectory=/home/mini/ugen300-lab
ExecStart=/home/mini/ugen300-lab/.venv/bin/python bench/attic/ugeng300_monitor.py --monitor
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
EOF

# Create systemd service for scheduler
cat > /tmp/ugeng300-scheduler.service << 'EOF'
[Unit]
Description=UGen300 Benchmark Scheduler
After=network.target

[Service]
Type=simple
User=mini
WorkingDirectory=/home/mini/ugen300-lab
ExecStart=/home/mini/ugen300-lab/.venv/bin/python bench/attic/ugeng300_scheduler.py
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
EOF

# Create cron job for weekly full benchmark
cat > /tmp/ugeng300-cron << 'EOF'
# UGen300 Weekly Full Benchmark
0 2 * * 0 cd /home/mini/ugen300-lab && ./bench/run_all_benchmarks.sh >> bench/results/automation/weekly_benchmark.log 2>&1
EOF

echo "Setup complete!"
echo ""
echo "To install systemd services:"
echo "  sudo cp /tmp/ugeng300-monitor.service /etc/systemd/system/"
echo "  sudo cp /tmp/ugeng300-scheduler.service /etc/systemd/system/"
echo "  sudo systemctl daemon-reload"
echo "  sudo systemctl enable ugeng300-monitor.service"
echo "  sudo systemctl enable ugeng300-scheduler.service"
echo "  sudo systemctl start ugeng300-monitor.service"
echo "  sudo systemctl start ugeng300-scheduler.service"
echo ""
echo "To install cron job:"
echo "  crontab -l | cat - /tmp/ugeng300-cron | crontab -"
echo ""
echo "To run benchmarks manually:"
echo "  cd /home/mini/ugen300-lab && ./bench/run_all_benchmarks.sh"
echo ""
echo "To run monitoring manually:"
echo "  cd /home/mini/ugen300-lab && .venv/bin/python bench/attic/ugeng300_monitor.py --monitor"
