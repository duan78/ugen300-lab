#!/bin/bash
# Script cron pour l'automatisation UGen300
# À exécuter toutes les 15 minutes

cd /home/mini/ugen300-lab
.venv/bin/python ugeng300_automation.py >> automation_cron.log 2>&1
