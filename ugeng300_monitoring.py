#!/usr/bin/env python3
"""
Script de surveillance pour le projet UGen300
Vérifie l'état des automatisations et des tests
"""

import subprocess
import json
from datetime import datetime
from pathlib import Path

PROJECT_DIR = Path("/home/mini/ugen300-lab")
LOG_FILE = PROJECT_DIR / "monitoring_log.txt"

def log_message(message):
    """Loguer les messages dans le fichier de log"""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(LOG_FILE, "a") as f:
        f.write(f"[{timestamp}] {message}\n")
    print(f"[{timestamp}] {message}")

def check_automation_status():
    """Vérifier le statut de l'automatisation"""
    log_message("Vérification du statut de l'automatisation...")
    
    # Vérifier si le script d'automatisation existe
    automation_script = PROJECT_DIR / "ugeng300_automation.py"
    if automation_script.exists():
        log_message("✅ Script d'automatisation présent")
    else:
        log_message("❌ Script d'automatisation manquant")
    
    # Vérifier le cron job
    cmd = "crontab -l | grep ugeng300_cron.sh"
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if result.returncode == 0:
        log_message("✅ Cron job configuré")
    else:
        log_message("❌ Cron job non configuré")

def check_results():
    """Vérifier les résultats des tests"""
    log_message("Vérification des résultats des tests...")
    
    results_dir = PROJECT_DIR / "bench" / "results"
    if results_dir.exists():
        result_files = list(results_dir.glob("*.json"))
        log_message(f"Fichiers de résultats: {len(result_files)}")
    else:
        log_message("❌ Répertoire de résultats manquant")

def main():
    """Fonction principale"""
    log_message("=== SURVEILLANCE UGEN300 ===")
    
    check_automation_status()
    check_results()
    
    log_message("=== SURVEILLANCE TERMINÉE ===")

if __name__ == "__main__":
    main()
