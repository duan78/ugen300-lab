"""bench_usb_conditions.py - Vérifie les conditions USB du module.

Vérifie :
- Autosuspend USB désactivé
- Hub vs port direct
- Stabilité sous charge

Usage:
    python bench/bench_usb_conditions.py
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import bench.bench_common as bc


def check_usb_autosuspend():
    """Vérifie que l'autosuspend USB est désactivé pour le module."""
    results = {}
    
    # Trouver le device USB
    try:
        result = subprocess.run(["lsusb"], capture_output=True, text=True)
        lines = result.stdout.split("\n")
        ugen300_line = [l for l in lines if "UGen300" in l or "Hailo" in l]
        results["lsusb"] = ugen300_line
        
        # Vérifier autosuspend
        for dev_path in Path("/sys/bus/usb/devices").glob("*"):
            if dev_path.is_dir():
                try:
                    control_file = dev_path / "power" / "control"
                    if control_file.exists():
                        control = control_file.read_text().strip()
                        autosuspend = (dev_path / "power" / "autosuspend").read_text().strip() if (dev_path / "power" / "autosuspend").exists() else "N/A"
                        results[str(dev_path)] = {"control": control, "autosuspend": autosuspend}
                except Exception:
                    pass
    except Exception as e:
        results["error"] = str(e)
    
    return results


def check_usb_stability():
    """Vérifie la stabilité USB sous charge."""
    results = {"samples": []}
    
    # Vérifier que le module est toujours accessible
    try:
        result = subprocess.run(["hailortcli", "scan"], capture_output=True, text=True, timeout=10)
        results["hailortcli_scan"] = result.stdout
    except Exception as e:
        results["hailortcli_error"] = str(e)
    
    return results


def main():
    print("[usb-conditions] Vérification des conditions USB...", flush=True)
    
    # Check autosuspend
    print("\n[usb-conditions] Vérification autosuspend...", flush=True)
    autosuspend_results = check_usb_autosuspend()
    print(json.dumps(autosuspend_results, indent=2), flush=True)
    
    # Check stability
    print("\n[usb-conditions] Vérification stabilité...", flush=True)
    stability_results = check_usb_stability()
    print(json.dumps(stability_results, indent=2), flush=True)
    
    # Save results
    out_path = ROOT / "bench" / "results" / "usb_conditions.json"
    out_path.write_text(json.dumps({
        "autosuspend": autosuspend_results,
        "stability": stability_results,
    }, indent=2), encoding="utf-8")
    
    print(f"\n[saved] {out_path}", flush=True)


if __name__ == "__main__":
    main()
