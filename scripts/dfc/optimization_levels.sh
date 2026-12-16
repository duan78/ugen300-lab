# flavor5.sh - (inside the compiler container) what each optimisation level runs
F=/local/workspace/hailo_virtualenv/lib/python3.10/site-packages/hailo_model_optimization/acceleras/model_optimization_config/mo_config.py
sed -n '62,124p' "$F" | cut -c1-170
sed -n '236,286p' "$F" | cut -c1-170
