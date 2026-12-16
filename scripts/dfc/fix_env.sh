# fix_env.sh - (inside the compiler container) the suite image lacks the torchmetrics package that
# hailo_sdk_client imports. Install it without dependencies, so pip does not replace the suite's
# PyTorch.
echo "HOME=$HOME"; python3 -m site | grep -i -E "user site|ENABLE|site-packages" | head -6
ls /home/hailo/.local/bin 2>/dev/null | head -5
pip install --no-deps torchmetrics lightning-utilities 2>&1 | tail -3
python3 - <<'PY' 2>&1 | grep -v "^\[info\]\|Info\]"
import inspect
import torch
print("torch", torch.__version__, torch.__file__)
import torchmetrics
print("torchmetrics", torchmetrics.__version__, torchmetrics.__file__)
from hailo_sdk_client import ClientRunner
print("sdk import OK")
for n in ("__init__", "translate_onnx_model", "load_model_script", "optimize", "compile", "save_har"):
    try: print(n, inspect.signature(getattr(ClientRunner, n)))
    except Exception as e: print(n, "?", e)
PY
