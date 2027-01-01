import subprocess
sp = "/content/dfc310/lib/python3.10/site-packages/sitecustomize.py"
body = chr(10).join([
    "import os",
    "os.environ.setdefault(\x27PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION\x27, \x27python\x27)",
])
open(sp, "w").write(body + chr(10))
print(open(sp).read())
code = """
import tensorflow as tf
from hailo_sdk_client import ClientRunner
import hailo_model_optimization
import hailo_model_zoo
print("TF", tf.__version__, "| GPUs:", len(tf.config.list_physical_devices("GPU")))
print("ALL_HAILO_IMPORTS_OK")
"""
p = subprocess.run(["/content/dfc310/bin/python", "-c", code], capture_output=True, text=True, timeout=300)
print((p.stdout + p.stderr)[-500:])
