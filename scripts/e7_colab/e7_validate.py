import subprocess
code = """
import tensorflow as tf
from hailo_sdk_client import ClientRunner
import hailo_model_optimization
import hailo_model_zoo
lines = ["TF " + tf.__version__, "GPUs " + str(len(tf.config.list_physical_devices(\"GPU\")))]
try:
    import hailo_sdk_client as h
    lines.append("sdk_client " + h.__version__ if hasattr(h, \"__version__\") else "sdk_client ?")
except Exception as e:
    lines.append("ERR1 " + repr(e)[:200])
try:
    from hailo_sdk_client import ClientRunner as C
    lines.append("ClientRunner OK")
except Exception as e:
    lines.append("ERR2 " + repr(e)[:200])
lines.append("ALL_DONE")
open("/content/e7_validate_result.txt", "w").write(chr(10).join(lines))
"""
p = subprocess.run(["/content/dfc310/bin/python", "-c", code], capture_output=True, text=True, timeout=420)
open("/content/e7_validate_rc.txt", "w").write(f"rc={p.returncode}")
print(open("/content/e7_validate_result.txt").read() if p.returncode == 0 else (p.stderr[-600:]))
