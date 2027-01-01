import subprocess, glob

def run(cmd, timeout=600):
    print(f"$ {cmd}", flush=True)
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    out = (p.stdout + p.stderr).strip()
    print(out[-2500:] if len(out) > 2500 else out, flush=True)
    print(f"rc={p.returncode}", flush=True)
    return p.returncode

SP = glob.glob("/content/dfc310/lib/python3.10/site-packages")[0]
run(f"tar xzf /content/e7_hailo_pkgs.tar.gz -C {SP}", 300)
run(f"tar xzf /content/e7_hailo_extra.tar.gz -C {SP} && tar xzf /content/e7_model_zoo.tar.gz -C /content && ls /content/hailo_model_zoo | head -5", 120)
run(f"echo /content/hailo_model_zoo > {SP}/ugen300_mz.pth", 30)

# validation: imports + TF GPU visibility
code = r'''
import os
import tensorflow as tf
print("TF", tf.__version__, "| GPUs:", tf.config.list_physical_devices("GPU"))
from hailo_sdk_client import ClientRunner
import hailo_model_optimization
import hailo_model_zoo
print("hailo imports OK")
'''
p = subprocess.run(["/content/dfc310/bin/python", "-c", code], capture_output=True, text=True, timeout=300)
print((p.stdout + p.stderr)[-2500:], flush=True)
print("SETUP_C_DONE rc=", p.returncode, flush=True)
