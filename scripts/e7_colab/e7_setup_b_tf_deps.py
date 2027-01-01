import subprocess

def run(cmd, timeout=3600):
    print(f"$ {cmd}", flush=True)
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    out = (p.stdout + p.stderr).strip()
    print(out[-2000:] if len(out) > 2000 else out, flush=True)
    print(f"rc={p.returncode}", flush=True)
    return p.returncode

UVP = "uv pip install --python /content/dfc310/bin/python"
# TF 2.19.1 with CUDA pip wheels (T4 = sm7.5, supported); faithful to the DFC 5.5.0 container
rc = run(f"{UVP} 'tensorflow[and-cuda]==2.19.1'", 3600)
deps = ("numpy==1.26.4 keras==3.5.0 pandas==1.5.2 absl-py==1.3.0 cloudpickle==3.1.2 "
        "tqdm prettytable==3.12.0 tabulate==0.9.0 texttable==1.6.7 omegaconf==2.3.0 "
        "shapely==2.0.7 opencv-python-headless==4.11.0.86 pillow==11.2.1 scipy==1.12.0 "
        "onnx==1.17.0 onnxruntime==1.18.0 onnxsim==0.6.3 matplotlib==3.9.4 jinja2 dill")
run(f"{UVP} {deps}", 2400)
print("SETUP_B_DONE rc_tf=", rc, flush=True)
