import subprocess, sys, os

def run(cmd, timeout=600):
    print(f"$ {cmd}", flush=True)
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    out = (p.stdout + p.stderr).strip()
    print(out[-3000:] if len(out) > 3000 else out, flush=True)
    print(f"rc={p.returncode}", flush=True)
    return p.returncode

# 1) uv on the VM (system python 3.13)
if run("command -v uv || pip install --quiet uv", 300) != 0:
    run("pip install uv", 300)
run("uv --version", 60)
# 2) python 3.10 toolchain + dedicated venv (DFC 5.5.0 wheels are py3.10)
run("uv python install 3.10", 600)
run("uv venv /content/dfc310 --python 3.10", 300)
run("/content/dfc310/bin/python --version", 60)
print("SETUP_A_DONE", flush=True)
