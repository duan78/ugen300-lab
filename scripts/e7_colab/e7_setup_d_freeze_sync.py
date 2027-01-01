import subprocess

lines = [l.strip() for l in open("/content/e7_freeze.txt") if l.strip() and not l.startswith("#")]
print(f"{len(lines)} packages to sync", flush=True)
ok = failed = 0
failures = []
for i, pkg in enumerate(lines):
    p = subprocess.run(["uv", "pip", "install", "--python", "/content/dfc310/bin/python", pkg],
                       capture_output=True, text=True, timeout=600)
    if p.returncode == 0:
        ok += 1
    else:
        failed += 1
        failures.append((pkg, (p.stdout + p.stderr).strip().splitlines()[-1][:160]))
        print(f"[FAIL {failed}] {pkg}: {failures[-1][1]}", flush=True)
    if (i + 1) % 40 == 0:
        print(f"... {i+1}/{len(lines)} (ok={ok} fail={failed})", flush=True)
print(f"SYNC_DONE ok={ok} fail={failed}", flush=True)
for pkg, err in failures:
    print(f"  FAILED: {pkg} -> {err}", flush=True)
