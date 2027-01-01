"""bench_rerank_preload.py - reranker preload validation over real HTTP (perf 2027-01-02).

Starts the real server (reranker preloaded at worker start, UGEN_PRELOAD_RERANK default ON),
then issues TWO /v1/rerank calls: with the preload the first call no longer pays the configure
(the E6-era lazy path cost seconds on the first call). Writes bench/results/rerank_preload.json.

Usage: python bench/bench_rerank_preload.py [--port 8493] [--model Llama3.2-1B-Instruct]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "bench" / "results"

DOCS = ["The UGen300 runs Llama at 10.2 tok/s", "Chocolate cake needs flour",
        "Hailo-10H has 40 TOPS INT4", "The weather is nice today"]
QUERY = "How fast is the LLM on the UGen300?"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8493)
    ap.add_argument("--model", default="Llama3.2-1B-Instruct")
    a = ap.parse_args()

    log = ROOT / "_tmp" / "bench_rerank_preload.log"
    log.parent.mkdir(exist_ok=True)
    # R3: -P + PYTHONPATH so the child never imports from the CWD
    import os
    env = dict(os.environ, PYTHONPATH=str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    with open(log, "w", encoding="utf-8") as lf:
        proc = subprocess.Popen(
            [sys.executable, "-P", "-m", "ugen300.server", "--model", a.model,
             "--port", str(a.port), "--stt-backend", "mock"],
            cwd=str(ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT)
    try:
        ready = False
        for _ in range(60):
            time.sleep(1.0)
            if proc.poll() is not None:
                raise RuntimeError(f"server died early, see {log}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{a.port}/v1/models", timeout=2) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:  # noqa: BLE001
                continue
        if not ready:
            raise RuntimeError("server not ready after 60s")

        calls = []
        for i in range(2):
            body = json.dumps({"query": QUERY, "documents": DOCS}).encode()
            req = urllib.request.Request(f"http://127.0.0.1:{a.port}/v1/rerank", data=body,
                                         headers={"Content-Type": "application/json"})
            t0 = time.perf_counter()
            with urllib.request.urlopen(req, timeout=60) as r:
                d = json.loads(r.read())
            calls.append({
                "call": i + 1,
                "ms": round((time.perf_counter() - t0) * 1000, 1),
                "model": d.get("model"),
                "top_index": d["results"][0]["index"],
                "top_score": d["results"][0]["score"],
            })
            print(f"[rerank-preload] call{i+1}: {calls[-1]}", flush=True)
        out = {
            "status": "ok",
            "hailo_rt": "5.5.0",
            "model": a.model,
            "preload": "UGEN_PRELOAD_RERANK=1 (default) - configure paid at worker start",
            "n_docs": len(DOCS),
            "calls": calls,
            "first_call_ms": calls[0]["ms"],
            "warm_call_ms": calls[1]["ms"],
            "expected_top_index": 0,
        }
        RES.mkdir(exist_ok=True)
        (RES / "rerank_preload.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(json.dumps(out, indent=2), flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:  # noqa: BLE001
            proc.kill()


if __name__ == "__main__":
    main()
