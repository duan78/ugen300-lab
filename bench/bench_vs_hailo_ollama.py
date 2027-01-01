"""bench_vs_hailo_ollama.py - V6 (NEXT_WORKSTREAMS): ugen300 serve vs hailo-ollama.

Runs BOTH runtimes over the same prompts and model, sequentially (hardware rule 1:
one process owns the module):
  A) hailo-ollama (OLLAMA_HOST=127.0.0.1:<port>) — must ALREADY be running;
     metrics parsed from the Ollama /api/generate response (load_duration,
     prompt_eval_*, eval_count/eval_duration).
  B) ugen300 serve — cold TTFT (first gen), warm TTFT (same prefix), decode tok/s,
     RAM SoC via /v1/telemetry, swap times.
The caller must have stopped one runtime before the other. A/B only covers models
present in BOTH runtimes.
Usage:
  python bench/bench_vs_hailo_ollama.py ollama  [--port 8055]
  python bench/bench_vs_hailo_ollama.py ugen300 [--port 8480]
Results land in bench/results/vs_hailo_ollama_{ollama,ugen300}.json and are merged
by `merge`.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import bench.bench_common as bc  # noqa: E402

RES = ROOT / "bench" / "results"
PROMPT = "Explain in simple terms what a neural network is."
MAX_TOKENS = 128

UGEN_MODELS = ["Llama3.2-1B-Instruct", "Qwen2.5-1.5B-Instruct"]
OLLAMA_MODELS = {"Llama3.2-1B-Instruct": "llama3.2:1b", "Qwen2.5-1.5B-Instruct": "qwen2.5:1.5b"}


def bench_ollama(port: int) -> dict:
    from urllib.request import Request, urlopen

    base = f"http://127.0.0.1:{port}"
    out: dict[str, dict] = {}
    for ugen_name, oname in OLLAMA_MODELS.items():
        rows = {"cold": None, "warm": None}
        for arm in ("cold", "warm"):
            body = json.dumps({"model": oname, "prompt": PROMPT, "stream": False,
                               "options": {"num_predict": MAX_TOKENS, "temperature": 0.0}}).encode()
            t0 = time.perf_counter()
            req = Request(f"{base}/api/generate", data=body,
                          headers={"Content-Type": "application/json"}, method="POST")
            with urlopen(req, timeout=600) as r:
                d = json.loads(r.read())
            wall = time.perf_counter() - t0
            load_s = (d.get("load_duration") or 0) / 1e9
            prompt_s = (d.get("prompt_eval_duration") or 0) / 1e9
            eval_s = (d.get("eval_duration") or 0) / 1e9
            n_eval = d.get("eval_count") or 0
            rows[arm] = {"wall_s": round(wall, 2), "load_s": round(load_s, 2),
                         "prompt_s": round(prompt_s, 2), "eval_s": round(eval_s, 2),
                         "tokens": n_eval, "tok_s": round(n_eval / eval_s, 2) if eval_s else None,
                         "ttft_s": round(load_s + prompt_s, 2)}
            print(f"[v6-ollama] {ugen_name} {arm}: {rows[arm]}", flush=True)
        out[ugen_name] = rows
    return out


def bench_ugen300(port: int) -> dict:
    from urllib.request import Request, urlopen

    base = f"http://127.0.0.1:{port}"
    out: dict[str, dict] = {}
    prev_model = None
    for name in UGEN_MODELS:
        arm_times: dict = {}
        # swap time (load)
        t0 = time.perf_counter()
        body = json.dumps({"model": name}).encode()
        req = Request(f"{base}/v1/swap", data=body,
                      headers={"Content-Type": "application/json"}, method="POST")
        with urlopen(req, timeout=600) as r:
            json.loads(r.read())
        swap_s = time.perf_counter() - t0
        arm_times["swap_s"] = round(swap_s, 2)

        for arm in ("cold", "warm"):
            prompt = PROMPT
            kwargs = {"model": name, "stream": False, "max_tokens": MAX_TOKENS,
                      "temperature": 0.0, "messages": [{"role": "user", "content": prompt}]}
            t = time.perf_counter()
            body = json.dumps(kwargs).encode()
            req = Request(f"{base}/v1/chat/completions", data=body,
                          headers={"Content-Type": "application/json"}, method="POST")
            with urlopen(req, timeout=600) as r:
                d = json.loads(r.read())
            wall = time.perf_counter() - t
            stats = d.get("ugen300_last_stats") or d.get("ugen300_stats") or {}
            arm_times[arm] = {"wall_s": round(wall, 2), "ttft_ms": stats.get("ttft_ms"),
                              "tok_s": stats.get("decode_tok_s"),
                              "context_tokens": stats.get("context_tokens")}
        tel = json.loads(urlopen(f"{base}/v1/telemetry", timeout=30).read())
        arm_times["ram_used_mb"] = (tel.get("telemetry") or {}).get("ram_used_mb")
        out[name] = arm_times
        prev_model = name
        print(f"[v6-ugen300] {name}: {arm_times}", flush=True)
    return out


def merge() -> None:
    a = RES / "vs_hailo_ollama_ollama.json"
    b = RES / "vs_hailo_ollama_ugen300.json"
    if not (a.exists() and b.exists()):
        print("[v6] merge: both phase files needed")
        return
    merged = {"ollama": json.loads(a.read_text(encoding="utf-8")),
              "ugen300": json.loads(b.read_text(encoding="utf-8")),
              "prompt": PROMPT, "max_tokens": MAX_TOKENS, "host": bc.host_info()}
    (RES / "vs_hailo_ollama.json").write_text(json.dumps(merged, indent=2), encoding="utf-8")
    print(f"[saved] {RES / 'vs_hailo_ollama.json'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["ollama", "ugen300", "merge"])
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--serve", action="store_true", help="(ugen300 phase) launch the server myself")
    ap.add_argument("--model", default="Llama3.2-1B-Instruct")
    a = ap.parse_args()

    if a.phase == "merge":
        merge()
        bc.exit_now()

    if a.phase == "ollama":
        res = bench_ollama(a.port or 8055)
        (RES / "vs_hailo_ollama_ollama.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        bc.exit_now()

    # ugen300 phase
    port = a.port or 8480
    proc = None
    if a.serve:
        proc = subprocess.Popen([sys.executable, "-m", "ugen300.server",
                                 "--model", a.model, "--host", "127.0.0.1", "--port", str(port)],
                                cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        from urllib.request import urlopen

        t0 = time.perf_counter()
        while True:
            try:
                with urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
                    if r.status == 200:
                        break
            except Exception:  # noqa: BLE001
                if time.perf_counter() - t0 > 120:
                    raise RuntimeError("ugen300 server did not come up")
                time.sleep(2)
    try:
        res = bench_ugen300(port)
        (RES / "vs_hailo_ollama_ugen300.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    finally:
        if proc is not None:
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                               capture_output=True, timeout=30)
            else:
                # Linux port of `taskkill /T /F` (2027-01-01): SIGKILL direct
                # children (VDevice holders), then the server.
                subprocess.run(["pkill", "-9", "-P", str(proc.pid)],
                               capture_output=True, timeout=30)
                subprocess.run(["kill", "-9", str(proc.pid)],
                               capture_output=True, timeout=30)
    bc.exit_now()


if __name__ == "__main__":
    main()
