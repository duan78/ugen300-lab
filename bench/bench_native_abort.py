"""bench_native_abort.py - N2 metal validation: SSE barge-in through POST /v1/abort.

Starts the real server (Llama resident), opens a streaming chat that would run for
~25 s, aborts it mid-stream through the endpoint, and measures time-to-stream-end vs
a full generation. Writes bench/results/native_abort.json.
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


def sse_chat(base, prompt, max_tokens=256):
    """Yield (time, kind) events from a streaming chat until done/error."""
    from urllib.request import Request, urlopen

    body = json.dumps({
        "model": "Llama3.2-1B-Instruct", "stream": True, "max_tokens": max_tokens,
        "temperature": 0.0,
        "messages": [{"role": "user", "content": prompt}],
    }).encode()
    req = Request(f"{base}/v1/chat/completions", data=body,
                  headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.perf_counter()
    events = []
    with urlopen(req, timeout=120) as r:
        for line in r:
            line = line.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                d = json.loads(payload)
            except ValueError:
                continue
            t = time.perf_counter() - t0
            if d.get("choices") and d["choices"][0].get("delta", {}).get("content"):
                events.append(("chunk", t))
            if d.get("choices") and d["choices"][0].get("finish_reason"):
                events.append(("finish:" + str(d["choices"][0]["finish_reason"]), t))
    return events


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8477)
    ap.add_argument("--save", default=str(RES / "native_abort.json"))
    a = ap.parse_args()

    from urllib.request import Request, urlopen

    cmd = [sys.executable, "-m", "ugen300.server",
           "--model", "Llama3.2-1B-Instruct", "--host", "127.0.0.1", "--port", str(a.port)]
    proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    base = f"http://127.0.0.1:{a.port}"
    out = {}
    try:
        t0 = time.perf_counter()
        while True:
            try:
                with urlopen(f"{base}/health", timeout=5) as r:
                    if r.status == 200:
                        break
            except Exception:  # noqa: BLE001
                if time.perf_counter() - t0 > 180:
                    raise RuntimeError("server did not come up")
                time.sleep(2)

        # baseline: full generation
        ev_full = sse_chat(base, "Count from 1 to 500 slowly:", 256)
        full_s = ev_full[-1][1] if ev_full else None
        out["full_generation_s"] = round(full_s, 2) if full_s else None
        out["full_chunks"] = sum(1 for k, _ in ev_full if k == "chunk")
        print(f"[n2] full: {out}", flush=True)

        # barge-in: abort after ~1.5 s through the endpoint
        import threading
        from urllib.request import Request as R2

        ev_aborted = []
        holder = {}

        def run_chat():
            holder["events"] = sse_chat(base, "Count from 1 to 500 slowly:", 256)

        th = threading.Thread(target=run_chat, daemon=True)
        t0 = time.perf_counter()
        th.start()
        time.sleep(1.5)
        t_abort_call = time.perf_counter()
        with urlopen(R2(f"{base}/v1/abort", data=b"{}", headers={"Content-Type": "application/json"},
                        method="POST"), timeout=10) as r:
            ack = json.loads(r.read())
        th.join(timeout=30)
        ev_aborted = holder.get("events", [])
        aborted_s = ev_aborted[-1][1] if ev_aborted else None
        out["abort_ack"] = ack
        out["aborted_stream_s"] = round(aborted_s, 2) if aborted_s else None
        out["aborted_chunks"] = sum(1 for k, _ in ev_aborted if k == "chunk")
        out["aborted_finish"] = next((k for k, _ in ev_aborted if k.startswith("finish:")), None)
        out["time_saved_pct"] = round(100 * (1 - (aborted_s / out["full_generation_s"])), 1) if aborted_s and out["full_generation_s"] else None
        print(f"[n2] aborted: {out}", flush=True)

        # KV still usable? next chat must answer normally
        ev_next = sse_chat(base, "What is 2+2? Answer with the number only.", 16)
        out["next_stream_ok"] = bool(ev_next)
        out["next_finish"] = next((k for k, _ in ev_next if k.startswith("finish:")), None)
        print(f"[n2] next: {out.get('next_finish')}", flush=True)

        Path(a.save).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[n2] saved {a.save}", flush=True)
    finally:
        # kill the whole tree: TerminateProcess only hits the server, leaving its NPU
        # worker + STT children alive with open VDevices (that wedges the module)
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                           capture_output=True, timeout=30)
        else:
            # Linux port of `taskkill /T /F` (2027-01-01): SIGKILL direct children
            # (NPU worker / STT process — the VDevice holders), then the server.
            subprocess.run(["pkill", "-9", "-P", str(proc.pid)],
                           capture_output=True, timeout=30)
            subprocess.run(["kill", "-9", str(proc.pid)],
                           capture_output=True, timeout=30)
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
    bc.exit_now()


if __name__ == "__main__":
    main()
