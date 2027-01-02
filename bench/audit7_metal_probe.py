"""Committed live metal verification probe for UGEN300-AUDIT-7 fixes."""
from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

PORT = 8714
KEY = "audit7probe"
BASE = f"http://127.0.0.1:{PORT}"


def _req(method: str, path: str, body=None, key: str | None = KEY, timeout: float = 30.0):
    data = json.dumps(body).encode() if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    r = urllib.request.Request(BASE + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(r, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        raw = e.read().decode(errors="replace")
        try:
            return e.code, json.loads(raw)
        except Exception:
            return e.code, raw


def main() -> None:
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "ugen300.server",
            "--model",
            "Llama3.2-1B-Instruct.hef",
            "--port",
            str(PORT),
            "--stt-backend",
            "mock",
            "--api-key",
            KEY,
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    results: dict = {}
    try:
        ready = False
        for _ in range(90):
            try:
                st, d = _req("GET", "/health", key=None, timeout=2.0)
                if st == 200 and d.get("worker_alive"):
                    ready = True
                    break
            except Exception:
                pass
            time.sleep(0.5)
        assert ready, "server failed to become ready"

        # 1. Probe I (7-R01): mid-stream disconnect must NOT deadlock server
        sreq = urllib.request.Request(
            BASE + "/v1/chat/completions",
            data=json.dumps({
                "messages": [{"role": "user", "content": "Count slowly from 1 to 100 in words."}],
                "max_tokens": 120,
                "stream": True,
            }).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {KEY}"},
            method="POST",
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(sreq, timeout=20.0) as resp:
            # Read first SSE chunk then drop connection abruptly
            chunk = resp.readline()
            while chunk and not chunk.startswith(b"data:"):
                chunk = resp.readline()
        time.sleep(0.5)
        # Next chat must succeed quickly (no deadlock!)
        st, d = _req("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "Say OK."}], "max_tokens": 8}, timeout=20.0)
        dt = round(time.perf_counter() - t0, 2)
        results["probe_i_disconnect_no_deadlock"] = {"ok": st == 200, "status": st, "elapsed_s": dt}

        # 2. Strict validation (7-C08)
        for name, payload in [
            ("stream_str", {"messages": [{"role": "user", "content": "hi"}], "stream": "false"}),
            ("max_tokens_bool", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": True}),
            ("top_k_huge", {"messages": [{"role": "user", "content": "hi"}], "top_k": 10**9}),
            ("freq_pen_10", {"messages": [{"role": "user", "content": "hi"}], "frequency_penalty": 10.0}),
        ]:
            st, d = _req("POST", "/v1/chat/completions", payload)
            results[f"bad_{name}"] = {"ok": st == 400, "status": st}

        # 3. Context boundary (7-R05 / 7-C04): 1998 tokens must be rejected cleanly with 400
        # Build ~2000 token prompt (using word "hello ")
        prompt_2000 = "hello " * 2000
        st, d = _req("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": prompt_2000}], "max_tokens": 16}, timeout=20.0)
        code = (d.get("error") or {}).get("code") if isinstance(d, dict) else None
        results["context_boundary_2000_rejected"] = {"ok": st == 400 and code == "context_length_exceeded", "status": st, "code": code}

        # 4. Final health
        hst, hd = _req("GET", "/health", key=None)
        results["final_health"] = {"ok": hst == 200 and hd.get("worker_alive") and hd.get("recover_count") == 0, "status": hst, "recover_count": hd.get("recover_count")}

        all_ok = all(v.get("ok") for v in results.values())
        out = {"all_ok": all_ok, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "results": results}
        out_path = Path("bench/results/audit7_metal_probe.json")
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(json.dumps(out, indent=2))
        assert all_ok, "One or more audit7 probes failed"
    finally:
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


if __name__ == "__main__":
    main()
