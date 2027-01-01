"""bench_abort_latency_decomposed.py - where do the ~198 ms of native abort() go? (PERF_PLAN fact check)

N2 measured ~198 ms signal latency end-to-end through the server (POST /v1/abort -> pipe ->
worker reader thread -> completion.abort()). This bench isolates the two halves, in-process,
no HTTP/IPC:

  A. direct   : main thread streams tokens, calls gen.abort() itself between two tokens,
                measures (t_abort_call -> stream end)  = pure binding+firmware latency
  B. threaded : a second Python thread sleeps until the 10th token then calls gen.abort(),
                measures (t_thread_wakeup -> stream end). If the GIL is held inside the
                blocking read(), the abort thread can only run BETWEEN tokens (~99 ms late);
                the excess of B over A is the GIL cost on abort latency.

Usage: python bench/bench_abort_latency_decomposed.py [--model Llama3.2-1B-Instruct] [--reps 5]
Output: bench/results/abort_latency_decomposed.json
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))
import bench_common as bc  # noqa: E402

PROMPT = ("Write a very long, detailed essay about the history of computing, from the "
          "abacus to modern GPUs. Be exhaustive.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Llama3.2-1B-Instruct")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--abort-at", type=int, default=10, help="abort after the Nth token")
    a = ap.parse_args()

    from hailo_platform.genai import LLM

    vd = bc.get_vdevice()
    hef = str(ROOT / "models" / "genai" / f"{a.model}.hef")
    llm = LLM(vd, hef)
    bc.keep(llm)
    content = PROMPT if "llama" in a.model.lower() else [{"type": "text", "text": PROMPT}]
    prompt = [{"role": "user", "content": content}]

    def run(mode: str) -> dict:
        llm.clear_context()
        t_first = None
        t_call = None
        t_thread_wake = None
        n_before_abort = 0
        holder: dict = {"gen": None}

        def aborter():
            nonlocal t_thread_wake
            # wait until the main thread has emitted the Nth token, then fire asap
            while n_before_abort < a.abort_at:
                time.sleep(0.001)
            t_thread_wake = time.perf_counter()
            holder["gen"].abort()

        th = None
        if mode == "threaded":
            th = threading.Thread(target=aborter, daemon=True)
        with llm.generate(prompt=prompt, max_generated_tokens=200, do_sample=False) as gen:
            holder["gen"] = gen
            if th is not None:
                th.start()
            for _ in gen:
                now = time.perf_counter()
                if t_first is None:
                    t_first = now
                n_before_abort += 1
                if mode == "direct" and n_before_abort == a.abort_at:
                    t_call = time.perf_counter()
                    gen.abort()
        t_end = time.perf_counter()
        if th is not None:
            th.join(timeout=5)
        ref = t_call if mode == "direct" else t_thread_wake
        return {
            "tokens_before_abort": n_before_abort,
            "abort_to_end_ms": round((t_end - ref) * 1000, 1) if ref else None,
            "ttft_ms": round((t_first - (t_first - 0)) * 1000, 1),
        }

    out_rows = {}
    for mode in ("direct", "threaded"):
        runs = [run(mode) for _ in range(a.reps)]
        lat = [r["abort_to_end_ms"] for r in runs if r["abort_to_end_ms"] is not None]
        out_rows[mode] = {
            "runs": runs,
            "abort_to_end_ms_p50": round(statistics.median(lat), 1) if lat else None,
            "abort_to_end_ms_min": round(min(lat), 1) if lat else None,
            "abort_to_end_ms_max": round(max(lat), 1) if lat else None,
        }
        print(f"[abort-lat] {mode}: {json.dumps(out_rows[mode])}", flush=True)

    d = out_rows["direct"]["abort_to_end_ms_p50"]
    t = out_rows["threaded"]["abort_to_end_ms_p50"]
    out = {
        "status": "ok",
        "hailo_rt": "5.5.0",
        "model": a.model,
        "abort_at_token": a.abort_at,
        "reps": a.reps,
        "rows": out_rows,
        "direct_ms_p50": d,
        "threaded_ms_p50": t,
        "threading_penalty_ms": round(t - d, 1) if (d is not None and t is not None) else None,
        "note": ("direct = binding+firmware latency only; threaded = what the server's reader "
                 "thread achieves. penalty > ~50 ms means the abort thread waits on the GIL "
                 "held by the blocking read()"),
    }
    (ROOT / "bench" / "results" / "abort_latency_decomposed.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")
    print(f"[abort-lat] VERDICT: direct {d} ms | threaded {t} ms | penalty {out['threading_penalty_ms']} ms", flush=True)
    bc.exit_now()


if __name__ == "__main__":
    main()
