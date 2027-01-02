"""bench_read_abort_concurrency.py - P10 safety gate: is a GIL-released read() safe against a concurrent abort()?

The rebuilt binding releases the GIL during LLMGeneratorCompletion.read()/next_token() (the 80-120 ms
USB wait per token). That only matters if another Python thread can now call abort() WHILE the native
read is in flight. This script exercises exactly that, N times, and checks the contract:

  - the token loop ends quickly after abort (no hang, no native crash),
  - the final generation_status is ABORTED,
  - the LLM is still usable for the next cycle (KV cache stays valid per the SDK abort() doc).

It also measures the interpreter freedom with a pure-Python ticker thread during the read phase
(= what the server's other threads get while a stream is being generated).

Usage: python bench/bench_read_abort_concurrency.py [--model Llama3.2-1B-Instruct] [--cycles 100]
                                                   [--abort-after-ms 100] [--max-tokens 64]
Output: bench/results/read_abort_concurrency.json  (exit 1 if any cycle fails)
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))
import bench_common as bc  # noqa: E402


class TickProbe:
    def __init__(self) -> None:
        self.ticks = 0
        self._stop = threading.Event()
        self._t: threading.Thread | None = None

    def _run(self) -> None:
        while not self._stop.is_set():
            self.ticks += 1

    def start(self) -> None:
        self.ticks = 0
        self._stop.clear()
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def stop(self) -> float:
        self._stop.set()
        if self._t is not None:
            self._t.join(timeout=5.0)
        return float(self.ticks)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Llama3.2-1B-Instruct")
    ap.add_argument("--cycles", type=int, default=100)
    ap.add_argument("--abort-after-ms", type=float, default=100.0)
    ap.add_argument("--max-tokens", type=int, default=64)
    a = ap.parse_args()

    from hailo_platform.genai import LLM

    vd = bc.get_vdevice()
    llm = LLM(vd, str(ROOT / "models" / "genai" / f"{a.model}.hef"))
    bc.keep(llm)
    is_llama = "llama" in a.model.lower()
    content = "x" if is_llama else [{"type": "text", "text": "x"}]
    prompt = [{"role": "user", "content": (
        "Explain in detail how a transformer neural network processes text. Write a long answer."
        if isinstance(content, str) else
        {"type": "text", "text": "Explain in detail how a transformer neural network processes text. "
                                  "Write a long answer."})}]

    probe = TickProbe()
    probe.start()
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 0.5:
        pass
    base = probe.stop() / 0.5
    print(f"[abort] ticker baseline: {base:,.0f} ticks/s", flush=True)

    rows = []
    failures = []
    for cycle in range(a.cycles):
        llm.clear_context()
        holder: dict = {"tokens": 0, "err": None, "end": None, "status": None}
        gen = llm.generate(prompt=prompt, max_generated_tokens=a.max_tokens, do_sample=False)
        gen.__enter__()
        t_start = time.perf_counter()

        def reader():
            try:
                for _ in gen:
                    holder["tokens"] += 1
            except Exception as e:  # noqa: BLE001
                holder["err"] = f"{type(e).__name__}: {e}"
            finally:
                holder["end"] = time.perf_counter()

        def aborter():
            time.sleep(a.abort_after_ms / 1000.0)
            holder["abort_at"] = time.perf_counter()
            try:
                gen.abort()
            except Exception as e:  # noqa: BLE001
                holder["abort_err"] = f"{type(e).__name__}: {e}"

        th_a = threading.Thread(target=reader)
        th_b = threading.Thread(target=aborter)
        probe.start()
        th_a.start()
        th_b.start()
        th_a.join(timeout=30.0)
        th_b.join(timeout=30.0)  # the native abort() must have returned before reading the status
        ticks = probe.stop()
        holder["status"] = str(gen.generation_status)  # ABORTED once abort() has completed
        gen.__exit__(None, None, None)
        wall = (holder["end"] or time.perf_counter()) - t_start
        abort_latency_ms = ((holder["end"] or 0) - holder.get("abort_at", 0)) * 1000.0
        ok = (holder["err"] is None) and ("ABORTED" in (holder["status"] or "")) and (not th_a.is_alive())             and ("abort_err" not in holder) and holder["end"] is not None
        if "abort_err" in holder:
            ok = False
        row = {"cycle": cycle, "ok": ok, "tokens": holder["tokens"], "wall_ms": round(wall * 1000, 1),
               "abort_to_end_ms": round(abort_latency_ms, 1), "status": holder["status"],
               "gil_free_pct": round(100.0 * (ticks / wall) / base, 1) if wall > 0 else None,
               "err": holder["err"] or holder.get("abort_err")}
        rows.append(row)
        if not ok:
            failures.append(row)
            print(f"[abort] cycle {cycle} FAILED: {row}", flush=True)
        if (cycle + 1) % 20 == 0:
            print(f"[abort] {cycle + 1}/{a.cycles} ok={sum(r['ok'] for r in rows)} "
                  f"last: tokens={row['tokens']} abort->end {row['abort_to_end_ms']} ms "
                  f"gil_free {row['gil_free_pct']} %", flush=True)

    # LLM still healthy after the storm: a plain generation must complete normally
    llm.clear_context()
    n = 0
    with llm.generate(prompt=prompt, max_generated_tokens=8, do_sample=False) as g:
        for _ in g:
            n += 1
    good = [r for r in rows if r["ok"]]
    out = {
        "status": "ok" if not failures else "error",
        "model": a.model,
        "cycles": a.cycles,
        "abort_after_ms": a.abort_after_ms,
        "ok_cycles": len(good),
        "failed_cycles": len(failures),
        "post_storm_generate_tokens": n,
        "abort_to_end_ms": bc.summarize([r["abort_to_end_ms"] for r in good]),
        "gil_free_pct_streaming": bc.summarize([r["gil_free_pct"] for r in good]),
        "tokens_before_abort": bc.summarize([float(r["tokens"]) for r in good]),
        "failures": failures[:10],
    }
    (ROOT / "bench" / "results" / "read_abort_concurrency.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "failures"}, indent=1), flush=True)
    bc.exit_now(0 if not failures else 1)


if __name__ == "__main__":
    main()
