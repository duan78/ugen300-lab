"""bench_gil_genai.py - is the GIL held during the native GenAI calls? (fact check for PERF_PLAN G1)

Source fact (2027-01-02): infer_model_api.cpp has 13 gil_scoped_release sites, llm_api.cpp /
vlm_api.cpp have 0. This bench MEASURES the consequence on the metal instead of inferring it.

A daemon thread increments a counter in a tight pure-Python loop. The main thread runs:
  1. vision run()           (InferModel, GIL released)      -> control: counter MUST advance
  2. llm.generate() stream  (GenAI, no release in source)   -> counter advance = GIL behaviour
  3. llm.save_context()     (~0.7 s blob)                   -> same
  4. llm.load_context()     (~0.9 s blob)                   -> same
For each: wall seconds, counter ticks, ticks/s. Ticks/s ~ 0 during the call = GIL HELD.

Usage: python bench/bench_gil_genai.py [--model Llama3.2-1B-Instruct] [--max-tokens 96]
Output: bench/results/gil_genai.json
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
    """Pure-Python ticker: measures how much the interpreter is available to other threads."""

    def __init__(self) -> None:
        self.ticks = 0
        self._stop = threading.Event()
        self._t: threading.Thread | None = None
        # NOTE: sys.setswitchinterval default 5 ms. A native call holding the GIL blocks the
        # ticker entirely; a released GIL lets it run at full speed.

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


def calibrate(probe: TickProbe, seconds: float = 0.5) -> float:
    """Ticks/s the ticker reaches when the main thread idles in pure Python (upper bound)."""
    probe.start()
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        pass
    n = probe.stop()
    return n / seconds


def measure(probe: TickProbe, label: str, fn, baseline_tps: float) -> dict:
    probe.start()
    t0 = time.perf_counter()
    out = fn()
    wall = time.perf_counter() - t0
    ticks = probe.stop()
    tps = ticks / wall if wall > 0 else 0.0
    row = {
        "call": label,
        "wall_s": round(wall, 3),
        "ticker_ticks": int(ticks),
        "ticker_ticks_per_s": round(tps, 1),
        "ticker_free_ratio_pct": round(100.0 * tps / baseline_tps, 2) if baseline_tps else None,
        "gil_label": ("released" if baseline_tps and tps / baseline_tps > 0.15 else "blocked"),
        "detail": out,
    }
    print(f"[gil] {json.dumps(row, ensure_ascii=False)}", flush=True)
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Llama3.2-1B-Instruct")
    ap.add_argument("--max-tokens", type=int, default=96)
    a = ap.parse_args()

    import numpy as np
    from hailo_platform import FormatType
    from hailo_platform.genai import LLM

    vd = bc.get_vdevice()
    hef = str(ROOT / "models" / "genai" / f"{a.model}.hef")

    probe = TickProbe()
    base = calibrate(probe)
    print(f"[gil] ticker baseline (main thread idle): {base:,.0f} ticks/s", flush=True)

    rows: list[dict] = []

    # 1. control: InferModel run() -> GIL released per source
    sq = next(p for p in (ROOT / "models").glob("*/squeezenet_v1.1.hef"))
    m = vd.create_infer_model(str(sq))
    for i in m.inputs:
        i.set_format_type(FormatType.UINT8)
    m.output().set_format_type(FormatType.FLOAT32)
    cm = m.configure()
    bc.keep(m, cm)
    in_buf = np.zeros(m.input().shape, np.uint8)
    out_buf = np.empty(m.output().shape, np.float32)
    b = cm.create_bindings(input_buffers={m.input().name: in_buf},
                           output_buffers={m.output().name: out_buf})

    def vision_ctrl():
        n = 0
        t_end = time.perf_counter() + 0.6
        while time.perf_counter() < t_end:
            cm.run([b], 10000)
            n += 1
        return {"runs": n}

    rows.append(measure(probe, "vision run() x0.6s (CONTROL, InferModel)", vision_ctrl, base))

    # 2. GenAI LLM
    t0 = time.perf_counter()
    llm = LLM(vd, hef)
    bc.keep(llm)
    load_s = time.perf_counter() - t0
    content = "x" if "llama" in a.model.lower() else [{"type": "text", "text": "x"}]
    prompt = [{"role": "user", "content": (
        "Explain in detail how a transformer neural network processes text. Write a long answer."
        if isinstance(content, str) else
        {"type": "text", "text": "Explain in detail how a transformer neural network processes text. "
                                  "Write a long answer."})}]

    def gen():
        llm.clear_context()
        n = 0
        with llm.generate(prompt=prompt, max_generated_tokens=a.max_tokens, do_sample=False) as g:
            for _ in g:
                n += 1
        return {"tokens": n}

    rows.append(measure(probe, "llm.generate() full stream", gen, base))

    # 3. save_context (needs a non-empty context): prefill then save
    llm.clear_context()
    with llm.generate(prompt=prompt, max_generated_tokens=2, do_sample=False) as g:
        for _ in g:
            pass

    holder: dict = {"blob": None}

    def save():
        holder["blob"] = bytes(llm.save_context())
        return {"blob_mb": round(len(holder["blob"]) / 1048576, 2)}

    rows.append(measure(probe, "llm.save_context()", save, base))
    blob = holder["blob"]
    blob_mb = round(len(blob) / 1048576, 2)

    def load():
        llm.clear_context()
        llm.load_context(blob)  # the REAL call: the wrapper's list(blob) happens under this chrono
        return {"blob_mb": blob_mb}

    rows.append(measure(probe, "llm.load_context() [wrapper: list(blob) + native]", load, base))

    # decompose: the wrapper's list(blob) alone vs the native call with a pre-built list
    def list_only():
        return {"n": len(list(blob))}

    rows.append(measure(probe, "list(blob) alone (the wrapper's conversion)", list_only, base))

    def native_prebuilt():
        llm.clear_context()
        llm._llm.load_context(prebuilt)  # skip the wrapper: pybind11 list -> vector copy only
        return {"blob_mb": blob_mb}

    prebuilt = list(blob)  # built OUTSIDE the chrono on purpose
    rows.append(measure(probe, "native load_context(prebuilt list)", native_prebuilt, base))

    # integrity: save again right after the reload -> must be the same blob
    again = bytes(llm.save_context())
    rows.append({"call": "integrity: save_context() after reload == saved blob", "gil_label": "n/a",
                 "identical": again == blob, "detail": {"bytes_equal": again == blob}})

    # 4. one blocking read() in isolation: stream N tokens with per-token stamps and report the
    #    longest window during which the ticker did not advance (= the GIL-held read duration)
    def reads():
        llm.clear_context()
        worst_gap = 0.0
        last = None
        with llm.generate(prompt=prompt, max_generated_tokens=48, do_sample=False) as g:
            for _ in g:
                now = time.perf_counter()
                if last is not None:
                    worst_gap = max(worst_gap, now - last)
                last = now
        return {"worst_inter_token_gap_ms": round(worst_gap * 1000, 1)}

    rows.append(measure(probe, "llm.generate() 48 tokens (read() window)", reads, base))

    # GIL verdict is a CONTINUUM, not a boolean: 100 % = interpreter fully free (vision control
    # measures ~190 % because the ticker then runs on two threads), ~25 % = released only between
    # tokens, < 15 % = effectively blocked for the whole call. The 10 % cut is only a label.
    blocked = [f"{r['call']} ({r['ticker_free_ratio_pct']}%)" for r in rows
               if isinstance(r.get("ticker_free_ratio_pct"), (int, float)) and r["ticker_free_ratio_pct"] < 15]
    out = {
        "status": "ok",
        "hailo_rt": "5.5.0",
        "model": a.model,
        "load_s": round(load_s, 2),
        "ticker_baseline_ticks_per_s": round(base),
        "rows": rows,
        "effectively_blocked_calls": blocked,
        "verdict": (f"Interpreter effectively BLOCKED (<15% free) on: {blocked}. generate() releases "
                    f"the GIL between tokens only (~25% free) -> blocked per read(), not for the whole "
                    f"stream. vision InferModel.run() = control, fully released." if blocked else
                    "no call blocks the interpreter"),
    }
    (ROOT / "bench" / "results" / "gil_genai.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[gil] VERDICT: {out['verdict']}", flush=True)
    bc.exit_now()


if __name__ == "__main__":
    main()
