"""A/B benchmark for P-04 / 6-O06: UGEN_KV_SKIP_DEFER_CONTINUABLE=0 vs 1 on real hardware."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULT_PATH = ROOT / "bench" / "results" / "p04_kv_defer_ab.json"

SYS_PROMPT = (
    "You are a concise, accurate systems engineering assistant specializing in embedded NPU runtimes, "
    "USB DMA transport, quantization, KV caching, and OpenAI-compatible inference servers. "
    "Always answer briefly in English with exact facts. " * 4
)


def _run_one(skip_flag: str) -> dict:
    code = r"""
import json, os, sys, time
sys.path.insert(0, os.getcwd())
from ugen300.llm import LLMEngine
eng = LLMEngine("models/genai/Llama3.2-1B-Instruct.hef")
sys_msg = json.loads(os.environ["P04_SYS"])
turns = []
history = [{"role": "system", "content": sys_msg}]
for i, q in enumerate(["Say hello in 5 words.", "Name one advantage of DMA.", "Summarize in 5 words."]):
    history.append({"role": "user", "content": q})
    t0 = time.perf_counter()
    txt = "".join(eng.stream(history, max_tokens=24, temperature=0.0))
    wall_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    st = dict(eng.last_stats)
    turns.append({"turn": i + 1, "wall_ms": wall_ms, "ttft_ms": st.get("ttft_ms"), "incremental": st.get("incremental"), "kv_hit": st.get("kv_hit"), "output_tokens": st.get("output_tokens")})
    history.append({"role": "assistant", "content": txt})
print("P04_JSON=" + json.dumps({"skip_flag": os.environ.get("UGEN_KV_SKIP_DEFER_CONTINUABLE"), "turns": turns}))
"""
    env = dict(os.environ)
    env["UGEN_KV_SKIP_DEFER_CONTINUABLE"] = skip_flag
    env["P04_SYS"] = json.dumps(SYS_PROMPT)
    r = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=180)
    if r.returncode != 0:
        raise RuntimeError(f"skip={skip_flag} failed: {r.stderr[-400:]}")
    for line in r.stdout.splitlines():
        if line.startswith("P04_JSON="):
            return json.loads(line[len("P04_JSON="):])
    raise RuntimeError(f"missing P04_JSON output: {r.stdout[-400:]}")


def main() -> None:
    res0 = _run_one("0")
    res1 = _run_one("1")
    t0_sum = round(sum(t["wall_ms"] for t in res0["turns"]), 1)
    t1_sum = round(sum(t["wall_ms"] for t in res1["turns"]), 1)
    out = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "model": "Llama3.2-1B-Instruct.hef",
        "skip_0": res0,
        "skip_1": res1,
        "total_wall_ms": {"skip_0": t0_sum, "skip_1": t1_sum, "delta_ms": round(t1_sum - t0_sum, 1)},
    }
    RESULT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
