"""A/B benchmark for P-04 / 6-O06: UGEN_KV_SKIP_DEFER_CONTINUABLE=0 vs 1 on real hardware.

NOTE (8-R09 / 8-C13): the currently committed ``bench/results/p04_kv_defer_ab.json`` was
produced by an earlier buggy version of this script (which queried the nonexistent key
``"incremental"`` instead of ``"incremental_prefill"``, omitted ``"kv_build_deferred"``,
and ran only n=1 sample per arm). Re-run this script on hardware with ``--samples 5`` to
replace the stale JSON artifact.

Usage:
    .venv/Scripts/python.exe bench/bench_p04_kv_defer_ab.py --samples 5
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
RESULT_PATH = ROOT / "bench" / "results" / "p04_kv_defer_ab.json"

SYS_PROMPT = (
    "You are a concise, accurate systems engineering assistant specializing in embedded NPU runtimes, "
    "USB DMA transport, quantization, KV caching, and OpenAI-compatible inference servers. "
    "Always answer briefly in English with exact facts. " * 4
)


def extract_turn_row(turn_idx: int, wall_ms: float, stats: dict[str, Any]) -> dict[str, Any]:
    """Build one turn record from ``LLMEngine.last_stats`` using the real stat keys."""
    return {
        "turn": turn_idx,
        "wall_ms": round(float(wall_ms), 1),
        "ttft_ms": stats.get("ttft_ms"),
        "incremental_prefill": stats.get("incremental_prefill"),
        "kv_build_deferred": stats.get("kv_build_deferred"),
        "kv_hit": stats.get("kv_hit"),
        "output_tokens": stats.get("output_tokens"),
    }


def _stats_summary(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"n": 0, "mean": None, "median": None, "min": None, "max": None}
    return {
        "n": len(values),
        "mean": round(statistics.fmean(values), 2),
        "median": round(statistics.median(values), 2),
        "min": round(min(values), 2),
        "max": round(max(values), 2),
    }


def aggregate_samples(samples_by_arm: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Compute mean/median per arm across repeated 3-turn samples."""
    summary: dict[str, Any] = {}
    for arm, runs in samples_by_arm.items():
        totals = [round(sum(float(t["wall_ms"]) for t in r["turns"]), 1) for r in runs]
        turn2_ttft = [
            float(t["ttft_ms"])
            for r in runs
            for t in r["turns"]
            if t["turn"] == 2 and t.get("ttft_ms") is not None
        ]
        inc_turn2 = sum(
            1 for r in runs for t in r["turns"]
            if t["turn"] == 2 and t.get("incremental_prefill") is True
        )
        deferred_turn1 = sum(
            1 for r in runs for t in r["turns"]
            if t["turn"] == 1 and t.get("kv_build_deferred") is True
        )
        summary[arm] = {
            "n": len(runs),
            "total_wall_ms": _stats_summary(totals),
            "turn2_ttft_ms": _stats_summary(turn2_ttft),
            "turn2_incremental_prefill_count": inc_turn2,
            "turn1_kv_build_deferred_count": deferred_turn1,
        }
    if "skip_0" in summary and "skip_1" in summary:
        m0 = summary["skip_0"]["total_wall_ms"]["mean"]
        m1 = summary["skip_1"]["total_wall_ms"]["mean"]
        med0 = summary["skip_0"]["total_wall_ms"]["median"]
        med1 = summary["skip_1"]["total_wall_ms"]["median"]
        summary["delta_skip1_minus_skip0"] = {
            "total_wall_mean_ms": round(m1 - m0, 2) if (m0 is not None and m1 is not None) else None,
            "total_wall_median_ms": round(med1 - med0, 2) if (med0 is not None and med1 is not None) else None,
        }
    return summary


def _run_one(skip_flag: str) -> dict[str, Any]:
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
    turns.append({
        "turn": i + 1,
        "wall_ms": wall_ms,
        "ttft_ms": st.get("ttft_ms"),
        "incremental_prefill": st.get("incremental_prefill"),
        "kv_build_deferred": st.get("kv_build_deferred"),
        "kv_hit": st.get("kv_hit"),
        "output_tokens": st.get("output_tokens"),
    })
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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="P-04 / 6-O06 A/B benchmark for UGEN_KV_SKIP_DEFER_CONTINUABLE.")
    ap.add_argument("--samples", type=int, default=5, help="Number of interleaved samples per arm (default: 5).")
    args = ap.parse_args(argv)
    if args.samples < 1:
        ap.error("--samples must be >= 1")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    samples_by_arm: dict[str, list[dict[str, Any]]] = {"skip_0": [], "skip_1": []}
    for idx in range(args.samples):
        order = ("0", "1") if idx % 2 == 0 else ("1", "0")
        for flag in order:
            samples_by_arm[f"skip_{flag}"].append(_run_one(flag))

    summary = aggregate_samples(samples_by_arm)
    out = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "model": "Llama3.2-1B-Instruct.hef",
        "samples_per_arm": args.samples,
        "summary": summary,
        "skip_0": samples_by_arm["skip_0"],
        "skip_1": samples_by_arm["skip_1"],
    }
    RESULT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
