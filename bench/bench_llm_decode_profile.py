"""bench_llm_decode_profile.py - where do the ~98 ms/token of the official LLM decode go? (perf 2027-01-02)

For Llama3.2-1B (and optionally more models), one generation with per-token timestamps:
  - inter-token interval distribution (min/p50/p90/p99/max) + drift (first vs last third)
  - host CPU consumed inside the decode window (time.process_time) vs wall time
    -> the complement is device wait (NPU + firmware + USB round trips)
  - trivial vs heavier callback body (string accumulation vs list append) to bound the
    host-side cost of the Python loop itself

Verdict rule: if host CPU share <= ~5% of the decode window, the loop is device-bound
and no host-side optimization can move tok/s; if it is high, the host loop is a target.

Usage: python bench/bench_llm_decode_profile.py [--models Llama3.2-1B-Instruct] [--max-tokens 128]
Output: bench/results/llm_decode_profile.json
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys_dir = str(ROOT / "bench")
if sys_dir not in __import__("sys").path:
    __import__("sys").path.insert(0, sys_dir)
import bench_common as bc  # noqa: E402

DEFAULT_MODELS = ["Llama3.2-1B-Instruct"]


def pct(values, p):
    if not values:
        return None
    s = sorted(values)
    k = max(0, min(len(s) - 1, int(round((p / 100.0) * (len(s) - 1)))))
    return round(s[k], 2)


def profile_model(name: str, max_tokens: int, prompt_text: str) -> dict:
    from hailo_platform.genai import LLM

    hef = ROOT / "models" / "genai" / f"{name}.hef"
    vd = bc.get_vdevice()
    t0 = time.perf_counter()
    llm = LLM(vd, str(hef))
    bc.keep(llm)
    load_s = time.perf_counter() - t0

    content = prompt_text if "llama" in name.lower() else [{"type": "text", "text": prompt_text}]
    prompt = [{"role": "user", "content": content}]
    n_in = len(llm.tokenize(prompt_text))

    runs = []
    for mode in ("append", "accumulate"):
        llm.clear_context()
        stamps = []
        chunk_chars = 0

        cpu0 = time.process_time()
        t_start = time.perf_counter()
        with llm.generate(prompt=prompt, max_generated_tokens=max_tokens,
                          do_sample=False) as gen:
            for tok in gen:
                now = time.perf_counter()
                stamps.append(now - t_start)
                if mode == "accumulate":
                    chunk_chars += len(tok)
                else:
                    _ = len(tok)
        wall_s = time.perf_counter() - t_start
        cpu_s = time.process_time() - cpu0

        ttft_s = stamps[0]
        intervals = [round((b - a) * 1000, 2) for a, b in zip(stamps, stamps[1:])]
        third = max(1, len(intervals) // 3)
        runs.append({
            "mode": mode,
            "output_tokens": len(stamps),
            "ttft_ms": round(ttft_s * 1000, 1),
            "decode_s": round(wall_s - ttft_s, 2),
            "decode_tok_s": round((len(stamps) - 1) / (wall_s - ttft_s), 2) if len(stamps) > 1 else None,
            "wall_s": round(wall_s, 2),
            "host_cpu_s": round(cpu_s, 3),
            "host_cpu_share_pct": round(100.0 * cpu_s / wall_s, 1) if wall_s > 0 else None,
            "host_cpu_ms_per_token": round(1000.0 * cpu_s / len(stamps), 2) if stamps else None,
            "interval_ms_p50": pct(intervals, 50),
            "interval_ms_p90": pct(intervals, 90),
            "interval_ms_p99": pct(intervals, 99),
            "interval_ms_max": pct(intervals, 100),
            "interval_first_third_mean_ms": round(statistics.mean(intervals[:third]), 1) if intervals else None,
            "interval_last_third_mean_ms": round(statistics.mean(intervals[-third:]), 1) if intervals else None,
            "chunk_chars_total": chunk_chars if mode == "accumulate" else None,
        })
        print(f"[decode-profile] {name} {json.dumps(runs[-1])}", flush=True)

    return {
        "model": name,
        "status": "ok",
        "hailo_rt": "5.5.0",
        "load_s": round(load_s, 1),
        "input_tokens": n_in,
        "max_generated_tokens": max_tokens,
        "runs": runs,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(DEFAULT_MODELS))
    ap.add_argument("--max-tokens", type=int, default=128)
    a = ap.parse_args()

    prompt_text = ("Explain in detail how a transformer neural network processes text, "
                   "covering attention, positional encoding and the feed-forward blocks. "
                   "Write a long, structured answer.")
    rows = [profile_model(m.strip(), a.max_tokens, prompt_text)
            for m in a.models.split(",") if m.strip()]

    best = [r for row in rows for r in row["runs"]]
    host_share = [r["host_cpu_share_pct"] for r in best if r["host_cpu_share_pct"] is not None]
    out = {
        "status": "ok",
        "rows": rows,
        "verdict": ("device-bound (no host-side gain available)" if max(host_share) <= 5.0
                    else f"host loop consumes up to {max(host_share)}% of the decode window -> target"),
        "host_cpu_share_pct_range": [min(host_share), max(host_share)] if host_share else None,
    }
    res = ROOT / "bench" / "results"
    res.mkdir(exist_ok=True)
    (res / "llm_decode_profile.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out["verdict"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
