"""bench_auto_prefix_kv.py - Live benchmark for automatic OpenAI system-prompt KV prefix caching.

Calls LLMEngine.stream() directly with plain OpenAI messages=[system, user] (NO prefix_messages)
on Llama3.2-1B-Instruct:
  1st call : cold (auto_prefix_kv='miss', full prefill)
  2nd call : warm-up & save (auto_prefix_kv='saved')
  3rd call : warm hit (auto_prefix_kv='hit', skips system prefill)
  4th call : warm hit on another question (auto_prefix_kv='hit')

Saves bench/results/auto_prefix_kv.json.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ugen300.device import get_device  # noqa: E402
from ugen300.llm import KVCacheStore, LLMEngine  # noqa: E402


def main() -> None:
    hef = ROOT / "models" / "genai" / "Llama3.2-1B-Instruct.hef"
    dev = get_device()
    eng = LLMEngine(hef, device=dev, kv_cache=KVCacheStore(), optimize_memory_on_device=True)
    # ~600 chars / ~130+ tokens repeated system prompt
    sys_prompt = (
        "You are an expert embedded AI systems engineer specializing in Hailo-10H NPU accelerators, "
        "USB-C bandwidth optimization, INT8 quantization fidelity, ONNX Runtime hybrid pipelines, "
        "CTranslate2 decoding, and zero-copy shared-memory IPC on Windows and Linux. "
        "Always respond clearly, concisely, and factually in English using short bullet points. "
        "Do not invent benchmark numbers, do not apologize, and keep every answer strictly under 40 words. "
        "When asked about hardware limits, mention DRAM capacity, USB link speed, and secure boot."
    )
    sys_msg = {"role": "system", "content": sys_prompt}
    queries = [
        "What is the role of INT8 quantization?",
        "Why use shared memory between processes?",
        "Why avoid loading CTranslate2 beside VDevice?",
        "What is a KV prefix cache?",
    ]
    rows = []
    for i, q in enumerate(queries, 1):
        t0 = time.perf_counter()
        out = "".join(eng.stream([sys_msg, {"role": "user", "content": q}], max_tokens=40, temperature=0.0))
        wall_ms = (time.perf_counter() - t0) * 1000.0
        st = dict(eng.last_stats)
        row = {
            "call": i,
            "query": q,
            "auto_prefix_kv": st.get("auto_prefix_kv"),
            "kv_hit": st.get("kv_hit"),
            "kv_load_ms": st.get("kv_load_ms"),
            "ttft_ms": st.get("ttft_ms"),
            "total_ms": round(wall_ms, 1),
            "decode_tok_s": st.get("decode_tok_s"),
            "output_tokens": st.get("output_tokens"),
            "answer_preview": out.strip()[:120],
        }
        rows.append(row)
        print(f"[auto-kv] #{i} mode={row['auto_prefix_kv']} hit={row['kv_hit']} "
              f"load={row['kv_load_ms']}ms ttft={row['ttft_ms']}ms total={row['total_ms']}ms "
              f"tok/s={row['decode_tok_s']}", flush=True)

    cold_ttft = rows[0]["ttft_ms"]
    warm_ttft = rows[2]["ttft_ms"]
    summary = {
        "model": hef.stem,
        "system_chars": len(sys_prompt),
        "cold_ttft_ms": cold_ttft,
        "warm_ttft_ms": warm_ttft,
        "ttft_speedup_x": round(cold_ttft / max(1e-6, warm_ttft), 2) if cold_ttft and warm_ttft else None,
        "kv_cache": eng.kv_cache.stats(),
        "calls": rows,
    }
    out_path = ROOT / "bench" / "results" / "auto_prefix_kv.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[auto-kv] saved {out_path} (cold={cold_ttft}ms -> warm={warm_ttft}ms, {summary['ttft_speedup_x']}x)", flush=True)
    import os
    os._exit(0)


if __name__ == "__main__":
    main()
