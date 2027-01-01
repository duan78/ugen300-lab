"""bench_auto_prefix_kv.py - Live benchmark for automatic OpenAI system-prompt KV prefix caching.

Default mode — calls LLMEngine.stream() with plain OpenAI messages=[system, user] (NO
prefix_messages) on Llama3.2-1B-Instruct:
  1st call : cold (auto_prefix_kv='miss', full prefill)
  2nd call : warm-up & save (auto_prefix_kv='saved')
  3rd call : warm hit (auto_prefix_kv='hit', skips system prefill)
  4th call : warm hit on another question (auto_prefix_kv='hit')
Saves bench/results/auto_prefix_kv.json.

--calibrate (2.1, REMAINING_WORKSTREAMS) — per-model prompt-length sweep: for each length L in
--lengths, measures cold (miss) vs warm-hit (3rd call) TTFT AND TOTAL wall time, then reports the
break-even length (warm_total < cold_total) that feeds AUTO_PREFIX_MIN_CHARS_BY_MODEL in
ugen300/llm.py. One short-lived subprocess per model (clean HailoRT release between models).
Saves bench/results/auto_prefix_kv_calibration.json.

Usage:
  python bench/bench_auto_prefix_kv.py
  python bench/bench_auto_prefix_kv.py --calibrate \
      [--models Llama3.2-1B-Instruct,Qwen2.5-1.5B-Instruct,Qwen3-4B-Instruct-2507] \
      [--lengths 100,300,600,1000,1600,2400,3200] [--max-tokens 40]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

RES = ROOT / "bench" / "results"
DEFAULT_MODELS = ["Llama3.2-1B-Instruct", "Qwen2.5-1.5B-Instruct", "Qwen3-4B-Instruct-2507"]
DEFAULT_LENGTHS = [100, 300, 600, 1000, 1600, 2400, 3200]

QUERIES = [
    "What is the role of INT8 quantization?",
    "Why use shared memory between processes?",
    "Why avoid loading CTranslate2 beside VDevice?",
    "What is a KV prefix cache?",
]

TAIL = ("Always respond clearly, concisely, and factually in English using short bullet points. "
        "Do not invent benchmark numbers, do not apologize, and keep every answer strictly under 40 words. "
        "When asked about hardware limits, mention DRAM capacity, USB link speed, and secure boot.")


def filler_prompt(n_chars: int) -> str:
    """Realistic system prompt of ~n_chars: knowledge filler + the fixed tail instructions."""
    filler = ("You are an expert embedded AI systems engineer specializing in Hailo-10H NPU accelerators, "
              "USB-C bandwidth optimization, INT8 quantization fidelity, ONNX Runtime hybrid pipelines, "
              "CTranslate2 decoding, and zero-copy shared-memory IPC on Windows and Linux. "
              "You have deployed production speech-to-text, retrieval-augmented generation, reranking, "
              "upscaling and object-detection services on USB AI accelerators, and you know the exact "
              "failure modes of quantized encoder tails, per-head quantization collapse and KV snapshots. ")
    body = (filler * (n_chars // max(1, len(filler)) + 1))[: max(0, n_chars - len(TAIL) - 1)]
    body = body[: body.rfind(" ") + 1] if " " in body else body  # cut on a word boundary
    return (body + " " + TAIL).strip()


def run_child(model: str, lengths: list[int], max_tokens: int) -> dict:
    """Calibration child: one VDevice, one LLM; prints __RESULT__{json} and os._exit(0)s."""
    import os

    # Force threshold=0 and synchronous snapshot build so EVERY length measures true
    # miss / saved / hit (otherwise call 3 absorbs the deferred build inline!).
    os.environ["UGEN_AUTO_PREFIX_MIN_CHARS"] = "0"
    os.environ["UGEN_KV_DEFER"] = "0"

    from ugen300.device import get_device
    from ugen300.llm import KVCacheStore, LLMEngine

    hef = ROOT / "models" / "genai" / f"{model}.hef"
    dev = get_device()
    eng = LLMEngine(hef, device=dev, kv_cache=KVCacheStore(), optimize_memory_on_device=True)
    sys_msg = {"role": "system", "content": ""}
    rows = []
    for L in lengths:
        sys_msg["content"] = filler_prompt(L)
        q = QUERIES[0]
        rec: dict = {"chars": len(sys_msg["content"]), "model": model}
        for call, tag in ((1, "cold"), (2, "saved"), (3, "warm")):
            t0 = time.perf_counter()
            out = "".join(eng.stream([dict(sys_msg), {"role": "user", "content": q}],
                                     max_tokens=max_tokens, temperature=0.0))
            wall_ms = (time.perf_counter() - t0) * 1000.0
            st = dict(eng.last_stats)
            rec[f"{tag}_mode"] = st.get("auto_prefix_kv")
            rec[f"{tag}_ttft_ms"] = st.get("ttft_ms")
            rec[f"{tag}_total_ms"] = round(wall_ms, 1)
            if tag == "warm":
                rec["kv_load_ms"] = st.get("kv_load_ms")
                rec["warm_answer"] = out.strip()[:80]
        cold, warm = rec["cold_total_ms"], rec["warm_total_ms"]
        rec["net_gain_ms"] = round(cold - warm, 1)
        rec["breaks_even"] = bool(cold and warm and warm < cold)
        rows.append(rec)
        print(f"[auto-kv-cal] {model} chars={rec['chars']} cold={cold}ms warm={warm}ms "
              f"ttft {rec['cold_ttft_ms']}->{rec['warm_ttft_ms']}ms gain={rec['net_gain_ms']}ms",
              flush=True)
    ok = [r for r in rows if r["breaks_even"]]
    be = min((r["chars"] for r in ok), default=None)
    res = {"model": model, "rows": rows, "break_even_chars": be,
           "kv_cache": eng.kv_cache.stats()}
    print("__RESULT__" + json.dumps(res, ensure_ascii=False), flush=True)
    os._exit(0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibrate", action="store_true", help="2.1 per-model length sweep")
    ap.add_argument("--models", default=",".join(DEFAULT_MODELS))
    ap.add_argument("--lengths", default=",".join(str(x) for x in DEFAULT_LENGTHS))
    ap.add_argument("--max-tokens", type=int, default=40)
    ap.add_argument("--child", help="internal: single-model calibration child")
    ap.add_argument("--save-prefix", default="auto_prefix_kv",
                    help="output basename in bench/results/ (default auto_prefix_kv -> "
                         "auto_prefix_kv.json + auto_prefix_kv_calibration.json); use e.g. "
                         "auto_prefix_kv_linux on the Ubuntu box so it does not overwrite the "
                         "Windows campaign files")
    a = ap.parse_args()

    if a.child:
        run_child(a.child, [int(x) for x in a.lengths.split(",") if x.strip()], a.max_tokens)
        return

    if a.calibrate:
        rows = []
        for model in [m.strip() for m in a.models.split(",") if m.strip()]:
            hef = ROOT / "models" / "genai" / f"{model}.hef"
            if not hef.exists():
                print(f"[auto-kv-cal] SKIP {model}: {hef} missing", flush=True)
                continue
            cmd = [sys.executable, str(Path(__file__).resolve()), "--calibrate", "--child", model,
                   "--lengths", a.lengths, "--max-tokens", str(a.max_tokens)]
            p = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=3600,
                               encoding="utf-8", errors="replace")
            line = [l for l in p.stdout.splitlines() if l.startswith("__RESULT__")]
            if p.returncode == 0 and line:
                rows.append(json.loads(line[-1].split("__RESULT__", 1)[1]))
            else:
                rows.append({"model": model, "status": "failed", "returncode": p.returncode,
                             "tail": ((p.stderr or "") + (p.stdout or ""))[-300:]})
            print(f"[auto-kv-cal] {model} done (rc={p.returncode})", flush=True)
        ok = [r for r in rows if r.get("break_even_chars") is not None]
        out = {
            "status": "ok" if ok else "failed",
            "hailo_rt": "5.5.0",
            "recommended_thresholds": {r["model"]: r["break_even_chars"] for r in ok},
            "note": "break_even_chars = smallest measured prompt length where the warm-hit "
                    "TOTAL beats the cold TOTAL (kv_load_ms included); thresholds are set "
                    "slightly above it for margin",
            "rows": rows,
        }
        pth = RES / f"{a.save_prefix}_calibration.json"
        pth.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(out, indent=2, ensure_ascii=False), flush=True)
        return

    # ---- original single-model flow (kept for the headline number) ----
    from ugen300.device import get_device
    from ugen300.llm import KVCacheStore, LLMEngine

    hef = ROOT / "models" / "genai" / "Llama3.2-1B-Instruct.hef"
    dev = get_device()
    eng = LLMEngine(hef, device=dev, kv_cache=KVCacheStore(), optimize_memory_on_device=True)
    sys_prompt = filler_prompt(600)  # ~600 chars / ~130+ tokens repeated system prompt
    sys_msg = {"role": "system", "content": sys_prompt}
    rows = []
    for i, q in enumerate(QUERIES, 1):
        t0 = time.perf_counter()
        out = "".join(eng.stream([sys_msg, {"role": "user", "content": q}], max_tokens=a.max_tokens,
                                 temperature=0.0))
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
    out_path = RES / f"{a.save_prefix}.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[auto-kv] saved {out_path} (cold={cold_ttft}ms -> warm={warm_ttft}ms, {summary['ttft_speedup_x']}x)", flush=True)
    import os
    os._exit(0)


if __name__ == "__main__":
    main()
