"""bench_kv_deferred_build.py - deferred vs legacy KV snapshot build on the metal (perf 2027-01-02).

Legacy (UGEN_KV_DEFER=0): the 2nd sighting of a system prompt blocks the request on
warm-up prefill + save_context + reload (~1.6-4 s on the USB link).
Deferred (default): the 2nd sighting answers via plain prefill; the snapshot is built in a
background thread AFTER the response; the 3rd sighting hits the same clean snapshot.

Sequence per mode: 4 requests sharing one >1500-char system prompt (Llama3.2-1B threshold),
1.5 s idle gap before the 3rd request to let the background build finish (realistic serving).

Usage: python bench/bench_kv_deferred_build.py [--model Llama3.2-1B-Instruct] [--max-tokens 64]
Output: bench/results/kv_deferred_build.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))
import bench_common as bc  # noqa: E402

QUESTION = "Donne trois conseils concrets pour sécuriser un serveur web exposé sur Internet."


def run_pass(eng, gap_s: float, max_tokens: int) -> dict:
    sys_prompt = {"role": "system", "content": (
        "Tu es un assistant technique specialise en infrastructure et securite informatique. "
        "Tu reponds en francais, de facon structuree et concise, avec des listes a puces. "
    ) * 10}  # ~2200 chars > 1500 (seuil 1B)
    rows = []
    for i in range(1, 5):
        if i == 3 and gap_s > 0:
            time.sleep(gap_s)
        msgs = [sys_prompt, {"role": "user", "content": f"{QUESTION} (variante {i})"}]
        t0 = time.perf_counter()
        chunks = list(eng.stream(msgs, max_tokens=max_tokens, temperature=0.0, do_sample=False))
        wall_ms = (time.perf_counter() - t0) * 1000.0  # includes the generator close (now cheap)
        flushed = eng.start_pending_build()  # the server hook, called AFTER the response closes
        st = dict(eng.last_stats)
        st["wall_ms"] = round(wall_ms, 1)
        st["build_flushed"] = flushed
        st["n_chunks"] = len(chunks)
        rows.append(st)
        print(f"[kv-defer] req{i}: {json.dumps({k: st[k] for k in ('auto_prefix_kv', 'kv_hit', 'kv_load_ms', 'ttft_ms', 'total_ms', 'wall_ms', 'build_flushed')})}", flush=True)
    return {"rows": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Llama3.2-1B-Instruct")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--gap-s", type=float, default=1.5)
    a = ap.parse_args()

    from ugen300.device import get_device, exit_now
    from ugen300.llm import KVCacheStore, LLMEngine

    dev = get_device()
    dev.open()
    eng = LLMEngine(ROOT / "models" / "genai" / f"{a.model}.hef", device=dev,
                    kv_cache=KVCacheStore(max_items=4))
    print(f"[kv-defer] model={a.model} load_s={eng.load_s:.1f}", flush=True)

    out: dict = {"status": "ok", "hailo_rt": "5.5.0", "model": a.model,
                 "max_tokens": a.max_tokens, "gap_s": a.gap_s}

    # legacy pass
    os.environ["UGEN_KV_DEFER"] = "0"
    eng._seen_sys_prefixes = {}
    eng.kv_cache = KVCacheStore(max_items=4)
    out["legacy"] = run_pass(eng, a.gap_s, a.max_tokens)

    # deferred pass (default)
    os.environ["UGEN_KV_DEFER"] = "1"
    eng._seen_sys_prefixes = {}
    eng.kv_cache = KVCacheStore(max_items=4)
    out["deferred"] = run_pass(eng, a.gap_s, a.max_tokens)
    eng.start_pending_build()
    eng._join_kv_build()

    def tot(p):
        return [r["wall_ms"] for r in p["rows"]]

    lg, df = tot(out["legacy"]), tot(out["deferred"])
    out["summary"] = {
        "legacy_wall_ms": lg,
        "deferred_wall_ms": df,
        "req2_saved_ms": round(lg[1] - df[1], 1),
        "req3_delta_ms": round(lg[2] - df[2], 1),
    }
    (ROOT / "bench" / "results" / "kv_deferred_build.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out["summary"], indent=2), flush=True)
    exit_now()


if __name__ == "__main__":
    main()
