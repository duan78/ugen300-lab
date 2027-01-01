"""bench_json_prefilled.py - P1 (NEXT_WORKSTREAMS): first-pass JSON reliability of the
SDK's generate_json_prefilled() across the 10 zoo LLMs, with generate_json() (warm-KV
retry) as the fallback arm, plus the enable_thinking probe on DeepSeek-R1.

One LLM per process (run through bench_json_prefilled_all.py or with a hef argument).
Output: bench/results/json_prefilled_<stem>.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

SCHEMAS = [
    ("invoice", ["invoice_id", "vendor", "amount", "currency"],
     "Extract the invoice fields as JSON. The invoice from Acme Corp, number 4821, total 1299.50 euros."),
    ("weather", ["city", "unit", "condition"],
     "Give the current weather as JSON for Paris: temperature 18C, partly cloudy, metric units."),
    ("person", ["name", "age", "city"],
     "Describe this person as JSON: Marie Curie, 44 years old, lives in Paris."),
    ("order", ["id", "items", "total"],
     "Summarize this order as JSON: order A-7734, two items, total 58.90 euros."),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("hef")
    ap.add_argument("--save", default="")
    ap.add_argument("--enable-thinking-probe", action="store_true",
                    help="also probe set_chat_template_kwargs(enable_thinking=False) (R1)")
    a = ap.parse_args()

    import bench.bench_common as bc  # noqa: E402

    from ugen300.device import UGenDevice, exit_now
    from ugen300.llm import LLMEngine

    dev = UGenDevice()
    vd = dev.open()
    hef = Path(a.hef)
    t0 = time.perf_counter()
    eng = LLMEngine(hef, device=dev)
    load_s = time.perf_counter() - t0
    rows = []
    first_ok = 0
    retried_ok = 0
    for name, keys, prompt in SCHEMAS:
        t = time.perf_counter()
        r1 = eng.generate_json_prefilled(prompt, required_keys=keys, max_tokens=160)
        dt1 = time.perf_counter() - t
        row = {"schema": name, "first_pass_ok": bool(r1["ok"]), "reason": r1["reason"],
               "ms": round(dt1 * 1000), "data": r1["data"], "raw_head": r1["raw"][:80]}
        if not r1["ok"]:
            t = time.perf_counter()
            r2 = eng.generate_json(prompt, required_keys=keys, max_tokens=192)
            dt2 = time.perf_counter() - t
            row["retry_ok"] = bool(r2["ok"])
            row["retry_attempts"] = r2["attempts"]
            row["retry_ms"] = round(dt2 * 1000)
            if r2["ok"]:
                retried_ok += 1
        else:
            first_ok += 1
        rows.append(row)
        print(f"[p1] {hef.stem} {name}: first={row['first_pass_ok']} {row.get('reason','')}", flush=True)

    think = None
    if a.enable_thinking_probe:
        # does enable_thinking=False suppress the <think> block on R1-style models?
        try:
            eng.clear_context()
            eng._llm.set_chat_template_kwargs({'enable_thinking': False})
        except Exception as e:  # noqa: BLE001
            think = {"set_error": f"{type(e).__name__}: {str(e)[:80]}"}
        if think is None:
            out = eng.generate_raw("Q: What is 2+2? A:", max_tokens=64, temperature=0.0)
            think = {"raw_head": out[:120], "has_think": "<think>" in out}

    out = {
        "model": hef.stem, "status": "ok", "hef_size_mb": round(hef.stat().st_size / 1e6, 1),
        "load_s": round(load_s, 2), "hailo_rt": "5.5.0", "nnc_mhz": dev.telemetry().to_dict().get("nnc_mhz"),
        "host": bc.host_info(),
        "schemas": len(SCHEMAS),
        "first_pass_ok": first_ok,
        "retry_rescued": retried_ok,
        "first_pass_rate": round(first_ok / len(SCHEMAS), 2),
        "enable_thinking_probe": think,
        "rows": rows,
    }
    save = a.save or str(ROOT / "bench" / "results" / f"json_prefilled_{hef.stem}.json")
    Path(save).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[saved] {save}", flush=True)
    exit_now(0)


if __name__ == "__main__":
    main()
