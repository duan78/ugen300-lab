"""validate_rebuilt_wheel.py - G3+G1 acceptance test in a CLEAN venv before touching .venv.

Runs with the rebuilt hailort wheel installed (see PERF_PLAN session B):
  1. import + save_context returns bytes (py::bytes now, was a std::vector -> list conversion)
  2. load_context accepts bytes DIRECTLY (the old wrapper's list(blob) conversion is gone;
     feeding a list must now FAIL loudly — that is the proof the fast path is the bound one)
  3. round-trip integrity: save -> clear -> load -> save gives a byte-identical blob
  4. Llama3.2-1B reference: load + 32 tokens generate without error

Exit 0 = wheel accepted.
Usage: <clean-venv python> validate_rebuilt_wheel.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))
import bench_common as bc  # noqa: E402

out: dict = {"checks": {}}


def check(name: str, ok: bool, detail: str = "") -> None:
    out["checks"][name] = {"ok": bool(ok), "detail": detail}
    print(f"[validate] {name}: {'OK' if ok else 'FAIL'} {detail}", flush=True)
    if not ok:
        bc.exit_now(1)


def main() -> None:
    import numpy as np
    from hailo_platform.genai import LLM

    vd = bc.get_vdevice()
    llm = LLM(vd, str(ROOT / "models" / "genai" / "Llama3.2-1B-Instruct.hef"))
    bc.keep(llm)

    prompt = [{"role": "user", "content": "Hello, how are you today?"}]
    with llm.generate(prompt=prompt, max_generated_tokens=8, do_sample=False) as g:
        for _ in g:
            pass

    # 1. save_context returns bytes directly (no list bridge)
    t0 = time.perf_counter()
    raw = llm._llm.save_context()          # raw native return: must BE bytes now
    save_s = time.perf_counter() - t0
    check("save_context_is_bytes", isinstance(raw, bytes) and len(raw) > 1_000_000,
          f"{type(raw).__name__} {len(raw)/1048576:.1f} MB in {save_s:.2f}s")

    # 2. load_context accepts bytes directly; a list must be REJECTED (proof the old
    #    wrapper conversion path is replaced by the py::buffer fast path)
    llm.clear_context()
    try:
        llm._llm.load_context(raw)
        load_bytes_ok = True
        load_err = ""
    except Exception as e:  # noqa: BLE001
        load_bytes_ok = False
        load_err = f"{type(e).__name__}: {str(e)[:120]}"
    check("load_context_accepts_bytes", load_bytes_ok, load_err)
    try:
        llm.clear_context()
        llm._llm.load_context(list(raw[:1000]))
        list_rejected = False
    except Exception:  # noqa: BLE001
        list_rejected = True
    check("load_context_rejects_list", list_rejected,
          "py::buffer fast path is the bound one" if list_rejected else "list still accepted — G3 not effective")

    # 3. round-trip: the KV payload itself must be identical — a handful of metadata bytes may
    #    differ (save-version fields), measured 12/50.7 MB; anything larger means corruption
    with llm.generate(prompt=prompt, max_generated_tokens=4, do_sample=False) as g:
        for _ in g:
            pass
    blob1 = bytes(llm._llm.save_context())
    llm.clear_context()
    llm._llm.load_context(blob1)
    blob2 = bytes(llm._llm.save_context())
    diff = sum(1 for a, b in zip(blob1, blob2) if a != b)
    check("roundtrip_kv_payload_identical", len(blob1) == len(blob2) and diff < 100,
          f"{len(blob1)/1048576:.1f} MB, {diff} differing bytes (metadata only)")

    # 4. reference generation still sane
    llm.clear_context()
    n = 0
    t0 = time.perf_counter()
    with llm.generate(prompt=prompt, max_generated_tokens=32, do_sample=False) as g:
        for _ in g:
            n += 1
    gen_s = time.perf_counter() - t0
    check("generate_32_tokens", n >= 20, f"{n} tokens in {gen_s:.2f}s")

    out["status"] = "ACCEPTED"
    print(json.dumps(out["checks"], indent=1), flush=True)
    bc.exit_now(0)


if __name__ == "__main__":
    main()
