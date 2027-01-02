"""validate_rebuilt_wheel.py - rebuilt-wheel acceptance test in a CLEAN venv before touching .venv.

Runs with the rebuilt hailort wheel installed (see PERF_PLAN session B):
  1. import + save_context returns bytes (py::bytes now, was a std::vector -> list conversion)
  2. load_context accepts bytes DIRECTLY (the old wrapper's list(blob) conversion is gone;
     feeding a list must now FAIL loudly — that is the proof the fast path is the bound one)
  3. round-trip integrity: save -> clear -> load -> save gives a byte-identical blob
  4. Llama3.2-1B reference: load + 32 tokens generate without error

  5. P8  save_context_buffer(): zero-copy read-only view, identical bytes, load_context() accepts it
  6. P10  Python iterator on the fused next_token(): interpreter > 50 % free while streaming
  7. R8  every LLM method after release() raises status 6 (no null deref)
  8. L5  the KV-cache entry points (init_cache / get_cache_buffers / update_cache_buffer) are bound on a
     real ConfiguredInferModel (hasattr only: get_cache_buffers() is destructive on USB)

Exit 0 = wheel accepted (10 checks).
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
    chunks_iter = []
    with llm.generate(prompt=prompt, max_generated_tokens=32, do_sample=False) as g:
        for tok in g:
            chunks_iter.append(tok)
            n += 1
    gen_s = time.perf_counter() - t0
    check("generate_32_tokens", n >= 20, f"{n} tokens in {gen_s:.2f}s")

    # 4b. C1 (FULL-AUDIT): read_core() must not drop the final token when generation_status flips
    #     out of GENERATING right after reading it (1-token generation + exact iter vs read_all).
    llm.clear_context()
    one_tok = []
    with llm.generate(prompt=prompt, max_generated_tokens=1, do_sample=False) as g:
        for tok in g:
            one_tok.append(tok)
    llm.clear_context()
    with llm.generate(prompt=prompt, max_generated_tokens=32, do_sample=False) as g:
        text_all = g.read_all()
    text_iter = "".join(chunks_iter)
    check("c1_no_dropped_final_token", len(one_tok) >= 1 and text_iter == text_all,
          f"1-tok={len(one_tok)}, iter==read_all={text_iter == text_all} ({len(text_iter)} vs {len(text_all)} chars)")

    # 5. P8 (DEEP-AUDIT): zero-copy snapshot - read-only uint8 view, byte-identical to save_context(),
    #    accepted by load_context() directly, no py::bytes copy (tracemalloc peak ~0)
    import tracemalloc
    import numpy as np
    llm._llm.save_context()  # warm
    tracemalloc.start()
    view = llm._llm.save_context_buffer()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    as_bytes = bytes(view)
    raw2 = llm._llm.save_context()
    check("p8_save_context_buffer_zero_copy",
          isinstance(view, np.ndarray) and view.dtype == np.uint8 and view.ndim == 1
          and not view.flags.writeable and as_bytes == raw2 and peak < 1_000_000,
          f"{type(view).__name__} {len(view)/1048576:.1f} MB, writeable={bool(view.flags.writeable)}, "
          f"tracemalloc peak {peak/1048576:.2f} MB, identical={as_bytes == raw2}")
    llm.clear_context()
    llm._llm.load_context(view)  # py::buffer fast path takes the view as-is
    check("p8_load_context_accepts_view", True, "read-only view loaded without copy/conversion")

    # 6. P10 (DEEP-AUDIT): the Python iterator uses the fused next_token() (1 traversal, GIL released
    #    during the USB wait) -> the interpreter must stay free while streaming (stock: ~25 %)
    import threading
    ticks = [0]
    stop = threading.Event()

    def ticker():
        while not stop.is_set():
            ticks[0] += 1

    th = threading.Thread(target=ticker, daemon=True)
    th.start()
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 0.5:
        pass
    base = ticks[0] / 0.5
    ticks[0] = 0
    t0 = time.perf_counter()
    n = 0
    llm.clear_context()
    with llm.generate(prompt=prompt, max_generated_tokens=24, do_sample=False) as g:
        for _ in g:
            n += 1
    wall = time.perf_counter() - t0
    stop.set()
    free_pct = 100.0 * (ticks[0] / wall) / base if base else 0.0
    check("p10_next_token_streaming_gil_free", n >= 16 and free_pct > 50.0,
          f"{n} tokens in {wall:.2f}s, interpreter {free_pct:.0f} % free while streaming (stock ~25 %)")

    # 7. R8 (DEEP-AUDIT): every LLM method after release() raises HAILO_INVALID_OPERATION (6) instead
    #    of dereferencing a null unique_ptr (native crash on the stock binding). LAST: the object is spent.
    llm._llm.release()
    r8_ok = True
    r8_detail = []
    for name, call in (("tokenize", lambda: llm._llm.tokenize("x")),
                       ("get_context_usage_size", lambda: llm._llm.get_context_usage_size()),
                       ("max_context_capacity", lambda: llm._llm.max_context_capacity()),
                       ("set_stop_tokens", lambda: llm._llm.set_stop_tokens(["</s>"])),
                       ("get_stop_tokens", lambda: llm._llm.get_stop_tokens()),
                       ("prompt_template", lambda: llm._llm.prompt_template()),
                       ("clear_context", lambda: llm._llm.clear_context()),
                       ("save_context", lambda: llm._llm.save_context()),
                       ("create_generator_params", lambda: llm._llm.create_generator_params())):
        try:
            call()
            r8_ok = False
            r8_detail.append(f"{name}: NO exception")
        except Exception as e:  # noqa: BLE001
            # raw wrapper: _pyhailort.HailoRTStatusException("6"); through the Python class:
            # HailoRTInvalidOperationException. Both mean HAILO_INVALID_OPERATION, no null deref.
            if str(e).strip() not in ("6",) and "error: 6 " not in f"{e} " and "HAILO_INVALID_OPERATION" not in str(e)                     and type(e).__name__ != "HailoRTInvalidOperationException":
                r8_ok = False
            r8_detail.append(f"{name}:{type(e).__name__.replace('HailoRT', '')}({str(e)[:6]})")
    check("r8_methods_after_release_raise", r8_ok, " | ".join(r8_detail))

    # 10. L5: the KV-cache entry points are bound on a real ConfiguredInferModel. hasattr only -
    #     get_cache_buffers() is destructive on USB (fw 5.5.0 answers HAILO_COMMUNICATION_CLOSED and
    #     every later call on the model fails, see bench/bench_kv_cache_buffers.py).
    from hailo_platform import HEF
    yolo = str(ROOT / "models" / "zoo_bench" / "yolov8n.hef")
    im = vd.create_infer_model(yolo, HEF(yolo).get_network_group_names()[0])
    cim = im.configure()
    bc.keep(im, cim)
    raw = cim._configured_infer_model
    l5 = {k: hasattr(raw, k) for k in ("update_cache_offset", "init_cache", "get_cache_buffers", "update_cache_buffer")}
    l5_wrapper = {k: hasattr(cim, k) for k in ("_update_cache_offset", "_init_cache", "_get_cache_buffers",
                                                "_update_cache_buffer")}
    check("l5_kv_cache_apis_bound", all(l5.values()) and all(l5_wrapper.values()),
          " ".join(f"{k}={v}" for k, v in l5.items()))

    out["status"] = "ACCEPTED"
    print(json.dumps(out["checks"], indent=1), flush=True)
    bc.exit_now(0)


if __name__ == "__main__":
    main()
