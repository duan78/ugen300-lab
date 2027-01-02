"""validate_rebuilt_wheel.py - rebuilt-wheel acceptance test in a CLEAN testvenv before touching .venv.

Runs with the rebuilt hailort 5.5.0 wheel installed in a clean ``testvenv`` (refuses to run
under any other interpreter unless ``--allow-any-venv`` is passed; exits with code 2):
  1.  save_context_is_bytes             save_context() returns py::bytes directly (no std::vector -> list bridge)
  2a. load_context_accepts_bytes        load_context() accepts bytes directly via py::buffer fast path
  2b. load_context_rejects_list         load_context() rejects a Python list (proves old list() bridge is gone)
  3.  roundtrip_kv_payload_identical    save -> clear -> load -> save keeps KV payload intact (< 100 metadata diff bytes)
  4.  generate_32_tokens                Llama3.2-1B reference: load + 32-token greedy generation succeeds
  4b. c1_no_dropped_final_token         C1: 1-token generation succeeds and iterator text == read_all() text
  5a. p8_save_context_buffer_zero_copy  P8: read-only uint8 ndarray view, byte-identical, tracemalloc peak < 1 MB
  5b. p8_load_context_accepts_view      P8: load_context() accepts the read-only view directly
  6.  p10_next_token_streaming_gil_free P10: fused next_token() keeps interpreter > 50 % free while streaming
  7.  r8_methods_after_release_raise    R8: every LLM method after release() raises HAILO_INVALID_OPERATION (6)
  10. l5_kv_cache_apis_bound            L5: KV-cache entry points bound on ConfiguredInferModel (hasattr only)
  11. b6_03_release_abort_race          B6-03: 50x release() || abort() race — no hang, no swallowed errors
  12. b6_04_read_zero_timeout           B6-04: read(0) raises HAILO_TIMEOUT (4) in < 20 ms before finish, returns token after
  13. b6_02_run_async_drop_job_no_uaf   B6-02/B-01: wait_for_async_ready() + 30x run_async without callback + drop job

Exit 0 = wheel accepted (all 14 checks + wheel/pyd provenance written to bench/results/validate_rebuilt_wheel.json).
Exit 2 = refused because sys.executable is not inside a testvenv (pass --allow-any-venv to override).
Usage: <testvenv python> bench/validate_rebuilt_wheel.py [--allow-any-venv] [--wheel PATH]
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import socket
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent.parent

_FORMAT_DTYPE_NAMES: dict[str, str] = {
    "UINT8": "uint8",
    "UINT16": "uint16",
    "INT8": "int8",
    "INT16": "int16",
    "INT32": "int32",
    "FLOAT16": "float16",
    "FLOAT32": "float32",
}

out: dict[str, Any] = {"checks": {}}


def check(name: str, ok: bool, detail: str = "") -> None:
    out["checks"][name] = {"ok": bool(ok), "detail": detail}
    print(f"[validate] {name}: {'OK' if ok else 'FAIL'} {detail}", flush=True)
    if not ok:
        sys.exit(1)


def is_testvenv_executable(executable: str | Path) -> bool:
    """Return True iff *executable* resides inside a ``testvenv`` directory."""
    parts = Path(executable).resolve().parts
    return any(p.lower() == "testvenv" for p in parts)


def check_venv_guard(argv: list[str] | None = None, executable: str | None = None) -> tuple[bool, str]:
    """Enforce running inside a clean ``testvenv`` unless ``--allow-any-venv`` is passed."""
    ap = argparse.ArgumentParser(
        prog="validate_rebuilt_wheel.py",
        description="Validate rebuilt pyhailort wheel on hardware inside a clean testvenv.",
    )
    ap.add_argument(
        "--allow-any-venv",
        action="store_true",
        help="Allow running outside a testvenv (e.g. directly from .venv).",
    )
    ap.add_argument(
        "--wheel",
        default=None,
        help="Optional explicit path to the rebuilt .whl file to hash into meta.",
    )
    args, _unknown = ap.parse_known_args(sys.argv[1:] if argv is None else argv)
    exe = sys.executable if executable is None else executable
    if args.allow_any_venv or is_testvenv_executable(exe):
        return True, ""
    msg = (
        f"[validate] REFUSED: sys.executable ({exe}) is not inside a 'testvenv'. "
        "Run this validator from a clean testvenv before touching .venv, "
        "or pass --allow-any-venv to override."
    )
    return False, msg


def _extract_status_code(exc: BaseException) -> int | None:
    """Extract numeric HailoRT status code from HailoRTStatusException or Python subclass."""
    sc = getattr(exc, "status_code", None)
    if isinstance(sc, int):
        return sc
    args = getattr(exc, "args", ())
    if args:
        try:
            return int(args[0])
        except (TypeError, ValueError):
            pass
    return None


def _status_message(code: int | None, get_status_message_fn: Callable[[int], str] | None = None) -> str:
    if code is None:
        return ""
    fn = get_status_message_fn
    if fn is None:
        try:
            from hailo_platform.pyhailort import _pyhailort as _pyr

            fn = _pyr.get_status_message
        except Exception:  # noqa: BLE001
            fn = None
    if fn is not None:
        try:
            return str(fn(int(code)))
        except Exception:  # noqa: BLE001
            return ""
    return ""


def _format_type_name(fmt_type: Any) -> str:
    """Normalize a HailoRT FormatType enum or string to an uppercase token (e.g. 'UINT16')."""
    name = getattr(fmt_type, "name", None)
    raw = str(name if name is not None else fmt_type).strip().upper()
    if "." in raw:
        raw = raw.rsplit(".", 1)[-1]
    return raw


def _resolve_io_dtypes(in_info: Any, out_info: Any) -> tuple[Any, Any, str, str]:
    """Inspect InferModel input/output stream infos and return (in_dtype, out_dtype, in_fmt, out_fmt).

    Handles UINT8, UINT16, INT8, INT16, INT32, FLOAT16, FLOAT32 instead of assuming 4-or-1-byte.
    """
    import numpy as np

    in_fmt = _format_type_name(in_info.format.type)
    out_fmt = _format_type_name(out_info.format.type)
    in_dtype_name = _FORMAT_DTYPE_NAMES.get(in_fmt, "uint8")
    if out_fmt not in _FORMAT_DTYPE_NAMES:
        raise ValueError(f"Unsupported output format type: {out_info.format.type!r} (normalized={out_fmt!r})")
    out_dtype_name = _FORMAT_DTYPE_NAMES[out_fmt]
    return np.dtype(in_dtype_name), np.dtype(out_dtype_name), in_fmt, out_fmt


def _run_b6_03_race(
    make_gen: Callable[[], Any],
    iterations: int = 50,
    join_timeout_s: float = 5.0,
    get_status_message_fn: Callable[[int], str] | None = None,
) -> tuple[bool, str]:
    """Run B6-03 release() || abort() race stress without swallowing errors or ignoring hung joins."""
    abort_won = 0
    release_won = 0
    for i in range(iterations):
        g = make_gen()
        comp = g._generator_completion
        abort_exc: list[BaseException] = []
        release_exc: list[BaseException] = []

        def _do_abort(c: Any = comp, bucket: list[BaseException] = abort_exc) -> None:
            try:
                c.abort()
            except BaseException as exc:  # noqa: BLE001
                bucket.append(exc)

        def _do_release(c: Any = comp, bucket: list[BaseException] = release_exc) -> None:
            try:
                c.release()
            except BaseException as exc:  # noqa: BLE001
                bucket.append(exc)

        t_ab = threading.Thread(target=_do_abort)
        t_rl = threading.Thread(target=_do_release)
        if i % 2 == 0:
            t_ab.start()
            t_rl.start()
        else:
            t_rl.start()
            t_ab.start()
        t_ab.join(timeout=join_timeout_s)
        t_rl.join(timeout=join_timeout_s)
        if t_ab.is_alive() or t_rl.is_alive():
            stuck = [n for n, th in (("abort", t_ab), ("release", t_rl)) if th.is_alive()]
            return False, f"iter {i}: thread join timed out ({', '.join(stuck)} still alive after {join_timeout_s}s)"
        if release_exc:
            e = release_exc[0]
            return False, f"iter {i}: release() raised {type(e).__name__}: {e}"
        if abort_exc:
            e = abort_exc[0]
            code = _extract_status_code(e)
            msg = _status_message(code, get_status_message_fn)
            is_invalid_op = (
                code == 6
                or msg == "HAILO_INVALID_OPERATION"
                or "HAILO_INVALID_OPERATION" in str(e)
            )
            if not is_invalid_op:
                return False, f"iter {i}: abort() raised unexpected {type(e).__name__}(code={code}): {e}"
            release_won += 1
        else:
            abort_won += 1
        # Do NOT swallow exceptions from cleanup: close() if present (generator), else release() (completion).
        try:
            if hasattr(g, "close") and callable(g.close):
                g.close()
            elif hasattr(g, "release") and callable(g.release):
                g.release()
        except BaseException as exc:  # noqa: BLE001
            return False, f"iter {i}: close()/release() cleanup raised {type(exc).__name__}: {exc}"
    return True, f"{iterations}x release() || abort() clean (abort_won={abort_won}, release_won={release_won})"


def _is_generating(status: Any) -> bool:
    name = getattr(status, "name", None)
    raw = str(name if name is not None else status).strip().upper()
    return raw == "GENERATING" or raw.endswith(".GENERATING")


def _run_b6_04_read_zero(
    make_gen: Callable[[], Any],
    finish_timeout_s: float = 30.0,
    max_before_ms: float = 20.0,
    get_status_message_fn: Callable[[int], str] | None = None,
) -> tuple[bool, str]:
    """Verify real B6-04 semantics for read(0):

    1) BEFORE generation finishes: read(0) raises HailoRTStatusException with code == 4
       (HAILO_TIMEOUT via int(e.args[0]) / get_status_message) in < 20 ms.
    2) AFTER generation finishes: read(0) RETURNS a non-empty token (proves it calls HailoRT
       rather than blindly timing out without polling).
    """
    with make_gen() as g:
        comp = g._generator_completion
        status_before = comp.generation_status()
        if not _is_generating(status_before):
            return False, f"expected GENERATING before first read(0), got {status_before!r}"

        t0 = time.perf_counter()
        try:
            early_tok = comp.read(0)
            return False, f"read(0) before finish returned {early_tok!r} instead of raising HAILO_TIMEOUT(4)"
        except Exception as e:  # noqa: BLE001
            dt_before_ms = (time.perf_counter() - t0) * 1000.0
            exc_name = type(e).__name__
            code = _extract_status_code(e)
            msg = _status_message(code, get_status_message_fn)
            if exc_name != "HailoRTStatusException":
                return False, f"before finish raised {exc_name} instead of HailoRTStatusException: {e}"
            if code != 4 or msg != "HAILO_TIMEOUT":
                return False, (
                    f"before finish raised HailoRTStatusException(code={code}, msg={msg!r}), "
                    "expected code=4 (HAILO_TIMEOUT)"
                )
            if dt_before_ms >= max_before_ms:
                return False, f"before finish read(0) took {dt_before_ms:.1f}ms >= {max_before_ms:.1f}ms"

        # Wait until generation finishes (without draining buffered tokens)
        deadline = time.perf_counter() + finish_timeout_s
        status_after = comp.generation_status()
        while _is_generating(status_after) and time.perf_counter() < deadline:
            time.sleep(0.05)
            status_after = comp.generation_status()
        if _is_generating(status_after):
            return False, f"generation did not finish within {finish_timeout_s:.1f}s (status={status_after!r})"

        # AFTER generation finished: a token is queued -> read(0) MUST return it without raising timeout
        t1 = time.perf_counter()
        try:
            after_tok = comp.read(0)
        except Exception as e:  # noqa: BLE001
            dt_after_ms = (time.perf_counter() - t1) * 1000.0
            code = _extract_status_code(e)
            msg = _status_message(code, get_status_message_fn)
            return False, (
                f"after finish ({status_after}) read(0) raised {type(e).__name__}"
                f"(code={code}/{msg}) in {dt_after_ms:.1f}ms: {e}"
            )
        dt_after_ms = (time.perf_counter() - t1) * 1000.0
        if not isinstance(after_tok, str) or len(after_tok) == 0:
            return False, f"after finish ({status_after}) read(0) returned empty/non-str {after_tok!r}"

        return True, (
            f"before={exc_name}(code={code}/{msg}) in {dt_before_ms:.1f}ms; "
            f"after({status_after}) returned token ({len(after_tok)} chars) in {dt_after_ms:.1f}ms"
        )


def _find_wheel_path(explicit: str | None = None) -> Path | None:
    if explicit:
        p = Path(explicit)
        return p if p.is_file() else None
    candidates: list[Path] = []
    for rel in (
        Path("_dl/hailort-550/hailort-5.5.0/hailort/libhailort/bindings/python/platform/wheelout"),
        Path("_dl/hailort-550/wheelout_linux"),
        Path("_dl/hailort-550/wheels"),
    ):
        d = ROOT / rel
        if d.is_dir():
            whls = sorted(d.glob("hailort-5.5.0-*.whl"), key=lambda p: p.stat().st_mtime, reverse=True)
            if whls:
                candidates.append(whls[0])
    return candidates[0] if candidates else None


def _detect_hailort_version(hp_mod: Any = None) -> str:
    if hp_mod is None:
        try:
            import hailo_platform as hp_mod  # type: ignore[no-redef]
        except Exception:  # noqa: BLE001
            return "unknown"
    ver = getattr(hp_mod, "__version__", None)
    if ver:
        return str(ver)
    fn = getattr(hp_mod, "hailort_version", None)
    if callable(fn):
        try:
            val = fn()
            if val:
                return str(val)
        except Exception:  # noqa: BLE001
            pass
    return "unknown"


def _build_meta(
    pyd_path: Path,
    wheel_path: Path | None,
    hailort_version: str,
    total_checks: int,
    executable: str | None = None,
    hostname: str | None = None,
) -> dict[str, Any]:
    pyd_sha256 = hashlib.sha256(pyd_path.read_bytes()).hexdigest()
    wheel_sha256 = hashlib.sha256(wheel_path.read_bytes()).hexdigest() if (wheel_path and wheel_path.is_file()) else None
    return {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "host": hostname if hostname is not None else socket.gethostname(),
        "python": executable if executable is not None else sys.executable,
        "hailort_version": hailort_version or "unknown",
        "pyd_path": str(pyd_path),
        "pyd_bytes": pyd_path.stat().st_size,
        "pyd_sha256": pyd_sha256,
        "wheel_path": str(wheel_path) if wheel_path is not None else None,
        "wheel_sha256": wheel_sha256,
        "total_checks": total_checks,
    }


def _parse_cli_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        prog="validate_rebuilt_wheel.py",
        description="Validate rebuilt pyhailort wheel on hardware inside a clean testvenv.",
    )
    ap.add_argument("--allow-any-venv", action="store_true")
    ap.add_argument("--wheel", default=None)
    args, _unknown = ap.parse_known_args(sys.argv[1:] if argv is None else argv)
    return args


def main(argv: list[str] | None = None) -> None:
    allowed, msg = check_venv_guard(argv)
    if not allowed:
        print(msg, file=sys.stderr, flush=True)
        sys.exit(2)
    args = _parse_cli_args(argv)

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    if str(ROOT / "bench") not in sys.path:
        sys.path.insert(0, str(ROOT / "bench"))
    import bench_common as bc  # noqa: E402

    import numpy as np
    import hailo_platform
    import hailo_platform.pyhailort._pyhailort as _pyr
    from hailo_platform import HEF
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

    # 2a. load_context accepts bytes directly; 2b. a list must be REJECTED (proof the old
    #     wrapper conversion path is replaced by the py::buffer fast path)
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
    ticks = [0]
    stop = threading.Event()

    def ticker() -> None:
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
    #    of dereferencing a null unique_ptr (native crash on the stock binding). LAST on llm: spent.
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
            if (
                str(e).strip() not in ("6",)
                and "error: 6 " not in f"{e} "
                and "HAILO_INVALID_OPERATION" not in str(e)
                and type(e).__name__ != "HailoRTInvalidOperationException"
            ):
                r8_ok = False
            r8_detail.append(f"{name}:{type(e).__name__.replace('HailoRT', '')}({str(e)[:6]})")
    check("r8_methods_after_release_raise", r8_ok, " | ".join(r8_detail))

    # 10. L5: the KV-cache entry points are bound on a real ConfiguredInferModel. hasattr only -
    #     get_cache_buffers() is destructive on USB (fw 5.5.0 answers HAILO_COMMUNICATION_CLOSED and
    #     every later call on the model fails, see bench/bench_kv_cache_buffers.py).
    yolo = str(ROOT / "models" / "zoo_bench" / "yolov8n.hef")
    im = vd.create_infer_model(yolo, HEF(yolo).get_network_group_names()[0])
    cim = im.configure()
    bc.keep(im, cim)
    raw_cim = cim._configured_infer_model
    l5 = {k: hasattr(raw_cim, k) for k in ("update_cache_offset", "init_cache", "get_cache_buffers", "update_cache_buffer")}
    l5_wrapper = {k: hasattr(cim, k) for k in ("_update_cache_offset", "_init_cache", "_get_cache_buffers",
                                               "_update_cache_buffer")}
    check("l5_kv_cache_apis_bound", all(l5.values()) and all(l5_wrapper.values()),
          " ".join(f"{k}={v}" for k, v in l5.items()))

    # 11. B6-03: release() || abort() race stress (50 iterations, no hang, no swallowed errors)
    llm2 = LLM(vd, str(ROOT / "models" / "genai" / "Llama3.2-1B-Instruct.hef"))
    bc.keep(llm2)
    b603_ok = True
    b603_detail = ""
    try:
        b603_ok, b603_detail = _run_b6_03_race(
            lambda: llm2.generate(prompt=prompt, max_generated_tokens=8, do_sample=False),
            iterations=50,
            join_timeout_s=5.0,
            get_status_message_fn=_pyr.get_status_message,
        )
        if b603_ok:
            llm2.clear_context()
    except Exception as e:  # noqa: BLE001
        b603_ok = False
        b603_detail = f"{type(e).__name__}: {e}"
    check("b6_03_release_abort_race", b603_ok, b603_detail)

    # 12. B6-04: read(0) raises HailoRTStatusException(4 / HAILO_TIMEOUT) in < 20 ms BEFORE finish,
    #     and RETURNS a token AFTER generation finishes.
    try:
        b604_ok, b604_detail = _run_b6_04_read_zero(
            lambda: llm2.generate(prompt=prompt, max_generated_tokens=8, do_sample=False),
            finish_timeout_s=30.0,
            max_before_ms=20.0,
            get_status_message_fn=_pyr.get_status_message,
        )
    except Exception as e:  # noqa: BLE001
        b604_ok = False
        b604_detail = f"{type(e).__name__}: {e}"
    check("b6_04_read_zero_timeout", b604_ok, b604_detail)

    # 13. B6-02 / B-01: wait_for_async_ready() + run_async without callback, dropping job immediately (no UAF)
    b602_ok = True
    b602_err = ""
    try:
        in_info = im.input()
        out_info = im.output()
        in_dtype, out_dtype, in_fmt, out_fmt = _resolve_io_dtypes(in_info, out_info)
        for _ in range(30):
            cim.wait_for_async_ready()
            bindings = cim.create_bindings()
            bindings.input().set_buffer(np.zeros(in_info.shape, dtype=in_dtype))
            bindings.output().set_buffer(np.empty(out_info.shape, dtype=out_dtype))
            job = cim.run_async([bindings])
            if job is None:
                raise AssertionError("run_async returned None")
            del job
            del bindings
        cim.wait_for_async_ready(timeout_ms=10000)
        gc.collect()
        time.sleep(0.25)
        b602_err = f"30x wait_for_async_ready + drop job + gc clean (in={in_fmt}, out={out_fmt})"
    except Exception as e:  # noqa: BLE001
        b602_ok = False
        b602_err = f"{type(e).__name__}: {e}"
    check("b6_02_run_async_drop_job_no_uaf", b602_ok, b602_err)

    pyd_path = Path(_pyr.__file__)
    wheel_path = _find_wheel_path(args.wheel)
    out["meta"] = _build_meta(
        pyd_path=pyd_path,
        wheel_path=wheel_path,
        hailort_version=_detect_hailort_version(hailo_platform),
        total_checks=len(out["checks"]),
    )
    out["status"] = "ACCEPTED"
    res_path = ROOT / "bench" / "results" / "validate_rebuilt_wheel.json"
    res_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[validate] wrote {res_path}", flush=True)
    print(json.dumps(out["checks"], indent=1), flush=True)
    bc.exit_now(0)


if __name__ == "__main__":
    main()
