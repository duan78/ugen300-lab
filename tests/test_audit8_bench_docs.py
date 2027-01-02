"""Hardware-free unit & regression tests for UGEN300-AUDIT-8 bench, packaging, CI, and docs fixes.

Covers:
  - bench/validate_rebuilt_wheel.py (7-N04 / 8-C13): venv guard, checks #11/#12/#13, meta fields, docstring
  - bench/bench_p04_kv_defer_ab.py (8-R09 / 8-C13): real stat keys, --samples N, mean/median aggregation
  - bench/bench_o08_kv_mmap.py (8-N02): 5+ alternating samples, psutil RSS peak sampler, token equivalence
  - bench/bench_o05_jpeg_reduced.py (8-N02): real photo zidane.jpg upscaled to 5120 px + PSNR > 35 dB
  - bench/audit7_metal_probe.py (8-N02): probe evaluators (I, H, D, K, M, X2, T, V2), all_ok, port 8499 guard
  - bench/check_readme_numbers.py (8-R09 / 7-N07): cp1252 exit 0, forbidden list, unittest count, pyd_sha256
  - pyproject.toml & .github/workflows/ci.yml (8-N04): extras, no soundfile, minimal CI + new checks
  - docs/STATUS.md & doc pointers (8-N05): architecture, routes, CLI, AUDIT8-STATUS table, pointers
"""
from __future__ import annotations

import ast
import contextlib
import hashlib
import io
import importlib.util
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "bench"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# Load bench modules cleanly (none of these touch hardware or bench/results on import)
vrw = _load_module("_test_vrw", BENCH / "validate_rebuilt_wheel.py")
bp04 = _load_module("_test_bp04", BENCH / "bench_p04_kv_defer_ab.py")
bo08 = _load_module("_test_bo08", BENCH / "bench_o08_kv_mmap.py")
crn = _load_module("_test_crn", BENCH / "check_readme_numbers.py")


class _FakeHailoRTStatusException(Exception):
    pass


def _fake_status_message(code: int) -> str:
    return {
        4: "HAILO_TIMEOUT",
        6: "HAILO_INVALID_OPERATION",
        8: "HAILO_INTERNAL_FAILURE",
    }.get(int(code), "")


class TestValidateRebuiltWheel(unittest.TestCase):
    def test_venv_guard_refuses_non_testvenv_and_allows_override(self):
        ok, msg = vrw.check_venv_guard([], executable=r"C:\repo\.venv\Scripts\python.exe")
        self.assertFalse(ok)
        self.assertIn("testvenv", msg)
        self.assertIn("--allow-any-venv", msg)

        ok_tv, msg_tv = vrw.check_venv_guard([], executable=r"C:\repo\_dl\hailort-550\testvenv\Scripts\python.exe")
        self.assertTrue(ok_tv)
        self.assertEqual(msg_tv, "")

        ok_ov, msg_ov = vrw.check_venv_guard(["--allow-any-venv"], executable=r"C:\repo\.venv\Scripts\python.exe")
        self.assertTrue(ok_ov)
        self.assertEqual(msg_ov, "")

        # main() must exit with code 2 when check_venv_guard returns False
        src = (BENCH / "validate_rebuilt_wheel.py").read_text(encoding="utf-8")
        self.assertIn("sys.exit(2)", src)

    def test_b6_03_fails_on_exceptions_close_error_and_hung_thread(self):
        class _CleanComp:
            def __init__(self, abort_exc=None, release_exc=None):
                self._abort_exc = abort_exc
                self._release_exc = release_exc

            def abort(self):
                if self._abort_exc is not None:
                    raise self._abort_exc

            def release(self):
                if self._release_exc is not None:
                    raise self._release_exc

        class _CleanGen:
            def __init__(self, comp, close_exc=None):
                self._generator_completion = comp
                self._close_exc = close_exc

            def close(self):
                if self._close_exc is not None:
                    raise self._close_exc

        # 1. Clean abort/release and expected status-6 race both pass
        ok, _ = vrw._run_b6_03_race(
            lambda: _CleanGen(_CleanComp()),
            iterations=4,
            get_status_message_fn=_fake_status_message,
        )
        self.assertTrue(ok)

        ok6, detail6 = vrw._run_b6_03_race(
            lambda: _CleanGen(_CleanComp(abort_exc=_FakeHailoRTStatusException(6))),
            iterations=4,
            get_status_message_fn=_fake_status_message,
        )
        self.assertTrue(ok6, detail6)

        # 2. Unexpected exception from abort() MUST fail
        ok_ab, detail_ab = vrw._run_b6_03_race(
            lambda: _CleanGen(_CleanComp(abort_exc=RuntimeError("boom-abort"))),
            iterations=2,
            get_status_message_fn=_fake_status_message,
        )
        self.assertFalse(ok_ab)
        self.assertIn("boom-abort", detail_ab)

        # 3. Non-6 status exception from abort() MUST fail
        ok_ab8, _ = vrw._run_b6_03_race(
            lambda: _CleanGen(_CleanComp(abort_exc=_FakeHailoRTStatusException(8))),
            iterations=2,
            get_status_message_fn=_fake_status_message,
        )
        self.assertFalse(ok_ab8)

        # 4. Exception from release() MUST fail
        ok_rl, detail_rl = vrw._run_b6_03_race(
            lambda: _CleanGen(_CleanComp(release_exc=RuntimeError("boom-release"))),
            iterations=2,
            get_status_message_fn=_fake_status_message,
        )
        self.assertFalse(ok_rl)
        self.assertIn("boom-release", detail_rl)

        # 5. Exception from g.close() MUST fail
        ok_cl, detail_cl = vrw._run_b6_03_race(
            lambda: _CleanGen(_CleanComp(), close_exc=RuntimeError("boom-close")),
            iterations=2,
            get_status_message_fn=_fake_status_message,
        )
        self.assertFalse(ok_cl)
        self.assertIn("boom-close", detail_cl)

        # 6. Hung thread that does not finish within join timeout MUST fail
        unblock = threading.Event()

        class _HangingComp:
            def abort(self):
                unblock.wait(2.0)

            def release(self):
                pass

        try:
            ok_hang, detail_hang = vrw._run_b6_03_race(
                lambda: _CleanGen(_HangingComp()),
                iterations=1,
                join_timeout_s=0.05,
                get_status_message_fn=_fake_status_message,
            )
        finally:
            unblock.set()
        self.assertFalse(ok_hang)
        self.assertIn("join timed out", detail_hang)

    def test_b6_04_asserts_timeout_before_finish_and_token_after(self):
        class _FakeComp:
            def __init__(self, mode: str):
                self.mode = mode
                self.reads = 0

            def generation_status(self):
                if self.mode == "never_finishes":
                    return "GENERATING"
                return "GENERATING" if self.reads == 0 else "MAX_TOKENS_REACHED"

            def read(self, timeout_ms: int) -> str:
                self.reads += 1
                if self.mode == "good":
                    if self.reads == 1:
                        raise _FakeHailoRTStatusException(4)
                    return "hello"
                if self.mode == "always_timeout":
                    raise _FakeHailoRTStatusException(4)
                if self.mode == "wrong_code":
                    if self.reads == 1:
                        raise _FakeHailoRTStatusException(6)
                    return "hello"
                if self.mode == "slow_timeout":
                    if self.reads == 1:
                        time.sleep(0.025)
                        raise _FakeHailoRTStatusException(4)
                    return "hello"
                if self.mode == "empty_after":
                    if self.reads == 1:
                        raise _FakeHailoRTStatusException(4)
                    return ""
                raise AssertionError(self.mode)

        class _FakeGen:
            def __init__(self, comp):
                self._generator_completion = comp

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        def _run(mode: str):
            return vrw._run_b6_04_read_zero(
                lambda: _FakeGen(_FakeComp(mode)),
                finish_timeout_s=0.2,
                max_before_ms=20.0,
                get_status_message_fn=_fake_status_message,
            )

        # Patch exception class name check via subclass named HailoRTStatusException
        class HailoRTStatusException(_FakeHailoRTStatusException):
            pass

        orig_exc = _FakeComp.read

        def _patched_read(self, timeout_ms: int) -> str:
            try:
                return orig_exc(self, timeout_ms)
            except _FakeHailoRTStatusException as e:
                raise HailoRTStatusException(e.args[0]) from None

        _FakeComp.read = _patched_read  # type: ignore[method-assign]

        ok, detail = _run("good")
        self.assertTrue(ok, detail)
        self.assertIn("HAILO_TIMEOUT", detail)
        self.assertIn("returned token", detail)

        for bad_mode in ("always_timeout", "wrong_code", "slow_timeout", "empty_after", "never_finishes"):
            ok_bad, detail_bad = _run(bad_mode)
            self.assertFalse(ok_bad, f"mode={bad_mode} unexpectedly passed: {detail_bad}")

    def test_b6_02_handles_uint16_and_calls_wait_for_async_ready(self):
        import numpy as np

        def _info(fmt_name: str):
            return SimpleNamespace(format=SimpleNamespace(type=SimpleNamespace(name=fmt_name)))

        in_dt, out_dt, in_f, out_f = vrw._resolve_io_dtypes(_info("UINT8"), _info("UINT16"))
        self.assertEqual(in_dt, np.dtype(np.uint8))
        self.assertEqual(out_dt, np.dtype(np.uint16))
        self.assertEqual((in_f, out_f), ("UINT8", "UINT16"))

        for fmt, expected in (
            ("UINT8", np.uint8),
            ("UINT16", np.uint16),
            ("INT8", np.int8),
            ("INT16", np.int16),
            ("FLOAT16", np.float16),
            ("FLOAT32", np.float32),
        ):
            _, dt, _, _ = vrw._resolve_io_dtypes(_info("UINT8"), _info(fmt))
            self.assertEqual(dt, np.dtype(expected))

        with self.assertRaises(ValueError):
            vrw._resolve_io_dtypes(_info("UINT8"), _info("UNKNOWN_BF16"))

        # Verify check #13 calls wait_for_async_ready() before run_async()
        tree = ast.parse((BENCH / "validate_rebuilt_wheel.py").read_text(encoding="utf-8"))
        main_fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
        wait_lines: list[int] = []
        run_lines: list[int] = []
        for node in ast.walk(main_fn):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr == "wait_for_async_ready":
                    wait_lines.append(node.lineno)
                elif node.func.attr == "run_async":
                    run_lines.append(node.lineno)
        self.assertTrue(wait_lines, "wait_for_async_ready() not called in main()")
        self.assertTrue(run_lines, "run_async() not called in main()")
        self.assertLess(min(wait_lines), min(run_lines))

    def test_meta_fields_and_docstring_refreshed(self):
        with tempfile.TemporaryDirectory() as td:
            p_pyd = Path(td) / "_pyhailort.pyd"
            p_whl = Path(td) / "hailort-5.5.0.whl"
            p_pyd.write_bytes(b"fake-pyd-bytes")
            p_whl.write_bytes(b"fake-whl-bytes")

            meta = vrw._build_meta(
                pyd_path=p_pyd,
                wheel_path=p_whl,
                hailort_version="5.5.0",
                total_checks=14,
                executable="/tmp/testvenv/bin/python",
                hostname="test-host",
            )
            for key in (
                "wheel_path",
                "wheel_sha256",
                "pyd_sha256",
                "host",
                "hailort_version",
                "python",
                "timestamp",
            ):
                self.assertIn(key, meta)
            self.assertEqual(meta["wheel_path"], str(p_whl))
            self.assertEqual(meta["wheel_sha256"], hashlib.sha256(b"fake-whl-bytes").hexdigest())
            self.assertEqual(meta["pyd_sha256"], hashlib.sha256(b"fake-pyd-bytes").hexdigest())
            self.assertEqual(meta["host"], "test-host")
            self.assertEqual(meta["hailort_version"], "5.5.0")
            self.assertEqual(meta["python"], "/tmp/testvenv/bin/python")

        # Version fallback
        self.assertEqual(vrw._detect_hailort_version(SimpleNamespace()), "unknown")
        self.assertEqual(vrw._detect_hailort_version(SimpleNamespace(__version__="5.5.0")), "5.5.0")
        self.assertEqual(
            vrw._detect_hailort_version(SimpleNamespace(hailort_version=lambda: "5.5.0-custom")),
            "5.5.0-custom",
        )

        # Docstring lists all 14 checks and drops stale PERF_PLAN
        doc = vrw.__doc__ or ""
        self.assertNotIn("PERF_PLAN", doc)
        for chk in (
            "save_context_is_bytes",
            "load_context_accepts_bytes",
            "load_context_rejects_list",
            "roundtrip_kv_payload_identical",
            "generate_32_tokens",
            "c1_no_dropped_final_token",
            "p8_save_context_buffer_zero_copy",
            "p8_load_context_accepts_view",
            "p10_next_token_streaming_gil_free",
            "r8_methods_after_release_raise",
            "l5_kv_cache_apis_bound",
            "b6_03_release_abort_race",
            "b6_04_read_zero_timeout",
            "b6_02_run_async_drop_job_no_uaf",
        ):
            self.assertIn(chk, doc)


class TestBenchScripts(unittest.TestCase):
    def test_bench_p04_stat_keys_samples_and_aggregation(self):
        doc = bp04.__doc__ or ""
        self.assertIn("buggy", doc.lower())
        self.assertIn("p04_kv_defer_ab.json", doc)

        self.assertEqual(bp04.parse_args([]).samples, 5)
        self.assertEqual(bp04.parse_args(["--samples", "7"]).samples, 7)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            bp04.parse_args(["--samples", "0"])

        row = bp04.extract_turn_row(
            2, 1234.56, {"ttft_ms": 340.0, "incremental_prefill": True, "kv_build_deferred": False, "kv_hit": False, "output_tokens": 12}
        )
        self.assertEqual(row["incremental_prefill"], True)
        self.assertEqual(row["kv_build_deferred"], False)
        self.assertNotIn("incremental", row)

        src = (BENCH / "bench_p04_kv_defer_ab.py").read_text(encoding="utf-8")
        self.assertIn('"incremental_prefill"', src)
        self.assertIn('"kv_build_deferred"', src)
        self.assertNotIn('"incremental":', src)

        arms = {
            "skip_0": [
                {"turns": [bp04.extract_turn_row(1, 1000, {"kv_build_deferred": False}),
                           bp04.extract_turn_row(2, 2000, {"ttft_ms": 900, "incremental_prefill": False}),
                           bp04.extract_turn_row(3, 1000, {})]},
                {"turns": [bp04.extract_turn_row(1, 1100, {"kv_build_deferred": False}),
                           bp04.extract_turn_row(2, 2200, {"ttft_ms": 920, "incremental_prefill": False}),
                           bp04.extract_turn_row(3, 1100, {})]},
                {"turns": [bp04.extract_turn_row(1, 1200, {"kv_build_deferred": False}),
                           bp04.extract_turn_row(2, 2400, {"ttft_ms": 940, "incremental_prefill": False}),
                           bp04.extract_turn_row(3, 1200, {})]},
            ],
            "skip_1": [
                {"turns": [bp04.extract_turn_row(1, 1000, {"kv_build_deferred": True}),
                           bp04.extract_turn_row(2, 1500, {"ttft_ms": 340, "incremental_prefill": True}),
                           bp04.extract_turn_row(3, 1000, {})]},
                {"turns": [bp04.extract_turn_row(1, 1100, {"kv_build_deferred": True}),
                           bp04.extract_turn_row(2, 1600, {"ttft_ms": 350, "incremental_prefill": True}),
                           bp04.extract_turn_row(3, 1100, {})]},
                {"turns": [bp04.extract_turn_row(1, 1200, {"kv_build_deferred": True}),
                           bp04.extract_turn_row(2, 1700, {"ttft_ms": 360, "incremental_prefill": True}),
                           bp04.extract_turn_row(3, 1200, {})]},
            ],
        }
        summary = bp04.aggregate_samples(arms)
        self.assertEqual(summary["skip_0"]["total_wall_ms"]["median"], 4400.0)
        self.assertEqual(summary["skip_1"]["total_wall_ms"]["median"], 3800.0)
        self.assertEqual(summary["skip_0"]["turn2_incremental_prefill_count"], 0)
        self.assertEqual(summary["skip_1"]["turn2_incremental_prefill_count"], 3)
        self.assertEqual(summary["skip_1"]["turn1_kv_build_deferred_count"], 3)
        self.assertEqual(summary["delta_skip1_minus_skip0"]["total_wall_median_ms"], -600.0)

    def test_bench_o08_alternating_rss_and_token_equivalence(self):
        self.assertEqual(bo08.parse_args([]).samples, 5)
        self.assertEqual(bo08.parse_args(["--samples", "6"]).samples, 6)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            bo08.parse_args(["--samples", "4"])

        order_log: list[str] = []

        def _fake_measure(arm: str, _store, _eng, _key: str) -> dict:
            order_log.append(arm)
            base_ms = 300.0 if arm == "read_bytes" else 290.0
            tm = 48.4 if arm == "read_bytes" else 0.02
            return {
                "load_total_ms": base_ms,
                "tracemalloc_peak_mb": tm,
                "rss_before_mb": 200.0,
                "rss_peak_mb": 248.4 if arm == "read_bytes" else 200.5,
                "rss_after_mb": 200.0,
                "rss_peak_delta_mb": 48.4 if arm == "read_bytes" else 0.5,
                "rss_samples": 10,
            }

        leg_rows, mm_rows, _ = bo08.run_ab_samples(None, None, samples=5, measure_fn=_fake_measure)
        self.assertEqual(len(leg_rows), 5)
        self.assertEqual(len(mm_rows), 5)
        expected_prefix = ["read_bytes", "mmap_open_buffer", "mmap_open_buffer", "read_bytes"]
        self.assertEqual(order_log[:4], expected_prefix)
        self.assertEqual(order_log[4:8], expected_prefix)

        # RssPeakSampler captures transient peak via injected rss_fn
        readings = iter([1000, 1000, 5000, 5000, 1200])
        with bo08.RssPeakSampler(interval_s=0.001, rss_fn=lambda: next(readings, 1200)) as samp:
            time.sleep(0.01)
        d = samp.to_dict()
        self.assertGreaterEqual(d["rss_peak_mb"], d["rss_before_mb"])
        self.assertGreater(samp.rss_peak, samp.rss_before)

        # Token equivalence check
        eq_ok = bo08.summarize_results(leg_rows, mm_rows, 48.38, 5, ["a", "b"], ["a", "b"])
        self.assertTrue(eq_ok["tokens_equal"])
        eq_bad = bo08.summarize_results(leg_rows, mm_rows, 48.38, 5, ["a", "b"], ["a", "c"])
        self.assertFalse(eq_bad["tokens_equal"])

    def test_bench_o05_real_photo_zidane_and_psnr_over_35db(self):
        bo05 = _load_module("_test_bo05", BENCH / "bench_o05_jpeg_reduced.py")
        real_bytes, real_shape = bo05.encode_upscaled_real_photo(bo05.REAL_PHOTO_PATH, target_width=5120, quality=92)
        self.assertEqual(real_shape[1], 5120)
        self.assertEqual(real_shape[2], 3)

        res = bo05.benchmark_jpeg_buffer(real_bytes, source_shape=real_shape, jpeg_kb=len(real_bytes) / 1024.0, runs=1)
        for mode in ("reduced_2", "reduced_4", "reduced_8"):
            psnr_val = res["psnr_vs_full_640_db"][mode]
            self.assertGreater(psnr_val, 35.0, f"{mode} PSNR {psnr_val} <= 35 dB")

        ok_good, fails_good = bo05.check_psnr_thresholds({"real_photo_zidane_5120": res}, min_psnr_db=35.0)
        self.assertTrue(ok_good, fails_good)

        bad_res = {"psnr_vs_full_640_db": {"reduced_8": 31.2}}
        ok_bad, fails_bad = bo05.check_psnr_thresholds({"real_photo_zidane_5120": bad_res}, min_psnr_db=35.0)
        self.assertFalse(ok_bad)
        self.assertEqual(len(fails_bad), 1)

    def test_audit7_metal_probe_evaluators_and_port_guard(self):
        amp = _load_module("_test_amp", BENCH / "audit7_metal_probe.py")

        # Port 8499 must be refused explicitly
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            amp.parse_args(["--port", "8499"])
        self.assertEqual(amp.parse_args([]).port, 8712)
        self.assertEqual(amp.parse_args([]).api_key, "auditkey")

        # Probe I: < 5 s and recover_count == 0
        self.assertTrue(amp.eval_probe_i(200, 2.3, 0)["ok"])
        self.assertFalse(amp.eval_probe_i(200, 5.2, 0)["ok"])
        self.assertFalse(amp.eval_probe_i(200, 2.3, 1)["ok"])

        # Probe H: non-stream disconnect idle <= 3 s
        self.assertTrue(amp.eval_probe_h([(0.0, True), (0.75, False)], 0, True)["ok"])
        self.assertFalse(amp.eval_probe_h([(0.0, True), (3.5, False)], 0, True)["ok"])
        self.assertFalse(amp.eval_probe_h([(0.0, True)], 0, True)["ok"])

        # Probe D: swap yolo -> 400 alive, swap smollm2 -> 400/404 alive
        dy, ds = amp.eval_probe_d(400, True, 404, True, 0)
        self.assertTrue(dy["ok"] and ds["ok"])
        _, ds_bad = amp.eval_probe_d(400, True, 500, False, 1)
        self.assertFalse(ds_bad["ok"])

        # Probe K: 3700 Chinese chars -> 400 context_length_exceeded, never 200
        self.assertEqual(len(amp.DENSE_ZH_TEXT), 3700)
        self.assertTrue(amp.eval_probe_k(400, {"error": {"code": "context_length_exceeded"}})["ok"])
        self.assertFalse(amp.eval_probe_k(200, {"choices": []})["ok"])

        # Probe M: 41-message conversation (~1940 tokens)
        msgs, est = amp.build_41_message_conversation(lambda txt: max(1, len(txt) // 4), target_tokens=1940)
        self.assertEqual(len(msgs), 41)
        self.assertEqual(msgs[-1]["role"], "user")
        self.assertGreaterEqual(est, 1900)
        self.assertTrue(amp.eval_probe_m(400, {"error": {"code": "context_length_exceeded"}}, est)["ok"])
        self.assertTrue(amp.eval_probe_m(200, {"ugen300_stats": {"context_tokens": 2048}}, est)["ok"])
        self.assertFalse(amp.eval_probe_m(200, {"ugen300_stats": {"context_tokens": 2219}}, est)["ok"])

        # Probe X2: TTFT after reject < 1000 ms when turn 2 < 500 ms
        self.assertTrue(amp.eval_probe_x2(200, 200, 342.0, 400, 200, 355.0)["ok"])
        self.assertFalse(amp.eval_probe_x2(200, 200, 342.0, 400, 200, 6444.0)["ok"])

        # Probe T: VLM swap + telemetry + health + swap back
        self.assertTrue(amp.eval_probe_t(200, 200, True, 200, True, 200, 200, True)["ok"])
        self.assertFalse(amp.eval_probe_t(200, 200, False, 503, False, 200, 200, True)["ok"])

        # Probe V2: null / 10**400 never closed connection; frequency_penalty 0.0 -> 200
        self.assertTrue(amp.eval_probe_v2_case("max_tokens_10pow400", 400)["ok"])
        self.assertFalse(amp.eval_probe_v2_case("max_tokens_10pow400", "closed_connection")["ok"])
        self.assertTrue(amp.eval_probe_v2_case("max_tokens_null", 200)["ok"])
        self.assertTrue(amp.eval_probe_v2_case("max_tokens_null", 400)["ok"])
        self.assertFalse(amp.eval_probe_v2_case("max_tokens_null", "closed_connection")["ok"])
        self.assertTrue(amp.eval_probe_v2_case("temperature_null", 200)["ok"])
        self.assertFalse(amp.eval_probe_v2_case("temperature_null", "closed_connection")["ok"])
        self.assertTrue(amp.eval_probe_v2_case("frequency_penalty_zero", 200)["ok"])
        self.assertFalse(amp.eval_probe_v2_case("frequency_penalty_zero", 500)["ok"])

        # all_ok is the conjunction of every probe
        self.assertTrue(amp.compute_all_ok({"a": {"ok": True}, "b": {"ok": True}}))
        self.assertFalse(amp.compute_all_ok({"a": {"ok": True}, "b": {"ok": False}}))


class TestCheckReadmePackagingCiAndDocs(unittest.TestCase):
    def test_check_readme_numbers_cp1252_forbidden_testcount_and_pyd_sha(self):
        # 1. Must exit 0 even under cp1252 stdio encoding
        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "cp1252"
        env["MOCKUGEN"] = "1"
        r = subprocess.run(
            [sys.executable, str(BENCH / "check_readme_numbers.py")],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            timeout=60,
        )
        self.assertEqual(
            r.returncode,
            0,
            f"check_readme_numbers.py failed under cp1252:\nstdout={r.stdout.decode('utf-8', 'replace')}\nstderr={r.stderr.decode('utf-8', 'replace')}",
        )

        # 2. Pure unit checks on verify_readme: every forbidden token, test count, pyd_sha256
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        c = crn.canon()
        cnt, errs = crn.discover_test_count()
        self.assertEqual(errs, [])
        self.assertGreater(cnt, 0)
        fake_sha = "b6118e3a6af7e05b4473759079e9b3658f103974ef863eb74d8807d3a13d59d3"

        ok_base, lines_base = crn.verify_readme(readme, c, cnt, [], fake_sha)
        self.assertTrue(ok_base, "\n".join(lines_base))

        for bad in (
            "503_JSON_results",
            "503 on-device",
            "11/11**",
            "validator 11/11",
            "24e2a4a6",
            "212/212",
            "zlib disk",
            "deskew",
            "videos_b64",
        ):
            ok_mut, _ = crn.verify_readme(readme + f"\n{bad}\n", c, cnt, [], fake_sha)
            self.assertFalse(ok_mut, f"forbidden substring {bad!r} was not caught")

        # Wrong test count must fail
        wrong_readme = re.sub(r"tests-\d+_passing", "tests-999_passing", readme)
        ok_cnt, _ = crn.verify_readme(wrong_readme, c, cnt, [], fake_sha)
        self.assertFalse(ok_cnt)

        # Wrong pyd_sha256 must fail
        wrong_sha_readme = re.sub(r"pyd_sha256=[0-9a-fA-F]+", "pyd_sha256=deadbeef", readme)
        ok_sha, _ = crn.verify_readme(wrong_sha_readme, c, cnt, [], fake_sha)
        self.assertFalse(ok_sha)

        # Missing pyd skips cleanly without failing
        ok_skip, lines_skip = crn.verify_readme(readme, c, cnt, [], None)
        self.assertTrue(ok_skip, "\n".join(lines_skip))
        self.assertTrue(any("SKIP pyd_sha256" in ln for ln in lines_skip))

    def test_pyproject_toml_extras_and_no_soundfile(self):
        data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        deps = data["project"]["dependencies"]
        extras = data["project"]["optional-dependencies"]

        self.assertFalse(any("hailo-platform" in d for d in deps))
        self.assertIn("hailo-platform", extras)
        self.assertIsInstance(extras["hailo-platform"], list)
        self.assertFalse(any("file://" in d for d in extras["hailo-platform"]))

        full_pkgs = " ".join(extras["full"])
        self.assertIn("torch", full_pkgs)
        self.assertIn("transformers", full_pkgs)

        for group, pkgs in extras.items():
            for dep in pkgs:
                self.assertFalse(dep.lower().startswith("soundfile"), f"soundfile still in extra {group}")

    def test_ci_workflow_steps_and_branches(self):
        ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        self.assertIn("branches: [main]", ci)
        self.assertNotIn("ubuntu-support", ci)
        self.assertIn("pip install -e .", ci)
        self.assertNotIn(".[full]", ci)
        self.assertIn("python bench/check_readme_numbers.py", ci)
        self.assertIn("python -m compileall -q ugen300 scripts", ci)
        self.assertIn("docs/patches/pyhailort-5.5.0-ugen300.patch", ci)

    def test_status_md_audit8_table_and_doc_pointers(self):
        status_path = ROOT / "docs" / "STATUS.md"
        self.assertTrue(status_path.is_file(), "docs/STATUS.md missing")
        status = status_path.read_text(encoding="utf-8")

        self.assertIn("<!-- AUDIT8-STATUS -->", status)
        self.assertIn("| Item | Statut | Preuve |", status)

        expected_ids = (
            [f"8-C{i:02d}" for i in range(1, 15)]
            + [f"8-N{i:02d}" for i in range(1, 8)]
            + [f"8-O{i:02d}" for i in range(1, 10)]
            + [f"8-F{i:02d}" for i in range(1, 9)]
        )
        for item_id in expected_ids:
            self.assertRegex(status, rf"(?m)^\|\s*\*\*{re.escape(item_id)}\*\*(?:\s|\|)", f"missing row for {item_id}")

        # All 4 docs point current state to docs/STATUS.md
        for rel in ("README.md", "CLAUDE.md", "docs/LINUX-SESSION-RUNBOOK.md", "NEXT_WORKSTREAMS.md"):
            txt = (ROOT / rel).read_text(encoding="utf-8")
            self.assertIn("docs/STATUS.md", txt, f"{rel} does not point to docs/STATUS.md")

        # README fixes & API/CLI reference
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertNotIn("Awaiting decisions", readme)
        for route in (
            "/v1/chat/completions",
            "/v1/completions",
            "/v1/tokenize",
            "/v1/embeddings",
            "/v1/multimodal/embed",
            "/v1/rerank",
            "/v1/vision/infer",
            "/v1/vision/tasks",
            "/v1/vlm/analyze",
            "/v1/vlm/followup",
            "/v1/audio/transcriptions",
            "/v1/audio/translations",
            "/v1/models",
            "/v1/telemetry",
            "/v1/kv/stats",
            "/v1/swap",
            "/v1/abort",
            "/v1/clock",
            "/v1/ws/live",
            "/health",
            "/metrics",
        ):
            self.assertIn(route, readme, f"README missing route {route}")
            self.assertIn(route, status, f"docs/STATUS.md missing route {route}")

        for cmd in (
            "ugen300 doctor",
            "ugen300 models",
            "ugen300 models pull",
            "ugen300 models manifest",
            "ugen300 serve",
            "ugen300 bench-vision",
            "ugen300 bench-kv",
            "ugen300 inspect",
            "ugen300 clock",
            "ugen300 export-embed",
            "ugen300 recover",
            "ugen300 transcribe",
            "ugen300 vision",
            "ugen300 vlm",
            "ugen300 status",
            "ugen300 swap",
            "ugen300 abort",
        ):
            self.assertIn(cmd, readme, f"README missing CLI command {cmd}")
            self.assertIn(cmd, status, f"docs/STATUS.md missing CLI command {cmd}")

        # Historical audit links in README are preserved
        for audit_doc in (
            "docs/PYHAILORT-5.5.0-DEEP-AUDIT.md",
            "docs/UGEN300-FULL-AUDIT.md",
            "docs/UGEN300-AUDIT-5.md",
        ):
            self.assertIn(audit_doc, readme)


if __name__ == "__main__":
    unittest.main()
