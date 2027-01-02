"""Non-circular regression tests for UGEN300-AUDIT-7 fixes."""
from __future__ import annotations

import json
import queue
import threading
import unittest
from types import SimpleNamespace

from ugen300 import llm, server


class _FakeHailoErr(Exception):
    def __init__(self, msg: str, status_code=None):
        super().__init__(msg)
        self.status_code = status_code


class TestAudit7Fixes(unittest.TestCase):
    def test_7r01_cancel_no_deadlock_inside_chat_stream(self) -> None:
        """Real non-reentrant lock test: closing chat_stream mid-stream MUST NOT deadlock."""
        sup = server.WorkerSupervisor.__new__(server.WorkerSupervisor)
        sup._lock = threading.Lock()
        sup._rw_cond = threading.Condition(threading.Lock())
        sup._rw_readers = 0
        sup._rw_writer = False
        sup._mux_lock = threading.Lock()
        sup._stdin_lock = threading.Lock()
        sup._next_id = 1
        sup._pending = {}
        sup._proc = SimpleNamespace(poll=lambda: None)
        sup._ensure_worker_unlocked = lambda: None
        sup._last_telemetry = {}
        sup.active_path = "mock.hef"
        sup.active_model = "mock"
        sup.require_model_path = lambda p: p
        sup._abort_w = None
        sup._stop_worker_unlocked = lambda: None

        def _fake_write(payload):
            rid = payload["_id"]
            q = sup._pending[rid]
            if payload["cmd"] == "chat":
                q.put(json.dumps({"event": "chunk", "delta": "hello"}))
                q.put(json.dumps({"event": "chunk", "delta": " world"}))
            elif payload["cmd"] == "cancel":
                q.put(json.dumps({"event": "cancelled", "cancelled": True, "target_id": payload["target_id"]}))
                # Simulate worker finishing the cancelled chat request
                tq = sup._pending.get(payload["target_id"])
                if tq is not None:
                    tq.put(json.dumps({"event": "done", "stats": {"finish_reason": "cancelled"}}))

        sup._write_stdin = _fake_write

        done = threading.Event()
        err: list[BaseException] = []

        def _runner():
            try:
                gen = sup.chat_stream({"messages": [{"role": "user", "content": "hi"}]})
                first = next(gen)
                self.assertEqual(first["event"], "chunk")
                gen.close()
                # Verify _lock is NOT stuck and a second request works
                self.assertTrue(sup._lock.acquire(timeout=1.0))
                sup._lock.release()
                done.set()
            except BaseException as e:  # noqa: BLE001
                err.append(e)

        t = threading.Thread(target=_runner, daemon=True)
        t.start()
        t.join(timeout=3.0)
        self.assertFalse(t.is_alive(), "DEADLOCK: chat_stream().close() hung on self._lock!")
        if err:
            raise err[0]
        self.assertTrue(done.is_set())

    def test_7c05_is_hailo_fatal_fail_closed(self) -> None:
        # Critical driver/memory/device errors MUST be fatal (Audit 7: fail-closed)
        # 8-C12: zombie codes are fatal too (NOT_IMPLEMENTED, INVALID_OPERATION which kills the LLM
        # object, *_NOT_ACTIVATED, DEVICE_IN_USE, 83/84): a worker in that state must respawn.
        for sc in (3, 4, 6, 8, 47, 62, 69, 70, 71, 72, 73, 74, 77, 81, 83, 84, 87, 89, 96, 97, 98):
            self.assertTrue(server._is_hailo_fatal(_FakeHailoErr("fatal", status_code=sc)), f"sc={sc} must be fatal")
        # Client/argument/HEF-format/timeout/abort/not-available errors remain non-fatal
        for sc in (2, 7, 9, 10, 41, 65, 79, 91, 92, 94, 95):
            self.assertFalse(server._is_hailo_fatal(_FakeHailoErr("non-fatal", status_code=sc)), f"sc={sc} must be non-fatal")
        # Generic HailoRTException with no status_code is never fatal
        HailoRTException = type("HailoRTException", (Exception,), {"__module__": "hailo_platform.pyhailort"})
        self.assertFalse(server._is_hailo_fatal(HailoRTException("python validation")))

    def test_7r05_context_guard_before_clear_and_tools(self) -> None:
        eng = llm.LLMEngine.__new__(llm.LLMEngine)
        eng.mock = False
        eng._max_ctx = 2048
        eng._llm = SimpleNamespace(tokenize=lambda s: [0] * (len(s) // 4))
        eng._ctx_usage = lambda: 0
        eng._join_kv_build = lambda: None
        eng._flush_pending_inline = lambda: None
        cleared = []
        eng.clear_context = lambda: cleared.append(True)
        # 8-C01: a RAW prompt is already rendered, so its exact count is the truth: 2 040 tokens
        # + the 16-token safety margin leave no room -> must raise BEFORE clear_context()
        with self.assertRaises(llm.ContextLengthError):
            list(eng.stream_raw("a" * (2040 * 4), max_tokens=16))
        self.assertEqual(cleared, [], "clear_context() must NOT run before ContextLengthError check")

    def test_7c08_validate_chat_body_strict(self) -> None:
        bad_cases = [
            ({"messages": [{"role": "user", "content": "hi"}], "stream": "false"}, "stream"),
            ({"messages": [{"role": "user", "content": "hi"}], "max_tokens": True}, "max_tokens"),
            ({"messages": [{"role": "user", "content": "hi"}], "max_tokens": float("inf")}, "max_tokens"),
            ({"messages": [{"role": "user", "content": "hi"}], "top_k": 10**9}, "top_k"),
            ({"messages": [{"role": "user", "content": "hi"}], "frequency_penalty": 10.0}, "frequency_penalty"),
            ({"messages": [{"role": "user", "content": "hi"}], "presence_penalty": -5.0}, "presence_penalty"),
        ]
        for body, expected_param in bad_cases:
            res = server.validate_chat_body(body)
            self.assertIsNotNone(res, f"expected rejection for {body!r}")
            assert res is not None
            self.assertEqual(res[1], expected_param)

    def test_7c11_dashboard_badge_err_css(self) -> None:
        self.assertIn(".badge.err", server.DASHBOARD_HTML)

    def test_7c06_swap_rejects_whisper_hef(self) -> None:
        sup = server.WorkerSupervisor.__new__(server.WorkerSupervisor)
        with self.assertRaises(ValueError):
            sup._validate_swap_target("models/genai/Whisper-Small.hef")

    def test_7c07_decode_windows_propagates_task(self) -> None:
        from ugen300 import transcribe

        w = transcribe.Ct2DecodeTranscriber.__new__(transcribe.Ct2DecodeTranscriber)
        w.mock = True
        w.backend = "npu-ct2"
        res = w.decode_windows([b""], [1.0], language="fr", task="translate")
        self.assertIn("translate", res["text"])

    def test_8c01_short_prompt_is_counted_exactly_and_memoized(self) -> None:
        """8-C01: the 7-O03 `len//2` shortcut is gone — every prompt is tokenized (dense scripts run
        0.6-2.8 tokens/char), identical texts are counted once (8-O01), overflow raises before any
        side effect. Reverting to the shortcut fails the first assertion."""
        eng = llm.LLMEngine.__new__(llm.LLMEngine)
        eng.mock = False
        eng._max_ctx = 2048
        calls = []
        eng._llm = SimpleNamespace(tokenize=lambda s: calls.append(len(s)) or [0] * (len(s) // 2))
        eng._ctx_usage = lambda: 0
        eng._join_kv_build = lambda: None
        eng._flush_pending_inline = lambda: None
        eng.clear_context = lambda: None
        cleared = []
        eng.clear_context = lambda: cleared.append(1)
        eng._raw_stream = lambda *a, **kw: iter(["ok"])
        eng._context_dirty = False
        eng._incremental_base = None
        eng._last_raw_text = None
        eng._active_kv_key = None
        eng._last_end_status = None
        eng.model_name = "mock"
        eng.last_stats = {}
        self.assertEqual(list(eng.stream_raw("hello world", max_tokens=64)), ["ok"])
        self.assertEqual(len(calls), 1, "even a short prompt is tokenized exactly (no chars-per-token guess)")
        self.assertEqual(list(eng.stream_raw("hello world", max_tokens=64)), ["ok"])
        self.assertEqual(len(calls), 1, "identical text is served from the token memo")
        calls.clear(); cleared.clear()
        # 3,700 chars of Chinese at 0.93 tokens/char (measured on the module) must be rejected
        zh = ("今天天气很好" * 600)[:3700]
        eng._llm = SimpleNamespace(tokenize=lambda s: calls.append(len(s)) or [0] * int(len(s) * 0.93))
        with self.assertRaises(llm.ContextLengthError):
            list(eng.stream_raw(zh, max_tokens=16))
        self.assertEqual(cleared, [], "the context is cleared only AFTER the guard accepted the prompt")

    def test_6o08_kv_store_open_buffer_mmap(self) -> None:
        import mmap
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as td:
            store = llm.KVCacheStore(max_items=2, max_ram_mb=16.0, disk_dir=Path(td), compress_disk=False)
            payload = b"kv-test-payload-" * 1024
            store.put("k_mmap", payload, async_disk=False)
            store._mem.clear()
            store._ram_bytes = 0
            with store.open_buffer("k_mmap") as buf:
                self.assertIsInstance(buf, mmap.mmap)
                self.assertEqual(bytes(buf), payload)


if __name__ == "__main__":
    unittest.main()
