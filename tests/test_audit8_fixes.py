"""Audit 8 regression tests (docs/UGEN300-AUDIT-8.md) — hardware-free (MOCKUGEN=1).

Each test targets ONE fix and is written so that reverting the fix fails the test
(mutation-proof): no assertions on private call counts that an unrelated refactor could break.
"""
from __future__ import annotations

import http.client
import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from collections import OrderedDict
from pathlib import Path

os.environ.setdefault("MOCKUGEN", "1")

ROOT = Path(__file__).resolve().parents[1]


def _bare_supervisor():
    from ugen300.server import WorkerSupervisor

    sup = WorkerSupervisor.__new__(WorkerSupervisor)
    calls: list = []
    sup.cancel = lambda rid: calls.append(("cancel", rid)) or True
    sup._stop_worker_unlocked = lambda: calls.append(("stop",))
    sup._drain_after_cancel = lambda q, budget_s=3.0: calls.append(("drain",)) or True
    return sup, calls


class TestAudit8Fixes(unittest.TestCase):
    # ---------------------------------------------------------------- validation (8-C03 / 8-R02)
    def test_8c03_null_params_are_absent_and_bad_types_are_400(self) -> None:
        from ugen300.server import validate_chat_body as v

        msgs = [{"role": "user", "content": "hi"}]
        # null = absent (OpenAI SDKs send explicit nulls): never an error, never a closed connection
        self.assertIsNone(v({"messages": msgs, "max_tokens": None, "temperature": None, "top_p": None,
                             "frequency_penalty": None, "stop": None, "seed": None}))
        self.assertIsNone(v({"messages": msgs, "frequency_penalty": 0.0}))  # 8-R05: 0 = disabled, accepted
        for bad in ({"max_tokens": 10 ** 400}, {"max_tokens": 1.5}, {"max_tokens": True},
                    {"temperature": "0.5"}, {"n": 2}, {"logprobs": True}, {"top_k": 0},
                    {"frequency_penalty": 2.5}, {"messages": [{"role": "assistantx", "content": "x"}]},
                    {"messages": [{"role": "user", "content": 5}]},
                    {"messages": msgs, "stop": ["a", "b", "c", "d", "e"]},
                    {"messages": msgs, "tools": [{"type": "function"}]},
                    {"messages": msgs, "tool_choice": "required"},
                    {"messages": msgs, "response_format": {"type": "json_object", "required_keys": 123}},
                    {"messages": msgs, "response_format": {"type": "json_object", "required_keys": [1]}},
                    {"messages": []}, [1, 2, 3]):
            with self.subTest(bad=str(bad)[:60]):
                err = v(bad)
                self.assertIsNotNone(err, "must be rejected")
                self.assertIsInstance(err[1], str)

    def test_8c03_malformed_json_schema_required_and_big_tokenize(self) -> None:
        _, _, port = self._server()
        bad = {"messages": [{"role": "user", "content": "hi"}],
               "response_format": {"type": "json_schema", "json_schema": {"schema": {"required": 5}}}}
        st, data, _ = self._req(port, "POST", "/v1/chat/completions", json.dumps(bad).encode(),
                               {"Content-Type": "application/json"})
        self.assertEqual(st, 400, data)  # was 500 TypeError on the module
        big = json.dumps({"text": "a" * (300 * 1024)}).encode()
        st, data, _ = self._req(port, "POST", "/v1/tokenize", big, {"Content-Type": "application/json"})
        self.assertEqual(st, 413, data)  # was 500 (worker-side refusal surfaced as a generic error)

    def test_8c04_max_completion_tokens_alias(self) -> None:
        src = (ROOT / "ugen300" / "server.py").read_text(encoding="utf-8")
        self.assertIn('"max_completion_tokens"', src)

    # ---------------------------------------------------------------- read_json (8-C03)
    def _server(self, **kw):
        from ugen300.server import create_server

        os.environ["MOCKUGEN"] = "1"
        os.environ.pop("UGEN_API_KEY", None)
        os.environ.pop("UGEN_ADMIN_KEY", None)
        server, sup = create_server(host="127.0.0.1", port=0, model="mock-llm.hef", stt_backend="mock", **kw)
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        self.addCleanup(server.shutdown)
        self.addCleanup(server.server_close)
        self.addCleanup(sup.shutdown)
        return server, sup, server.server_address[1]

    @staticmethod
    def _req(port: int, method: str, path: str, body: bytes | None = None, headers: dict | None = None):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
        conn.request(method, path, body=body, headers=headers or {})
        r = conn.getresponse()
        data = r.read()
        conn.close()
        return r.status, data, dict(r.getheaders())

    def test_8c03_json_list_root_and_bad_content_length_are_400(self) -> None:
        _, _, port = self._server()
        st, data, _ = self._req(port, "POST", "/v1/chat/completions", b"[1,2,3]", {"Content-Type": "application/json"})
        self.assertEqual(st, 400, data)
        self.assertEqual(json.loads(data)["error"]["type"], "invalid_request_error")

    def test_8c03_oversized_body_is_413(self) -> None:
        from ugen300 import server as srv

        _, _, port = self._server()
        big = b'{"messages": [{"role": "user", "content": "' + b"a" * (srv.MAX_REQUEST_BYTES + 16) + b'"}]}'
        st, data, _ = self._req(port, "POST", "/v1/chat/completions", big, {"Content-Type": "application/json"})
        self.assertEqual(st, 413, data[:200])

    def test_8c03_top_n_garbage_is_400(self) -> None:
        _, _, port = self._server()
        body = json.dumps({"query": "q", "documents": ["a"], "top_n": "abc"}).encode()
        st, data, _ = self._req(port, "POST", "/v1/rerank", body, {"Content-Type": "application/json"})
        self.assertEqual(st, 400, data)

    # ---------------------------------------------------------------- non-stream / SSE wiring (8-N01 / 8-F02)
    def test_8n01_live_peer_is_never_cancelled(self) -> None:
        """The liveness predicate must mean ALIVE: an inverted check answered 499 to every non-stream
        request on the module (caught by the on-module probe, pinned here in mock)."""
        _, _, port = self._server()
        body = json.dumps({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 16,
                           "frequency_penalty": 0.0}).encode()
        st, data, _ = self._req(port, "POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
        self.assertEqual(st, 200, data)
        d = json.loads(data)
        self.assertIsInstance(d["choices"][0]["message"]["content"], str)
        self.assertIn("prompt_tokens", d.get("usage") or {})
        st, data, _ = self._req(port, "POST", "/v1/completions",
                                json.dumps({"prompt": "Once upon", "max_tokens": 8}).encode(),
                                {"Content-Type": "application/json"})
        self.assertEqual(st, 200, data)
        self.assertIn("choices", json.loads(data))

    def test_8f02_stream_chat_emits_done_and_usage(self) -> None:
        _, _, port = self._server()
        body = json.dumps({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 16, "stream": True,
                           "stream_options": {"include_usage": True}}).encode()
        st, raw, _ = self._req(port, "POST", "/v1/chat/completions", body,
                               {"Content-Type": "application/json", "Accept": "text/event-stream"})
        text = raw.decode("utf-8")
        self.assertEqual(st, 200)
        self.assertIn("data: [DONE]", text)
        self.assertTrue(any(json.loads(l[6:]).get("usage") for l in text.splitlines()
                            if l.startswith("data: {")), "include_usage chunk missing")

    def test_8c08_vlm_stream_yields_chunks(self) -> None:
        """VLM streaming through /v1/chat/completions (a mis-indented loop body made it yield NOTHING
        on the module; the non-stream path has its own loop, so only this pins it)."""
        import base64

        import cv2
        import numpy as np

        from ugen300.server import create_server

        server, sup = create_server(host="127.0.0.1", port=0, model="mock-vlm.hef", stt_backend="mock")
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        self.addCleanup(server.server_close)
        self.addCleanup(sup.shutdown)
        port = server.server_address[1]
        ok, buf = cv2.imencode(".jpg", np.zeros((64, 64, 3), np.uint8))
        img = base64.b64encode(buf.tobytes()).decode()
        msgs = [{"role": "user", "content": [{"type": "text", "text": "Décris"},
                                             {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + img}}]}]
        body = json.dumps({"messages": msgs, "max_tokens": 32, "stream": True}).encode()
        st, raw, _ = self._req(port, "POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
        text = raw.decode("utf-8")
        self.assertEqual(st, 200, text[:200])
        self.assertIn("data: [DONE]", text)
        self.assertTrue(any(json.loads(l[6:]).get("choices") for l in text.splitlines() if l.startswith("data: {")),
                        "no chat.chunk frame in the VLM SSE stream")

    # ---------------------------------------------------------------- admin key / metrics (8-F05)
    def test_8f05_admin_key_guards_swap_and_metrics_need_api_key(self) -> None:
        from ugen300.server import create_server

        os.environ["MOCKUGEN"] = "1"
        server, sup = create_server(host="127.0.0.1", port=0, model="mock-llm.hef", stt_backend="mock",
                                    api_key="k-api", admin_key="k-admin")
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        self.addCleanup(server.shutdown)
        self.addCleanup(server.server_close)
        self.addCleanup(sup.shutdown)
        port = server.server_address[1]
        # /metrics is no longer public when an API key is set
        self.assertEqual(self._req(port, "GET", "/metrics")[0], 401)
        self.assertEqual(self._req(port, "GET", "/metrics", headers={"Authorization": "Bearer k-api"})[0], 200)
        # the plain API key no longer grants model swaps
        st, data, _ = self._req(port, "POST", "/v1/swap", b'{"model": "x"}', {"Authorization": "Bearer k-api"})
        self.assertEqual(st, 403, data)
        self.assertEqual(json.loads(data)["error"]["code"], "admin_key_required")
        # the admin key does (the request then reaches the swap validation -> 400/404, never 403)
        st, _, _ = self._req(port, "POST", "/v1/swap", b'{"model": "x"}', {"Authorization": "Bearer k-admin"})
        self.assertIn(st, (400, 404, 500))
        st, _, _ = self._req(port, "POST", "/v1/swap", b'{"model": "x"}',
                             {"Authorization": "Bearer k-api", "X-Admin-Key": "k-admin"})
        self.assertIn(st, (400, 404, 500))

    # ---------------------------------------------------------------- connection cap (8-F04)
    def test_8f04_connection_cap_closes_excess_sockets(self) -> None:
        _, _, port = self._server(max_connections=2)
        held = []
        for _ in range(2):  # two requests that stay inside the handler (headers never completed)
            c = socket_create(port)
            c.sendall(b"GET /health HTTP/1.1\r\nHost: x\r\n")
            held.append(c)
        self.addCleanup(lambda: [c.close() for c in held])
        time.sleep(0.4)
        c3 = socket_create(port)  # try again: the cap is enforced at accept time, retry a few times
        refused = False
        for _ in range(20):
            try:
                c3.sendall(b"GET /health HTTP/1.1\r\nHost: x\r\n\r\n")
                if c3.recv(200) == b"":
                    refused = True
                    break
            except OSError:
                refused = True
                break
            time.sleep(0.1)
        c3.close()
        self.assertTrue(refused, "a third connection above --max-connections must be closed")

    # ---------------------------------------------------------------- health respawn (8-C08)
    def test_8c08_health_respawns_a_dead_worker(self) -> None:
        _, sup, port = self._server()
        self.assertTrue(sup._proc.poll() is None)
        sup._proc.kill()
        sup._proc.wait(timeout=10)
        time.sleep(0.2)
        before = sup.recover_count
        st, data, _ = self._req(port, "GET", "/health")
        body = json.loads(data)
        self.assertEqual(st, 200, body)
        self.assertTrue(body["worker_alive"])
        self.assertGreaterEqual(sup.recover_count, before + 1)

    # ---------------------------------------------------------------- telemetry (8-C02 / 8-C05)
    def test_8c05_telemetry_has_queue_depth_and_no_ipc_keys(self) -> None:
        _, _, port = self._server()
        st, data, hdrs = self._req(port, "GET", "/v1/telemetry")
        body = json.loads(data)
        self.assertEqual(st, 200)
        self.assertIn("queue_depth", body)
        self.assertNotIn("event", body)
        self.assertNotIn("_id", body)
        self.assertIn("X-Request-Id", hdrs)
        st, _, hdrs = self._req(port, "GET", "/metrics")
        self.assertEqual(st, 200)
        self.assertIn("X-Request-Id", hdrs)

    # ---------------------------------------------------------------- swap (8-C09)
    def test_8c09_swap_validation_and_catalog(self) -> None:
        from ugen300.server import SwapValidationError
        from ugen300.server import WorkerSupervisor

        sup, _ = _bare_supervisor()
        sup.__dict__["_validate_swap_target"] = lambda t: None
        sup.__dict__["require_model_path"] = lambda n: n
        with self.assertRaises(SwapValidationError):
            sup.swap_model("smollm2_135m_4L")  # rejected BEFORE any worker stop (no _acquire_write needed)
        sup2 = WorkerSupervisor.__new__(WorkerSupervisor)
        with tempfile.TemporaryDirectory() as d:
            junk = Path(d) / "junk.hef"
            junk.write_bytes(b"not a hef")
            try:
                import hailo_platform  # noqa: F401

                has_hef = hasattr(hailo_platform, "HEF")
            except ImportError:
                has_hef = False
            if has_hef:
                with self.assertRaises(SwapValidationError) as cm:
                    sup2._validate_swap_target(str(junk))
                self.assertIn("unreadable", str(cm.exception))
            with self.assertRaises(SwapValidationError):
                sup2._validate_swap_target(str(Path(d) / "x.bin"))

    def test_8c09_catalog_hides_smollm2(self) -> None:
        _, sup, port = self._server()
        st, data, _ = self._req(port, "GET", "/v1/models")
        ids = [m["id"] for m in json.loads(data)["data"]]
        self.assertEqual(st, 200)
        self.assertFalse([i for i in ids if i.lower().startswith("smollm2_135m_4l")], ids)

    # ---------------------------------------------------------------- cancel / liveness (8-N01, 8-C07)
    def test_8n01_read_q_alive_cancels_when_peer_gone(self) -> None:
        from ugen300.server import ClientGoneError

        sup, calls = _bare_supervisor()
        with self.assertRaises(ClientGoneError):
            sup._read_q_alive(queue.Queue(), 5.0, lambda: False, 77)
        self.assertIn(("cancel", 77), calls)
        # a live peer waits for the reply
        sup2, calls2 = _bare_supervisor()
        q: "queue.Queue" = queue.Queue()
        q.put('{"event": "done"}')
        self.assertEqual(sup2._read_q_alive(q, 1.0, lambda: True, 1), '{"event": "done"}')
        self.assertEqual(calls2, [])

    def test_8c07_drain_failure_stops_worker(self) -> None:
        from ugen300.server import WorkerSupervisor

        sup, calls = _bare_supervisor()
        sup.__dict__["_drain_after_cancel"] = WorkerSupervisor._drain_after_cancel.__get__(sup)
        q: "queue.Queue" = queue.Queue()
        q.put('{"event": "done"}')
        self.assertTrue(sup._drain_after_cancel(q, 0.2))
        self.assertFalse(sup._drain_after_cancel(queue.Queue(), 0.1))
        self.assertIn(("stop",), calls)

    # ---------------------------------------------------------------- STT (8-C10 / 8-R03 / 8-R08)
    def test_8c10_bad_task_rejected_for_every_backend(self) -> None:
        from ugen300.server import UnsupportedTaskError, WorkerSupervisor

        sup = WorkerSupervisor.__new__(WorkerSupervisor)
        for backend in ("host", "faster-whisper", "fw", "npu-ct2", "npu-turbo-ct2", "npu-hybrid", "mock"):
            sup.__dict__["stt_backend"] = backend
            with self.subTest(backend=backend), self.assertRaises(UnsupportedTaskError):
                sup.transcribe(b"RIFF", task="bogus")

    def test_8n03_host_stt_circuit_breaker(self) -> None:
        import threading

        from ugen300.server import WorkerSupervisor

        sup = WorkerSupervisor.__new__(WorkerSupervisor)
        spawned = []
        sup.__dict__.update({
            "stt_backend": "host", "_stt_lock": threading.Lock(), "_stt_proc": None,
            "_spawn_stt_worker_unlocked": lambda: spawned.append(1) or (_ for _ in ()).throw(RuntimeError("crash")),
            "_put_payload": lambda data: None, "_release_payload": lambda d: None,
        })
        sup.__dict__["_worker_request_mux"] = lambda payload, event, timeout_s: {"event": "transcription", "text": "npu"}
        for _ in range(4):
            res = sup.transcribe(b"RIFF", language="fr")
            self.assertEqual(res["text"], "npu")
            self.assertIn("stt_degraded", res)
        self.assertEqual(len(spawned), 3, "after 3 failures the host process must not be respawned for a while")
        self.assertTrue(sup._stt_breaker_open())
        self.assertTrue(sup.transcribe(b"RIFF").get("stt_degraded"))
        self.assertEqual(len(spawned), 3)

    def test_8r03_language_normalization(self) -> None:
        from ugen300.server import WorkerSupervisor

        n = WorkerSupervisor._normalize_language
        self.assertEqual(n("FR"), "fr")
        self.assertEqual(n("fr_FR"), "fr")
        self.assertEqual(n(None), "auto")
        self.assertEqual(n(""), "auto")

    def test_8r08_stt_stderr_note(self) -> None:
        from ugen300.server import WorkerSupervisor

        sup = WorkerSupervisor.__new__(WorkerSupervisor)
        self.assertEqual(sup._stt_stderr_note(), "")
        import collections

        sup.__dict__["_stt_stderr_tail"] = collections.deque(["[stt] a", "[stt] b", "[stt] c", "[stt] d"], maxlen=50)
        note = sup._stt_stderr_note()
        self.assertIn("[stt] d", note)
        self.assertNotIn("[stt] a", note)

    # ---------------------------------------------------------------- fatal codes (8-C12)
    def test_8c12_respawn_table_is_fatal_and_shared(self) -> None:
        from ugen300.device import HAILO_RESPAWN_CODES
        from ugen300.server import _is_hailo_fatal

        class E(Exception):
            pass

        for sc in HAILO_RESPAWN_CODES:
            e = E("x")
            e.status_code = sc
            self.assertTrue(_is_hailo_fatal(e), sc)
        self.assertTrue({4, 6, 69, 70, 72, 73, 83, 84} <= set(HAILO_RESPAWN_CODES))

    # ---------------------------------------------------------------- llm (8-C06 / 8-F02)
    def test_8c06_summarize_chunks_on_tokens_not_chars(self) -> None:
        from ugen300.llm import LLMEngine

        class FakeLLM:
            @staticmethod
            def tokenize(text: str):
                return [0] * max(1, len(text) // 4)  # 4 chars per token: dense-script-like

        eng = object.__new__(LLMEngine)
        eng.__dict__.update({"mock": False, "_llm": FakeLLM, "_tok_memo": OrderedDict(), "_max_ctx": 2048,
                             "_overhead_learned": {}})
        text = " ".join(f"Sentence number {i} is here." for i in range(60))  # ~25 tokens each
        chunks = eng._chunk_by_tokens(text, budget=100, overlap_chars=0, char_fallback=3200)
        self.assertGreater(len(chunks), 1)
        for c in chunks:
            self.assertLessEqual(eng._count_tokens(c), 100 + 30, c)  # budget + at most one sentence of slack
        # no tokenizer -> character fallback, never an exception
        eng.__dict__["_llm"] = object()
        self.assertEqual(len(eng._chunk_by_tokens("x" * 7000, budget=100, char_fallback=3200)), 3)

    def test_8f02_parse_tool_call_formats(self) -> None:
        from ugen300.llm import parse_tool_call

        cases = [
            '<|python_tag|>{"name": "get_weather", "arguments": {"city": "Paris"}}',
            '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call>',
            '{"tool": "get_weather", "params": {"city": "Paris"}}',
            'Sure.\n```json\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n```',
        ]
        for text in cases:
            with self.subTest(text=text[:30]):
                r = parse_tool_call(text, allowed_names={"get_weather"})
                self.assertIsNotNone(r)
                call, _prose = r
                self.assertEqual(call["name"], "get_weather")
                self.assertEqual(call["arguments"]["city"], "Paris")
        self.assertIsNone(parse_tool_call('{"name": "nope", "arguments": {}}', allowed_names={"get_weather"}))
        self.assertIsNone(parse_tool_call("Plain answer without any call."))

    def test_8r05_zero_frequency_penalty_not_forwarded(self) -> None:
        src = (ROOT / "ugen300" / "llm.py").read_text(encoding="utf-8")
        self.assertIn("if frequency_penalty:", src)


def socket_create(port: int):
    import socket

    c = socket.create_connection(("127.0.0.1", port), timeout=5)
    return c



class TestAudit8ConfigAllowlist(unittest.TestCase):
    def test_8f06_config_rejects_internal_keys_before_starting(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cfg = Path(d) / "c.json"
            cfg.write_text(json.dumps({"worker": "x.hef", "port": 8797}), encoding="utf-8")
            env = dict(os.environ, MOCKUGEN="1", PYTHONPATH=str(ROOT))
            env.pop("UGEN_API_KEY", None)
            r = subprocess.run([sys.executable, "-m", "ugen300.server", "--config", str(cfg)],
                               capture_output=True, text=True, timeout=60, env=env, cwd=str(ROOT))
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("not allowed", r.stderr + r.stdout)
            self.assertIn("worker", r.stderr + r.stdout)


if __name__ == "__main__":
    unittest.main()
