"""Unit tests for remaining Audit-5 items: D-09 /metrics, D-02 tool_calls, D-10 CLI, B-09 AVX2 clamp."""
from __future__ import annotations

import http.client
import io
import json
import os
import threading
import unittest
from contextlib import redirect_stdout

import numpy as np


class TestAudit5Remaining(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        os.environ["MOCKUGEN"] = "1"
        from ugen300.server import create_server
        cls.server, cls.sup = create_server(host="127.0.0.1", port=0, model="mock-llm.hef", stt_backend="mock")
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.sup.shutdown()
        cls.server.server_close()

    def test_d09_metrics_prometheus(self) -> None:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        conn.request("GET", "/metrics")
        r = conn.getresponse()
        body = r.read().decode("utf-8")
        conn.close()
        self.assertEqual(r.status, 200)
        self.assertIn("text/plain", r.getheader("Content-Type", ""))
        self.assertIn("ugen300_worker_alive 1", body)
        self.assertIn("ugen300_ram_used_mb", body)
        self.assertIn("ugen300_kv_hits_total", body)

    def test_d02_tool_calls_structured(self) -> None:
        payload = json.dumps({
            "messages": [{"role": "user", "content": "What is the weather in Paris?"}],
            "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}],
        }).encode("utf-8")
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        conn.request("POST", "/v1/chat/completions", body=payload, headers={"Content-Type": "application/json"})
        r = conn.getresponse()
        d = json.loads(r.read())
        conn.close()
        self.assertEqual(r.status, 200)
        choice = d["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        tc = choice["message"]["tool_calls"][0]
        self.assertEqual(tc["function"]["name"], "get_weather")
        self.assertEqual(json.loads(tc["function"]["arguments"])["city"], "Paris")

    def test_d10_cli_status_subcommand(self) -> None:
        from ugen300 import cli
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli.main(["status", "--server", f"http://127.0.0.1:{self.port}"])
        self.assertEqual(rc, 0)
        d = json.loads(buf.getvalue())
        self.assertIn("active_model", d)

    def test_b09_avx2_saturation_nan_inf(self) -> None:
        try:
            from hailo_platform.pyhailort import _pyhailort as m
        except ImportError:
            self.skipTest("hailo_platform unavailable")
        if not hasattr(m, "quantize_f32_to_u8"):
            self.skipTest("stock binding without SIMD ops")
        x = np.array([np.nan, np.inf, -np.inf, 3e9, -10.0, 42.6] * 4, dtype=np.float32)
        u8 = m.quantize_f32_to_u8(x, 1.0, 0.0)
        u16 = m.quantize_f32_to_u16(x, 1.0, 0.0)
        self.assertEqual(u8[:6].tolist(), [0, 255, 0, 255, 0, 43])
        self.assertEqual(u16[:6].tolist(), [0, 65535, 0, 65535, 0, 43])


if __name__ == "__main__":
    unittest.main()
