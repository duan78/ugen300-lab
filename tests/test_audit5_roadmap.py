"""Unit tests for final Audit-5 roadmap items: D-09 X-Request-Id, D-05 base64 embeddings, D-07 draw overlay."""
from __future__ import annotations

import base64
import http.client
import json
import os
import struct
import threading
import unittest

import numpy as np


class TestAudit5Roadmap(unittest.TestCase):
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

    def test_d09_x_request_id_header(self) -> None:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        conn.request("GET", "/health")
        r1 = conn.getresponse()
        r1.read()
        self.assertTrue(r1.getheader("X-Request-Id"))

        conn.request("GET", "/health", headers={"X-Request-Id": "req-custom-42"})
        r2 = conn.getresponse()
        r2.read()
        self.assertEqual(r2.getheader("X-Request-Id"), "req-custom-42")
        conn.close()

    def test_d05_embeddings_base64_format(self) -> None:
        payload = json.dumps({"input": ["hello world"], "encoding_format": "base64"}).encode("utf-8")
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        conn.request("POST", "/v1/embeddings", body=payload, headers={"Content-Type": "application/json"})
        r = conn.getresponse()
        d = json.loads(r.read())
        conn.close()
        self.assertEqual(r.status, 200)
        b64 = d["data"][0]["embedding"]
        self.assertIsInstance(b64, str)
        raw = base64.b64decode(b64)
        self.assertEqual(len(raw) % 4, 0)
        vals = struct.unpack(f"<{len(raw) // 4}f", raw)
        self.assertGreater(len(vals), 0)

    def test_d07_draw_detections_overlay(self) -> None:
        from ugen300.server import _draw_detections_overlay
        img = np.zeros((100, 160, 3), dtype=np.uint8)
        dets = [{"label": "person", "score": 0.91, "bbox": [10, 15, 80, 90]}]
        b64 = _draw_detections_overlay(img, dets, "png")
        self.assertTrue(b64)
        raw = base64.b64decode(b64)
        self.assertTrue(raw.startswith(b"\x89PNG"))


if __name__ == "__main__":
    unittest.main()
