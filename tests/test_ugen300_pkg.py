"""Unit & integration tests for the ugen300 package (runs without hardware via MOCKUGEN=1)."""
from __future__ import annotations

import json
import os
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

os.environ["MOCKUGEN"] = "1"

import numpy as np  # noqa: E402

from ugen300.device import UGenDevice, Telemetry  # noqa: E402
from ugen300.embeddings import NpuEmbedder, build_attention_mask, mean_pool_l2  # noqa: E402
from ugen300.llm import (  # noqa: E402
    KVCacheStore,
    LLMEngine,
    VLMEngine,
    parse_json_strict,
    parse_qwen_tool_call,
)
from ugen300.server import create_server  # noqa: E402
from ugen300.vision import VisionEngine, dequantize, letterbox  # noqa: E402


class TestDevice(unittest.TestCase):
    def test_mock_telemetry_and_oom_guard(self):
        dev = UGenDevice(mock=True)
        tel = dev.telemetry()
        self.assertIsInstance(tel, Telemetry)
        self.assertTrue(tel.mock)
        self.assertGreater(tel.ram_free_mb, 6000.0)
        d = tel.to_dict()
        self.assertIn("ram_free_mb", d)
        self.assertIn("temp_max_c", d)
        self.assertTrue(dev.set_nnc_clock_mhz(600))
        self.assertFalse(dev.set_nnc_clock_mhz(999))


class TestVision(unittest.TestCase):
    def test_dequantize(self):
        q = np.array([0, 128, 255], dtype=np.uint8)
        out = dequantize(q, 0.5, 128.0)
        self.assertEqual(out.dtype, np.float32)
        np.testing.assert_allclose(out, [-64.0, 0.0, 63.5])

    def test_letterbox_reuses_canvas(self):
        img = np.full((100, 200, 3), 255, dtype=np.uint8)
        canvas = np.zeros((224, 224, 3), dtype=np.uint8)
        out, scale, (pl, pt) = letterbox(img, (224, 224), canvas=canvas)
        self.assertIs(out, canvas)
        self.assertAlmostEqual(scale, 224 / 200, places=4)
        self.assertEqual(pl, 0)
        self.assertEqual(pt, 56)

    def test_vision_engine_mock(self):
        dev = UGenDevice(mock=True)
        eng = VisionEngine("mock_model.hef", device=dev, pool_size=4)
        frame = np.full((224, 224, 3), 127, dtype=np.uint8)
        res = eng.infer(frame)
        self.assertIn("output", res)
        self.assertEqual(res["output"].shape, (1000,))
        batch = eng.infer_batch_async([frame, frame, frame], depth=2)
        self.assertEqual(len(batch), 3)
        b = eng.benchmark(frames=5, warmup=1, async_depth=2)
        self.assertEqual(b["model"], "mock_model")
        self.assertGreaterEqual(b["fps_sync"], 0.0)


class TestLLMAndKV(unittest.TestCase):
    def test_parse_json_strict(self):
        obj, ok, why = parse_json_strict('```json\n{"a": 1, "b": "x"}\n```', required_keys=["a", "b"])
        self.assertTrue(ok)
        self.assertEqual(why, "ok")
        self.assertEqual(obj, {"a": 1, "b": "x"})

        _, ok2, why2 = parse_json_strict('{"a": 1}', required_keys=["a", "b"])
        self.assertFalse(ok2)
        self.assertIn("missing keys", why2)

        obj3, ok3, _ = parse_json_strict("no json here")
        self.assertIsNone(obj3)
        self.assertFalse(ok3)

    def test_parse_qwen_tool_call(self):
        tc = parse_qwen_tool_call('{"tool": {"name": "get_weather", "arguments": {"city": "Paris"}}}')
        self.assertIsNotNone(tc)
        self.assertEqual(tc["name"], "get_weather")

    def test_kv_cache_store_ram_and_disk(self):
        with tempfile.TemporaryDirectory() as td:
            kv = KVCacheStore(max_items=2, max_ram_mb=1.0, disk_dir=Path(td))
            kv.put("k1", b"hello")
            kv.put("k2", b"world")
            self.assertEqual(kv.get("k1"), b"hello")
            self.assertEqual(kv.stats()["hits"], 1)
            # Evicts k2 from RAM when k3 arrives, but k2 still exists on disk
            kv.put("k3", b"third")
            self.assertEqual(kv.get("k2"), b"world")
            self.assertIsNone(kv.get("missing"))
            self.assertEqual(kv.stats()["misses"], 1)

    def test_llm_engine_mock_prefix_kv_and_json(self):
        dev = UGenDevice(mock=True)
        kv = KVCacheStore()
        eng = LLMEngine("mock-llm.hef", device=dev, kv_cache=kv)
        prefix = [{"role": "system", "content": "Knowledge base facts."}]
        ans1 = eng.generate([{"role": "user", "content": "Hi"}], prefix_messages=prefix)
        self.assertIn("OK", ans1)
        self.assertFalse(eng.last_stats["kv_hit"])
        ans2 = eng.generate([{"role": "user", "content": "Again"}], prefix_messages=prefix)
        self.assertIn("OK", ans2)
        self.assertTrue(eng.last_stats["kv_hit"])

        jres = eng.generate_json("Return JSON with keys status and mock", required_keys=["status", "mock"])
        self.assertTrue(jres["ok"])
        self.assertEqual(jres["data"]["status"], "ok")

        sres = eng.summarize_long("A" * 5000, chunk_chars=2000, overlap_chars=100)
        self.assertEqual(sres["chunks"], 3)
        self.assertEqual(len(sres["partials"]), 3)

    def test_vlm_engine_mock(self):
        dev = UGenDevice(mock=True)
        vlm = VLMEngine("mock-vlm.hef", device=dev)
        out = vlm.analyze(np.zeros((100, 100, 3), dtype=np.uint8), "Describe this.")
        self.assertIn("Image analyzed", out["answer"])


class TestEmbeddings(unittest.TestCase):
    def test_mask_and_pool(self):
        m = np.array([1, 1, 0, 0], dtype=np.float32)
        out = build_attention_mask(m, seq_len=4, heads=2, pad_val=-30.0)
        self.assertEqual(out.shape, (1, 4, 2, 4))
        self.assertEqual(float(out[0, 0, 0, 0]), 0.0)
        self.assertEqual(float(out[0, 0, 0, 3]), -30.0)

        h = np.array([[2.0, 0.0], [2.0, 0.0], [100.0, 100.0], [100.0, 100.0]], dtype=np.float32)
        v = mean_pool_l2(h, m)
        np.testing.assert_allclose(v, [1.0, 0.0], atol=1e-5)

    def test_embedder_mock_deterministic(self):
        dev = UGenDevice(mock=True)
        emb = NpuEmbedder("mock.hef", device=dev, dim=384)
        v1 = emb.embed_one("bonjour")
        v2 = emb.embed_one("bonjour")
        np.testing.assert_allclose(v1, v2)
        self.assertAlmostEqual(float(np.linalg.norm(v1)), 1.0, places=5)
        va = emb.embed_async(["bonjour", "salut"], depth=2)
        self.assertEqual(va.shape, (2, 384))
        np.testing.assert_allclose(va[0], v1)


class TestEmbedNativeU8(unittest.TestCase):
    """2.3 (Linux campaign): native UINT8 embedder I/O gate — auto is Linux-only until the
    Windows hardware re-test; env UGEN_EMBED_NATIVE_U8 overrides."""

    def test_resolve_native_u8_matrix(self):
        from ugen300.embeddings import resolve_native_u8

        # auto = ON everywhere since the Windows re-test (247.6 vs 182.3 ch/s, cos 1.0)
        self.assertTrue(resolve_native_u8("auto", "linux"))
        self.assertTrue(resolve_native_u8("auto", "win32"))
        self.assertTrue(resolve_native_u8("auto", "darwin"))
        self.assertTrue(resolve_native_u8("on", "win32"))
        self.assertTrue(resolve_native_u8("1", "linux"))
        self.assertFalse(resolve_native_u8("off", "linux"))
        self.assertFalse(resolve_native_u8("0", "linux"))

    def test_mock_embedder_flag_and_env(self):
        import os

        from ugen300.embeddings import NpuEmbedder

        dev = UGenDevice(mock=True)
        self.assertTrue(NpuEmbedder("mock.hef", device=dev, dim=8).native_u8)  # auto = ON everywhere
        self.assertFalse(NpuEmbedder("mock.hef", device=dev, dim=8, native_u8="off").native_u8)
        old = os.environ.get("UGEN_EMBED_NATIVE_U8")
        try:
            os.environ["UGEN_EMBED_NATIVE_U8"] = "on"
            self.assertTrue(NpuEmbedder("mock.hef", device=dev, dim=8).native_u8)
            os.environ["UGEN_EMBED_NATIVE_U8"] = "0"
            self.assertFalse(
                NpuEmbedder("mock.hef", device=dev, dim=8, native_u8="on").native_u8)
        finally:
            if old is None:
                os.environ.pop("UGEN_EMBED_NATIVE_U8", None)
            else:
                os.environ["UGEN_EMBED_NATIVE_U8"] = old

    def test_quantize_dequantize_roundtrip(self):
        import numpy as np

        from ugen300.embeddings import NpuEmbedder

        dev = UGenDevice(mock=True)
        e = NpuEmbedder("mock.hef", device=dev, dim=8)
        e.native_u8 = True
        e._in_q = {"h": (0.01, 128.0), "m": (0.05, 64.0)}
        e._out_q = (0.02, 96.0)
        e._h_in = type("I", (), {"name": "h"})()
        e._m_in = type("I", (), {"name": "m"})()
        e._h_shape, e._m_shape, e.seq_len, e.dim = (4, 8), (16, 8), 4, 8
        hb = np.empty((4, 8), np.uint8)
        mb = np.empty((16, 8), np.uint8)
        emb = np.full((4, 8), 1.28, np.float32)  # -> round(1.28/0.01+128)=256 -> clipped 255
        mflat = np.full((16, 8), -1.5, np.float32)  # -> round(-1.5/0.05+64)=34
        e._fill_inputs(hb, mb, emb, mflat)
        self.assertEqual(int(hb.max()), 255)
        np.testing.assert_allclose(mb, np.full((16, 8), 34, np.uint8))
        ob = np.full((4, 8), 200, np.uint8)
        out = e._read_output(ob)
        np.testing.assert_allclose(out, (200.0 - 96.0) * 0.02)


class TestServerMock(unittest.TestCase):
    def test_http_endpoints_and_sse(self):
        server, sup = create_server(host="127.0.0.1", port=0, model="mock-llm.hef")
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        base = f"http://127.0.0.1:{port}"
        try:
            with urllib.request.urlopen(f"{base}/health", timeout=10) as r:
                health = json.loads(r.read().decode("utf-8"))
                self.assertTrue(health["ok"])
                self.assertTrue(health["mock"])

            with urllib.request.urlopen(f"{base}/v1/telemetry", timeout=10) as r:
                tel = json.loads(r.read().decode("utf-8"))
                self.assertIn("telemetry", tel)

            with urllib.request.urlopen(f"{base}/v1/models", timeout=10) as r:
                models = json.loads(r.read().decode("utf-8"))
                self.assertEqual(models["object"], "list")

            with urllib.request.urlopen(f"{base}/", timeout=10) as r:
                html = r.read().decode("utf-8")
                self.assertIn("UGen300 Server", html)

            req = urllib.request.Request(
                f"{base}/v1/chat/completions",
                data=json.dumps({"model": "mock-llm", "messages": [{"role": "user", "content": "hi"}], "stream": False}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=10) as r:
                ans = json.loads(r.read().decode("utf-8"))
                self.assertEqual(ans["object"], "chat.completion")
                self.assertIn("OK", ans["choices"][0]["message"]["content"])

            req_s = urllib.request.Request(
                f"{base}/v1/chat/completions",
                data=json.dumps({"model": "mock-llm", "messages": [{"role": "user", "content": "hi"}], "stream": True}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_s, timeout=10) as r:
                sse = r.read().decode("utf-8")
                self.assertIn("data: [DONE]", sse)
                self.assertIn("chat.completion.chunk", sse)

            req_e = urllib.request.Request(
                f"{base}/v1/embeddings",
                data=json.dumps({"input": ["bonjour", "hello"]}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_e, timeout=10) as r:
                emb = json.loads(r.read().decode("utf-8"))
                self.assertEqual(emb["object"], "list")
                self.assertEqual(len(emb["data"]), 2)
                self.assertEqual(len(emb["data"][0]["embedding"]), 384)
        finally:
            sup.shutdown()
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
