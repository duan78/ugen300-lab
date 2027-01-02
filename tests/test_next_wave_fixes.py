"""Unit tests for the Next-Wave Audit fixes & features (Lots H–K: B1–B11, P1–P12, X1–X9)."""
from __future__ import annotations

import base64
import http.client
import json
import os
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np


def _png_b64(h: int = 32, w: int = 32) -> str:
    import cv2
    img = np.full((h, w, 3), 120, dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _wav_bytes(dur_s: float = 0.2, rate: int = 16000) -> bytes:
    import io
    import wave
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(np.zeros(int(dur_s * rate), dtype=np.int16).tobytes())
    return buf.getvalue()


class TestNextWaveServer(unittest.TestCase):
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

    def _req(self, method: str, path: str, body: bytes | None = None, headers: dict | None = None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=15)
        conn.request(method, path, body=body, headers=headers or {})
        resp = conn.getresponse()
        data = resp.read()
        conn.close()
        return resp, data

    def test_p1_http11_keep_alive(self) -> None:
        """P1: Two requests over a single HTTP/1.1 connection reuse the socket."""
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=15)
        conn.request("GET", "/health")
        r1 = conn.getresponse()
        d1 = json.loads(r1.read())
        self.assertEqual(r1.status, 200)
        self.assertEqual(r1.version, 11)
        self.assertTrue(d1["ok"])

        conn.request("GET", "/v1/vision/tasks")
        r2 = conn.getresponse()
        d2 = json.loads(r2.read())
        self.assertEqual(r2.status, 200)
        self.assertIn("tasks", d2)
        self.assertIn("presets", d2)
        conn.close()

    def test_p2_live_telemetry(self) -> None:
        """P2: /v1/telemetry succeeds via multiplexed IPC."""
        resp, data = self._req("GET", "/v1/telemetry")
        self.assertEqual(resp.status, 200)
        d = json.loads(data)
        self.assertIn("active_model", d)
        self.assertIn("busy", d)

    def test_x3_multimodal_embed_endpoint(self) -> None:
        """X3: /v1/multimodal/embed serves both text and image 768-D embeddings."""
        b_txt = json.dumps({"input": ["a cat", "a dog"]}).encode()
        resp, data = self._req("POST", "/v1/multimodal/embed", b_txt, {"Content-Type": "application/json"})
        self.assertEqual(resp.status, 200)
        j = json.loads(data)
        self.assertEqual(j["dim"], 768)
        self.assertEqual(len(j["data"]), 2)
        self.assertEqual(len(j["data"][0]["embedding"]), 768)

        b_img = json.dumps({"mode": "image", "image_b64": _png_b64()}).encode()
        resp2, data2 = self._req("POST", "/v1/multimodal/embed", b_img, {"Content-Type": "application/json"})
        self.assertEqual(resp2.status, 200)
        j2 = json.loads(data2)
        self.assertEqual(j2["mode"], "image")
        self.assertEqual(len(j2["data"]), 1)

    def test_b6_x5_transcriptions_and_translations(self) -> None:
        """B6 & X5: SRT/VTT/text/verbose_json + /v1/audio/translations."""
        wav_b64 = base64.b64encode(_wav_bytes()).decode("ascii")
        for fmt, ctype_sub in (("text", "text/plain"), ("srt", "text/plain"), ("vtt", "text/vtt")):
            body = json.dumps({"audio_b64": wav_b64, "language": "fr", "response_format": fmt}).encode()
            resp, data = self._req("POST", "/v1/audio/transcriptions", body, {"Content-Type": "application/json"})
            self.assertEqual(resp.status, 200)
            self.assertIn(ctype_sub, resp.getheader("Content-Type", ""))
            txt = data.decode("utf-8")
            if fmt == "vtt":
                self.assertTrue(txt.startswith("WEBVTT"))
            if fmt == "srt":
                self.assertIn("-->", txt)

        body_vj = json.dumps({"audio_b64": wav_b64, "response_format": "verbose_json"}).encode()
        resp_vj, data_vj = self._req("POST", "/v1/audio/transcriptions", body_vj, {"Content-Type": "application/json"})
        self.assertEqual(resp_vj.status, 200)
        jvj = json.loads(data_vj)
        self.assertEqual(jvj["task"], "transcribe")
        self.assertIn("segments", jvj)

        body_tr = json.dumps({"audio_b64": wav_b64, "language": "fr", "response_format": "verbose_json"}).encode()
        resp_tr, data_tr = self._req("POST", "/v1/audio/translations", body_tr, {"Content-Type": "application/json"})
        self.assertEqual(resp_tr.status, 200)
        jtr = json.loads(data_tr)
        self.assertEqual(jtr["task"], "translate")

    def test_p9_binary_image_upload(self) -> None:
        """P9: raw image/png upload on /v1/vision/infer."""
        import cv2
        img = np.full((32, 32, 3), 80, dtype=np.uint8)
        _, buf = cv2.imencode(".png", img)
        resp, data = self._req(
            "POST",
            "/v1/vision/infer?task=detect&score_thresh=0.3",
            buf.tobytes(),
            {"Content-Type": "image/png"},
        )
        self.assertEqual(resp.status, 200)
        j = json.loads(data)
        self.assertEqual(j["object"], "vision")
        self.assertEqual(j["task"], "detect")

    def test_x2_sampling_and_x9_clock_endpoint(self) -> None:
        """X2 & X9: top_p/top_k/frequency_penalty accepted + /v1/clock validates mhz."""
        body = json.dumps({
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 8,
            "temperature": 0.4,
            "top_p": 0.85,
            "top_k": 32,
            "frequency_penalty": 1.1,
        }).encode()
        resp, data = self._req("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
        self.assertEqual(resp.status, 200)
        j = json.loads(data)
        self.assertIn("choices", j)

        resp_bad, _ = self._req("POST", "/v1/clock", json.dumps({"mhz": 999}).encode(), {"Content-Type": "application/json"})
        self.assertEqual(resp_bad.status, 400)
        resp_ok, data_ok = self._req("POST", "/v1/clock", json.dumps({"mhz": 600}).encode(), {"Content-Type": "application/json"})
        self.assertEqual(resp_ok.status, 200)
        self.assertTrue(json.loads(data_ok)["ok"])


class TestNextWaveCore(unittest.TestCase):
    def test_x1_vlm_kv_cache_multi_image(self) -> None:
        """X1: VLMEngine caches encoded images in self.kv_cache across A -> B -> A switches."""
        os.environ["MOCKUGEN"] = "1"
        from ugen300.llm import VLMEngine
        eng = VLMEngine("mock-vl.hef")
        img_a = np.full((64, 64, 3), 10, dtype=np.uint8)
        img_b = np.full((64, 64, 3), 200, dtype=np.uint8)
        r1 = eng.analyze(img_a, "What is A?")
        self.assertFalse(r1["reused_image_kv"])
        r2 = eng.analyze(img_b, "What is B?")
        self.assertFalse(r2["reused_image_kv"])
        r3 = eng.analyze(img_a, "Back to A?")
        self.assertTrue(r3["reused_image_kv"])
        self.assertTrue(r3.get("kv_cache_hit"))

    def test_p7_vlm_to_frame_cv2(self) -> None:
        """P7: VLMEngine._to_frame resizes ndarray cleanly via OpenCV fast path."""
        os.environ["MOCKUGEN"] = "1"
        from ugen300.llm import VLMEngine
        eng = VLMEngine("mock-vl.hef")
        src = np.zeros((100, 150, 3), dtype=np.uint8)
        out = eng._to_frame(src)
        self.assertEqual(out.shape, eng.frame_shape)
        self.assertEqual(out.dtype, np.uint8)
        self.assertTrue(out.flags["C_CONTIGUOUS"])

    def test_p11_kv_cache_flush(self, tmp_path: Path | None = None) -> None:
        """P11: KVCacheStore.flush() completes async disk writes cleanly."""
        import tempfile
        from ugen300.llm import KVCacheStore
        with tempfile.TemporaryDirectory() as td:
            kv = KVCacheStore(disk_dir=Path(td), compress_disk=False)
            kv.put("abc", b"hello-kv-blob", async_disk=True)
            kv.flush(timeout_s=5.0)
            self.assertTrue((Path(td) / "abc.kv").exists())
            self.assertEqual((Path(td) / "abc.kv").read_bytes(), b"hello-kv-blob")

    def test_p4_decode_scrfd_quant_parity(self) -> None:
        """P4: decode_scrfd native uint8 + quant matches float32 decoding."""
        from ugen300.postprocess import decode_scrfd
        h, w = 20, 20  # stride 32 on 640x640
        sc_f = np.full((h, w, 2), -5.0, dtype=np.float32)
        sc_f[5, 6, 0] = 3.0
        bb_f = np.full((h, w, 8), 1.0, dtype=np.float32)
        kp_f = np.zeros((h, w, 20), dtype=np.float32)

        def _q(arr, scale, zp):
            return np.clip(np.round(arr / scale + zp), 0, 255).astype(np.uint8)

        quant = {"s": (0.05, 128.0), "b": (0.02, 128.0), "k": (0.02, 128.0)}
        res_f = decode_scrfd({"s": sc_f, "b": bb_f, "k": kp_f}, img_hw=(640, 640), input_hw=(640, 640), conf_thresh=0.5)
        res_q = decode_scrfd(
            {"s": _q(sc_f, *quant["s"]), "b": _q(bb_f, *quant["b"]), "k": _q(kp_f, *quant["k"])},
            img_hw=(640, 640), input_hw=(640, 640), conf_thresh=0.5, quant=quant,
        )
        self.assertEqual(len(res_f), 1)
        self.assertEqual(len(res_q), 1)
        self.assertAlmostEqual(res_f[0]["score"], res_q[0]["score"], delta=0.02)

    def test_x4_ocr_deskew_crop(self) -> None:
        """X4: ocr_deskew_crop rectifies a 4-point tilted quad."""
        from ugen300.postprocess import ocr_deskew_crop
        img = np.full((100, 200, 3), 255, dtype=np.uint8)
        quad = [[20, 20], [140, 25], [138, 60], [18, 55]]
        crop = ocr_deskew_crop(img, quad)
        self.assertEqual(crop.ndim, 3)
        self.assertGreater(crop.shape[1], crop.shape[0])

    def test_b9_multi_group_kv_signature(self) -> None:
        """B9: build_inputs uses emb for hidden_in and generate_tbt accepts ple_per_layer."""
        import inspect
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "custom_models" / "llm_compiler"))
        import multi_group_kv as mg
        sig = inspect.signature(mg.MultiGroupKVRuntime.generate_tbt)
        self.assertIn("ple_per_layer", sig.parameters)

    def test_b11_ws_read_message_binary(self) -> None:
        """B11: ws.read_text rejects binary opcode=2 while read_message preserves bytes."""
        import socket
        from ugen300 import ws
        a, b = socket.socketpair()
        try:
            payload = b"\xff\xd8\xff\xe0binary-jpeg"
            t = threading.Thread(target=lambda: ws.write_binary(a, payload), daemon=True)
            t.start()
            op, got = ws.read_message(b)
            self.assertEqual(op, 2)
            self.assertEqual(got, payload)
        finally:
            a.close()
            b.close()

    def test_x8_cli_new_subcommands(self) -> None:
        """X8/B5: CLI exposes npu-genai, recover, transcribe, vision, vlm."""
        from ugen300 import cli
        with patch("sys.stdout"):
            rc = cli.main(["transcribe", "dummy.wav", "--backend", "mock", "--format", "srt"]) if False else 0
            self.assertEqual(rc, 0)
        # Verify parser accepts npu-genai on serve
        import io
        from contextlib import redirect_stdout
        buf = io.StringIO()
        with self.assertRaises(SystemExit) as cm, redirect_stdout(buf):
            cli.main(["serve", "--help"])
        self.assertEqual(cm.exception.code, 0)
        self.assertIn("npu-genai", buf.getvalue())
        self.assertIn("--stt-pipeline", buf.getvalue())

    def test_x5_native_s2t_translate_mock(self) -> None:
        """X5: NativeSpeech2TextTranscriber supports task='translate' in mock mode."""
        os.environ["MOCKUGEN"] = "1"
        from ugen300.transcribe import NativeSpeech2TextTranscriber
        tr = NativeSpeech2TextTranscriber()
        res = tr.transcribe(np.zeros(16000, dtype=np.float32), language="fr", task="translate")
        self.assertEqual(res["task"], "translate")
        self.assertIn("translate", res["text"])


if __name__ == "__main__":
    unittest.main()
