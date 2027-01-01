"""N3 hot-image KV reuse: VLMEngine reuse_hot + the /v1/vlm/followup endpoint (mock mode)."""
import base64
import io
import json
import threading
import time
import unittest
import urllib.request

import numpy as np
try:
    from PIL import Image
except ImportError:  # pragma: no cover — minimal CI without pillow
    Image = None  # type: ignore[assignment]

from ugen300.llm import VLMEngine


def _png() -> str:
    if Image is None:
        raise unittest.SkipTest("Pillow not installed")
    buf = io.BytesIO()
    Image.fromarray(np.zeros((16, 16, 3), np.uint8)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class TestVlmHotImageKv(unittest.TestCase):
    """N3 (NEXT_WORKSTREAMS): same image answered on the hot KV without re-encoding."""

    def test_reuse_hot_reuses_on_identical_frame_and_invalidates_on_change(self):
        eng = VLMEngine("mock-vlm.hef")
        img = np.zeros((8, 8, 3), np.uint8)
        r1 = eng.analyze(img, "what is this?")
        self.assertFalse(r1["reused_image_kv"])
        r2 = eng.analyze(img, "how many people?")
        self.assertTrue(r2["reused_image_kv"])
        self.assertEqual(r2["hot_turn"], 1)
        # a different image must invalidate the hot KV
        r3 = eng.analyze(img + 1, "and now?")
        self.assertFalse(r3["reused_image_kv"])
        # reuse_hot=False forces the re-encode even on the same image
        r4 = eng.analyze(img, "again", reuse_hot=False)
        self.assertFalse(r4["reused_image_kv"])

    def test_hot_image_cap_forces_reencode(self):
        eng = VLMEngine("mock-vlm.hef")
        img = np.zeros((8, 8, 3), np.uint8)
        eng.HOT_IMAGE_MAX_TURNS = 2
        eng.analyze(img, "q0")
        self.assertTrue(eng.analyze(img, "q1")["reused_image_kv"])
        self.assertTrue(eng.analyze(img, "q2")["reused_image_kv"])
        self.assertFalse(eng.analyze(img, "q3")["reused_image_kv"])  # cap reached

    def test_followup_endpoint_on_hot_image(self):
        from ugen300.server import create_server

        server, sup = create_server(host="127.0.0.1", port=0, model="mock-vlm-vl.hef")
        port = server.server_address[1]
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            png = _png()
            # the worker boots async: wait until the VLM engine is resident
            for _ in range(50):
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=10) as r:
                    if json.loads(r.read()).get("active_model"):
                        break
                time.sleep(0.2)
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/vlm/analyze",
                data=json.dumps({"image_b64": png, "question": "what is this?"}).encode(),
                headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=60) as r:
                d1 = json.loads(r.read())
            self.assertIn("reused_image_kv", d1)
            req2 = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/vlm/followup",
                data=json.dumps({"question": "and its color?"}).encode(),
                headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req2, timeout=60) as r:
                d2 = json.loads(r.read())
            self.assertIn("answer", d2)
            # a second analyze with the same image is answered on the hot KV
            req3 = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/vlm/analyze",
                data=json.dumps({"image_b64": png, "question": "same again"}).encode(),
                headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req3, timeout=60) as r:
                d3 = json.loads(r.read())
            self.assertTrue(d3["reused_image_kv"])
        finally:
            sup.shutdown()
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
