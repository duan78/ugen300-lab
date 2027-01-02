"""Unit tests for UGEN300-AUDIT-5 fixes (S-01..S-26, R-01..R-14, P-02..P-17)."""
from __future__ import annotations

import http.client
import json
import os
import threading
import unittest
from pathlib import Path

import numpy as np


class TestAudit5Core(unittest.TestCase):
    def setUp(self) -> None:
        os.environ["MOCKUGEN"] = "1"

    def test_s02_extract_vision_request_last_user_text(self) -> None:
        from ugen300.server import _extract_vision_request
        msgs = [
            {"role": "user", "content": [
                {"type": "text", "text": "What is on the table?"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
            ]},
            {"role": "assistant", "content": "A cup."},
            {"role": "user", "content": "And what colour is the wall?"},
        ]
        q, b64 = _extract_vision_request(msgs)
        self.assertEqual(q, "And what colour is the wall?")
        self.assertEqual(b64, "AAAA")

    def test_s06_segment_default_hef_is_semantic(self) -> None:
        from ugen300.server import _TASK_DEFAULT_HEF
        self.assertEqual(_TASK_DEFAULT_HEF["segment"], "yolo26s_sem")

    def test_s07_hand_landmark_non_square_letterbox_remap(self) -> None:
        from ugen300.postprocess import decode_hand_landmark
        # 1280x720 letterboxed onto 224x224: scale=224/1280=0.175, nw=224, nh=126, pl=0, pt=49
        pts = np.full((21, 3), 0.5, dtype=np.float32)  # center of canvas -> center of image (640, 360)
        res = decode_hand_landmark({"out": pts.ravel()}, img_hw=(720, 1280), letterbox_params=(0, 49, 224, 126))
        self.assertAlmostEqual(res[0]["keypoints"][0][0], 640.0, delta=1.0)
        self.assertAlmostEqual(res[0]["keypoints"][0][1], 360.0, delta=2.0)

    def test_s09_join_windows_dedup_cyrillic_preserved(self) -> None:
        from ugen300.stt import join_windows_dedup
        t1 = "Привет мир это тест системы"
        t2 = "тест системы работает очень хорошо сегодня"
        out = join_windows_dedup([t1, t2])
        self.assertIn("Привет", out)
        self.assertIn("работает", out)
        self.assertIn("сегодня", out)
        self.assertEqual(out.count("тест системы"), 1)

    def test_s12_r14_arena_fast_fail_and_validation(self) -> None:
        from ugen300.ipc import ArenaFull, make_arena
        arena = make_arena(size_mb=0.05, wait_s=5.0)
        if arena is None:
            self.skipTest("shared_memory unavailable")
        try:
            with self.assertRaises(ArenaFull):
                arena.put(b"x" * (1024 * 1024))
            desc = arena.put(b"hello")
            self.assertEqual(bytes(arena.get(desc)), b"hello")
            with self.assertRaises(ValueError):
                arena.get({"off": -1, "n": 5})
            with self.assertRaises(ValueError):
                arena.get({"off": arena.size, "n": 10})
            arena.release(desc)
            with self.assertRaises(RuntimeError):
                arena.get(desc)
        finally:
            arena.close()

    def test_s15_is_transient_error_comm_closed(self) -> None:
        from ugen300.device import is_transient_error

        class HailoCommunicationClosedException(Exception):
            pass

        self.assertTrue(is_transient_error(HailoCommunicationClosedException("Communication closed failure")))
        self.assertTrue(is_transient_error(RuntimeError("LIBUSB_ERROR_IO")))

    def test_s17_instance_seg_class_aware_nms(self) -> None:
        from ugen300.postprocess import decode_yolo_instance_seg
        # Two identical boxes at same cell? Use two adjacent scales / same box, different classes!
        # Construct 80x80 and 40x40 with 1 box each at identical pixel coords, class 0 vs class 1
        proto = np.ones((160, 160, 32), dtype=np.float32)
        def _scale(s, cid, score_logit):
            box = np.zeros((s, s, 64), dtype=np.float32)
            box[:, :, 0:16] = 1.0  # DFL
            cls = np.full((s, s, 80), -10.0, dtype=np.float32)
            coeff = np.ones((s, s, 32), dtype=np.float32)
            return box, cls, coeff

        b80, c80, k80 = _scale(80, 0, 5.0)
        b40, c40, k40 = _scale(40, 1, 5.0)
        c80[40, 40, 0] = 5.0
        c40[20, 20, 1] = 5.0
        res = decode_yolo_instance_seg(
            {"p": proto, "b80": b80, "c80": c80, "k80": k80, "b40": b40, "c40": c40, "k40": k40},
            img_hw=(640, 640), conf_thresh=0.5, nms_iou=0.1,
        )
        self.assertEqual(len(res), 2)
        self.assertEqual({d["class_id"] for d in res}, {0, 1})

    def test_s18_is_hailo_fatal_narrowed(self) -> None:
        from ugen300.server import _is_hailo_fatal

        class HailoRTInvalidArgumentException(Exception):
            pass

        class HailoCommunicationClosedException(Exception):
            pass

        self.assertFalse(_is_hailo_fatal(HailoRTInvalidArgumentException("bad arg")))
        self.assertTrue(_is_hailo_fatal(HailoCommunicationClosedException("closed")))

    def test_s24_vlm_no_kv_leak_by_default(self) -> None:
        from ugen300.llm import VLMEngine
        eng = VLMEngine("mock-vl.hef")
        a = np.full((64, 64, 3), 10, dtype=np.uint8)
        b = np.full((64, 64, 3), 200, dtype=np.uint8)
        self.assertFalse(eng.analyze(a, "Q1")["reused_image_kv"])
        self.assertFalse(eng.analyze(b, "Q2")["reused_image_kv"])
        # Default cache_image_kv=False -> returning to A re-encodes cleanly instead of leaking Q1+R1
        self.assertFalse(eng.analyze(a, "Q3")["reused_image_kv"])

    def test_r08_multipart_preserves_trailing_crlf(self) -> None:
        from ugen300.server import _parse_multipart
        payload = b"RIFF\x00\x00\x00\x00WAVE\r\n"
        body = (
            b"--BOUND\r\n"
            b'Content-Disposition: form-data; name="file"; filename="a.wav"\r\n'
            b"Content-Type: audio/wav\r\n\r\n"
            + payload +
            b"\r\n--BOUND--\r\n"
        )
        fields = _parse_multipart(body, "multipart/form-data; boundary=BOUND")
        self.assertEqual(fields["file"][1], payload)

    def test_p06_jpeg_header_hw(self) -> None:
        import cv2
        from ugen300.server import _jpeg_header_hw
        img = np.zeros((240, 320, 3), dtype=np.uint8)
        ok, buf = cv2.imencode(".jpg", img)
        self.assertTrue(ok)
        self.assertEqual(_jpeg_header_hw(buf.tobytes()), (240, 320))


class TestAudit5Server(unittest.TestCase):
    def test_s08_env_api_key_enforced_in_create_server(self) -> None:
        os.environ["MOCKUGEN"] = "1"
        old = os.environ.get("UGEN_API_KEY")
        os.environ["UGEN_API_KEY"] = "secret-test-key"
        server = sup = None
        try:
            from ugen300.server import create_server
            server, sup = create_server(host="127.0.0.1", port=0, model="mock-llm.hef", stt_backend="mock")
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            conn.request("GET", "/v1/models")
            r1 = conn.getresponse()
            r1.read()
            self.assertEqual(r1.status, 401)
            conn.request("GET", "/v1/models", headers={"Authorization": "Bearer secret-test-key"})
            r2 = conn.getresponse()
            r2.read()
            self.assertEqual(r2.status, 200)
            # S-01: /v1/clock via worker IPC
            conn.request("POST", "/v1/clock", body=json.dumps({"mhz": 600}).encode(),
                         headers={"Authorization": "Bearer secret-test-key", "Content-Type": "application/json"})
            r3 = conn.getresponse()
            self.assertEqual(r3.status, 200)
            self.assertTrue(json.loads(r3.read())["ok"])

            # D-03: /v1/tokenize and /v1/completions
            conn.request("POST", "/v1/tokenize", body=json.dumps({"text": "hello world hailo"}).encode(),
                         headers={"Authorization": "Bearer secret-test-key", "Content-Type": "application/json"})
            rt = conn.getresponse()
            dt = json.loads(rt.read())
            self.assertEqual(rt.status, 200)
            self.assertEqual(dt["count"], 3)

            conn.request("POST", "/v1/completions", body=json.dumps({"prompt": "def add(a, b):", "max_tokens": 8}).encode(),
                         headers={"Authorization": "Bearer secret-test-key", "Content-Type": "application/json"})
            rc = conn.getresponse()
            dc = json.loads(rc.read())
            self.assertEqual(rc.status, 200)
            self.assertEqual(dc["object"], "text_completion")

            # S-21: unknown task -> 400, missing model on swap -> 400
            conn.request("POST", "/v1/vision/infer", body=json.dumps({"task": "bogus_task"}).encode(),
                         headers={"Authorization": "Bearer secret-test-key", "Content-Type": "application/json"})
            rb = conn.getresponse()
            rb.read()
            self.assertEqual(rb.status, 400)

            conn.request("POST", "/v1/swap", body=json.dumps({}).encode(),
                         headers={"Authorization": "Bearer secret-test-key", "Content-Type": "application/json"})
            rs = conn.getresponse()
            rs.read()
            self.assertEqual(rs.status, 400)

            # S-26: multipart/form-data on /v1/vision/infer and /v1/multimodal/embed
            import cv2
            img = np.full((32, 32, 3), 90, dtype=np.uint8)
            _, png = cv2.imencode(".png", img)
            mp = (
                b"--MPB\r\nContent-Disposition: form-data; name=\"task\"\r\n\r\ndetect\r\n"
                b"--MPB\r\nContent-Disposition: form-data; name=\"file\"; filename=\"t.png\"\r\n"
                b"Content-Type: image/png\r\n\r\n" + png.tobytes() + b"\r\n--MPB--\r\n"
            )
            conn.request("POST", "/v1/vision/infer", body=mp,
                         headers={"Authorization": "Bearer secret-test-key", "Content-Type": "multipart/form-data; boundary=MPB"})
            rm = conn.getresponse()
            dm = json.loads(rm.read())
            self.assertEqual(rm.status, 200)
            self.assertEqual(dm["task"], "detect")
            conn.close()
        finally:
            if server is not None:
                server.shutdown()
            if sup is not None:
                sup.shutdown()
            if server is not None:
                server.server_close()
            if old is None:
                os.environ.pop("UGEN_API_KEY", None)
            else:
                os.environ["UGEN_API_KEY"] = old


if __name__ == "__main__":
    unittest.main()
