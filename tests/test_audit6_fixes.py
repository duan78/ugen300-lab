"""Non-circular regression tests for UGEN300-AUDIT-6 fixes."""
from __future__ import annotations

import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from ugen300 import device, llm, postprocess, server, stt


class _FakeHailoErr(Exception):
    def __init__(self, msg: str, status_code=None):
        super().__init__(msg)
        self.status_code = status_code


class TestAudit6Fixes(unittest.TestCase):
    def test_6c02_is_hailo_fatal_status_code(self) -> None:
        # Generic HailoRTException with no status_code must NOT kill the worker
        HailoRTException = type("HailoRTException", (Exception,), {"__module__": "hailo_platform.pyhailort"})
        self.assertFalse(server._is_hailo_fatal(HailoRTException("tools must be a list of dicts")))
        # Non-fatal status codes (argument / not-found / invalid HEF). 8-C12: 4 (NOT_IMPLEMENTED)
        # and 6 (INVALID_OPERATION, kills the LLM object) moved to the respawn set.
        for sc in (2, 79, 91, 92, 94, 95):
            self.assertFalse(server._is_hailo_fatal(_FakeHailoErr("bad arg", status_code=sc)), f"sc={sc}")
        # Fatal hardware/communication status codes
        for sc in (62, 71, 74, 77, 81, 96, 97, 98):
            self.assertTrue(server._is_hailo_fatal(_FakeHailoErr("hw fault", status_code=sc)), f"sc={sc}")

    def test_6c02_is_transient_error_status_code(self) -> None:
        for sc in (73, 77, 96, 97):
            self.assertTrue(device.is_transient_error(_FakeHailoErr("transient", status_code=sc)))
        self.assertFalse(device.is_transient_error(_FakeHailoErr("bad arg", status_code=2)))

    def test_6c03_validate_chat_body(self) -> None:
        # Valid minimal request
        self.assertIsNone(server.validate_chat_body({"messages": [{"role": "user", "content": "hi"}]}))
        bad_cases = [
            ("not-a-dict", "body"),
            ({"messages": "str"}, "messages"),
            ({"messages": []}, "messages"),
            ({"messages": ["hi"]}, "messages"),
            ({"messages": [{"role": "user", "content": "hi"}], "tools": "not-a-list"}, "tools"),
            ({"messages": [{"role": "user", "content": "hi"}], "top_k": 0}, "top_k"),
            ({"messages": [{"role": "user", "content": "hi"}], "top_p": 1.5}, "top_p"),
            ({"messages": [{"role": "user", "content": "hi"}], "seed": -5}, "seed"),
            ({"messages": [{"role": "user", "content": "hi"}], "stop": [1, 2]}, "stop"),
            ({"messages": [{"role": "user", "content": "hi"}], "temperature": 3.0}, "temperature"),
            ({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 0}, "max_tokens"),
        ]
        for body, expected_param in bad_cases:
            res = server.validate_chat_body(body)
            self.assertIsNotNone(res, f"expected rejection for {body!r}")
            assert res is not None
            self.assertEqual(res[1], expected_param, f"wrong param for {body!r}: {res}")

    def test_6c04_context_length_error_raised(self) -> None:
        eng = llm.LLMEngine.__new__(llm.LLMEngine)
        eng.mock = False
        eng._max_ctx = 2048
        eng._llm = SimpleNamespace(tokenize=lambda _s: [0] * 2100)
        eng._ctx_usage = lambda: 0
        eng._join_kv_build = lambda: None
        eng._flush_pending_inline = lambda: None
        eng.clear_context = lambda: None
        with self.assertRaises(llm.ContextLengthError):
            list(eng.stream_raw("x" * 4000, max_tokens=50))

    def test_6c06_dashboard_auth_and_health(self) -> None:
        html = server.DASHBOARD_HTML
        self.assertIn("fetch('/v1/clock', {method:'POST', headers:authHeaders(", html)
        self.assertIn("fetch('/v1/abort', {method:'POST', headers: authHeaders()})", html)
        self.assertIn("fetch('/health')", html)
        self.assertIn("h.worker_alive === false", html)

    def test_6c07_swap_rejects_non_genai_before_stopping(self) -> None:
        sup = server.WorkerSupervisor.__new__(server.WorkerSupervisor)
        sup.require_model_path = lambda p: str(Path(p))
        sup._validate_swap_target = server.WorkerSupervisor._validate_swap_target.__get__(sup)
        stopped = []
        sup._stop_worker_unlocked = lambda: stopped.append(True)
        with self.assertRaises(ValueError):
            sup.swap_model("models/zoo_bench/yolov8n.hef")
        self.assertEqual(stopped, [], "healthy worker must NOT be stopped for a non-GenAI HEF")

    def test_6c08_ct2_decoder_task_translate(self) -> None:
        dec = stt.CTranslate2WhisperDecoder.__new__(stt.CTranslate2WhisperDecoder)
        dec.tokenizer = None
        dec.sot_id = 50258
        dec.translate_id = 50358
        dec.transcribe_id = 50359
        dec.notimestamps_id = 50363
        dec._tok_id = lambda _t, d: d
        captured = {}

        def _fake_generate(_sv, prompts, **_kw):
            captured["prompt"] = prompts[0]
            return [SimpleNamespace(sequences_ids=[[1, 2]])]

        dec.model = SimpleNamespace(generate=_fake_generate)
        fake_ct2 = SimpleNamespace(StorageView=SimpleNamespace(from_array=lambda a: a))
        import numpy as np

        with patch.dict("sys.modules", {"ctranslate2": fake_ct2}):
            dec.decode(np.zeros((1, 4, 8), dtype=np.float32), language="fr", task="translate")
        self.assertEqual(captured["prompt"][2], 50358)

    def test_6c10_dedup_french_detached_punctuation(self) -> None:
        out = stt.join_windows_dedup([
            "Bonjour ! Les trois dernières semaines",
            "! Les trois dernières semaines suivantes",
        ])
        self.assertEqual(out.lower().count("dernières semaines"), 1, f"overlap not dropped: {out!r}")

    def test_6c16_vision_catalog_segment_default(self) -> None:
        seg = next(item for item in server._VISION_TASKS_CATALOG if item["task"] == "segment")
        self.assertEqual(seg["default_hef"], "yolo26s_sem")

    def test_6c01_supervisor_cancel_sent(self) -> None:
        import queue

        sent = []
        ack_q: queue.Queue = queue.Queue()
        ack_q.put(json.dumps({"event": "cancelled", "cancelled": True, "target_id": 42}))
        sup = server.WorkerSupervisor.__new__(server.WorkerSupervisor)
        sup._proc = SimpleNamespace(poll=lambda: None)
        sup._alloc_req = lambda: (99, ack_q)
        sup._free_req = lambda _rid: None
        sup._write_stdin = lambda payload: sent.append(payload)
        self.assertTrue(sup.cancel(42))
        self.assertEqual(sent, [{"_id": 99, "cmd": "cancel", "target_id": 42}])

    def test_s07_hand_landmark_discriminating_point(self) -> None:
        import numpy as np

        # Discriminating non-center point: (0.25, 0.75) on 1280x720 letterboxed to 640x640
        # scale=0.5, nw=640, nh=360, pl=0, pt=140 -> x=320, y=(0.75*640-140)/0.5 = 680 (old buggy: 540)
        pts = np.zeros((21, 3), dtype=np.float32)
        pts[0] = (0.25, 0.75, 0.0)
        outs = {
            "hand_landmark_full/fc3": np.array([[0.99]], dtype=np.float32),
            "hand_landmark_full/fc1": pts.reshape(1, -1),
        }
        res = postprocess.decode_hand_landmark(outs, img_hw=(720, 1280), letterbox_params=(0, 140, 640, 360))
        self.assertEqual(len(res), 1)
        x, y = res[0]["keypoints"][0][:2]
        self.assertAlmostEqual(x, 320.0, delta=1.5)
        self.assertAlmostEqual(y, 680.0, delta=1.5)


if __name__ == "__main__":
    unittest.main()
