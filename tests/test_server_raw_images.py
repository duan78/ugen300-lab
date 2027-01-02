"""Regression tests for binary image payloads in the supervisor.

These tests are hardware-free: they stub arena allocation and worker IPC, then assert
that raw uploads stay raw when shared memory is available and use base64 only as a fallback.
"""
from __future__ import annotations

import base64
import os
import unittest

os.environ.setdefault("MOCKUGEN", "1")

from ugen300.server import WorkerSupervisor  # noqa: E402


class TestRawImagePayloads(unittest.TestCase):
    @staticmethod
    def _supervisor(*, arena_available: bool = True) -> WorkerSupervisor:
        sup = WorkerSupervisor.__new__(WorkerSupervisor)
        sup._arena = object() if arena_available else None

        def put_rgb_raw(raw: bytes, max_dim=None):
            return {"kind": "rgb", "raw": raw} if arena_available else None

        def put_payload(data: bytes):
            return {"kind": "payload", "data": data} if arena_available else None

        sup._put_rgb_raw = put_rgb_raw
        sup._put_payload = put_payload
        sup._release_payload = lambda desc: None
        sup._worker_request_mux = lambda payload, **kwargs: payload
        return sup

    def test_vlm_raw_uses_arena_without_base64(self):
        raw = b"\xff\xd8raw-image"
        payload = self._supervisor().vlm_analyze("", "Describe", image_raw=raw)
        self.assertEqual(payload["img_shm"]["raw"], raw)
        self.assertNotIn("image_b64", payload)

    def test_vlm_raw_falls_back_to_base64_only_without_arena(self):
        raw = b"\xff\xd8raw-image"
        payload = self._supervisor(arena_available=False).vlm_analyze("", "Describe", image_raw=raw)
        self.assertEqual(payload["image_b64"], base64.b64encode(raw).decode("ascii"))
        self.assertNotIn("img_shm", payload)

    def test_multimodal_raw_uses_arena_without_base64(self):
        raw = b"\x89PNG\r\n\x1a\nraw-image"
        payload = self._supervisor().multimodal_embed(mode="image", image_raw=raw)
        self.assertEqual(payload["img_shm"]["raw"], raw)
        self.assertNotIn("image_b64", payload)


if __name__ == "__main__":
    unittest.main()
