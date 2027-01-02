"""Unit tests for the UGen300 Full Audit fixes & features (Lots 1-4, hardware-free)."""
from __future__ import annotations

import os
import unittest
from pathlib import Path
from unittest import mock

import numpy as np


class TestFullAuditFixes(unittest.TestCase):
    def test_c4_build_snapshot_no_acknowledge_turn(self) -> None:
        from ugen300.llm import LLMEngine

        eng = LLMEngine("mock-llm.hef", device=mock.Mock(mock=True))
        eng.device.note_kv_context_mb = mock.Mock()
        eng.device.release_kv_context_mb = mock.Mock()
        seen_prompts = []

        def fake_raw_stream(prompt, **kw):
            seen_prompts.append(prompt)
            yield "ok"

        eng._raw_stream = fake_raw_stream
        eng._build_snapshot_now("k1", [{"role": "system", "content": "You are terse."}])
        self.assertEqual(len(seen_prompts), 1)
        self.assertEqual(seen_prompts[0], [{"role": "system", "content": "You are terse."}])

    def test_c6_pose_sigmoid_low_positive_logit(self) -> None:
        from ugen300.postprocess import decode_yolov8_pose

        # Single scale (80,80): max logit is 0.8 (<= 1.5!) so sigmoid(0.8) ~= 0.69 >= 0.5
        box = np.zeros((80, 80, 64), dtype=np.float32)
        cls = np.full((80, 80, 1), -5.0, dtype=np.float32)
        cls[10, 10, 0] = 0.8
        kpts = np.zeros((80, 80, 51), dtype=np.float32)
        persons = decode_yolov8_pose({"b": box, "c": cls, "k": kpts}, (640, 640), conf_thresh=0.5)
        self.assertEqual(len(persons), 1)
        self.assertAlmostEqual(persons[0]["score"], 1.0 / (1.0 + np.exp(-0.8)), places=3)

    def test_c6_ocr_ctc_decode_dequantized_conf(self) -> None:
        from ugen300.postprocess import ocr_ctc_decode

        logits = np.zeros((3, 5), dtype=np.uint8)
        logits[0, 1] = 200  # scale=1/255, zp=0 -> ~0.784
        logits[1, 0] = 250  # blank
        logits[2, 2] = 255  # ~1.000
        text, conf = ocr_ctc_decode(logits, ["<blank>", "a", "b", "c", "d"], quant=(1.0 / 255.0, 0.0))
        self.assertEqual(text, "ab")
        self.assertGreaterEqual(conf, 0.0)
        self.assertLessEqual(conf, 1.0)
        self.assertAlmostEqual(conf, (200.0 + 255.0) / (2.0 * 255.0), places=3)

    def test_o3_tile_blend_batch_tile_fn(self) -> None:
        from ugen300.postprocess import tile_blend

        img = np.full((64, 64, 3), 42, dtype=np.uint8)
        calls = {"batch": 0, "single": 0}

        def single_fn(tile: np.ndarray) -> np.ndarray:
            calls["single"] += 1
            return tile

        def batch_fn(tiles: list[np.ndarray]) -> list[np.ndarray]:
            calls["batch"] += len(tiles)
            return tiles

        out = tile_blend(img, single_fn, (32, 32), overlap=8, batch_tile_fn=batch_fn)
        self.assertEqual(out.shape, img.shape)
        self.assertEqual(calls["single"], 1)  # probe tile only
        self.assertGreater(calls["batch"], 0)
        np.testing.assert_array_equal(out, img)

    def test_o4_ws_unmask_uint32_exact(self) -> None:
        from ugen300.ws import _unmask

        mask = b"\x37\xfa\x21\x3d"
        for length in (0, 1, 3, 4, 5, 17, 1025):
            raw = bytes((i * 7 + 3) & 0xFF for i in range(length))
            masked = bytes(b ^ mask[i & 3] for i, b in enumerate(raw))
            self.assertEqual(_unmask(masked, mask), raw)

    def test_o5_resample_decimation_float32(self) -> None:
        from ugen300.transcribe import _resample

        x48 = np.ones(48000, dtype=np.float32) * 0.5
        y16 = _resample(x48, 48000, 16000)
        self.assertEqual(y16.dtype, np.float32)
        self.assertEqual(len(y16), 16000)
        np.testing.assert_allclose(y16, 0.5, atol=1e-6)

    def test_f2_gemma_raw_prefix_and_thinking_hash(self) -> None:
        from ugen300.llm import LLMEngine, _hash_prefix

        eng = LLMEngine("Gemma4-E2B-Instruct.hef", device=mock.Mock(mock=True))
        p = eng.format_raw_prefix("Salut", system_prompt="Sois bref.", assistant_prefix="{")
        self.assertIn("<bos><start_of_turn>user", p)
        self.assertIn("<end_of_turn>\n<start_of_turn>model\n{", p)

        msgs = [{"role": "system", "content": "x"}]
        self.assertNotEqual(
            _hash_prefix("Qwen3-4B", msgs, enable_thinking=True),
            _hash_prefix("Qwen3-4B", msgs, enable_thinking=False),
        )

    def test_f3_subtitles_srt_and_vtt(self) -> None:
        from ugen300.transcribe import format_subtitles

        segs = [{"start_sec": 0.5, "end_sec": 2.25, "text": "Bonjour"}]
        srt = format_subtitles(segs, "srt")
        vtt = format_subtitles(segs, "vtt")
        self.assertIn("00:00:00,500 --> 00:00:02,250", srt)
        self.assertTrue(vtt.startswith("WEBVTT"))
        self.assertIn("00:00:00.500 --> 00:00:02.250", vtt)

    def test_f4_instance_seg_decoder(self) -> None:
        from ugen300.postprocess import decode_yolo_instance_seg

        proto = np.ones((160, 160, 32), dtype=np.float32) * 0.2
        box = np.zeros((80, 80, 64), dtype=np.float32)
        cls = np.full((80, 80, 2), -5.0, dtype=np.float32)
        cls[20, 20, 1] = 2.0
        coeff = np.ones((80, 80, 32), dtype=np.float32) * 0.5
        inst = decode_yolo_instance_seg({"p": proto, "b": box, "c": cls, "m": coeff}, (640, 640), conf_thresh=0.5)
        self.assertEqual(len(inst), 1)
        self.assertEqual(inst[0]["class_id"], 1)
        self.assertGreater(inst[0]["mask_area_proto"], 0)

    def test_f4_multimodal_mock(self) -> None:
        with mock.patch.dict(os.environ, {"MOCKUGEN": "1"}):
            from ugen300.device import UGenDevice
            from ugen300.multimodal import SigLIP2Embedder

            mm = SigLIP2Embedder(device=UGenDevice(mock=True))
            v = mm.embed_text("a cat")
            self.assertEqual(v.shape, (768,))
            self.assertAlmostEqual(float(np.linalg.norm(v)), 1.0, places=5)

    def test_c5_discover_models_includes_vlm(self) -> None:
        with mock.patch.dict(os.environ, {"MOCKUGEN": "1"}):
            from ugen300.server import WorkerSupervisor

            fake_cat = {
                "llm": [{"name": "Llama3.2-1B-Instruct", "path": "models/genai/Llama3.2-1B-Instruct.hef", "size_mb": 1337.0}],
                "vlm": [{"name": "Qwen2-VL-2B-Instruct", "path": "models/genai/Qwen2-VL-2B-Instruct.hef", "size_mb": 2987.0}],
                "stt": [], "vision": [], "other": [],
            }
            fake_dev = mock.Mock(mock=True)
            fake_dev.list_models.return_value = fake_cat
            with mock.patch("ugen300.server.get_device", return_value=fake_dev):
                sup = WorkerSupervisor(initial_model=None, ipc_arena_mb=0.0)
                ids = {m["id"]: m["kind"] for m in sup.models}
                self.assertEqual(ids.get("Qwen2-VL-2B-Instruct"), "vlm")
                self.assertEqual(ids.get("Llama3.2-1B-Instruct"), "llm")
                sup.shutdown()


if __name__ == "__main__":
    unittest.main()
