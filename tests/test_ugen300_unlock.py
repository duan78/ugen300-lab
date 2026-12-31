"""Additional unit tests for ugen300 new modules: hef, postprocess, stt, ThinkSplitter, XLM-R embeddings."""
from __future__ import annotations

import os
import struct
import tempfile
import unittest
from pathlib import Path

os.environ["MOCKUGEN"] = "1"

import numpy as np  # noqa: E402

from ugen300.embeddings import build_attention_mask, compute_position_ids  # noqa: E402
from ugen300.hef import inspect_hef  # noqa: E402
from ugen300.llm import LLMEngine, ThinkSplitter, parse_json_strict  # noqa: E402
from ugen300.postprocess import ctc_greedy_decode, decode_yolo_nms, l2_normalize, tile_blend  # noqa: E402
from ugen300.stt import vad_energy_causal  # noqa: E402


class TestEmbeddingsXLMR(unittest.TestCase):
    def test_position_ids_bert_vs_xlmr(self):
        # BERT: pad_id=0, pos_offset=0 -> 0, 1, 2, 3
        ids_bert = np.array([101, 200, 0, 0], dtype=np.int64)
        np.testing.assert_array_equal(compute_position_ids(ids_bert, pad_id=0, pos_offset=0), [0, 1, 2, 3])
        # XLM-RoBERTa: pad_id=1, pos_offset=2 -> non-pad start at 2, pad stays at 1
        ids_xlmr = np.array([0, 200, 2, 1, 1], dtype=np.int64)
        np.testing.assert_array_equal(compute_position_ids(ids_xlmr, pad_id=1, pos_offset=2), [2, 3, 4, 1, 1])

    def test_mask_2d_and_4d(self):
        m = np.array([1, 1, 0, 0], dtype=np.float32)
        m2d = build_attention_mask(m, seq_len=4, heads=2, pad_val=-30.0, target_shape=(1, 4, 4))
        self.assertEqual(m2d.shape, (1, 4, 4))
        self.assertEqual(float(m2d[0, 0, 3]), -30.0)
        m4d = build_attention_mask(m, seq_len=4, heads=2, pad_val=-30.0, target_shape=(1, 4, 2, 4))
        self.assertEqual(m4d.shape, (1, 4, 2, 4))


class TestThinkSplitterAndJSON(unittest.TestCase):
    def test_think_splitter_across_chunks(self):
        sp = ThinkSplitter()
        chunks = ["<thi", "nk>step 1 ", "step 2</th", "ink>Hello ", "world!"]
        r_acc, c_acc = "", ""
        for ch in chunks:
            for kind, txt in sp.feed(ch):
                if kind == "reasoning":
                    r_acc += txt
                else:
                    c_acc += txt
        for kind, txt in sp.flush():
            if kind == "reasoning":
                r_acc += txt
            else:
                c_acc += txt
        self.assertEqual(r_acc, "step 1 step 2")
        self.assertEqual(c_acc, "Hello world!")

    def test_raw_decode_multiple_objects(self):
        txt = 'Result: {"a": 1, "b": 2} trailing {"noise": 3}'
        obj, ok, _ = parse_json_strict(txt, required_keys=["a", "b"])
        self.assertTrue(ok)
        self.assertEqual(obj, {"a": 1, "b": 2})

    def test_raw_prefix_and_json_prefilled_mock(self):
        eng = LLMEngine("DeepSeek-R1-Distill-Qwen-1.5B.hef")
        p = eng.format_raw_prefix("hi", assistant_prefix="{", skip_thinking=True)
        self.assertIn("<think>\n</think>\n{", p)
        j = eng.generate_json_prefilled("Return JSON with status and mock", required_keys=["status", "mock"])
        self.assertTrue(j["ok"])


class TestHefInspector(unittest.TestCase):
    def test_synthetic_hef_v3(self):
        with tempfile.TemporaryDirectory() as td:
            fp = Path(td) / "tiny.hef"
            # Minimal big-endian HEF v3 header: magic + version=3 + proto_size=0 + crc=0 + 44-byte distinct
            hdr = b"\x01HEF" + struct.pack(">III", 3, 0, 0x12345678) + (b"\x00" * 44)
            fp.write_bytes(hdr)
            info = inspect_hef(fp)
            self.assertEqual(info["version"], 3)
            self.assertEqual(info["crc_hex"], "0x12345678")


class TestPostprocessAndSTT(unittest.TestCase):
    def test_yolo_nms_3d_and_ragged(self):
        arr = np.zeros((2, 3, 5), dtype=np.float32)
        arr[1, 0] = [0.1, 0.2, 0.5, 0.8, 0.9]
        dets = decode_yolo_nms(arr, (100, 200), score_thresh=0.5, labels=["bg", "person"])
        self.assertEqual(len(dets), 1)
        self.assertEqual(dets[0]["label"], "person")
        self.assertEqual(dets[0]["bbox"], [40.0, 10.0, 160.0, 50.0])

    def test_ctc_and_l2(self):
        logits = np.zeros((5, 4), dtype=np.float32)
        for t, c in enumerate([0, 1, 1, 2, 0]):
            logits[t, c] = 10.0
        self.assertEqual(ctc_greedy_decode(logits, ["_", "A", "B", "C"], blank_id=0), "AB")
        v = l2_normalize(np.array([3.0, 4.0], dtype=np.float32))
        np.testing.assert_allclose(v, [0.6, 0.8], atol=1e-5)

    def test_tile_blend_identity(self):
        img = np.full((64, 64, 3), 120, dtype=np.uint8)
        out = tile_blend(img, lambda t: t, (32, 32), overlap=8)
        self.assertEqual(out.shape, (64, 64, 3))
        self.assertEqual(int(out[32, 32, 0]), 120)

    def test_vad_silence_returns_empty(self):
        silence = np.zeros(16000 * 2, dtype=np.float32)
        self.assertEqual(vad_energy_causal(silence), [])
        tone = (np.sin(np.linspace(0, 400 * np.pi, 16000)) * 0.2).astype(np.float32)
        segs = vad_energy_causal(tone)
        self.assertGreaterEqual(len(segs), 1)


if __name__ == "__main__":
    unittest.main()
