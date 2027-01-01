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
from ugen300.stt import join_windows_dedup, split_audio_smart, vad_energy_causal  # noqa: E402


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

    def test_fuzzy_join_windows_dedup_and_split(self):
        # Cross-window + accented/plural consecutive clause dedup (real fr_30s Turbo v3 bug)
        t = ["Pendant les trois dernières semaines,", "pendant les trois dernière semaines, L'équipe"]
        self.assertEqual(join_windows_dedup(t), "Pendant les trois dernières semaines, L'équipe")
        audio = np.ones(16000 * 14, dtype=np.float32) * 0.1
        audio[16000 * 8 : 16000 * 9] = 0.0  # pause at 8-9s
        chunks = split_audio_smart(audio, max_sec=10.0, min_sec=6.0)
        self.assertEqual(len(chunks), 2)
        self.assertLessEqual(len(chunks[0]), 16000 * 10)

    def test_attached_arena_fails_fast(self):
        from ugen300.ipc import ArenaFull, attach_arena, make_arena
        import time

        a = make_arena(1.0)
        try:
            assert a is not None
            b = attach_arena(a.name)
            assert b is not None
            t0 = time.perf_counter()
            with self.assertRaises(ArenaFull):
                b.put(b"nope")
            self.assertLess(time.perf_counter() - t0, 0.5)  # must NOT stall 5 s
            b.close()
        finally:
            a.close()

    def test_vlm_abort_mock(self):
        from ugen300.llm import VLMEngine
        v = VLMEngine("mock-vlm-vl.hef")
        self.assertFalse(v.abort())

    def test_auto_prefix_kv_lifecycle(self):
        """LEGACY in-request warm+save+reload path (UGEN_KV_DEFER=0)."""
        from ugen300.llm import KVCacheStore, LLMEngine
        import unittest.mock as mock

        eng = LLMEngine("mock-llm.hef", kv_cache=KVCacheStore())
        sys_msg = {"role": "system", "content": "Tu es un assistant technique. " * 25}  # > 400 chars
        assert len(sys_msg["content"]) >= eng.AUTO_PREFIX_MIN_CHARS
        with mock.patch.dict("os.environ", {"UGEN_KV_DEFER": "0"}):
            # 1st call: miss (no warm-up penalty on one-shot)
            list(eng.stream([sys_msg, {"role": "user", "content": "q1"}], max_tokens=8))
            self.assertEqual(eng.last_stats["auto_prefix_kv"], "miss")
            self.assertFalse(eng.last_stats["kv_hit"])
            # 2nd call: warms + saves KV snapshot (in-request, blocking)
            list(eng.stream([sys_msg, {"role": "user", "content": "q2"}], max_tokens=8))
            self.assertEqual(eng.last_stats["auto_prefix_kv"], "saved")
            self.assertFalse(eng.last_stats["kv_build_deferred"])
            # 3rd call: hits KV cache directly
            list(eng.stream([sys_msg, {"role": "user", "content": "q3"}], max_tokens=8))
            self.assertEqual(eng.last_stats["auto_prefix_kv"], "hit")
            self.assertTrue(eng.last_stats["kv_hit"])

    def test_auto_prefix_kv_deferred_build(self):
        """Default mode: the 2nd sighting answers via plain prefill and the snapshot
        (warm-up + save_context) is RECORDED at generator close and built in the
        background between requests (start_pending_build)."""
        from ugen300.llm import KVCacheStore, LLMEngine

        eng = LLMEngine("mock-llm.hef", kv_cache=KVCacheStore())
        sys_msg = {"role": "system", "content": "Tu es un assistant technique. " * 25}
        # 1st call: miss
        list(eng.stream([sys_msg, {"role": "user", "content": "q1"}], max_tokens=8))
        self.assertEqual(eng.last_stats["auto_prefix_kv"], "miss")
        # 2nd call: deferred — full prefill, no in-request save, no kv_load
        list(eng.stream([sys_msg, {"role": "user", "content": "q2"}], max_tokens=8))
        self.assertEqual(eng.last_stats["auto_prefix_kv"], "deferred")
        self.assertTrue(eng.last_stats["kv_build_deferred"])
        self.assertEqual(eng.last_stats["kv_load_ms"], 0.0)
        self.assertFalse(eng.last_stats["kv_hit"])
        # the generator only RECORDED the build; the server flushes it after closing the response
        self.assertIsNotNone(eng._pending_build)
        self.assertIsNone(eng._kv_build_thread)
        self.assertTrue(eng.start_pending_build())
        eng._join_kv_build()
        self.assertIsNone(eng._pending_build)
        # 3rd call is a clean hit exactly as before
        list(eng.stream([sys_msg, {"role": "user", "content": "q3"}], max_tokens=8))
        self.assertEqual(eng.last_stats["auto_prefix_kv"], "hit")
        self.assertTrue(eng.last_stats["kv_hit"])

    def test_auto_prefix_kv_deferred_inline_fallback(self):
        """Without a server hook, the NEXT request runs the pending build inline (legacy cost)
        and still gets the clean hit."""
        from ugen300.llm import KVCacheStore, LLMEngine

        eng = LLMEngine("mock-llm.hef", kv_cache=KVCacheStore())
        sys_msg = {"role": "system", "content": "Tu es un assistant technique. " * 25}
        list(eng.stream([sys_msg, {"role": "user", "content": "q1"}], max_tokens=8))
        list(eng.stream([sys_msg, {"role": "user", "content": "q2"}], max_tokens=8))
        self.assertEqual(eng.last_stats["auto_prefix_kv"], "deferred")
        self.assertIsNotNone(eng._pending_build)  # nobody called start_pending_build
        list(eng.stream([sys_msg, {"role": "user", "content": "q3"}], max_tokens=8))
        self.assertEqual(eng.last_stats["auto_prefix_kv"], "hit")
        self.assertTrue(eng.last_stats["kv_hit"])
        self.assertIsNone(eng._pending_build)  # flushed inline by the request entry

    def test_worker_exit_cause_typed_and_faulthandler_dumps(self):
        """R2 (PERF_PLAN): native deaths get a typed cause + faulthandler leaves a thread stack."""
        import subprocess
        import sys as _sys

        from ugen300.server import _worker_exit_cause

        class _FakeProc:
            def __init__(self, rc):
                self._rc = rc

            def poll(self):
                return self._rc

        m = _worker_exit_cause(_FakeProc(-1073740791))
        self.assertIn("0xC0000409", m)
        self.assertIn("-1073740791", m)
        m2 = _worker_exit_cause(_FakeProc(1))
        self.assertIn("exit code 1", m2)
        m3 = _worker_exit_cause(_FakeProc(None))
        self.assertEqual(m3, "worker exited unexpectedly")

        # mechanical proof (host-only): a child dying natively with faulthandler enabled
        # leaves a thread stack on stderr — this is what makes the next 0xC0000409 diagnosable
        code = "import faulthandler, os; faulthandler.enable(all_threads=True); os.abort()"
        p = subprocess.run([_sys.executable, "-I", "-c", code], capture_output=True, text=True,
                           timeout=60)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("Current thread", p.stderr)  # faulthandler stack dump present

    def test_stream_raw_joins_pending_build(self):
        """stream_raw must join a running background build before touching the device."""
        import threading
        import time as _time

        from ugen300.llm import LLMEngine

        eng = LLMEngine("mock-llm.hef")
        started: list[bool] = []
        finished: list[bool] = []

        def _slow_build():
            started.append(True)
            _time.sleep(0.3)
            finished.append(True)

        eng._kv_build_thread = threading.Thread(target=_slow_build, daemon=True)
        eng._kv_build_thread.start()
        t0 = _time.perf_counter()
        text = eng.generate_raw("hello", max_tokens=4)
        dt = _time.perf_counter() - t0
        self.assertTrue(started)
        self.assertTrue(finished)  # the build completed BEFORE the raw generation
        self.assertGreaterEqual(dt, 0.25)
        self.assertTrue(text)

    def test_rerank_hef_resolution(self):
        """Auto reranker HEF selection: base by default, batch-8 when present, env overrides."""
        import unittest.mock as mock

        from ugen300 import rerank as rr

        with mock.patch.object(rr.Path, "exists", lambda self: False):
            p, b = rr.resolve_rerank_hef()
            self.assertEqual(b, 1)
            self.assertFalse("b8" in str(p))
        with mock.patch.object(rr.Path, "exists", lambda self: True):
            p, b = rr.resolve_rerank_hef()
            self.assertEqual(b, rr.BATCH)
            self.assertTrue("b8" in str(p))
        with mock.patch.dict("os.environ", {"UGEN_RERANK_BATCH": "0"}):
            _, b = rr.resolve_rerank_hef()
            self.assertEqual(b, 1)
        with mock.patch.dict("os.environ", {"UGEN_RERANK_BATCH": "1"}):
            _, b = rr.resolve_rerank_hef()
            self.assertEqual(b, rr.BATCH)

    def test_reranker_mock_rank_batch_invariant(self):
        """The mock rank() must return the same ordering interface regardless of batch size."""
        from ugen300.rerank import NpuReranker

        class _MockDev:
            mock = True

        r = NpuReranker(device=_MockDev())
        docs = ["alpha beta", "gamma", "alpha beta gamma"]
        res = r.rank("alpha beta", docs, top_n=2)
        self.assertEqual(len(res), 2)
        # overlap uses len(q.split()): "alpha beta"(1.0) and "alpha beta gamma"(1.0) beat "gamma"(0.5)
        self.assertNotEqual(res[0]["index"], 1)
        self.assertNotIn(1, {d["index"] for d in res})
        self.assertTrue(all(set(d) >= {"index", "score"} for d in res))
        self.assertEqual(r.model_name, "ms_marco_reranker")

    def test_ort_session_thread_env(self):
        """_ort_session honours UGEN_ORT_THREADS and runs a host-only inference.

        Runs in a FRESH subprocess: onnxruntime must be imported before hailo_platform
        (Windows DLL init order), which is not guaranteed inside this test process.
        """
        import subprocess
        import sys as _sys
        import unittest.mock as mock

        from ugen300 import transcribe as tr

        with mock.patch.dict("os.environ", {"UGEN_ORT_THREADS": "4"}):
            self.assertEqual(tr.resolve_thread_env("UGEN_ORT_THREADS", 8), 4)
        with mock.patch.dict("os.environ", {"UGEN_ORT_THREADS": "bogus"}):
            self.assertEqual(tr.resolve_thread_env("UGEN_ORT_THREADS", 8), 8)
        stem = Path(__file__).resolve().parents[1] / "custom_models/_downloads/whisper_small_ort/stem.onnx"
        if not stem.exists():
            self.skipTest("whisper_small_ort not present")
        code = (
            "import numpy as np;"
            f"from ugen300.transcribe import _ort_session;"
            f"s = _ort_session(r'{stem}');"
            "out = s.run(None, {'mel': np.random.randn(1, 80, 1000).astype(np.float32)});"
            "assert np.asarray(out[0]).shape[-1] == 768, 'shape';"
            "print('ORT-OK')"
        )
        env = dict(os.environ, MOCKUGEN="1", UGEN_ORT_THREADS="8")
        p = subprocess.run([_sys.executable, "-I", "-c", code], capture_output=True, text=True,
                           timeout=120, cwd=str(Path(__file__).resolve().parents[1]), env=env)
        self.assertEqual(p.returncode, 0, f"subprocess failed: {p.stderr[-300:]}")
        self.assertIn("ORT-OK", p.stdout)

    def test_vision_shard_mock_end_to_end(self):
        """Standalone vision shard + dispatcher (mock): health, infer, round-robin, fail-over."""
        import base64
        import threading
        from io import BytesIO

        from PIL import Image

        from ugen300.vision_shard import ShardDispatcher, make_shard_server

        srv = make_shard_server(port=0)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            buf = BytesIO()
            Image.new("RGB", (64, 64), (120, 120, 120)).save(buf, format="PNG")
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")

            d = ShardDispatcher([f"http://127.0.0.1:{port}"])
            try:
                self.assertEqual(d.wait_healthy(deadline_s=5), [0])
                res, idx = d.infer({"task": "detect", "image_b64": b64, "score_thresh": 0.25})
                self.assertEqual(idx, 0)
                self.assertTrue(res.get("mock"))
                self.assertIn("detections", res)
            finally:
                d.close()

            # fail-over: the first URL is unreachable, the dispatcher must fall through
            d2 = ShardDispatcher(["http://127.0.0.1:1", f"http://127.0.0.1:{port}"])
            try:
                res2, idx2 = d2.infer({"task": "detect", "image_b64": b64})
                self.assertEqual(idx2, 1)
                self.assertIn("detections", res2)
            finally:
                d2.close()
        finally:
            srv.shutdown()
            srv.server_close()

    def test_vision_upscale_and_clip_embed_tasks(self):
        from ugen300.server import _TASK_DEFAULT_HEF, _vision_task_impl

        self.assertEqual(_TASK_DEFAULT_HEF["upscale"], "spanf_x4")
        self.assertEqual(_TASK_DEFAULT_HEF["clip_embed"], "siglip2_b_32_256_image_encoder")

        class _FakeEng:
            def __init__(self, out_arr):
                self.output_names = ["out"]
                self.output_quant = {}
                self.input_shape = (1, 16, 16, 3)
                self._out = out_arr

            def infer(self, _prep):
                return {"out": self._out}

        import base64
        from io import BytesIO
        from PIL import Image

        buf = BytesIO()
        Image.new("RGB", (16, 16), (128, 128, 128)).save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        class _FakeDev:
            mock = True

        r_up = _vision_task_impl({"task": "upscale", "image_b64": b64}, _FakeDev(), {})
        self.assertEqual(r_up["task"], "upscale")
        self.assertEqual(r_up["output_hw"], [2048, 2048])
        self.assertTrue(r_up["image_b64"])

        r_clip = _vision_task_impl({"task": "clip_embed", "image_b64": b64}, _FakeDev(), {})
        self.assertEqual(r_clip["task"], "clip_embed")
        self.assertEqual(r_clip["dim"], 768)
        self.assertEqual(len(r_clip["embedding"]), 768)


if __name__ == "__main__":
    unittest.main()
