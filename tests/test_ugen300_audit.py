"""Tests for the 2026-12-31 audit fixes and unlocks (all hardware-free, MOCKUGEN=1).

Covers:
  - LLMEngine correctness: no cross-request context bleed via the resident-KV path,
    incremental prefill matching logic, stats written even when the consumer abandons the
    stream, native stop tokens plumbing, finish_reason derivation.
  - StopTokenFilter: marker removal across arbitrary chunk boundaries.
  - Server: unknown model -> ModelNotFoundError (worker untouched), OpenAI 404 shape,
    generation watchdog constants, worker protocol hygiene.
  - postprocess: dict output from VisionEngine.infer() accepted by decode_yolo_nms.
  - device: DRAM estimate consistency (optimize on/off).
"""
import os
import unittest
from pathlib import Path

os.environ.setdefault("MOCKUGEN", "1")

from ugen300.llm import (  # noqa: E402
    LLMEngine,
    StopTokenFilter,
    _clean_text,
    _status_name,
    parse_json_strict,
)
from ugen300.device import (  # noqa: E402
    DRAM_SAFETY_MARGIN_MB,
    HEF_DRAM_MULTIPLIER,
    HEF_DRAM_OVERHEAD_OPT_MB,
    HEF_DRAM_OVERHEAD_STD_MB,
    UGenDevice,
    get_device,
)
from ugen300.postprocess import decode_yolo_nms  # noqa: E402


class TestStopTokenFilter(unittest.TestCase):
    def test_whole_marker_in_one_chunk(self):
        f = StopTokenFilter(["<|eot_id|>"])
        self.assertEqual(f.feed("Hello.<|eot_id|>") + f.flush(), "Hello.")

    def test_marker_split_across_chunks(self):
        f = StopTokenFilter(["<|eot_id|>"])
        out = f.feed("Hello.<|eot") + f.feed("_id|>") + f.flush()
        self.assertEqual(out, "Hello.")

    def test_partial_marker_is_held_then_released(self):
        f = StopTokenFilter(["</s>"])
        a = f.feed("abc</")          # potential partial: must be held
        b = f.feed("s>def") + f.flush()
        self.assertEqual(a + b, "abcdef")

    def test_no_stops_passthrough(self):
        f = StopTokenFilter([])
        self.assertEqual(f.feed("anything") + f.flush(), "anything")

    def test_default_marker_set_covers_llama_eot(self):
        f = StopTokenFilter()
        self.assertEqual(f.feed("done<|eot_id|>") + f.flush(), "done")


class TestStatusAndClean(unittest.TestCase):
    def test_status_name(self):
        self.assertEqual(_status_name("LLMGeneratorCompletionStatus.MAX_TOKENS_REACHED"), "MAX_TOKENS_REACHED")
        self.assertIsNone(_status_name(None))

    def test_clean_text_strips_stop_markers(self):
        self.assertEqual(_clean_text("Hi there<|eot_id|>"), "Hi there")


class TestLLMEngineMock(unittest.TestCase):
    def setUp(self):
        self.eng = LLMEngine("mock.hef")

    def test_stats_written_when_consumer_abandons_stream(self):
        it = self.eng.stream([{"role": "user", "content": "long prompt"}], max_tokens=8)
        next(it)  # consume one chunk then stop
        del it    # GC/close -> generator finally block must still fill last_stats
        # force generator close semantics
        stats = self.eng.last_stats
        self.assertIn("finish_reason", stats)
        self.assertIn("ttft_ms", stats)
        self.assertIn("context_tokens", stats)

    def test_finish_reason_present_and_valid(self):
        text = "".join(self.eng.stream([{"role": "user", "content": "hi"}], max_tokens=8))
        self.assertTrue(text)
        self.assertIn(self.eng.last_stats["finish_reason"], ("stop", "length", "abort"))

    def test_incremental_match_logic(self):
        prev = [{"role": "user", "content": "My name is Alice"}]
        raw_answer = "OK<|eot_id|>"
        self.eng._context_dirty = False
        self.eng._last_messages = prev
        self.eng._last_raw_answer = raw_answer
        self.eng._last_end_status = "LOGICAL_END_OF_GENERATION"
        nxt = prev + [{"role": "assistant", "content": "OK"}, {"role": "user", "content": "And now?"}]
        tail = self.eng._try_incremental(nxt)
        self.assertEqual(tail, [{"role": "user", "content": "And now?"}])

    def test_incremental_rejects_wrong_history(self):
        self.eng._context_dirty = False
        self.eng._last_messages = [{"role": "user", "content": "A"}]
        self.eng._last_raw_answer = "B<|eot_id|>"
        self.eng._last_end_status = "LOGICAL_END_OF_GENERATION"
        different = [{"role": "user", "content": "totally different"}] + [{"role": "assistant", "content": "B"}, {"role": "user", "content": "c"}]
        self.assertIsNone(self.eng._try_incremental(different))

    def test_incremental_rejects_after_truncated_generation(self):
        self.eng._context_dirty = False
        self.eng._last_messages = [{"role": "user", "content": "A"}]
        self.eng._last_raw_answer = "B<|eot_id|>"
        self.eng._last_end_status = "MAX_TOKENS_REACHED"  # recovery sequence unknown -> no match
        nxt = [{"role": "user", "content": "A"}, {"role": "assistant", "content": "B"}, {"role": "user", "content": "c"}]
        self.assertIsNone(self.eng._try_incremental(nxt))

    def test_incremental_rejects_system_in_tail(self):
        self.eng._context_dirty = False
        self.eng._last_messages = [{"role": "user", "content": "A"}]
        self.eng._last_raw_answer = "B<|eot_id|>"
        self.eng._last_end_status = "LOGICAL_END_OF_GENERATION"
        nxt = [{"role": "user", "content": "A"}, {"role": "assistant", "content": "B"},
               {"role": "system", "content": "new rules"}]
        self.assertIsNone(self.eng._try_incremental(nxt))

    def test_no_bleed_after_resident_prefix_generation(self):
        """The 2026-12-31 P0: request B must not inherit request A's content."""
        prefix = [{"role": "system", "content": "terse"}]
        # request A: prefix + Alice question
        a_msgs = [{"role": "user", "content": "My name is Alice"}]
        list(self.eng.stream(a_msgs, max_tokens=6, prefix_messages=prefix))
        # after A the context is dirty: the next request with the same prefix must NOT be
        # treated as resident-clean (it would generate on top of A's Q/A)
        self.assertTrue(self.eng._context_dirty)

    def test_stop_passthrough_plumbing(self):
        # mock engine accepts stop= without error and reflects it in _active_stop
        list(self.eng.stream([{"role": "user", "content": "hi"}], max_tokens=4, stop=["goodbye"]))
        self.assertIn("goodbye", self.eng._active_stop)


class TestDeviceMemoryEstimate(unittest.TestCase):
    def test_estimate_uses_optimize_overhead(self):
        dev = UGenDevice()
        import json
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as td:
            hef = Path(td) / "fake.hef"
            hef.write_bytes(b"\x01HEF" + b"\x00" * 1023)
            mb = hef.stat().st_size / (1024 * 1024)
            est_opt = dev.estimate_hef_dram_mb(hef, optimize_memory=True)
            est_std = dev.estimate_hef_dram_mb(hef, optimize_memory=False)
            self.assertAlmostEqual(est_opt, mb * HEF_DRAM_MULTIPLIER + HEF_DRAM_OVERHEAD_OPT_MB, places=1)
            self.assertAlmostEqual(est_std, mb * HEF_DRAM_MULTIPLIER + HEF_DRAM_OVERHEAD_STD_MB, places=1)
            self.assertGreater(est_std, est_opt)


class TestDecodeYoloNmsDictInput(unittest.TestCase):
    def test_dict_with_dense_boxes(self):
        import numpy as np
        boxes = np.zeros((1, 2, 1, 5), dtype=np.float32)  # (B, C, D, 5)
        boxes[0, 0, 0] = [0.1, 0.2, 0.3, 0.4, 0.9]
        dets = decode_yolo_nms({"nms_output": boxes}, img_hw=(100, 200), score_thresh=0.5)
        self.assertEqual(len(dets), 1)
        self.assertEqual(dets[0]["class_id"], 0)

    def test_list_input_still_works(self):
        import numpy as np
        boxes = np.array([[[0.1, 0.2, 0.3, 0.4, 0.9]]], dtype=np.float32)  # (1,1,5)
        dets = decode_yolo_nms([boxes], img_hw=(100, 200), score_thresh=0.5)
        self.assertEqual(len(dets), 1)


class TestServerModelResolution(unittest.TestCase):
    def test_unknown_model_raises_typed_error_on_real_mode(self):
        from ugen300 import server as srv
        sup = srv.WorkerSupervisor.__new__(srv.WorkerSupervisor)
        sup.models = [{"id": "m1", "kind": "llm", "path": "m1.hef", "size_mb": 1.0}]
        old = os.environ.get("MOCKUGEN")
        os.environ["MOCKUGEN"] = "0"  # strict validation applies on real hardware
        try:
            with self.assertRaises(srv.ModelNotFoundError):
                sup.require_model_path("gpt-4")
        finally:
            if old is None:
                os.environ.pop("MOCKUGEN", None)
            else:
                os.environ["MOCKUGEN"] = old

    def test_existing_path_accepted(self):
        import tempfile
        from pathlib import Path
        from ugen300 import server as srv
        sup = srv.WorkerSupervisor.__new__(srv.WorkerSupervisor)
        sup.models = []
        with tempfile.NamedTemporaryFile(suffix=".hef", delete=False) as fh:
            path = fh.name
        try:
            self.assertEqual(sup.require_model_path(path), str(Path(path).resolve()))
        finally:
            os.unlink(path)

    def test_watchdog_constants_ordering(self):
        # stall bound must exist and be positive; first-token bound >= stall bound
        from ugen300 import server as srv
        self.assertGreater(srv.GEN_FIRST_LINE_TIMEOUT_S, 0)
        self.assertGreater(srv.GEN_LINE_STALL_TIMEOUT_S, 0)
        self.assertGreaterEqual(srv.GEN_FIRST_LINE_TIMEOUT_S, srv.GEN_LINE_STALL_TIMEOUT_S)


if __name__ == "__main__":
    unittest.main()


class TestToolsSeedPlumbing(unittest.TestCase):
    """tools/seed pass-through (HailoRT 5.5.0 API) exposed through the engine and server."""

    def setUp(self):
        self.eng = LLMEngine("mock.hef")

    def test_engine_accepts_tools_and_seed(self):
        text = "".join(self.eng.stream([{"role": "user", "content": "weather?"}], max_tokens=8,
                                       tools=[{"type": "function", "function": {"name": "get_weather"}}], seed=42))
        self.assertTrue(text)
        self.assertEqual(self.eng._mock_tools and self.eng._mock_tools[0]["function"]["name"], "get_weather")
        self.assertEqual(self.eng._mock_seed, 42)

    def test_generate_accepts_seed(self):
        out = self.eng.generate([{"role": "user", "content": "hi"}], max_tokens=4, seed=7)
        self.assertTrue(out)
        self.assertEqual(self.eng._mock_seed, 7)

    def test_mock_tools_change_reply(self):
        text = "".join(self.eng.stream([{"role": "user", "content": "call"}], max_tokens=8, tools=[{"type": "function"}]))
        self.assertIn("get_weather", text)


class TestBenchCommon(unittest.TestCase):
    def test_normalize_folds_accents(self):
        from bench import bench_common as bc  # type: ignore[import-not-found]
        self.assertEqual(bc.normalize_text("L'été à Château-Thierry"), "l'ete a chateau-thierry")

    def test_wer_canonical(self):
        from bench import bench_common as bc
        self.assertEqual(bc.wer("le chat dort", "le chat dort"), 0.0)
        self.assertAlmostEqual(bc.wer("le chat dort", "le chien dort"), 1 / 3)
        # accents/punctuation must not inflate the score
        self.assertEqual(bc.wer("L'été, il fait chaud.", "l'ete il fait chaud"), 0.0)

    def test_decode_tok_s_convention(self):
        from bench import bench_common as bc
        # prefill chunk excluded: 10 chunks in 9 s of decode after first -> 1 tok/s
        self.assertEqual(bc.decode_tok_s(10, 0.0, 9.0), 1.0)
        # MAX_TOKENS cut: recovery chunk subtracted: (26 - recovery - prefill)/24 s = 1.0
        self.assertEqual(bc.decode_tok_s(26, 0.0, 24.0, end_status="MAX_TOKENS_REACHED"), 1.0)
        self.assertEqual(bc.decode_tok_s(1, 0.0, 1.0), 0.0)

    def test_exit_now_default_reads_fail_flag(self):
        from bench import bench_common as bc  # noqa: F401
        import os as _os
        import subprocess
        import sys as _sys
        code = ("import sys; sys.path.insert(0, 'bench'); import bench_common as bc; "
                "bc.exit_now()")
        r = subprocess.run([_sys.executable, "-c", code], capture_output=True, text=True,
                           cwd=".", env={**_os.environ, "MOCKUGEN": "1"})
        self.assertEqual(r.returncode, 0)  # no fail() -> 0
        code2 = ("import sys; sys.path.insert(0, 'bench'); import bench_common as bc; "
                 "bc.fail('vision', 'm.hef', 'boom'); bc.exit_now()")
        r2 = subprocess.run([_sys.executable, "-c", code2], capture_output=True, text=True,
                            cwd=".", env={**_os.environ, "MOCKUGEN": "1"})
        self.assertEqual(r2.returncode, 1)  # fail() recorded -> 1
        junk = Path("bench/results/vision_m.json")  # fail() wrote a result JSON: don't leave it
        if junk.exists():
            junk.unlink()


class TestTranscriptionsEndpoint(unittest.TestCase):
    def test_multipart_parser(self):
        from ugen300.server import _parse_multipart
        boundary = "XBOUNDARYX"
        payload = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="a.wav"\r\n'
            f"Content-Type: audio/wav\r\n\r\n"
            f"RIFFxxxx\r\n"
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="language"\r\n\r\n'
            f"fr\r\n"
            f"--{boundary}--\r\n"
        ).encode("utf-8")
        fields = _parse_multipart(payload, f"multipart/form-data; boundary={boundary}")
        self.assertEqual(fields["file"][0], "a.wav")
        self.assertEqual(fields["file"][1], b"RIFFxxxx")
        self.assertEqual(fields["language"][1], b"fr")

    def test_load_audio_wav_resamples(self):
        import io
        import wave
        from ugen300.transcribe import load_audio
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(8000)
            w.writeframes(b"\x00\x10" * 8000)  # 1 s of quiet at 8 kHz
        pcm = load_audio(buf.getvalue(), "a.wav")
        self.assertEqual(len(pcm), 16000)
        self.assertEqual(pcm.dtype, __import__("numpy").float32)

    def test_mock_transcriber(self):
        import numpy as np
        from ugen300.transcribe import MockTranscriber
        r = MockTranscriber().transcribe(np.zeros(16000, dtype=np.float32), language="fr")
        self.assertIn("mock-transcriber", r["text"])

    def test_create_transcriber_mock(self):
        from ugen300.transcribe import MockTranscriber, create_transcriber
        self.assertIsInstance(create_transcriber("mock"), MockTranscriber)

    def test_transcriptions_endpoint_mock(self):
        import io
        import json as _json
        import urllib.request
        import wave
        from ugen300.server import create_server

        server, sup = create_server(host="127.0.0.1", port=0, model="mock-llm.hef",
                                    stt_backend="mock")
        port = server.server_address[1]
        import threading
        th = threading.Thread(target=server.serve_forever, daemon=True)
        th.start()
        try:
            buf = io.BytesIO()
            with wave.open(buf, "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(16000)
                w.writeframes(b"\x00\x10" * 3200)
            b = "XB7"
            body = (
                f"--{b}\r\n"
                f'Content-Disposition: form-data; name="file"; filename="t.wav"\r\n'
                f"Content-Type: audio/wav\r\n\r\n"
            ).encode() + buf.getvalue() + f"\r\n--{b}\r\n".encode() + (
                f'Content-Disposition: form-data; name="language"\r\n\r\nfr\r\n--{b}--\r\n'
            ).encode()
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/audio/transcriptions",
                data=body,
                headers={"Content-Type": f"multipart/form-data; boundary={b}"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=60) as r:
                d = _json.loads(r.read())
            self.assertIn("mock-transcriber", d["text"])
            self.assertEqual(d["language"], "fr")
        finally:
            server.shutdown()
            sup.shutdown()
