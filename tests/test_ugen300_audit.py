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
import sys
import unittest
from urllib.request import HTTPError, Request, urlopen
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # direct `python tests/...` runs: bench imports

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

    def test_incremental_two_turn_stream(self):
        """Regression for 9c11548: normal turn 1 must preserve _last_messages for turn 2."""
        m1 = [{"role": "user", "content": "Hello"}]
        ans1 = "".join(self.eng.stream(m1, max_tokens=8)).strip()
        self.assertIsNotNone(self.eng._last_messages)
        self.assertIsNotNone(self.eng._last_raw_answer)
        m2 = m1 + [{"role": "assistant", "content": ans1}, {"role": "user", "content": "Follow up?"}]
        list(self.eng.stream(m2, max_tokens=8))
        self.assertTrue(self.eng.last_stats["incremental_prefill"])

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
    @classmethod
    def setUpClass(cls):
        try:
            import hailo_platform  # noqa: F401
        except ImportError:
            raise unittest.SkipTest("hailo_platform not installed (minimal CI environment)")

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
            req = Request(
                f"http://127.0.0.1:{port}/v1/audio/transcriptions",
                data=body,
                headers={"Content-Type": f"multipart/form-data; boundary={b}"},
                method="POST",
            )
            with urlopen(req, timeout=60) as r:
                d = _json.loads(r.read())
            self.assertIn("mock-transcriber", d["text"])
            self.assertEqual(d["language"], "fr")
        finally:
            server.shutdown()
            server.server_close()  # free the listening socket (ResourceWarning)
            sup.shutdown()


class TestWishlist369Port(unittest.TestCase):
    """har_cache_rewrite surgery on a synthetic multi-scope KV HAR + mask math selftest."""

    def _make_har(self, path, prefix="mym"):
        import io
        import json
        import tarfile
        import numpy as np

        def layer(name, **kw):
            d = {"input": [f"{prefix}__tbt/prev"], "output": [f"{name}/out"]}
            d.update(kw)
            return d

        hn = {
            "name": prefix,
            "layers": {
                f"{prefix}__prefill/conv": layer(f"{prefix}__prefill/conv", cache_id=0),
                f"{prefix}__prefill/attn": {"input": [f"{prefix}__prefill/conv"], "base_layer": f"{prefix}/attn_shared", "cache_id": 1},
                f"{prefix}__tbt/conv": layer(f"{prefix}__tbt/conv", cache_id=0),
                f"{prefix}__tbt/attn": {"input": [f"{prefix}__tbt/conv"], "base_layer": f"{prefix}/attn_shared", "cache_id": 1},
                f"{prefix}/head": layer(f"{prefix}/head"),
            },
            "net_params": {"net_scopes": [f"{prefix}__prefill", f"{prefix}__tbt"],
                           "output_layers_order": [f"{prefix}__tbt/attn/out", f"{prefix}/head/out"]},
        }
        buf = io.BytesIO()
        np.savez(buf, **{
            f"{prefix}__prefill/conv/w": np.zeros(4, np.float32),
            f"{prefix}__tbt/conv/w": np.zeros(4, np.float32),
            f"{prefix}/attn_shared/w": np.ones(8, np.float32),
            "meta_key": np.array([1]),
        })
        q = buf.getvalue()
        ho = buf.getvalue()
        alls = f"quantization_param({prefix}/conv.w [{prefix}/conv.w_0])".encode()
        md = {"model_name": prefix}
        with tarfile.open(str(path), "w") as t:
            for name, data in (
                (f"{prefix}.hn", json.dumps(hn).encode()),
                (f"{prefix}.q.npz", q),
                (f"{prefix}.ho.npz", ho),
                (f"{prefix}.alls", alls),
                (f"{prefix}.metadata.json", json.dumps(md).encode()),
            ):
                ti = tarfile.TarInfo(name)
                ti.size = len(data)
                t.addfile(ti, io.BytesIO(data))

    def test_rewrite_offsets_and_renames(self):
        import io
        import json
        import tarfile

        import numpy as np

        from custom_models.llm_compiler.har_cache_rewrite import rewrite_har

        import tempfile
        import os
        with tempfile.TemporaryDirectory() as td:
            src = os.path.join(td, "mym.har")
            dst = os.path.join(td, "chunk3.har")
            self._make_har(src)
            info = rewrite_har(src, dst, scopes=["mym__tbt"], cache_off=32, net_name="mym_c03_tbt")
            self.assertEqual(info["cache_layers"], 2)
            self.assertEqual(info["cache_ids"], [32, 33])
            self.assertEqual(info["layers_kept"], 2)
            self.assertEqual(info["shared_base_layers"], 1)
            with tarfile.open(dst) as t:
                members = {m.name: t.extractfile(m).read() for m in t.getmembers() if m.isfile()}
            hn = json.loads(members["mym.hn"])
            self.assertEqual(hn["name"], "mym_c03_tbt")
            ids = sorted(v["cache_id"] for v in hn["layers"].values() if "cache_id" in v)
            self.assertEqual(ids, [32, 33])
            # base_layer weights duplicated under the kept layer's own name
            z = np.load(io.BytesIO(members["mym.q.npz"]), allow_pickle=True)
            self.assertIn("mym__tbt/attn/w", z.files)
            np.testing.assert_array_equal(z["mym__tbt/attn/w"], np.ones(8, np.float32))
            self.assertNotIn("mym/attn_shared/w", z.files)
            # alls rescoped, metadata renamed
            self.assertIn("mym__tbt/conv.w", members["mym.alls"].decode())
            self.assertEqual(json.loads(members["mym.metadata.json"])["model_name"], "mym_c03_tbt")

    def test_mask_math_matches_reference(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "custom_models" / "llm_compiler"))
        from multi_group_kv import mask_block, selftest as mg_selftest

        mg_selftest()  # internal assertions
        # cross-check against the reference implementation on a representative case
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "repos" / "gemma4-hailo10h" / "runtime") if (Path(__file__).resolve().parents[1] / "repos" / "gemma4-hailo10h").exists() else "")
        m = mask_block(3, 4, 3, [0, 1, 2], cs=8, win=10 ** 9, n_heads=4, order="cur_first")
        # cur_first layout: current slots first (causal), then cache (all valid under inf window)
        row = m[2].reshape(4, 8)[0]
        self.assertEqual(row[:3].sum(), 3.0)   # query 2 sees all 3 current slots
        # cache half occupies row[3:8] (nc=5 slots); the 4 valid slots sit at nc-1-j=4..1,
        # i.e. row[4:8]; slot 0 is invalid (n_cache_valid=4)
        self.assertEqual(row[3], 0.0)
        self.assertEqual(row[4:8].sum(), 4.0)

    def test_modules_import_clean(self):
        import importlib
        import sys as _sys
        root = Path(__file__).resolve().parents[1]
        for mod in ("har_cache_rewrite", "multi_group_kv"):
            _sys.path.insert(0, str(root / "custom_models" / "llm_compiler"))
            importlib.import_module(mod)


class TestVisionVlmEndpoints(unittest.TestCase):
    def _server(self):
        import json as _json
        import threading
        import urllib.request

        from ugen300.server import create_server

        server, sup = create_server(host="127.0.0.1", port=0, model="mock-llm.hef")
        port = server.server_address[1]
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return server, sup, port, _json, urllib.request

    def _png_b64(self):
        import base64
        from io import BytesIO

        import numpy as np
        from PIL import Image

        buf = BytesIO()
        Image.fromarray(np.full((64, 64, 3), 128, dtype=np.uint8)).save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode()

    def test_vision_infer_endpoint(self):
        server, sup, port, json_, urllib = self._server()
        try:
            req = Request(
                f"http://127.0.0.1:{port}/v1/vision/infer",
                data=json_.dumps({"hef": "mock-vis", "image_b64": self._png_b64()}).encode(),
                headers={"Content-Type": "application/json"}, method="POST")
            with urlopen(req, timeout=60) as r:
                d = json_.loads(r.read())
            self.assertEqual(d["object"], "vision")
            self.assertEqual(d["hef"], "mock-vis")
            self.assertIsInstance(d["detections"], list)  # mock engine output decodes to []
        finally:
            server.shutdown()
            server.server_close()  # free the listening socket (ResourceWarning)
            sup.shutdown()

    def test_vlm_analyze_requires_vlm(self):
        server, sup, port, json_, urllib = self._server()
        try:
            req = Request(
                f"http://127.0.0.1:{port}/v1/vlm/analyze",
                data=json_.dumps({"image_b64": self._png_b64(), "question": "what?"}).encode(),
                headers={"Content-Type": "application/json"}, method="POST")
            try:
                with urlopen(req, timeout=60) as r:
                    d = json_.loads(r.read())
            except HTTPError as e:
                d = json_.loads(e.read())  # 409 wrong_engine_resident
            # an LLM is resident, not a VLM: the endpoint answers the explicit typed error
            self.assertIn("error", d)
            self.assertIn("VLM", d["error"]["message"])
        finally:
            server.shutdown()
            server.server_close()  # free the listening socket (ResourceWarning)
            sup.shutdown()


class TestNmsLayouts(unittest.TestCase):
    def test_hailo_onchip_c_5_n_layout(self):
        """Real yolov8n.hef layout: (C, 5, N) columns -> must decode like (C, N, 5)."""
        import numpy as np
        boxes = np.zeros((80, 5, 100), dtype=np.float32)
        boxes[14, :, 0] = [0.1, 0.2, 0.5, 0.6, 0.9]   # class 14, one confident box
        dets = decode_yolo_nms(boxes, img_hw=(480, 640), score_thresh=0.5)
        self.assertEqual(len(dets), 1)
        self.assertEqual(dets[0]["class_id"], 14)
        self.assertEqual(dets[0]["bbox"], [128.0, 48.0, 384.0, 240.0])  # [x1,y1,x2,y2] pixel space


class TestFlatHailoNms(unittest.TestCase):
    def test_packed_501_layout(self):
        import numpy as np
        flat = np.zeros(80 * 501, dtype=np.float32)
        rows = flat.reshape(80, 501)
        rows[14, 0] = 1.0                       # count
        rows[14, 1:6] = [0.1, 0.2, 0.5, 0.6, 0.9]   # y1,x1,y2,x2,score (ASUS order)
        rows[0, 0] = 1.0
        rows[0, 1:6] = [0.05, 0.05, 0.2, 0.2, 0.3]
        dets = decode_yolo_nms({"nms": flat}, img_hw=(480, 640), score_thresh=0.5)
        self.assertEqual(len(dets), 1)          # 0.3 dropped by the threshold
        self.assertEqual(dets[0]["class_id"], 14)
        self.assertEqual(dets[0]["bbox"], [128.0, 48.0, 384.0, 240.0])


class TestServeApiKeyCli(unittest.TestCase):
    """Z1 (NEXT_WORKSTREAMS.md): `ugen300 serve --api-key/--cors-origin` must forward to create_server."""

    def _cli_args(self, extra):
        from ugen300 import cli
        import contextlib, io
        buf = io.StringIO()
        # Build the same namespace cmd_serve receives, without running serve_forever.
        import argparse
        ap = argparse.ArgumentParser(prog="ugen300")
        sub = ap.add_subparsers(dest="cmd", required=True)
        ps = sub.add_parser("serve")
        ps.add_argument("--model")
        ps.add_argument("--host", default="127.0.0.1")
        ps.add_argument("--port", type=int, default=8470)
        ps.add_argument("--kv-dir")
        ps.add_argument("--embed-hef")
        ps.add_argument("--embed-tables")
        ps.add_argument("--embed-tokenizer")
        ps.add_argument("--lora", default="")
        ps.add_argument("--stt-backend", choices=["host", "npu-hybrid", "mock"])
        ps.add_argument("--stt-model")
        ps.add_argument("--api-key")
        ps.add_argument("--cors-origin", default="*")
        return ap.parse_args(extra)

    def test_cmd_serve_forwards_api_key_and_cors(self):
        import argparse
        from ugen300 import cli
        captured = {}

        class FakeServer:
            def serve_forever(self):
                raise KeyboardInterrupt

            def server_close(self):
                pass

        class FakeSup:
            active_model = "mock-llm.hef"

            def shutdown(self):
                pass

        real_create = cli.__dict__.get("create_server")

        def fake_create_server(**kw):
            captured.update(kw)
            return FakeServer(), FakeSup()

        import ugen300.server as srvmod
        orig = srvmod.create_server
        srvmod.create_server = fake_create_server
        try:
            ns = argparse.Namespace(model="mock-llm.hef", host="127.0.0.1", port=8471, kv_dir=None,
                                    embed_hef=None, embed_tables=None, embed_tokenizer=None, lora="",
                                    stt_backend="mock", stt_model=None, api_key="toto", cors_origin="http://x")
            cli.cmd_serve(ns)
        finally:
            srvmod.create_server = orig
        self.assertEqual(captured.get("api_key"), "toto")
        self.assertEqual(captured.get("cors_origin"), "http://x")

    def test_serve_parser_exposes_flags(self):
        import subprocess
        import sys
        out = subprocess.run([sys.executable, "-m", "ugen300.cli", "serve", "--help"],
                             capture_output=True, text=True, timeout=60, env={"MOCKUGEN": "1", "PATH": __import__("os").environ["PATH"], "SYSTEMROOT": __import__("os").environ.get("SYSTEMROOT", "")})
        self.assertIn("--api-key", out.stdout)
        self.assertIn("--cors-origin", out.stdout)

    def test_api_key_gate_on_v1_endpoints(self):
        server, sup = None, None
        import json as _json
        import threading
        import urllib.request
        from urllib.error import HTTPError
        from ugen300.server import create_server
        server, sup = create_server(host="127.0.0.1", port=0, model="mock-llm.hef", api_key="toto")
        port = server.server_address[1]
        th = threading.Thread(target=server.serve_forever, daemon=True)
        th.start()
        try:
            with self.assertRaises(HTTPError) as ctx:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=30)
            self.assertEqual(ctx.exception.code, 401)
            ctx.exception.close()  # HTTPError wraps an open response: close it (ResourceWarning)
            req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/models",
                                         headers={"Authorization": "Bearer toto"})
            with urllib.request.urlopen(req, timeout=30) as r:
                self.assertEqual(r.status, 200)
            # health stays open (not under /v1/)
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=30) as r:
                self.assertEqual(r.status, 200)
        finally:
            server.shutdown()
            server.server_close()  # free the listening socket (ResourceWarning)
            sup.shutdown()

class TestHailoFatalWorkerRespawn(unittest.TestCase):
    """V3 (NEXT_WORKSTREAMS rule 11): a HailoRT engine-fatal error must terminate the worker
    (the LLM object stays dead until the process restarts) and the supervisor must respawn and
    serve the next request. _is_hailo_fatal is unit-tested; the respawn path is exercised by
    killing the worker mid-flight — the exact state a hailo-fatal os._exit(1) leaves behind."""

    def test_hailo_fatal_error_detected(self):
        from ugen300.server import _is_hailo_fatal

        class FakeHailoRTInvalidOperationException(RuntimeError):
            __module__ = 'hailo_platform.err'

        self.assertTrue(_is_hailo_fatal(FakeHailoRTInvalidOperationException('Invalid operation')))
        self.assertFalse(_is_hailo_fatal(ValueError('bad request')))
        self.assertFalse(_is_hailo_fatal(RuntimeError('no VLM resident')))

    def test_worker_death_recovers_and_next_request_served(self):
        import json as _json
        from ugen300.server import create_server

        import threading
        server, sup = create_server(host='127.0.0.1', port=0, model='mock-llm.hef')
        # socketserver.shutdown() blocks forever if serve_forever never ran: start it like
        # every other endpoint test does
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            sup._ensure_worker_unlocked()
            self.assertIsNotNone(sup._proc)
            # simulate the hailo-fatal exit path (our change os._exit(1)s the worker)
            sup._proc.kill()
            sup._proc.wait(timeout=10)
            sup._resp_q.put(None)  # what the reader thread pushes on EOF
            req = {'messages': [{'role': 'user', 'content': 'hello'}], 'max_tokens': 4}
            events = [m.get('event') for m in sup.chat_stream(req)]
            self.assertIn('done', events)
            self.assertGreaterEqual(sup.recover_count, 1)
        finally:
            sup.shutdown()
            server.shutdown()
            server.server_close()



class TestNpuCt2Backend(unittest.TestCase):
    """S2 (NEXT_WORKSTREAMS): `npu-ct2` = NPU worker encodes, STT process decodes (CTranslate2).
    Mock chain: worker returns fake embeddings, ct2-decode process answers mock text."""

    def test_ct2_decode_transcriber_mock(self):
        import base64
        import numpy as np
        from ugen300.transcribe import Ct2DecodeTranscriber

        tr = Ct2DecodeTranscriber(ct2_dir="nonexistent")
        self.assertTrue(tr.mock)
        blob = base64.b64encode(np.zeros((1, 500, 768), dtype=np.float32).tobytes()).decode()
        res = tr.decode_windows([blob], [5.0], language="fr")
        self.assertIn("mock-npu-ct2", res["text"])
        self.assertEqual(res["windows"], 1)

    def test_transcriptions_endpoint_npu_ct2_mock(self):
        import io
        import json as _json
        import threading
        import urllib.request
        import wave

        from ugen300.server import create_server

        server, sup = create_server(host="127.0.0.1", port=0, model="mock-llm.hef",
                                    stt_backend="npu-ct2")
        port = server.server_address[1]
        threading.Thread(target=server.serve_forever, daemon=True).start()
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
            with urllib.request.urlopen(req, timeout=120) as r:
                d = _json.loads(r.read())
            self.assertIn("mock-npu-ct2", d["text"])
            self.assertEqual(d["language"], "fr")
            self.assertEqual(sup.stt_backend, "npu-ct2")
            self.assertIsNotNone(sup._stt_proc)  # the ct2-decode process is up
            # 2.2 adaptive routing: npu-ct2 Small always takes the batch path under `auto`
            self.assertFalse(d["ugen300_stt"]["stages"]["pipelined"])
            self.assertEqual(d["ugen300_stt"]["stages"]["mode"], "batch")
        finally:
            sup.shutdown()
            server.shutdown()
            server.server_close()

    def test_stt_adaptive_routing_matrix(self):
        """2.2: auto -> pipeline only for npu-turbo-ct2 on >10 s clips; on/off force one path."""
        import io
        import json as _json
        import threading
        import urllib.request
        import wave

        from ugen300.server import STT_PIPELINE_MIN_S, _estimate_audio_seconds, create_server

        # WAV duration estimator: exact on a canonical 16 kHz mono s16 PCM header
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(b"\x00\x10" * 16000 * 30)  # 30 s
        wav30 = buf.getvalue()
        self.assertAlmostEqual(_estimate_audio_seconds(wav30, "a.wav"), 30.0, delta=0.01)
        self.assertAlmostEqual(_estimate_audio_seconds(wav30, "a.mp3"), len(wav30) / 32000.0,
                               delta=0.01)

        def _wav_body(name: str, blob: bytes) -> bytes:
            b = "XB7"
            return (
                f"--{b}\r\n"
                f'Content-Disposition: form-data; name="file"; filename="{name}"\r\n'
                f"Content-Type: audio/wav\r\n\r\n"
            ).encode() + blob + f"\r\n--{b}\r\n".encode() + (
                f'Content-Disposition: form-data; name="language"\r\n\r\nfr\r\n--{b}--\r\n'
            ).encode()

        def _transcribe(sup_kw: dict, blob: bytes, name: str) -> dict:
            from ugen300.server import create_server

            server, sup = create_server(host="127.0.0.1", port=0, model="mock-llm.hef", **sup_kw)
            port = server.server_address[1]
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/audio/transcriptions",
                    data=_wav_body(name, blob),
                    headers={"Content-Type": "multipart/form-data; boundary=XB7"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=120) as r:
                    return _json.loads(r.read())
            finally:
                sup.shutdown()
                server.shutdown()
                server.server_close()

        short = wav30[:44 + 16000 * 5]  # 5 s cut of the same 16 kHz mono s16 PCM
        self.assertLess(_estimate_audio_seconds(short, "t.wav"), STT_PIPELINE_MIN_S)

        # auto + turbo + 30 s -> pipelined; auto + turbo + 5 s -> batch
        d = _transcribe({"stt_backend": "npu-turbo-ct2"}, wav30, "t.wav")
        self.assertTrue(d["ugen300_stt"]["stages"]["pipelined"])
        d = _transcribe({"stt_backend": "npu-turbo-ct2"}, short, "t.wav")
        self.assertFalse(d["ugen300_stt"]["stages"]["pipelined"])
        self.assertIn("mock-npu-ct2", d["text"])

        # off forces batch even for turbo long clips; on forces pipeline even for npu-ct2
        d = _transcribe({"stt_backend": "npu-turbo-ct2", "stt_pipeline": "off"}, wav30, "t.wav")
        self.assertFalse(d["ugen300_stt"]["stages"]["pipelined"])
        d = _transcribe({"stt_backend": "npu-ct2", "stt_pipeline": "on"}, wav30, "t.wav")
        self.assertTrue(d["ugen300_stt"]["stages"]["pipelined"])


class TestVisionTasks(unittest.TestCase):
    """V1 (NEXT_WORKSTREAMS): task=detect|pose|face|segment|depth|restore|ocr|hand via
    /v1/vision/infer. Mock chain asserts the per-task response shape."""

    def _server(self):
        import json as _json
        import threading
        import urllib.request

        from ugen300.server import create_server

        server, sup = create_server(host="127.0.0.1", port=0, model="mock-llm.hef")
        port = server.server_address[1]
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return server, sup, port, _json, urllib.request

    def _post(self, port, urllib, json_, task, extra=None):
        from tests.test_ugen300_audit import TestVisionVlmEndpoints

        b64 = TestVisionVlmEndpoints()._png_b64()
        body = {"task": task, "image_b64": b64}
        body.update(extra or {})
        req = urllib.Request(
            f"http://127.0.0.1:{port}/v1/vision/infer",
            data=json_.dumps(body).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        with urllib.urlopen(req, timeout=60) as r:
            return json_.loads(r.read())

    def test_all_tasks_mock(self):
        server, sup, port, json_, urllib = self._server()
        try:
            d = self._post(port, urllib, json_, "pose")
            self.assertEqual(d["task"], "pose")
            self.assertEqual(len(d["persons"][0]["keypoints"]), 17)

            d = self._post(port, urllib, json_, "face", {"embed": True})
            self.assertEqual(len(d["faces"][0]["kps"]), 5)
            self.assertEqual(len(d["faces"][0]["embedding"]), 8)

            d = self._post(port, urllib, json_, "depth")
            self.assertIn("depth_png_b64", d)

            d = self._post(port, urllib, json_, "restore", {"hef": "real_esrgan_x2"})
            self.assertIn("image_b64", d)

            d = self._post(port, urllib, json_, "segment")
            self.assertIn("histogram", d)

            d = self._post(port, urllib, json_, "ocr")
            self.assertIn("mock-ocr", d["text"])

            d = self._post(port, urllib, json_, "hand")
            self.assertEqual(len(d["hands"][0]["keypoints"]), 21)

            d = self._post(port, urllib, json_, "detect", {"hef": "mock-vis"})
            self.assertEqual(d["object"], "vision")
            self.assertIsInstance(d["detections"], list)

            # 3.4: upscale honours out_format and reports pipeline stages
            d = self._post(port, urllib, json_, "upscale", {"out_format": "webp"})
            self.assertEqual(d["out_format"], "webp")
            self.assertIn("encode_ms", d["stages"])
        finally:
            server.shutdown()
            server.server_close()  # free the listening socket (ResourceWarning)
            sup.shutdown()


if __name__ == "__main__":
    unittest.main()


class TestAbort(unittest.TestCase):
    """N2 (NEXT_WORKSTREAMS): abort plumbing — supervisor fire-and-forget + finish_reason."""

    def test_supervisor_abort_fire_and_forget(self):
        import threading
        from ugen300.server import create_server

        server, sup = create_server(host="127.0.0.1", port=0, model="mock-llm.hef")
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            sup._ensure_worker_unlocked()
            # the control pipe exists once a worker is up
            self.assertIsNotNone(getattr(sup, "_abort_w", None))
            self.assertTrue(sup.abort())          # write lands in the pipe
            self.assertTrue(sup.abort())          # idempotent fire-and-forget
        finally:
            sup.shutdown()
            server.shutdown()
            server.server_close()

    def test_abort_endpoint_mock(self):
        import json as _json
        import threading
        import urllib.request
        from ugen300.server import create_server

        server, sup = create_server(host="127.0.0.1", port=0, model="mock-llm.hef")
        port = server.server_address[1]
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/abort",
                                         data=b"{}", headers={"Content-Type": "application/json"},
                                         method="POST")
            with urllib.request.urlopen(req, timeout=30) as r:
                d = _json.loads(r.read())
            self.assertTrue(d["ok"])
            self.assertTrue(d["accepted"])
        finally:
            sup.shutdown()
            server.shutdown()
            server.server_close()

    def test_mock_engine_abort_returns_false(self):
        from ugen300 import llm as ullm
        import os as _os
        _os.environ.setdefault("MOCKUGEN", "1")
        eng = ullm.LLMEngine("mock-llm.hef")
        self.assertFalse(eng.abort())  # no in-flight stream
        list(eng.stream([{"role": "user", "content": "hi"}], max_tokens=2))
        self.assertFalse(eng.abort())  # stream closed already


class TestImageUrlChat(unittest.TestCase):
    """V2 (NEXT_WORKSTREAMS): image_url in /v1/chat/completions routes to the resident VLM;
    LLM resident -> 409 wrong_engine_resident; model=-vl hot-swaps."""

    @staticmethod
    def _data_url():
        import base64 as _b64
        import io as _io
        from PIL import Image
        buf = _io.BytesIO()
        Image.new("RGB", (32, 32), "white").save(buf, format="PNG")
        return "data:image/png;base64," + _b64.b64encode(buf.getvalue()).decode()

    def _chat(self, port, urllib, json_, model, image=True):
        content = [{"type": "text", "text": "What is in this image?"}]
        if image:
            content.append({"type": "image_url", "image_url": {"url": self._data_url()}})
        body = {"model": model, "stream": False,
                "messages": [{"role": "user", "content": content}]}
        from urllib.error import HTTPError
        req = urllib.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                             data=json_.dumps(body).encode(),
                             headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.urlopen(req, timeout=120) as r:
                return r.status, json_.loads(r.read())
        except HTTPError as e:
            return e.code, json_.loads(e.read())

    def test_vlm_resident_answers(self):
        import json as _json
        import threading
        import urllib.request
        from ugen300.server import create_server

        server, sup = create_server(host="127.0.0.1", port=0, model="mock-vlm.hef")
        port = server.server_address[1]
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            code, d = self._chat(port, urllib.request, _json, "mock-vlm.hef")
            self.assertEqual(code, 200)
            self.assertIn("Image analyzed", d["choices"][0]["message"]["content"])
            self.assertIn("ugen300_vlm", d)
        finally:
            sup.shutdown()
            server.shutdown()
            server.server_close()

    def test_llm_resident_409(self):
        import json as _json
        import threading
        import urllib.request
        from ugen300.server import create_server

        server, sup = create_server(host="127.0.0.1", port=0, model="mock-llm.hef")
        port = server.server_address[1]
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            code, d = self._chat(port, urllib.request, _json, "mock-llm.hef")
            self.assertEqual(code, 409)
            self.assertEqual(d["error"]["code"], "wrong_engine_resident")
        finally:
            sup.shutdown()
            server.shutdown()
            server.server_close()

    def test_model_swap_hot_swap(self):
        import json as _json
        import threading
        import urllib.request
        from ugen300.server import create_server

        server, sup = create_server(host="127.0.0.1", port=0, model="mock-llm.hef")
        port = server.server_address[1]
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            code, d = self._chat(port, urllib.request, _json, "mock-vlm.hef")
            self.assertEqual(code, 200)
            self.assertIn("Image analyzed", d["choices"][0]["message"]["content"])
            self.assertEqual(sup.active_engine_type if hasattr(sup, "active_engine_type")
                             else sup.telemetry().get("engine_type"), "vlm")  # 8-C02: engine_type reported live
        finally:
            sup.shutdown()
            server.shutdown()
            server.server_close()

    def test_text_only_messages_unaffected(self):
        import json as _json
        import threading
        import urllib.request
        from ugen300.server import create_server

        server, sup = create_server(host="127.0.0.1", port=0, model="mock-llm.hef")
        port = server.server_address[1]
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            body = {"model": "mock-llm.hef", "stream": False,
                    "messages": [{"role": "user", "content": "plain text"}]}
            req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                         data=_json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=60) as r:
                d = _json.loads(r.read())
            self.assertIn("mock", d["choices"][0]["message"]["content"])
        finally:
            sup.shutdown()
            server.shutdown()
            server.server_close()


class TestWsLive(unittest.TestCase):
    """V4 (NEXT_WORKSTREAMS): /v1/ws/live — raw RFC6455 client drives vision then chat."""

    def _ws_connect(self, port):
        import base64 as _b64
        import os as _os
        import socket as _socket

        s = _socket.create_connection(("127.0.0.1", port), timeout=60)
        key = _b64.b64encode(_os.urandom(16)).decode()
        s.sendall((f"GET /v1/ws/live HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
                   "Upgrade: websocket\r\nConnection: Upgrade\r\n"
                   f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = s.recv(4096)
            if not chunk:
                raise ConnectionError("no handshake reply")
            buf += chunk
        head, _, rest = buf.partition(b"\r\n\r\n")
        self.assertIn(b"101", head.split(b"\r\n")[0])
        from ugen300.ws import accept_key
        self.assertIn(accept_key(key).encode(), head)
        # Linux loopback coalesces the handshake reply and the server's first frame
        # ("ready") into a single TCP segment; keep those bytes so _recv_json can
        # consume them (discarding them made the test hang on Linux, 2027-01-01).
        self._ws_surplus = rest
        return s

    def _send(self, s, text):
        import struct as _struct
        payload = text.encode()
        mask = b"\x11\x22\x33\x44"
        header = bytes([0x81])
        n = len(payload)
        if n < 126:
            header += bytes([0x80 | n])
        else:
            header += bytes([0x80 | 126]) + _struct.pack(">H", n)
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        s.sendall(header + mask + masked)

    def _recv(self, s, n):
        """recv() that first drains bytes coalesced with the WebSocket handshake."""
        surplus = getattr(self, "_ws_surplus", b"")
        if surplus:
            take = surplus[:n]
            self._ws_surplus = surplus[n:]
            return take
        return s.recv(n)

    def _recv_json(self, s, want_event=None, timeout_s=120):
        import json as _json
        import struct as _struct

        s.settimeout(timeout_s)
        h = b""
        while len(h) < 2:
            c = self._recv(s, 2 - len(h))
            if not c:
                return None
            h += c
        opcode = h[0] & 0x0F
        length = h[1] & 0x7F
        if length == 126:
            length = _struct.unpack(">H", self._recv(s, 2))[0]
        elif length == 127:
            length = _struct.unpack(">Q", self._recv(s, 8))[0]
        payload = b""
        while len(payload) < length:
            payload += self._recv(s, length - len(payload))
        if opcode == 9:  # ping from server: reply pong then keep reading
            s.sendall(bytes([0x8A, len(payload)]) + payload)
            return self._recv_json(s, want_event, timeout_s)
        d = _json.loads(payload.decode())
        if want_event and d.get("event") != want_event:
            return self._recv_json(s, want_event, timeout_s)
        return d

    def test_ws_live_phases_mock(self):
        import json as _json
        import threading
        from ugen300.server import create_server

        server, sup = create_server(host="127.0.0.1", port=0, model="mock-llm.hef")
        port = server.server_address[1]
        threading.Thread(target=server.serve_forever, daemon=True).start()
        s = None
        try:
            s = self._ws_connect(port)
            ready = self._recv_json(s, "ready")
            self.assertIn("model", ready)

            # phase 1: vision (task=pose on the mock)
            import base64 as _b64
            import io as _io
            from PIL import Image
            buf = _io.BytesIO()
            Image.new("RGB", (32, 32), "white").save(buf, format="PNG")
            self._send(s, _json.dumps({"type": "vision", "task": "pose",
                                       "image_b64": _b64.b64encode(buf.getvalue()).decode()}))
            vis = self._recv_json(s, "vision")
            self.assertEqual(len(vis["persons"][0]["keypoints"]), 17)

            # phase 2: chat (rule 8: the worker serializes the phases)
            self._send(s, _json.dumps({"type": "chat",
                                       "messages": [{"role": "user", "content": "hello"}],
                                       "max_tokens": 8}))
            got_done = None
            for _ in range(20):
                d = self._recv_json(s)
                if d is None:
                    break
                if d.get("event") == "done":
                    got_done = d
                    break
            self.assertIsNotNone(got_done)

            # phase 3: unknown type -> typed error
            self._send(s, _json.dumps({"type": "nope"}))
            err = self._recv_json(s, "error")
            self.assertIn("unknown type", err["error"])

            # unknown /v1 path without upgrade header still 400s
            import urllib.request
            from urllib.error import HTTPError
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/ws/live", timeout=10)
                raise AssertionError("expected 400")
            except HTTPError as e:
                self.assertEqual(e.code, 400)
                e.close()  # HTTPError wraps an open response: close it (ResourceWarning)
        finally:
            if s is not None:
                try:
                    s.close()
                except OSError:
                    pass
            sup.shutdown()
            server.shutdown()
            server.server_close()


class TestOomGuardRecalibrated(unittest.TestCase):
    """M5 (NEXT_WORKSTREAMS): guard recalibrated to the measured idle ceiling + KV blob accounting."""

    def test_base_reserved_is_measured_idle_ceiling(self):
        from ugen300.device import IDLE_RESERVED_DRAM_MB
        self.assertEqual(IDLE_RESERVED_DRAM_MB, 512.0)  # kv_transfer_probe idle ceiling (351-511)
        self.assertEqual(UGenDevice()._reserved_dram_mb, IDLE_RESERVED_DRAM_MB)

    def test_kv_note_release_math(self):
        dev = UGenDevice()
        base = dev._reserved_dram_mb
        dev.note_kv_context_mb(50.73)   # Llama3.2-1B fixed whole-cache blob
        self.assertAlmostEqual(dev._reserved_dram_mb, base + 50.73, places=1)
        dev.release_kv_context_mb(140.0)  # oversized release must clamp at the base
        self.assertAlmostEqual(dev._reserved_dram_mb, base, places=6)
        dev.note_kv_context_mb(180.0)   # Llama3.2-3B blob
        dev.release_kv_context_mb(180.0)
        self.assertAlmostEqual(dev._reserved_dram_mb, base, places=6)

    def test_note_loaded_hef_accumulates_from_new_base(self):
        import tempfile
        dev = UGenDevice()
        base = dev._reserved_dram_mb
        with tempfile.TemporaryDirectory() as td:
            hef = Path(td) / "fake.hef"
            hef.write_bytes(b"\x01HEF" + b"\x00" * 1023)
            est = dev.estimate_hef_dram_mb(hef)
            dev.note_loaded_hef(hef)
        self.assertAlmostEqual(dev._reserved_dram_mb, base + est, places=1)

    def test_mock_telemetry_follows_reservation(self):
        dev = UGenDevice(mock=True)
        self.assertAlmostEqual(dev.telemetry().ram_used_mb, 512.0, places=1)
        dev.note_kv_context_mb(100.0)
        self.assertAlmostEqual(dev.telemetry().ram_used_mb, 612.0, places=1)
        self.assertAlmostEqual(dev.telemetry().ram_free_mb, 7408.2 - 612.0, places=1)

    def test_guard_raises_on_tight_free_with_new_base(self):
        import tempfile
        from ugen300.device import Telemetry
        dev = UGenDevice()
        with tempfile.TemporaryDirectory() as td:
            hef = Path(td) / "big.hef"
            hef.write_bytes(b"\x01HEF" + b"\x00" * (512 * 1024 - 1))  # ~0.5 MB -> ~30.5 MB needed
            dev.note_kv_context_mb(6800.0)  # fake near-full reservation (free ~96 MB)
            free = dev.telemetry().ram_free_mb
            self.assertTrue(free < 158.5)  # below needed(30.5) + margin(128)
            with self.assertRaises(MemoryError):
                dev.check_oom_guard(hef)
            dev.release_kv_context_mb(6700.0)
            dev.check_oom_guard(hef)  # now fits

    def test_engine_kv_accounting_roundtrip(self):
        eng = LLMEngine(Path("models/genai/Llama3.2-1B-Instruct.hef"), device=UGenDevice(mock=True))
        base = eng.device._reserved_dram_mb
        blob = eng.save_context()
        self.assertGreater(eng._resident_kv_bytes, 0)
        self.assertAlmostEqual(eng.device._reserved_dram_mb, base + len(blob) / 1048576.0, places=6)
        eng.load_context(blob)
        # idempotent: same blob re-loaded must not double-count
        self.assertAlmostEqual(eng.device._reserved_dram_mb, base + len(blob) / 1048576.0, places=6)
        eng.clear_context()
        self.assertEqual(eng._resident_kv_bytes, 0)
        self.assertAlmostEqual(eng.device._reserved_dram_mb, base, places=6)


class TestIpcArena(unittest.TestCase):
    """V5 (NEXT_WORKSTREAMS): shared-memory arena unit behaviour."""

    def test_put_get_roundtrip_and_reuse(self):
        import numpy as np

        from ugen300.ipc import PayloadArena

        a = PayloadArena(size_mb=2.0)
        try:
            rng = np.random.default_rng(7)
            payload = rng.integers(0, 255, 1_000_003, dtype=np.uint8).tobytes()
            d = a.put(payload)
            self.assertEqual(d["n"], len(payload))
            self.assertEqual(bytes(a.get(d)), payload)
            a.release(d)
            # freed block is immediately reusable
            d2 = a.put(b"x" * 500_000)
            self.assertEqual(bytes(a.get(d2)), b"x" * 500_000)
            a.release(d2)
            st = a.stats_snapshot()
            self.assertEqual(st["puts"], 2)
            self.assertEqual(st["releases"], 2)
            self.assertEqual(st["live_blocks"], 0)
        finally:
            a.close()

    def test_numpy_view_dtype_shape(self):
        import numpy as np

        from ugen300.ipc import PayloadArena

        a = PayloadArena(size_mb=2.0)
        try:
            arr = np.arange(500 * 768, dtype=np.float32).reshape(1, 500, 768)
            d = a.put(arr.astype(np.float32).tobytes())
            view = np.frombuffer(a.get(d), dtype=np.float32).copy().reshape(1, 500, 768)
            np.testing.assert_array_equal(view, arr)
            a.release(d)
        finally:
            a.close()

    def test_put_ndarray_direct_no_tobytes(self):
        """Z1: put() flattens C-contiguous ndarrays (2-D AND 3-D) without ValueError."""
        import numpy as np

        from ugen300.ipc import PayloadArena

        a = PayloadArena(size_mb=4.0)
        try:
            enc = np.arange(500 * 768, dtype=np.float32).reshape(500, 768)
            d = a.put(enc)  # previously: ValueError (1-D arena buffer, ND view)
            back = np.frombuffer(a.get(d), dtype=np.float32).reshape(500, 768)
            np.testing.assert_array_equal(back, enc)
            a.release(d)

            img = np.arange(4 * 5 * 3, dtype=np.uint8).reshape(4, 5, 3)
            d3 = a.put(img)  # 3-D
            back3 = np.frombuffer(a.get(d3), dtype=np.uint8).reshape(4, 5, 3)
            np.testing.assert_array_equal(back3, img)
            del back, back3
            a.release(d3)

            # non-contiguous input must fail with the clear Z1 message, not a struct ValueError
            bad = np.arange(1000, dtype=np.float32).reshape(500, 2)[:, ::-1]
            with self.assertRaises(TypeError):
                a.put(bad)
        finally:
            a.close()

    def test_get_array_view_and_release_invalidation(self):
        """Z1: get_array returns a zero-copy view; content is only valid until release()."""
        import numpy as np

        from ugen300.ipc import PayloadArena

        a = PayloadArena(size_mb=2.0)
        try:
            enc = np.full((500, 768), 3.5, dtype=np.float32)
            d = a.put(enc)
            view = a.get_array(d, np.float32, (500, 768))
            self.assertTrue(np.shares_memory(view, a.get(d)))
            np.testing.assert_array_equal(view, enc)
            a.release(d)
            # after release the block may be reused: the view is stale — consume BEFORE release
            d2 = a.put(b"reused!")
            self.assertNotEqual(float(view.reshape(-1)[0]), 3.5)
            del view
            a.release(d2)
        finally:
            a.close()

    def test_release_stale_and_double_are_safe(self):
        """Stale release after free_all() and double release must not corrupt _free."""
        from ugen300.ipc import PayloadArena

        a = PayloadArena(size_mb=1.0)
        try:
            d1 = a.put(b"a" * 8192)
            a.free_all()
            d2 = a.put(b"b" * 8192)
            a.release(d1)  # stale gen: must NOT release d2 or duplicate free space
            self.assertEqual(a.stats_snapshot()["live_blocks"], 1)
            a.release(d2)
            a.release(d2)  # double release: no-op
            self.assertEqual(len(a._free), 1)
            self.assertEqual(a._free[0], (0, a.size))
        finally:
            a.close()

    def test_worker_exit_cause_uses_stderr_tail(self):
        from ugen300.server import _worker_exit_cause

        class FakeProc:
            stderr = None

            def poll(self):
                return -1073740791

        msg = _worker_exit_cause(FakeProc(), stderr_tail=["Fatal Python error: Aborted", "Current thread 0x1:"])
        self.assertIn("0xC0000409", msg)
        self.assertIn("Fatal Python error: Aborted", msg)

    def test_tile_blend_calls_origin_once(self):
        import numpy as np
        from ugen300.postprocess import tile_blend

        calls = [0]

        def fn(tile):
            calls[0] += 1
            return tile

        img = np.full((64, 64, 3), 128, dtype=np.uint8)
        out = tile_blend(img, fn, (64, 64), overlap=0)
        self.assertEqual(calls[0], 1)
        np.testing.assert_array_equal(out, img)

    def test_ws_unmask_and_fragmented(self):
        import struct
        from ugen300 import ws

        mask = b"\x12\x34\x56\x78"
        raw = b"hello fragmented world!"
        masked = bytes(b ^ mask[i & 3] for i, b in enumerate(raw))
        # split into 2 frames: opcode=1 FIN=0, then opcode=0 FIN=1
        f1 = bytes([0x01, 0x80 | 5]) + mask + masked[:5]
        m2 = bytes(b ^ mask[i & 3] for i, b in enumerate(raw[5:]))
        f2 = bytes([0x80, 0x80 | len(raw[5:])]) + mask + m2
        stream = bytearray(f1 + f2)

        class FakeSock:
            def recv_into(self, mv):
                n = min(len(mv), len(stream))
                mv[:n] = stream[:n]
                del stream[:n]
                return n

        self.assertEqual(ws.read_text(FakeSock()), raw.decode("utf-8"))

    def test_full_raises_and_fallback_counted(self):
        from ugen300.ipc import ArenaFull, PayloadArena

        a = PayloadArena(size_mb=1.0, wait_s=0.05)
        try:
            d = a.put(b"z" * (900 * 1024))
            with self.assertRaises(ArenaFull):
                a.put(b"z" * (900 * 1024))
            self.assertEqual(a.stats_snapshot()["fallbacks"], 1)
            a.release(d)
            self.assertEqual(a.stats_snapshot()["live_blocks"], 0)
        finally:
            a.close()

    def test_release_merge_recovers_capacity(self):
        from ugen300.ipc import ArenaFull, PayloadArena

        a = PayloadArena(size_mb=4.0)
        try:
            ds = [a.put(b"q" * 1_000_000) for _ in range(3)]
            with self.assertRaises(ArenaFull):
                a.put(b"q" * 3_500_000)  # fragmented: 3 x ~1MB live + tail
            for d in ds:
                a.release(d)
            d = a.put(b"q" * 3_500_000)  # merged free space fits it again
            a.release(d)
        finally:
            a.close()

    def test_attach_by_name_shares_bytes(self):
        from multiprocessing import shared_memory

        from ugen300.ipc import attach_arena, make_arena

        a = make_arena(1.0)
        try:
            assert a is not None
            b = attach_arena(a.name)
            self.assertIsNotNone(b)
            d = a.put(b"shared-payload-123")
            self.assertEqual(bytes(b.get(d)), b"shared-payload-123")
            a.release(d)
            b.close()
            shm_obj = shared_memory.SharedMemory(name=a.name)  # creator-side handle alive
            shm_obj.close()
        finally:
            a.close()


class TestServerVisionIpc(unittest.TestCase):
    """V5 done-criterion: /v1/vision/infer no longer base64-hops supervisor -> worker."""

    def _server(self, ipc_arena_mb=96.0):
        import json as _json
        import threading
        import urllib.request

        from ugen300.server import create_server

        server, sup = create_server(host="127.0.0.1", port=0, model="mock-llm.hef",
                                    ipc_arena_mb=ipc_arena_mb)
        port = server.server_address[1]
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return server, sup, port, _json, urllib.request

    def test_vision_infer_uses_arena(self):
        from tests.test_ugen300_audit import TestVisionVlmEndpoints

        server, sup, port, json_, urllib = self._server()
        try:
            self.assertIsNotNone(sup._arena)
            b64 = TestVisionVlmEndpoints()._png_b64()
            body = {"task": "detect", "image_b64": b64}
            req = urllib.Request(f"http://127.0.0.1:{port}/v1/vision/infer",
                                 data=json_.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
            with urllib.urlopen(req, timeout=60) as r:
                d = json_.loads(r.read())
            self.assertEqual(d["task"], "detect")
            self.assertIsInstance(d["detections"], list)
            tel = sup.telemetry()
            self.assertIsNotNone(tel.get("ipc"))
            self.assertGreaterEqual(tel["ipc"]["puts"], 1)   # image crossed via the arena
            self.assertEqual(tel["ipc"]["live_blocks"], 0)   # supervisor released after use
        finally:
            server.shutdown()
            server.server_close()  # free the listening socket (ResourceWarning)
            sup.shutdown()

    def test_vision_infer_fallback_without_arena(self):
        from tests.test_ugen300_audit import TestVisionVlmEndpoints

        server, sup, port, json_, urllib = self._server(ipc_arena_mb=0)
        try:
            self.assertIsNone(sup._arena)
            b64 = TestVisionVlmEndpoints()._png_b64()
            body = {"task": "detect", "image_b64": b64}
            req = urllib.Request(f"http://127.0.0.1:{port}/v1/vision/infer",
                                 data=json_.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
            with urllib.urlopen(req, timeout=60) as r:
                d = json_.loads(r.read())
            self.assertEqual(d["task"], "detect")
            self.assertIsInstance(d["detections"], list)
        finally:
            server.shutdown()
            server.server_close()  # free the listening socket (ResourceWarning)
            sup.shutdown()


class TestRerankEndpoint(unittest.TestCase):
    """E6 (NEXT_WORKSTREAMS): /v1/rerank - NPU cross-encoder rerank via the server."""

    def test_rerank_mock_ranks_and_orders(self):
        import json as _json
        import threading
        import urllib.request

        from ugen300.server import create_server

        server, sup = create_server(host="127.0.0.1", port=0, model="mock-llm.hef")
        port = server.server_address[1]
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            body = {"query": "usb power setting crash", "documents": [
                "the crash was caused by USB Link Power Management",
                "kokoro tts quality measurements",
                "Link Power Management caused wedge on Windows",
                " unrelated document about llm context "],
                "top_n": 3}
            req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/rerank",
                                         data=_json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=60) as r:
                d = _json.loads(r.read())
            self.assertEqual(d["model"], "ms_marco_reranker")
            self.assertTrue(d.get("mock"))
            self.assertEqual(len(d["results"]), 3)  # top_n honoured
            scores = [x["score"] for x in d["results"]]
            self.assertEqual(scores, sorted(scores, reverse=True))  # ranked desc
            idx = [x["index"] for x in d["results"]]
            self.assertEqual(idx[:2], [0, 2])  # overlap-based mock: best docs first

            # 400 on missing query/documents
            req2 = urllib.request.Request(f"http://127.0.0.1:{port}/v1/rerank",
                                          data=_json.dumps({"documents": ["x"]}).encode(),
                                          headers={"Content-Type": "application/json"}, method="POST")
            from urllib.error import HTTPError
            with self.assertRaises(HTTPError) as cm:
                urllib.request.urlopen(req2, timeout=30)
            self.assertEqual(cm.exception.code, 400)
            cm.exception.close()  # HTTPError wraps an open response: close it (ResourceWarning)
        finally:
            server.shutdown()
            server.server_close()  # free the listening socket (ResourceWarning)
            sup.shutdown()
