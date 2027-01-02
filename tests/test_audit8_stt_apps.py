"""Hardware-free regression tests for the UGEN300-AUDIT-8 fixes.

Covers: 8-C10/8-D04 (STT language normalization + task validation, stt.py/transcribe.py),
8-N04 (explicit export_whisper_small_chunks ImportError), 8-N06 (apps --tag, voice_qa
re-split/padding/tmp leak, npu_rag dev._vdevice, --server modes, scripts) and the 8-F06
"translate -> English" documentation hooks.

Mutation rule (audit-8 §10): each test must FAIL if its fix is reverted.
Run (no pytest): MOCKUGEN=1 .venv/Scripts/python.exe -m unittest tests.test_audit8_stt_apps -v
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
import urllib.request
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

os.environ.setdefault("MOCKUGEN", "1")

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "apps") not in sys.path:
    sys.path.insert(0, str(ROOT / "apps"))
if str(ROOT / "bench") not in sys.path:
    sys.path.insert(0, str(ROOT / "bench"))

from ugen300 import stt, transcribe  # noqa: E402
import multimodal_search as msearch  # noqa: E402
import npu_rag as npu_rag_app  # noqa: E402
import voice_qa as vqa  # noqa: E402

_SCRIPTS = ROOT / "scripts"
_RECOVER_SH = _SCRIPTS / "linux" / "recover_ugen300.sh"
_POST_SOAK_SH = _SCRIPTS / "post_soak_chain.sh"
_WSL_START_SH = _SCRIPTS / "wsl_dfc_start.sh"


def _write_silence_wav(path: Path, n_frames: int = 8000) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(np.zeros(n_frames, np.int16).tobytes())


class _FakeHttpResponse:
    """urlopen() stand-in returning a canned JSON body."""

    def __init__(self, payload: dict) -> None:
        self._body = json.dumps(payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self) -> bytes:
        return self._body


class Test8C10NormalizeLanguageAndTask(unittest.TestCase):
    def test_normalize_language_auto_and_empty_are_none(self) -> None:
        for raw in (None, "", "   ", "auto", "AUTO", "Auto", " auto "):
            self.assertIsNone(stt.normalize_language(raw), msg=f"input {raw!r}")

    def test_normalize_language_keeps_codes_lowercase(self) -> None:
        self.assertEqual(stt.normalize_language("fr"), "fr")
        self.assertEqual(stt.normalize_language("  FR "), "fr")
        self.assertEqual(stt.normalize_language("en"), "en")
        self.assertEqual(stt.normalize_language("zh"), "zh")

    def test_validate_task_accepts_both_case_insensitive(self) -> None:
        self.assertEqual(stt.validate_task("transcribe"), "transcribe")
        self.assertEqual(stt.validate_task("TRANSLATE"), "translate")
        self.assertEqual(stt.validate_task(" Translate "), "translate")

    def test_validate_task_rejects_otherwise(self) -> None:
        for bad in ("summarize", "", None, "banana", 123):
            with self.assertRaises(ValueError, msg=f"input {bad!r}") as cm:
                stt.validate_task(bad)
            self.assertIn("unsupported task", str(cm.exception))


class _StubCT2:
    """ct2 stand-in: records prompts instead of touching ctranslate2 (hardware-free)."""

    def __init__(self, case: "Test8C10Ct2DecoderLanguageToken") -> None:
        self.case = case

    def generate(self, sv, prompts, **kw):
        self.case.prompts.append(list(prompts[0]))
        return [SimpleNamespace(sequences_ids=[[9, 10]])]


class Test8C10Ct2DecoderLanguageToken(unittest.TestCase):
    """8-D04: 'auto'/''/None must NOT force a <|xx|> language token in the ct2 prompt."""

    def _decoder(self):
        dec = stt.CTranslate2WhisperDecoder.__new__(stt.CTranslate2WhisperDecoder)
        dec.tokenizer = None  # _tok_id falls back to the hardcoded ids
        dec.sot_id = 50258
        dec.translate_id = 50358
        dec.transcribe_id = 50359
        dec.notimestamps_id = 50363
        self.prompts = []
        dec.model = _StubCT2(self)
        return dec

    def _decode(self, dec, **kw) -> list[int]:
        ct2_stub = types.SimpleNamespace(StorageView=SimpleNamespace(from_array=lambda a: a))
        with mock.patch.dict(sys.modules, {"ctranslate2": ct2_stub}):
            dec.decode(np.zeros((1, 4, 8), np.float32), **kw)
        return self.prompts[-1]

    def test_auto_and_empty_omit_language_token(self) -> None:
        dec = self._decoder()
        for lang in ("auto", "AUTO", "Auto", "", None):
            self.assertEqual(self._decode(dec, language=lang), [50258, 50359, 50363],
                             msg=f"language {lang!r} must omit the <|xx|> token")

    def test_explicit_language_keeps_token_and_translate_uses_translate_id(self) -> None:
        dec = self._decoder()
        self.assertEqual(self._decode(dec, language="fr"), [50258, 50265, 50359, 50363])
        self.assertEqual(self._decode(dec, language="FR"), [50258, 50265, 50359, 50363])
        self.assertEqual(self._decode(dec, language=None, task="translate"),
                         [50258, 50358, 50363])
        self.assertEqual(self._decode(dec, language="fr", task="translate"),
                         [50258, 50265, 50358, 50363])


class Test8C10FasterWhisperLanguageNone(unittest.TestCase):
    def _transcriber(self, recorded: list):
        tr = transcribe.FasterWhisperTranscriber.__new__(transcribe.FasterWhisperTranscriber)
        tr.backend = "faster-whisper:test"

        class _FakeModel:
            def transcribe(self, audio, language=None, task=None, vad_filter=False):
                recorded.append({"language": language, "task": task})
                return iter([SimpleNamespace(start=0.0, end=0.5, text=" hi")]), None

        tr.model = _FakeModel()
        return tr

    def test_auto_and_empty_pass_language_none(self) -> None:
        recorded: list = []
        tr = self._transcriber(recorded)
        audio = np.zeros(16000, np.float32)
        res = tr.transcribe(audio, language="auto", task="transcribe")
        self.assertIsNone(recorded[-1]["language"])
        self.assertEqual(res["task"], "transcribe")
        tr.transcribe(audio, language="", task="TRANSLATE")
        self.assertIsNone(recorded[-1]["language"])
        self.assertEqual(recorded[-1]["task"], "translate")

    def test_explicit_language_normalized(self) -> None:
        recorded: list = []
        tr = self._transcriber(recorded)
        tr.transcribe(np.zeros(16000, np.float32), language=" FR ")
        self.assertEqual(recorded[-1]["language"], "fr")

    def test_unknown_task_raises_valueerror(self) -> None:
        tr = self._transcriber([])
        with self.assertRaises(ValueError):
            tr.transcribe(np.zeros(16000, np.float32), task="summarize")


class Test8C10HybridHfGenerate(unittest.TestCase):
    def _transcriber(self, calls: list):
        tr = transcribe.HybridWhisperTranscriber.__new__(transcribe.HybridWhisperTranscriber)
        tr.ct2 = None  # force the hf.generate branch
        tr.backend = "npu-hybrid:test"
        tr._use_ort = False
        tr._encode_window = lambda window: np.zeros((1, 4, 768), np.float32)

        class _FakeHF:
            def generate(self, **kw):
                calls.append(kw)
                return ["ids"]

        tr.hf = _FakeHF()
        tr.proc = SimpleNamespace(batch_decode=lambda ids, skip_special_tokens=True: [" hi"])
        return tr

    def test_hf_generate_omits_language_when_auto_and_lowercases_task(self) -> None:
        calls: list = []
        tr = self._transcriber(calls)
        audio = np.zeros(8000, np.float32)
        torch_stub = types.SimpleNamespace(from_numpy=lambda a: a)
        tmo_stub = types.SimpleNamespace(BaseModelOutput=lambda **kw: kw)
        with mock.patch.dict(sys.modules, {"torch": torch_stub,
                                           "transformers.modeling_outputs": tmo_stub}):
            tr.transcribe(audio, language="AUTO", task="TRANSLATE")
        self.assertNotIn("language", calls[0])
        self.assertEqual(calls[0]["task"], "translate")

    def test_hf_generate_passes_normalized_explicit_language(self) -> None:
        calls: list = []
        tr = self._transcriber(calls)
        torch_stub = types.SimpleNamespace(from_numpy=lambda a: a)
        tmo_stub = types.SimpleNamespace(BaseModelOutput=lambda **kw: kw)
        with mock.patch.dict(sys.modules, {"torch": torch_stub,
                                           "transformers.modeling_outputs": tmo_stub}):
            tr.transcribe(np.zeros(8000, np.float32), language=" FR ", task="transcribe")
        self.assertEqual(calls[0]["language"], "fr")

    def test_unknown_task_raises_valueerror(self) -> None:
        tr = self._transcriber([])
        with self.assertRaises(ValueError):
            tr.transcribe(np.zeros(8000, np.float32), task="summarize")


class Test8C10TaskValidationEntryPoints(unittest.TestCase):
    def test_mock_transcriber_validates_task(self) -> None:
        m = transcribe.MockTranscriber()
        res = m.transcribe(np.zeros(16000, np.float32), language="auto", task="TRANSLATE")
        self.assertEqual(res["task"], "translate")
        with self.assertRaises(ValueError):
            m.transcribe(np.zeros(16000, np.float32), task="banana")

    def test_ct2_decode_windows_validates_task(self) -> None:
        w = transcribe.Ct2DecodeTranscriber.__new__(transcribe.Ct2DecodeTranscriber)
        w.mock = True
        w.backend = "npu-ct2"
        res = w.decode_windows([b""], [1.0], language="fr", task="translate")
        self.assertIn("translate", res["text"])
        with self.assertRaises(ValueError):
            w.decode_windows([b""], [1.0], task="banana")

    def test_npu_genai_mock_validates_task(self) -> None:
        t = transcribe.NativeSpeech2TextTranscriber.__new__(transcribe.NativeSpeech2TextTranscriber)
        t.mock = True
        t.backend = "npu-genai:mock-whisper"
        res = t.transcribe(np.zeros(16000, np.float32), language="auto", task="translate")
        self.assertEqual(res["task"], "translate")
        self.assertIn("translate", res["text"])
        with self.assertRaises(ValueError):
            t.transcribe(np.zeros(16000, np.float32), task="banana")


class Test8N04HfBodyImport(unittest.TestCase):
    def test_load_hf_body_error_names_expected_path(self) -> None:
        # sys.modules[...] = None makes `from export_whisper_small_chunks import Body` raise
        # ImportError without touching torch (the real module imports torch at module level).
        with mock.patch.dict(sys.modules, {"export_whisper_small_chunks": None}):
            with self.assertRaises(ImportError) as cm:
                transcribe._load_hf_body()
        msg = str(cm.exception)
        self.assertIn("export_whisper_small_chunks.py", msg)
        self.assertIn("custom_models", msg)

    def test_hybrid_init_goes_through_load_hf_body(self) -> None:
        src = (ROOT / "ugen300" / "transcribe.py").read_text(encoding="utf-8")
        self.assertIn("Body = _load_hf_body()", src)


class Test8N06MultimodalSearch(unittest.TestCase):
    def test_query_passes_tag_to_load_index(self) -> None:
        calls: dict = {}
        vec = np.zeros(768, np.float32)
        vec[0] = 1.0
        fake_ms = SimpleNamespace(mock=True,
                                  embed_text=lambda q: vec,
                                  embed_text_post=lambda q: vec)

        def fake_load_index(ms, tag=""):
            calls["tag"] = tag
            return ["bench/assets/zidane.jpg"], np.asarray([vec])

        with mock.patch.object(msearch, "load_index", side_effect=fake_load_index), \
             mock.patch.object(msearch, "MultimodalSearch", return_value=fake_ms), \
             mock.patch.object(sys, "argv",
                               ["multimodal_search.py", "--query", "a house", "--tag", "linux"]):
            msearch.main()
        self.assertEqual(calls["tag"], "linux")

    def test_server_mode_skips_sdk_and_builds_client(self) -> None:
        made: list = []
        vec = np.ones(4, np.float32) / 2
        fake_ms = SimpleNamespace(mock=False, owns_device=False,
                                  embed_text=lambda q: vec, embed_text_post=lambda q: vec)
        tags: list = []

        def fake_ctor(url, api_key=""):
            made.append((url, api_key))
            return fake_ms

        def fake_load(ms, tag=""):
            tags.append(tag)
            return ["f.jpg"], np.asarray([vec])

        sdk_boom = mock.Mock(side_effect=AssertionError("SDK path must not run with --server"))
        with mock.patch.object(msearch, "MultimodalSearch", sdk_boom), \
             mock.patch.object(msearch, "ServerMultimodalSearch", side_effect=fake_ctor), \
             mock.patch.object(msearch, "load_index", side_effect=fake_load), \
             mock.patch.object(sys, "argv",
                               ["multimodal_search.py", "--server", "http://127.0.0.1:8499",
                                "--api-key", "sekrit", "--query", "a house"]):
            msearch.main()
        self.assertEqual(made, [("http://127.0.0.1:8499", "sekrit")])
        self.assertEqual(tags, [""])

    def test_server_client_embed_text_posts_multimodal_embed(self) -> None:
        import json as _json

        reqs: list = []
        resp = _FakeHttpResponse({"data": [{"embedding": [3.0, 4.0]}]})

        def fake_urlopen(req, timeout=None):
            reqs.append(req)
            return resp

        with mock.patch.object(urllib.request, "urlopen", side_effect=fake_urlopen):
            c = msearch.ServerMultimodalSearch("http://x:1/", api_key="k")
            v = c.embed_text("a house")
        self.assertTrue(reqs[0].full_url.startswith("http://x:1/v1/multimodal/embed"))
        self.assertEqual(reqs[0].headers.get("Authorization"), "Bearer k")
        self.assertEqual(_json.loads(reqs[0].data.decode("utf-8")),
                         {"mode": "text", "input": ["a house"]})
        np.testing.assert_allclose(v, [0.6, 0.8], rtol=1e-6)

    def test_server_client_embed_image_posts_image_b64(self) -> None:
        import base64
        import json as _json

        reqs: list = []
        resp = _FakeHttpResponse({"data": [{"embedding": [1.0, 0.0]}]})

        def fake_urlopen(req, timeout=None):
            reqs.append(req)
            return resp

        img = Path(tempfile.mkdtemp(prefix="msearch8_")) / "img.jpg"
        img.write_bytes(b"\xff\xd8fakejpeg")
        with mock.patch.object(urllib.request, "urlopen", side_effect=fake_urlopen):
            msearch.ServerMultimodalSearch("http://x:1").embed_image(img)
        payload = _json.loads(reqs[0].data.decode("utf-8"))
        self.assertEqual(payload["mode"], "image")
        self.assertEqual(base64.b64decode(payload["image_b64"]), b"\xff\xd8fakejpeg")


class Test8N06VoiceQaHybrid(unittest.TestCase):
    def _wav(self, n_frames: int = 8000) -> Path:
        wav = Path(tempfile.mkdtemp(prefix="vqa8wav_")) / "a.wav"
        _write_silence_wav(wav, n_frames)
        return wav

    def test_stt_hybrid_sends_raw_vad_speech_child_args_and_dedup_join(self) -> None:
        run_calls: list = []
        seen: list = []

        def fake_run(cmd, cwd=None, env=None, capture_output=True, text=True, timeout=600):
            d = {cmd[i]: cmd[i + 1] for i in range(len(cmd) - 1)}
            run_calls.append({"cmd": list(cmd), "env": dict(env or {}),
                              "pcm_len": int(np.load(d["--pcm-npy"]).shape[0])})
            np.save(d["--out-npy"], np.zeros((2, 1, 500, 768), np.float32))
            Path(d["--out-json"]).write_text(
                '{"speech_s": [0.4, 0.5], "backend": "ort-int8:ct2"}', encoding="utf-8")
            return SimpleNamespace(returncode=0, stderr="")

        class _StubDecoder:
            def __init__(self, ct2_dir, compute_type=None):
                seen.append(("init", str(ct2_dir)))

            def decode(self, enc, language=None, max_length=None,
                       repetition_penalty=None, task="transcribe"):
                seen.append(("decode", language, task))
                texts = ["le chat dort", "le chat dort profondément"]
                return texts[len([s for s in seen if s[0] == "decode"]) - 1]

        wav = self._wav()
        with mock.patch.object(vqa.subprocess, "run", side_effect=fake_run), \
             mock.patch.object(stt, "CTranslate2WhisperDecoder", _StubDecoder):
            text, info = vqa.stt_hybrid(wav, task="translate")

        # 8-N06: raw VAD speech (fallback = whole 8000-frame clip), NOT re-split + zero-padded
        # to 30 s windows (reversion concatenates padded 160000-sample windows)
        self.assertEqual(run_calls[0]["pcm_len"], 8000)
        # 8-N06: child spawned with -P and an explicit PYTHONPATH pointing at the repo root
        self.assertIn("-P", run_calls[0]["cmd"])
        self.assertIn(str(ROOT), run_calls[0]["env"].get("PYTHONPATH", ""))
        # --task reaches the CT2 decoder; language defaults to the .lang sidecar (fr here)
        self.assertIn(("decode", "fr", "translate"), seen)
        # 8-N06: window texts joined with join_windows_dedup, not " ".join
        self.assertEqual(text, "le chat dort profondément")
        self.assertEqual(info["n_windows"], 2)

    def test_stt_hybrid_tempdir_removed_on_exception(self) -> None:
        wav = self._wav()

        def boom(cmd, **kw):
            raise RuntimeError("child crashed")

        def voiceqa_dirs() -> int:
            return len(list(Path(tempfile.gettempdir()).glob("voiceqa_*")))

        before = voiceqa_dirs()
        with mock.patch.object(vqa.subprocess, "run", side_effect=boom):
            with self.assertRaises(RuntimeError):
                vqa.stt_hybrid(wav)
        self.assertEqual(voiceqa_dirs(), before)


class Test8N06VoiceQaServerMode(unittest.TestCase):
    def test_server_client_transcribe_uses_route_per_task(self) -> None:
        import json as _json

        from ugen300.server import _parse_multipart

        reqs: list = []
        resp = _FakeHttpResponse({"text": "hello there"})

        def fake_urlopen(req, timeout=None):
            reqs.append(req)
            return resp

        wav = Path(tempfile.mkdtemp(prefix="vqa8srv_")) / "a.wav"
        _write_silence_wav(wav)
        wav_bytes = wav.read_bytes()
        with mock.patch.object(urllib.request, "urlopen", side_effect=fake_urlopen):
            c = vqa.UgenServerClient("http://x:1", api_key="k")
            self.assertEqual(c.transcribe_wav(wav, language="auto", task="translate"),
                             "hello there")
            self.assertEqual(c.transcribe_wav(wav, language="fr", task="transcribe"),
                             "hello there")
        self.assertTrue(reqs[0].full_url.endswith("/v1/audio/translations"))
        self.assertTrue(reqs[1].full_url.endswith("/v1/audio/transcriptions"))
        self.assertEqual(reqs[0].headers.get("Authorization"), "Bearer k")
        ctype1 = reqs[0].headers.get("Content-type")
        fields1 = _parse_multipart(reqs[0].data, ctype1)
        self.assertNotIn("language", fields1)  # "auto" normalized -> no language field
        self.assertEqual(fields1["file"][0], "a.wav")
        self.assertEqual(fields1["file"][1], wav_bytes)
        fields2 = _parse_multipart(reqs[1].data, reqs[1].headers.get("Content-type"))
        self.assertEqual(fields2["language"], (None, b"fr"))

    def test_server_client_chat_answer_posts_chat_completions(self) -> None:
        import json as _json

        reqs: list = []
        resp = _FakeHttpResponse({"choices": [{"message": {"content": "Trois points."}}]})

        def fake_urlopen(req, timeout=None):
            reqs.append(req)
            return resp

        with mock.patch.object(urllib.request, "urlopen", side_effect=fake_urlopen):
            c = vqa.UgenServerClient("http://x:1")
            out = c.chat_answer("Résume", "le chat dort", max_tokens=96)
        self.assertEqual(out, "Trois points.")
        self.assertTrue(reqs[0].full_url.endswith("/v1/chat/completions"))
        payload = _json.loads(reqs[0].data.decode("utf-8"))
        self.assertEqual(payload["max_tokens"], 96)
        self.assertIn("Transcript: le chat dort", payload["messages"][0]["content"])

    def test_main_validates_task(self) -> None:
        with mock.patch.object(sys, "argv",
                               ["voice_qa.py", "nope.wav", "q", "--task", "summarize"]):
            with self.assertRaises(ValueError):
                vqa.main()

    def test_main_host_only_passes_task_to_stt(self) -> None:
        import bench_common

        seen: list = []
        wav = Path(tempfile.mkdtemp(prefix="vqa8main_")) / "a.wav"
        _write_silence_wav(wav)

        def fake_host_only(wav_path, task="transcribe"):
            seen.append(task)
            return "T", {"s": 0.1, "x_rt": 1.0}

        def fake_llm_host(question, transcript, max_tokens=96):
            return "A", {"load_s": 0.0, "gen_s": 0.1, "tok_s": 1.0, "n_tok": 1}

        orig_write = Path.write_text

        def guarded_write(self, data, *a, **kw):
            if self.name == "voice_qa.json":  # keep the test off bench/results/
                seen.append(("json", self))
                return len(data)
            return orig_write(self, data, *a, **kw)

        with mock.patch.object(sys, "argv",
                               ["voice_qa.py", str(wav), "q", "--host-only", "--task", "translate"]), \
             mock.patch.object(vqa, "stt_host_only", side_effect=fake_host_only), \
             mock.patch.object(vqa, "llm_answer_host", side_effect=fake_llm_host), \
             mock.patch.object(bench_common, "exit_now", lambda code=0: None), \
             mock.patch.object(Path, "write_text", autospec=True, side_effect=guarded_write):
            vqa.main()
        self.assertEqual(seen[0], "translate")
        self.assertIn(("json", ROOT / "bench" / "results" / "voice_qa.json"), seen)


class Test8N06NpuRag(unittest.TestCase):
    def test_embedder_receives_ugen_device_not_raw_vdevice(self) -> None:
        import ugen300.embeddings as emb_mod
        from ugen300.device import UGenDevice

        captured: dict = {}

        class _StubNpuEmbedder:
            def __init__(self, hef_path, tables_npz=None, tokenizer_json=None, device=None, **kw):
                captured["device"] = device

        fake_bc = SimpleNamespace(get_vdevice=lambda: "raw-vdevice", keep=lambda *a: None)
        dev = UGenDevice(mock=True)
        with mock.patch.object(emb_mod, "NpuEmbedder", _StubNpuEmbedder):
            npu_rag_app.NpuMiniLMEmbedder("whatever.hef", device=dev)
        self.assertIs(captured["device"], dev)
        self.assertIsInstance(captured["device"], UGenDevice)
        # the raw bench_common vdevice must never be hand-poked into _vdevice (8-N06)
        self.assertIsNot(dev._vdevice, "raw-vdevice")


def _find_bash() -> str:
    """A Git Bash (MSYS) bash.exe — NOT the WSL System32 launcher, which cannot run .sh files."""
    cand = shutil.which("bash")
    if cand and "system32" not in cand.lower() and "windowsapps" not in cand.lower():
        return cand
    for c in ("C:\\Program Files\\Git\\bin\\bash.exe",
              "C:\\Program Files\\Git\\usr\\bin\\bash.exe"):
        if Path(c).exists():
            return c
    return "bash"


class Test8N06Scripts(unittest.TestCase):
    def test_post_soak_chain_derives_root_and_uses_curl_f(self) -> None:
        src = _POST_SOAK_SH.read_text(encoding="utf-8")
        self.assertNotIn("/c/Users/Arnaud", src)
        self.assertIn("${BASH_SOURCE[0]}", src)
        self.assertIn("curl -sf", src)

    def test_wsl_dfc_start_derives_root(self) -> None:
        src = _WSL_START_SH.read_text(encoding="utf-8")
        self.assertNotIn("/mnt/c/Users/Arnaud", src)
        self.assertIn("${BASH_SOURCE[0]}", src)
        self.assertIn("wslpath", src)

    # ---- recover_ugen300.sh, exercised with shims (no hardware, no real hailortcli) ----

    @staticmethod
    def _make_bin(tmp: Path, *, with_usbreset: bool = True) -> Path:
        bin_dir = tmp / "bin"
        bin_dir.mkdir(parents=True, exist_ok=True)

        def shim(name: str, body: str) -> None:
            p = bin_dir / name
            p.write_text("#!/bin/sh\n" + body, encoding="utf-8", newline="\n")
            os.chmod(p, 0o755)

        shim("lsusb", 'echo "Bus 002 Device 003: ID 0b05:1d6f ASUS UGen300"')
        shim("sleep", "exit 0")
        shim("hailortcli", 'echo "hailortcli $*" >> "$FAKE_LOG"\n'
                           'case "$1" in\n'
                           '  scan)\n'
                           '    [ "$FAKE_SCAN_OK" = "1" ] && { echo "Device: usb/002:001"; exit 0; }\n'
                           '    exit 1 ;;\n'
                           '  fw-control)\n'
                           '    exit "${FAKE_RESET_RC:-0}" ;;\n'
                           'esac\nexit 0')
        if with_usbreset:
            shim("usbreset", 'echo "usbreset $*" >> "$FAKE_LOG"; exit 0')
        shim("pkexec", 'echo "pkexec $*" >> "$FAKE_LOG"; exit 0')
        return bin_dir

    @staticmethod
    def _msys_path(p: Path) -> str:
        """Windows path -> MSYS path (/c/...) so bash can open it as an argument."""
        s = str(p).replace("\\", "/")
        if len(s) > 2 and s[1] == ":":
            return "/" + s[0].lower() + s[2:]
        return s

    def _run_recover(self, bin_dir: Path, extra_env: dict, *args: str) -> subprocess.CompletedProcess:
        env = dict(os.environ)
        env["PATH"] = str(bin_dir) + os.pathsep + env.get("PATH", "")
        env.update(extra_env)
        return subprocess.run([_find_bash(), self._msys_path(_RECOVER_SH), *args],
                              capture_output=True, text=True, env=env, timeout=120)

    def test_recover_tries_non_elevated_fw_reset_first(self) -> None:
        with tempfile.TemporaryDirectory(prefix="recover8_") as td:
            tmp = Path(td)
            log = tmp / "log"
            bin_dir = self._make_bin(tmp)
            for args in ((), ("--non-interactive",)):
                log.write_text("", encoding="utf-8")
                proc = self._run_recover(bin_dir, {"FAKE_LOG": str(log), "FAKE_SCAN_OK": "1"}, *args)
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)
                entries = log.read_text(encoding="utf-8")
                self.assertIn("hailortcli fw-control reset --reset-type reboot", entries)
                # the non-elevated reset succeeds: no interactive fallback is touched
                self.assertNotIn("usbreset", entries)
                self.assertNotIn("pkexec", entries)

    def test_recover_non_interactive_never_calls_usbreset_or_pkexec(self) -> None:
        with tempfile.TemporaryDirectory(prefix="recover8_") as td:
            tmp = Path(td)
            log = tmp / "log"
            bin_dir = self._make_bin(tmp)
            proc = self._run_recover(bin_dir, {"FAKE_LOG": str(log), "FAKE_SCAN_OK": "0",
                                               "FAKE_RESET_RC": "1"}, "--non-interactive")
            self.assertEqual(proc.returncode, 1, msg=proc.stdout + proc.stderr)
            entries = log.read_text(encoding="utf-8")
            self.assertIn("hailortcli fw-control reset --reset-type reboot", entries)
            self.assertNotIn("usbreset", entries)
            self.assertNotIn("pkexec", entries)

    def test_recover_interactive_falls_back_then_pkexec(self) -> None:
        with tempfile.TemporaryDirectory(prefix="recover8_") as td:
            tmp = Path(td)
            log = tmp / "log"
            bin_dir = self._make_bin(tmp)
            proc = self._run_recover(bin_dir, {"FAKE_LOG": str(log), "FAKE_SCAN_OK": "0",
                                               "FAKE_RESET_RC": "1"})
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            entries = log.read_text(encoding="utf-8")
            self.assertIn("usbreset /dev/bus/usb/002/003", entries)
            self.assertIn("pkexec hailo_usb_loader fw-update", entries)
            self.assertLess(entries.index("usbreset"), entries.index("pkexec"))

    def test_recover_survives_missing_usbreset(self) -> None:
        with tempfile.TemporaryDirectory(prefix="recover8_") as td:
            tmp = Path(td)
            log = tmp / "log"
            bin_dir = self._make_bin(tmp, with_usbreset=False)
            proc = self._run_recover(bin_dir, {"FAKE_LOG": str(log), "FAKE_SCAN_OK": "0",
                                               "FAKE_RESET_RC": "1"})
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            entries = log.read_text(encoding="utf-8")
            self.assertNotIn("usbreset", entries)
            self.assertIn("pkexec hailo_usb_loader fw-update", entries)


if __name__ == "__main__":
    unittest.main()
