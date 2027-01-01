"""ugen300.transcribe - Pluggable STT backends behind the OpenAI /v1/audio/transcriptions endpoint.

Backends (create_transcriber):
  - "npu-hybrid"  : the measured UGen300 hybrid Whisper-Small (in-process port of
                    bench/bench_whisper_hybrid_v2.py): mel+conv stem on host -> encoder
                    blocks 0-5 on NPU INT8 (wtsm_enc_b00_05.hef) -> blocks 6-11 on host ->
                    CTranslate2 INT8 decoder (StorageView). Runs inside the server worker,
                    which already owns the VDevice (1 GenAI + 1 STT coexist on Hailo-10H).
  - "host"        : faster-whisper CT2 INT8 on CPU (no NPU, no torch).
  - "mock"        : deterministic CI stub.

Audio decoding: 16 kHz mono float32. WAV (PCM 8/16/32) via the stdlib; anything else
through PyAV (lazy import, clear error if absent).
"""
from __future__ import annotations

import io
import os
import time
import wave
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .device import ROOT, UGenDevice, get_device

DEFAULT_HEF = ROOT / "custom_models/_downloads/whisper_small_enc_chunks/b00_05/build/wtsm_enc_b00_05.hef"
DEFAULT_ORT_DIR = ROOT / "custom_models/_downloads/whisper_small_ort"


def resolve_thread_env(env_name: str, default: int) -> int:
    """Thread count from env (0 = library default); invalid values fall back to `default`."""
    try:
        return max(0, int(os.environ.get(env_name, default)))
    except (TypeError, ValueError):
        return default


def _ort_session(onnx_path: Path):
    """CPUExecutionProvider session with tuned intra-op threads (perf 2027-01-02).

    bench_host_stt_threads.json (Windows, 32 logical CPUs): intra_op=8 beats the library
    default on the Whisper int8 tail (17.4 vs 20.8 ms) while 32 threads collapses (56.9 ms).
    UGEN_ORT_THREADS=0 restores the library default.
    """
    import onnxruntime as ort

    threads = resolve_thread_env("UGEN_ORT_THREADS", 8)
    if threads <= 0:
        return ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    return ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
DEFAULT_CT2 = ROOT / "custom_models/_downloads/fw_small_ct2"
DEFAULT_TURBO_HEF_A = ROOT / "custom_models/_downloads/whisper_turbo_enc_chunks/b00_07/build/wturbo_enc_b00_07.hef"
DEFAULT_TURBO_HEF_B = ROOT / "custom_models/_downloads/whisper_turbo_enc_chunks/b08_15/build/wturbo_enc_b08_15.hef"
DEFAULT_TURBO_ORT_DIR = ROOT / "custom_models/_downloads/whisper_turbo_tail_onnx"
DEFAULT_TURBO_CT2 = ROOT / "custom_models/_downloads/fw_turbo_ct2"


def load_audio(data: bytes, filename: str = "audio.wav", target_sr: int = 16000) -> np.ndarray:
    """Decode audio bytes to mono float32 at target_sr (WAV via stdlib, rest via PyAV)."""
    filename = (filename or "").lower()
    if not (filename.endswith(".wav") or filename.endswith(".wave")) and data[:4] == b"RIFF":
        pass  # RIFF header wins over the extension
    if data[:4] == b"RIFF" or filename.endswith(".wav"):
        try:
            return _decode_wav(data, target_sr)
        except Exception as e:  # noqa: BLE001
            if data[:4] == b"RIFF":
                raise ValueError(f"unreadable WAV: {e}") from e
            # extension said .wav but content is not RIFF: fall through to av
    try:
        import av  # noqa: F401  (PyAV optional dependency)
    except ImportError as e:
        raise ValueError(
            f"unsupported audio format {filename!r}: install PyAV (`pip install av`) or send WAV/PCM16"
        ) from e
    import av

    with av.open(io.BytesIO(data)) as container:
        frames = []
        for frame in container.decode(audio=0):
            arr = frame.to_ndarray()
            if arr.dtype != np.float32:
                arr = arr.astype(np.float32)
            # to_ndarray for planar/interleaved layouts: collapse to mono samples
            if arr.ndim == 2:
                arr = arr.mean(axis=0) if arr.shape[0] < arr.shape[1] else arr.mean(axis=1)
            frames.append(arr.reshape(-1))
        if not frames:
            raise ValueError("no audio frames decoded")
        mono = np.concatenate(frames)
        sr = container.streams.audio[0].rate
    return _resample(mono.astype(np.float32), int(sr), target_sr)


def _decode_wav(data: bytes, target_sr: int) -> np.ndarray:
    with wave.open(io.BytesIO(data), "rb") as w:
        n = w.getnframes()
        ch = w.getnchannels()
        sw = w.getsampwidth()
        sr = w.getframerate()
        raw = w.readframes(n)
    if sw == 2:
        x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 1:
        x = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sw == 4:
        x = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"unsupported WAV sample width {sw * 8} bits")
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return _resample(x, sr, target_sr)


def _resample(x: np.ndarray, sr: int, target_sr: int) -> np.ndarray:
    if sr == target_sr or len(x) == 0:
        return x.astype(np.float32)
    n_out = int(round(len(x) * target_sr / sr))
    idx = np.linspace(0, len(x) - 1, n_out)
    return np.interp(idx, np.arange(len(x)), x).astype(np.float32)


class MockTranscriber:
    """Deterministic stub for MOCKUGEN CI runs."""

    def __init__(self, **kw) -> None:  # noqa: ARG002
        self.backend = "mock"

    def transcribe(self, audio: np.ndarray, language: str = "fr") -> dict[str, Any]:
        dur = len(audio) / 16000.0
        return {"text": f"[mock-transcriber] {language} {dur:.1f}s", "backend": "mock",
                "audio_s": round(dur, 2), "x_rt": None}


class FasterWhisperTranscriber:
    """faster-whisper (CT2) INT8 on host CPU — the measured best host fallback."""

    def __init__(self, model: str | Path = DEFAULT_CT2, compute_type: str = "int8", **kw) -> None:  # noqa: ARG002
        from faster_whisper import WhisperModel

        path = str(model)
        if not Path(path).exists() and not Path(path).is_dir():
            pass  # bare HF id ("small", "large-v3-turbo"): faster-whisper resolves it
        self.model = WhisperModel(path, device="cpu", compute_type=compute_type)
        self.backend = f"faster-whisper:{Path(path).name or path}"

    def transcribe(self, audio: np.ndarray, language: str = "fr") -> dict[str, Any]:
        dur = len(audio) / 16000.0
        t0 = time.perf_counter()
        segments, _info = self.model.transcribe(audio, language=language, vad_filter=False)
        text = " ".join(s.text for s in segments).strip()
        dt = time.perf_counter() - t0
        return {"text": text, "backend": self.backend, "audio_s": round(dur, 2),
                "s": round(dt, 2), "x_rt": round(dur / max(1e-6, dt), 2)}


class HybridWhisperTranscriber:
    """Whisper-Small hybrid on the UGen300 — in-process port of bench_whisper_hybrid_v2.

    NPU INT8 encoder blocks 0-5 (single HEF) + host FP32 tail blocks 6-11 + decoder.
    decoder="ct2": CTranslate2 INT8 (fastest, bench-v2 path). WARNING: ctranslate2
    natively crashes once a VDevice is open in the same process (verified 2026-12-31 on
    Windows / HailoRT 5.5.0, both load orders) — use only in a process that never opened
    the device, i.e. NOT inside the server's NPU worker.
    decoder="hf": HF PyTorch greedy generate (v1 path, ~1x RT). torch coexists with
    GenAI/HEF inference (proven by apps/voice_qa.py) — the safe choice inside the
    server's NPU worker.
    """

    def __init__(
        self,
        hef_path: str | Path = DEFAULT_HEF,
        ct2_dir: str | Path = DEFAULT_CT2,
        hf_model: str = "openai/whisper-small",
        device: Optional[UGenDevice] = None,
        decoder: str = "ct2",
        ort_dir: str | Path = DEFAULT_ORT_DIR,
        prefer_ort: bool = True,
        **kw,  # noqa: ARG002
    ) -> None:
        hef_path = Path(hef_path)
        if not hef_path.exists():
            raise FileNotFoundError(
                f"NPU encoder chunk HEF not found: {hef_path} "
                "(build it with custom_models/whisper_fr_finetune/compile_sm_chunk.py, "
                "or use --stt-backend host)"
            )
        ort_dir = Path(ort_dir)
        stem_onnx = ort_dir / "stem.onnx"
        tail_int8 = ort_dir / "tail_b06_11.int8.onnx"
        tail_fp32 = ort_dir / "tail_b06_11.onnx"
        tail_onnx = tail_int8 if tail_int8.exists() else tail_fp32
        self._use_ort = bool(prefer_ort and stem_onnx.exists() and tail_onnx.exists() and decoder != "hf")

        if self._use_ort:
            # Import onnxruntime BEFORE hailo_platform (avoids native init ordering crashes)
            import onnxruntime as ort
            from faster_whisper.feature_extractor import FeatureExtractor

            self._fe = FeatureExtractor(feature_size=80, sampling_rate=16000, hop_length=160,
                                        chunk_length=30, n_fft=400)
            self._sess_stem = _ort_session(stem_onnx)
            self._sess_tail = _ort_session(tail_onnx)
            self._torch = None
            self._F = None
            self.hf = None
            self.proc = None
        else:
            import torch
            from transformers import WhisperForConditionalGeneration, WhisperProcessor

            torch.set_grad_enabled(False)
            self._torch = torch
            import torch.nn.functional as F

            self._F = F

        from hailo_platform import FormatType

        self.device = device or get_device()
        self.decoder_mode = decoder
        self.device.check_oom_guard(hef_path)
        im = self.device.vdevice.create_infer_model(str(hef_path))
        im.input().set_format_type(FormatType.UINT8)
        im.output().set_format_type(FormatType.FLOAT32)
        cm = im.configure()
        self.device.keep(im, cm)
        self.device.note_loaded_hef(hef_path)
        self._cm = cm
        self._in_buf = np.zeros(im.input().shape, dtype=np.uint8)
        self._out_buf = np.empty(im.output().shape, dtype=np.float32)
        qi = im.input().quant_infos[0]
        self._in_scale, self._in_zp = float(qi.qp_scale), float(qi.qp_zp)
        self._b = cm.create_bindings(
            input_buffers={im.input().name: self._in_buf},
            output_buffers={im.output().name: self._out_buf},
        )
        self.device.keep(self._b, self._in_buf, self._out_buf)

        if not self._use_ort:
            import sys
            from transformers import WhisperForConditionalGeneration, WhisperProcessor

            p = str(ROOT / "custom_models" / "whisper_fr_finetune")
            if p not in sys.path:
                sys.path.insert(0, p)
            self.hf = WhisperForConditionalGeneration.from_pretrained(hf_model).float().eval()
            self.proc = WhisperProcessor.from_pretrained(hf_model)
            enc = self.hf.model.encoder
            self._enc = enc
            from export_whisper_small_chunks import Body

            self._blocks = Body(self.hf, 0, 12).eval()

        if decoder == "ct2":
            from .stt import CTranslate2WhisperDecoder

            self.ct2 = CTranslate2WhisperDecoder(ct2_dir, compute_type="int8")
        else:
            self.ct2 = None
        enc_tag = "ort-int8" if self._use_ort else "torch-fp32"
        self.backend = f"npu-hybrid-whisper-small:{enc_tag}:{decoder}"

    def _encode_window(self, window: np.ndarray) -> np.ndarray:
        """float32 16k window -> encoder hidden state via stem+b0-5(NPU)+b6-11+LN."""
        if self._use_ort:
            mel = self._fe(window)[:80, :1000].astype(np.float32)
            x0 = self._sess_stem.run(["x0"], {"mel": mel[None]})[0]
            q = np.clip(np.round(x0 / self._in_scale + self._in_zp), 0, 255).astype(np.uint8)
            np.copyto(self._in_buf, q.reshape(self._in_buf.shape))
            self._cm.run([self._b], 10000)
            x6 = self._out_buf.reshape(1, 500, 768).copy()
            return self._sess_tail.run(["y"], {"x": x6})[0].astype(np.float32)
        torch, F = self._torch, self._F
        mel = self.proc.feature_extractor(window, sampling_rate=16000, return_tensors="pt").input_features[0]
        h = F.gelu(self._enc.conv1(mel.unsqueeze(0)))
        h = F.gelu(self._enc.conv2(h))
        x0 = (h.squeeze(0).permute(1, 0)[:500] + self._enc.embed_positions.weight[:500]).numpy()
        q = np.clip(np.round(x0 / self._in_scale + self._in_zp), 0, 255).astype(np.uint8)
        np.copyto(self._in_buf, q.reshape(self._in_buf.shape))
        self._cm.run([self._b], 10000)
        x6 = self._out_buf.reshape(1, 500, 768).copy()
        ht = torch.from_numpy(x6)
        for i in range(6, 12):
            ht = self._blocks.blocks[i](ht)
        return self._enc.layer_norm(ht).numpy().astype(np.float32)

    def iter_encode_windows(self, audio: np.ndarray):
        """Yield (enc_out, speech_s) per silence-aware window for pipelined STT decode."""
        from .stt import split_audio_smart

        segs = split_audio_smart(audio, max_sec=10.0)
        if not segs:
            yield self._encode_window(np.zeros(160000, dtype=np.float32)), 0.0
            return
        for seg in segs:
            padded = np.pad(seg, (0, max(0, 160000 - len(seg))))[:160000]
            yield self._encode_window(padded), len(seg) / 16000.0

    def encode_windows(self, audio: np.ndarray) -> tuple[list[np.ndarray], list[float]]:
        """S2 (NEXT_WORKSTREAMS): silence-aware windows encoded through b0-5(NPU)+tail+LN.

        Uses pure-NumPy split_audio_smart() from ugen300.stt (zero torch import)."""
        encs, speech_s = [], []
        for enc, spk in self.iter_encode_windows(audio):
            encs.append(enc)
            speech_s.append(spk)
        return encs, speech_s

    def transcribe(self, audio: np.ndarray, language: str = "fr") -> dict[str, Any]:
        dur = len(audio) / 16000.0
        t0 = time.perf_counter()
        win = 10 * 16000
        texts = []
        stage_s = {"stem_npu_tail": 0.0, "decode": 0.0}
        n_windows = 0
        for i in range(0, max(1, len(audio)), win):
            seg = audio[i : i + win]
            if len(seg) < win:
                seg = np.pad(seg, (0, win - len(seg)))
            n_windows += 1
            t1 = time.perf_counter()
            enc_out = self._encode_window(seg)
            stage_s["stem_npu_tail"] += time.perf_counter() - t1
            t1 = time.perf_counter()
            if self.ct2 is not None:
                texts.append(self.ct2.decode(enc_out, language=language))
            else:
                import torch
                from transformers.modeling_outputs import BaseModelOutput

                ids = self.hf.generate(
                    encoder_outputs=BaseModelOutput(last_hidden_state=torch.from_numpy(enc_out)),
                    language=language, task="transcribe", max_new_tokens=224,
                )
                texts.append(self.proc.batch_decode(ids, skip_special_tokens=True)[0])
            stage_s["decode"] += time.perf_counter() - t1
        text = " ".join(t for t in texts).strip()
        dt = time.perf_counter() - t0
        return {"text": text, "backend": self.backend, "audio_s": round(dur, 2),
                "windows": n_windows, "s": round(dt, 2), "x_rt": round(dur / max(1e-6, dt), 2),
                "stages": {k: round(v, 3) for k, v in stage_s.items()}}


class HybridTurboEncoder:
    """Zero-PyTorch Whisper-large-v3-turbo v4 encoder for the split `npu-turbo-ct2` backend.

    mel(NumPy) -> stem.onnx -> b00_07.hef(NPU) -> b08_15.hef(NPU) -> tail_b16_19.int8.onnx
    -> tail_b20_31.int8.onnx -> ln_post.onnx. Zero torch/transformers/whisper imports!
    """

    def __init__(
        self,
        hef_a: str | Path = DEFAULT_TURBO_HEF_A,
        hef_b: str | Path = DEFAULT_TURBO_HEF_B,
        ort_dir: str | Path = DEFAULT_TURBO_ORT_DIR,
        device: Optional[UGenDevice] = None,
        **kw,  # noqa: ARG002
    ) -> None:
        import onnxruntime as ort  # noqa: F401  (must precede hailo_platform: DLL init order)
        from faster_whisper.feature_extractor import FeatureExtractor
        from hailo_platform import FormatType

        ort_dir = Path(ort_dir)
        self._fe = FeatureExtractor(feature_size=128, sampling_rate=16000, hop_length=160,
                                    chunk_length=30, n_fft=400)
        self._sess_stem = _ort_session(ort_dir / "stem.onnx")
        t1 = ort_dir / ("tail_b16_19.int8.onnx" if (ort_dir / "tail_b16_19.int8.onnx").exists() else "tail_b16_19.onnx")
        t2 = ort_dir / ("tail_b20_31.int8.onnx" if (ort_dir / "tail_b20_31.int8.onnx").exists() else "tail_b20_31.onnx")
        self._sess_tails = [_ort_session(t1), _ort_session(t2)]
        self._sess_ln = _ort_session(ort_dir / "ln_post.onnx")
        self.device = device or get_device()
        self._stages = []
        for hp in (Path(hef_a), Path(hef_b)):
            if not hp.exists():
                raise FileNotFoundError(f"Turbo encoder chunk HEF not found: {hp}")
            self.device.check_oom_guard(hp)
            im = self.device.vdevice.create_infer_model(str(hp))
            im.input().set_format_type(FormatType.UINT8)
            im.output().set_format_type(FormatType.FLOAT32)
            cm = im.configure()
            self.device.keep(im, cm)
            self.device.note_loaded_hef(hp)
            in_buf = np.zeros(im.input().shape, dtype=np.uint8)
            out_buf = np.empty(im.output().shape, dtype=np.float32)
            qi = im.input().quant_infos[0]
            b = cm.create_bindings(input_buffers={im.input().name: in_buf}, output_buffers={im.output().name: out_buf})
            self.device.keep(b, in_buf, out_buf)
            self._stages.append((cm, b, in_buf, out_buf, float(qi.qp_scale), float(qi.qp_zp)))
        self.backend = "npu-turbo-v4:ort-int8"

    def _encode_window(self, window: np.ndarray) -> np.ndarray:
        mel = self._fe(window)[:128, :1000].astype(np.float32)
        h = self._sess_stem.run(["x0"], {"mel": mel[None]})[0]
        for cm, b, in_buf, out_buf, sc, zp in self._stages:
            q = np.clip(np.round(h / sc + zp), 0, 255).astype(np.uint8)
            np.copyto(in_buf, q.reshape(in_buf.shape))
            cm.run([b], 10000)
            h = out_buf.reshape(1, 500, 1280).copy()
        for s in self._sess_tails:
            h = s.run(["y"], {"x": h})[0]
        return self._sess_ln.run(["y"], {"x": h})[0].astype(np.float32)

    def iter_encode_windows(self, audio: np.ndarray):
        """Yield (enc_out, speech_s) per silence-aware window for pipelined STT decode."""
        from .stt import split_audio_smart

        segs = split_audio_smart(audio, max_sec=10.0)
        if not segs:
            yield self._encode_window(np.zeros(160000, dtype=np.float32)), 0.0
            return
        for seg in segs:
            padded = np.pad(seg, (0, max(0, 160000 - len(seg))))[:160000]
            yield self._encode_window(padded), len(seg) / 16000.0

    def encode_windows(self, audio: np.ndarray) -> tuple[list[np.ndarray], list[float]]:
        encs, speech_s = [], []
        for enc, spk in self.iter_encode_windows(audio):
            encs.append(enc)
            speech_s.append(spk)
        return encs, speech_s


class Ct2DecodeTranscriber:
    """S2: CTranslate2 decoder for PRE-ENCODED Whisper hidden states (the STT-process half
    of the `npu-ct2` and `npu-turbo-ct2` server backends). Lives only in the dedicated STT
    process, which never opens the VDevice — rule 12."""

    def __init__(self, ct2_dir: str | Path = DEFAULT_CT2, **kw) -> None:  # noqa: ARG002
        from .device import is_mock

        self.mock = is_mock()
        self.ct2_dir = Path(ct2_dir)
        self._dec = None
        self.is_turbo = "turbo" in self.ct2_dir.name.lower()
        self.hidden_dim = 1280 if self.is_turbo else 768
        self.rep_penalty = 1.15 if self.is_turbo else 1.0
        self.backend = "npu-turbo-ct2:ct2" if self.is_turbo else "npu-ct2-whisper-small:ct2"

    def _decoder(self):
        if self._dec is None:
            from .stt import CTranslate2WhisperDecoder

            self._dec = CTranslate2WhisperDecoder(self.ct2_dir, compute_type="int8")
        return self._dec

    def warmup(self) -> None:
        if not self.mock:
            self._decoder()

    def decode_windows(self, encs: list, speech_s: list[float], language: str = "fr") -> dict[str, Any]:
        """encs: base64-encoded float32 [1,500,D] hidden states from the NPU worker,
        or ready float32 ndarrays (the V5 zero-copy path resolves descriptors upstream)."""
        import base64
        from .stt import join_windows_dedup

        t0 = time.perf_counter()
        if self.mock:
            text = f"[mock-npu-ct2] {language} {len(encs)} windows"
            return {"text": text, "backend": self.backend, "windows": len(encs),
                    "s": round(time.perf_counter() - t0, 2), "x_rt": None}
        texts = []
        for blob, spk in zip(encs, speech_s):
            if isinstance(blob, np.ndarray):
                arr = np.ascontiguousarray(blob, dtype=np.float32)
            else:
                arr = np.frombuffer(base64.b64decode(blob), dtype=np.float32).copy()
            d = self.hidden_dim if arr.size == 500 * self.hidden_dim else int(arr.size // 500)
            arr = arr.reshape(1, 500, d)
            budget = max(32, min(224, int(spk * 13.0) + 8))
            texts.append(self._decoder().decode(arr, language=language, max_length=budget,
                                               repetition_penalty=self.rep_penalty))
        dt = time.perf_counter() - t0
        return {"text": join_windows_dedup(texts), "backend": self.backend, "windows": len(encs),
                "s": round(dt, 2), "x_rt": None}  # x_rt computed server-side with audio_s


def create_transcriber(backend: Optional[str] = None, **kw) -> Any:
    """Factory. backend: 'mock' | 'host' | 'npu-hybrid' | 'npu-turbo' | 'ct2-decode' | None (auto)."""
    if backend == "mock":
        return MockTranscriber()
    if backend in ("host", "faster-whisper", "fw"):
        return FasterWhisperTranscriber(**kw)
    if backend == "npu-hybrid":
        return HybridWhisperTranscriber(**kw)
    if backend == "npu-turbo":
        return HybridTurboEncoder(**kw)
    if backend == "ct2-decode":
        return Ct2DecodeTranscriber(**kw)
    if backend is None:
        if kw.get("mock") or (kw.get("device") is not None and getattr(kw["device"], "mock", False)):
            return MockTranscriber()
        if DEFAULT_HEF.exists():
            try:
                # auto-selection targets the server's NPU worker: force the torch decoder —
                # the ct2 decoder natively crashes in a process with an open VDevice
                return HybridWhisperTranscriber(decoder="hf", **kw)
            except Exception:  # noqa: BLE001  (missing torch/transformers/HEF: fall back)
                pass
        try:
            import faster_whisper  # noqa: F401
            return FasterWhisperTranscriber(**kw)
        except ImportError:
            return MockTranscriber()
    raise ValueError(f"unknown STT backend: {backend!r} (mock|host|npu-hybrid)")
