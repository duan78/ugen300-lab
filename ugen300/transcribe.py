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

Language / task semantics (8-C10 / 8-D04, shared via ugen300.stt):
  - language: "auto" (any case), "" or None -> language detection. faster-whisper gets
    language=None, the ct2 prompt omits the <|xx|> language token, native Speech2Text gets
    language=None (firmware auto-detect).
  - task: only "transcribe" / "translate" accepted (validate_task, case-insensitive).
    Whisper `translate` ALWAYS translates INTO ENGLISH regardless of `language`; responses
    still echo the requested source `language` field (mock texts / verbose_json / plain json).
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
from .stt import normalize_language, validate_task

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


def _load_hf_body(hf_root: Path = ROOT / "custom_models" / "whisper_fr_finetune"):
    """8-N04: import export_whisper_small_chunks.Body with an explicit error.

    The module only exists under custom_models/whisper_fr_finetune/ (it is NOT packaged);
    reached ONLY when the npu-hybrid hf decoder is actually constructed, and raises an
    ImportError naming the expected path instead of a bare ModuleNotFoundError.
    """
    try:
        from export_whisper_small_chunks import Body  # type: ignore
    except ImportError as e:
        raise ImportError(
            f"export_whisper_small_chunks (Body) not found: expected "
            f"{Path(hf_root) / 'export_whisper_small_chunks.py'} (repo: "
            "custom_models/whisper_fr_finetune/). Build the export or use --stt-backend host "
            "/ prefer_ort=True, which do not need it."
        ) from e
    return Body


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
        resampler = av.AudioResampler(format="fltp", layout="mono", rate=target_sr)
        frames = []
        for frame in container.decode(audio=0):
            for rframe in resampler.resample(frame):
                arr = np.asarray(rframe.to_ndarray(), dtype=np.float32).reshape(-1)
                if arr.size:
                    frames.append(arr)
        # Flush resampler tail
        for rframe in resampler.resample(None):
            arr = np.asarray(rframe.to_ndarray(), dtype=np.float32).reshape(-1)
            if arr.size:
                frames.append(arr)
        if not frames:
            raise ValueError("no audio frames decoded")
        mono = np.concatenate(frames)
    mono = np.nan_to_num(mono.astype(np.float32, copy=False), nan=0.0, posinf=1.0, neginf=-1.0)
    return np.clip(mono, -1.0, 1.0)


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
    """Float32 resampling with anti-aliasing decimation for common 2x/3x ratios (O5)."""
    if sr == target_sr or len(x) == 0:
        return x.astype(np.float32, copy=False)
    xf = x.astype(np.float32, copy=False)
    # Anti-aliasing boxcar decimation for exact 2x (32k->16k) and 3x (48k->16k)
    if sr == target_sr * 2:
        n = (len(xf) // 2) * 2
        return xf[:n].reshape(-1, 2).mean(axis=1).astype(np.float32)
    if sr == target_sr * 3:
        n = (len(xf) // 3) * 3
        return xf[:n].reshape(-1, 3).mean(axis=1).astype(np.float32)
    n_out = int(round(len(xf) * target_sr / sr))
    pos = np.linspace(0.0, float(len(xf) - 1), n_out, dtype=np.float32)
    i0 = np.floor(pos).astype(np.int32)
    i1 = np.minimum(i0 + 1, len(xf) - 1)
    frac = pos - i0
    return (xf[i0] * (1.0 - frac) + xf[i1] * frac).astype(np.float32)


class MockTranscriber:
    """Deterministic stub for MOCKUGEN CI runs."""

    def __init__(self, **kw) -> None:  # noqa: ARG002
        self.backend = "mock"

    def transcribe(self, audio: np.ndarray, language: str = "fr", task: str = "transcribe") -> dict[str, Any]:
        """Mock echo: the text echoes the source `language`; `task` is validated (8-C10)."""
        dur = len(audio) / 16000.0
        task_name = validate_task(task)
        return {"text": f"[mock-transcriber] {language} {dur:.1f}s" + (" [translate]" if task_name == "translate" else ""),
                "backend": "mock", "task": task_name, "audio_s": round(dur, 2), "x_rt": None}


class FasterWhisperTranscriber:
    """faster-whisper (CT2) INT8 on host CPU — the measured best host fallback."""

    def __init__(self, model: str | Path = DEFAULT_CT2, compute_type: str = "int8", **kw) -> None:  # noqa: ARG002
        from faster_whisper import WhisperModel

        path = str(model)
        if not Path(path).exists() and not Path(path).is_dir():
            pass  # bare HF id ("small", "large-v3-turbo"): faster-whisper resolves it
        self.model = WhisperModel(path, device="cpu", compute_type=compute_type)
        self.backend = f"faster-whisper:{Path(path).name or path}"

    def transcribe(self, audio: np.ndarray, language: str = "fr", task: str = "transcribe") -> dict[str, Any]:
        """Host fallback. 8-D04: language "auto"/""/None -> language=None (faster-whisper
        detection; "auto" used to raise ValueError: 'auto' is not a valid language code).
        task="translate" always decodes into English regardless of `language` (see module doc)."""
        dur = len(audio) / 16000.0
        t0 = time.perf_counter()
        task_name = validate_task(task)
        segments, _info = self.model.transcribe(audio, language=normalize_language(language), task=task_name, vad_filter=False)
        seg_list = [
            {"start_sec": round(float(s.start), 3), "end_sec": round(float(s.end), 3), "text": s.text.strip()}
            for s in segments
        ]
        text = " ".join(s["text"] for s in seg_list if s["text"]).strip()
        dt = time.perf_counter() - t0
        return {"text": text, "segments": seg_list, "task": task_name, "backend": self.backend,
                "audio_s": round(dur, 2), "s": round(dt, 2), "x_rt": round(dur / max(1e-6, dt), 2)}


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
        from .dma import dma_array, quantize_f32_to_u8
        self._q_u8 = quantize_f32_to_u8
        self._in_buf = dma_array(im.input().shape, np.uint8)
        self._out_buf = dma_array(im.output().shape, np.float32)
        qi = im.input().quant_infos[0]
        self._in_scale, self._in_zp = float(qi.qp_scale), float(qi.qp_zp)
        self._in_inv_scale = float(1.0 / self._in_scale)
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
            Body = _load_hf_body()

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
            self._q_u8(np.ascontiguousarray(x0, np.float32), self._in_inv_scale, self._in_zp, self._in_buf)
            self._cm.run([self._b], 10000)
            x6 = self._out_buf.reshape(1, 500, 768).copy()
            return self._sess_tail.run(["y"], {"x": x6})[0].astype(np.float32)
        torch, F = self._torch, self._F
        mel = self.proc.feature_extractor(window, sampling_rate=16000, return_tensors="pt").input_features[0]
        h = F.gelu(self._enc.conv1(mel.unsqueeze(0)))
        h = F.gelu(self._enc.conv2(h))
        x0 = (h.squeeze(0).permute(1, 0)[:500] + self._enc.embed_positions.weight[:500]).numpy()
        self._q_u8(np.ascontiguousarray(x0, np.float32), self._in_inv_scale, self._in_zp, self._in_buf)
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

    def transcribe(self, audio: np.ndarray, language: str = "fr", task: str = "transcribe") -> dict[str, Any]:
        """Hybrid NPU+host STT. 8-C10: language "auto"/""/None -> detection (no <|xx|> token on
        ct2, `language=` kwarg omitted on hf.generate); task validated, lowercased for hf.generate
        — "translate" always decodes into English regardless of `language` (module doc)."""
        from .stt import join_windows_dedup, split_audio_smart

        dur = len(audio) / 16000.0
        t0 = time.perf_counter()
        task_name = validate_task(task)
        lang = normalize_language(language)
        segs = split_audio_smart(audio, max_sec=10.0) or [np.zeros(160000, dtype=np.float32)]
        texts = []
        stage_s = {"stem_npu_tail": 0.0, "decode": 0.0}
        for seg in segs:
            spk = len(seg) / 16000.0
            padded = np.pad(seg, (0, max(0, 160000 - len(seg))))[:160000]
            t1 = time.perf_counter()
            enc_out = self._encode_window(padded)
            stage_s["stem_npu_tail"] += time.perf_counter() - t1
            t1 = time.perf_counter()
            if self.ct2 is not None:
                budget = max(32, min(224, int(spk * 13.0) + 8))
                texts.append(self.ct2.decode(enc_out, language=lang, max_length=budget, task=task_name))
            else:
                import torch
                from transformers.modeling_outputs import BaseModelOutput

                gen_kw: dict[str, Any] = {
                    "encoder_outputs": BaseModelOutput(last_hidden_state=torch.from_numpy(enc_out)),
                    "task": task_name, "max_new_tokens": 224,
                }
                if lang is not None:
                    gen_kw["language"] = lang
                ids = self.hf.generate(**gen_kw)
                texts.append(self.proc.batch_decode(ids, skip_special_tokens=True)[0])
            stage_s["decode"] += time.perf_counter() - t1
        text = join_windows_dedup(texts)
        dt = time.perf_counter() - t0
        return {"text": text, "backend": self.backend, "audio_s": round(dur, 2),
                "windows": len(segs), "s": round(dt, 2), "x_rt": round(dur / max(1e-6, dt), 2),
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
            from .dma import dma_array, quantize_f32_to_u8
            self._q_u8 = quantize_f32_to_u8
            in_buf = dma_array(im.input().shape, np.uint8)
            out_buf = dma_array(im.output().shape, np.float32)
            qi = im.input().quant_infos[0]
            b = cm.create_bindings(input_buffers={im.input().name: in_buf}, output_buffers={im.output().name: out_buf})
            self.device.keep(b, in_buf, out_buf)
            self._stages.append((cm, b, in_buf, out_buf, float(1.0 / qi.qp_scale), float(qi.qp_zp)))
        self.backend = "npu-turbo-v4:ort-int8"

    def _encode_window(self, window: np.ndarray) -> np.ndarray:
        mel = self._fe(window)[:128, :1000].astype(np.float32)
        h = self._sess_stem.run(["x0"], {"mel": mel[None]})[0]
        for cm, b, in_buf, out_buf, inv_sc, zp in self._stages:
            self._q_u8(np.ascontiguousarray(h, np.float32), inv_sc, zp, in_buf)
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

    def decode_windows(self, encs: list, speech_s: list[float], language: str = "fr", task: str = "transcribe") -> dict[str, Any]:
        """encs: base64-encoded float32 [1,500,D] hidden states from the NPU worker,
        or ready float32 ndarrays (the V5 zero-copy path resolves descriptors upstream).
        8-C10: task validated (transcribe|translate); language "auto"/""/None -> no <|xx|>
        token; "translate" always decodes into English regardless of `language`."""
        import base64
        from .stt import join_windows_dedup

        task = validate_task(task)
        lang = normalize_language(language)
        t0 = time.perf_counter()
        if self.mock:
            text = f"[mock-npu-ct2] {language} {task} {len(encs)} windows"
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
            texts.append(self._decoder().decode(arr, language=lang, max_length=budget,
                                               repetition_penalty=self.rep_penalty, task=task))
        dt = time.perf_counter() - t0
        return {"text": join_windows_dedup(texts), "backend": self.backend, "windows": len(encs),
                "s": round(dt, 2), "x_rt": None}  # x_rt computed server-side with audio_s


def format_srt_timestamp(seconds: float) -> str:
    ms = max(0, int(round(seconds * 1000.0)))
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def format_subtitles(segments: list[dict[str, Any]], fmt: str = "srt") -> str:
    """Format timestamped STT segments as SRT or WebVTT (F3)."""
    sep = "." if fmt.lower() == "vtt" else ","
    lines = ["WEBVTT", ""] if fmt.lower() == "vtt" else []
    for i, seg in enumerate(segments, start=1):
        st = format_srt_timestamp(float(seg.get("start_sec", 0.0))).replace(",", sep)
        en = format_srt_timestamp(float(seg.get("end_sec", 0.0))).replace(",", sep)
        txt = str(seg.get("text", "")).strip()
        if fmt.lower() != "vtt":
            lines.append(str(i))
        lines.append(f"{st} --> {en}")
        lines.append(txt)
        lines.append("")
    return "\n".join(lines).strip() + "\n"


class NativeSpeech2TextTranscriber:
    """F3: 100 % on-NPU Whisper via HailoRT 5.5.0 genai.Speech2Text (Tiny/Base/Small/Medium.hef).

    Runs with zero CPU ORT/CT2 compute, coexists with a resident LLM on the same VDevice, and
    returns native per-segment timestamps (SRT / WebVTT / verbose_json).
    """

    def __init__(
        self,
        hef_path: Optional[str | Path] = None,
        device: Optional[UGenDevice] = None,
        **kw,  # noqa: ARG002
    ) -> None:
        self.device = device or get_device()
        self.mock = self.device.mock
        if hef_path is None:
            for cand in ("Whisper-Small.hef", "Whisper-Medium.hef", "Whisper-Base.hef", "Whisper-Tiny.hef"):
                p = ROOT / "models" / "genai" / cand
                if p.exists():
                    hef_path = p
                    break
        if hef_path is None and not self.mock:
            raise FileNotFoundError("No Whisper-*.hef found under models/genai/ for npu-genai backend")
        self.hef_path = Path(hef_path) if hef_path is not None else Path("mock-whisper.hef")
        self.backend = f"npu-genai:{self.hef_path.stem}"
        if self.mock:
            self._s2t = None
            return
        from hailo_platform.genai import Speech2Text

        self.device.check_oom_guard(self.hef_path)
        self._s2t = Speech2Text(self.device.vdevice, str(self.hef_path))
        self.device.keep(self._s2t)
        self.device.note_loaded_hef(self.hef_path)

    def transcribe(self, audio: np.ndarray, language: str = "fr", task: str = "transcribe") -> dict[str, Any]:
        """Native on-NPU Speech2Text. 8-C10: task validated; language "auto"/""/None -> the
        firmware detects the language (generate_all_segments(language=None)). Whisper
        `translate` semantics: output is always English regardless of `language`."""
        dur = len(audio) / 16000.0
        t0 = time.perf_counter()
        task_name = validate_task(task)
        lang = normalize_language(language)
        if self.mock:
            label = "translate" if task_name == "translate" else (lang or "auto")
            segs = [{"start_sec": 0.0, "end_sec": round(dur, 2), "text": f"[mock-npu-genai] {label}"}]
            return {"text": segs[0]["text"], "segments": segs, "backend": self.backend,
                    "task": task_name, "audio_s": round(dur, 2), "s": 0.0, "x_rt": None}
        from hailo_platform.genai import Speech2TextTask

        s2t_task = Speech2TextTask.TRANSLATE if task_name == "translate" else Speech2TextTask.TRANSCRIBE
        pcm = np.nan_to_num(np.ascontiguousarray(audio, dtype=np.float32), nan=0.0, posinf=1.0, neginf=-1.0)
        pcm = np.clip(pcm, -1.0, 1.0)
        if pcm.size == 0:
            return {"text": "", "segments": [], "backend": self.backend,
                    "task": task_name, "audio_s": 0.0, "s": 0.0, "x_rt": None}
        seg_infos = self._s2t.generate_all_segments(pcm, task=s2t_task, language=lang)
        segments = [
            {
                "start_sec": round(float(s.start_sec), 3),
                "end_sec": round(float(s.end_sec), 3),
                "text": str(s.text).strip(),
            }
            for s in seg_infos
        ]
        text = " ".join(s["text"] for s in segments if s["text"]).strip()
        dt = time.perf_counter() - t0
        return {
            "text": text,
            "segments": segments,
            "backend": self.backend,
            "task": task_name,
            "audio_s": round(dur, 2),
            "s": round(dt, 3),
            "x_rt": round(dur / max(1e-6, dt), 2),
        }


def create_transcriber(backend: Optional[str] = None, **kw) -> Any:
    """Factory. backend: 'mock' | 'host' | 'npu-hybrid' | 'npu-turbo' | 'npu-genai' | 'ct2-decode' | None (auto)."""
    if backend == "mock":
        return MockTranscriber()
    if backend in ("host", "faster-whisper", "fw"):
        return FasterWhisperTranscriber(**kw)
    if backend == "npu-hybrid":
        return HybridWhisperTranscriber(**kw)
    if backend == "npu-turbo":
        return HybridTurboEncoder(**kw)
    if backend == "npu-genai":
        return NativeSpeech2TextTranscriber(**kw)
    if backend == "ct2-decode":
        return Ct2DecodeTranscriber(**kw)
    if backend is None:
        from .device import is_mock
        if is_mock() or kw.get("mock") or (kw.get("device") is not None and getattr(kw["device"], "mock", False)):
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
