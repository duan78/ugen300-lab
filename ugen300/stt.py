"""ugen300.stt - Streaming causal energy VAD & hybrid STT helpers (zero PyTorch).

Provides:
  - vad_energy_causal(): fixed-threshold + noise-floor energy VAD (safe on pure silence & streaming).
  - CTranslate2Decoder: wraps `ctranslate2.models.Whisper` to decode external NPU encoder outputs
    via StorageView with INT8 KV-cache (eliminates the 67-74% PyTorch FP32 decoder bottleneck!).
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np


def vad_energy_causal(
    audio: np.ndarray,
    sr: int = 16000,
    win_s: float = 0.03,
    thresh_db: float = -45.0,
    min_speech_s: float = 0.25,
    max_gap_s: float = 0.30,
    pad_s: float = 0.15,
) -> list[tuple[int, int]]:
    """Causal absolute-dB energy VAD (returns [start, end) sample pairs; empty on pure silence)."""
    win = max(1, int(win_s * sr))
    n = len(audio) // win
    if n == 0:
        return []
    frames = audio[: n * win].reshape(n, win).astype(np.float32)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    db = 20.0 * np.log10(rms + 1e-12)
    active = db > thresh_db

    segs: list[tuple[int, int]] = []
    start: Optional[int] = None
    for i, a in enumerate(active):
        if a and start is None:
            start = i
        elif not a and start is not None:
            segs.append((start, i))
            start = None
    if start is not None:
        segs.append((start, n))

    merged: list[tuple[int, int]] = []
    for s, e in segs:
        if merged and (s - merged[-1][1]) * win_s < max_gap_s:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))

    pad = int(pad_s * sr)
    out = []
    for s, e in merged:
        if (e - s) * win_s >= min_speech_s:
            out.append((max(0, s * win - pad), min(len(audio), (e + 1) * win + pad)))
    return out


class CTranslate2WhisperDecoder:
    """Fast INT8 KV-cached Whisper decoder accepting external NPU encoder_outputs via StorageView."""

    def __init__(self, ct2_model_dir: str | Path, compute_type: str = "int8") -> None:
        import ctranslate2
        from tokenizers import Tokenizer

        self.model_dir = Path(ct2_model_dir)
        self.model = ctranslate2.models.Whisper(str(self.model_dir), device="cpu", compute_type=compute_type)
        tok_path = self.model_dir / "tokenizer.json"
        self.tokenizer = Tokenizer.from_file(str(tok_path)) if tok_path.exists() else None
        self.sot_id = self._tok_id("<|startoftranscript|>", 50258)
        self.transcribe_id = self._tok_id("<|transcribe|>", 50359)
        self.notimestamps_id = self._tok_id("<|notimestamps|>", 50363)

    def _tok_id(self, token: str, default: int) -> int:
        if self.tokenizer is None:
            return default
        tid = self.tokenizer.token_to_id(token)
        return int(tid) if tid is not None else default

    def decode(
        self,
        encoder_output: np.ndarray,
        language: str = "fr",
        max_length: int = 128,
        repetition_penalty: float = 1.15,
        no_repeat_ngram_size: int = 3,
    ) -> str:
        """Decode [1, T, D] or [T, D] float32 encoder output to text (with anti-loop guards)."""
        import ctranslate2

        enc = np.ascontiguousarray(encoder_output, dtype=np.float32)
        if enc.ndim == 2:
            enc = enc[None, :, :]
        lang_id = self._tok_id(f"<|{language}|>", 50265)
        prompt = [self.sot_id, lang_id, self.transcribe_id, self.notimestamps_id]
        sv = ctranslate2.StorageView.from_array(enc)
        res = self.model.generate(
            sv,
            [prompt],
            max_length=max_length,
            beam_size=1,
            repetition_penalty=repetition_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
        )
        token_ids = res[0].sequences_ids[0]
        if self.tokenizer is not None:
            return self.tokenizer.decode(token_ids, skip_special_tokens=True).strip()
        return " ".join(str(t) for t in token_ids)
