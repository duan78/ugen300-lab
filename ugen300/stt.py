"""ugen300.stt - Streaming causal energy VAD & hybrid STT helpers (zero PyTorch).

Provides:
  - normalize_language() / validate_task(): 8-C10 request normalization shared by every STT
    decoder ("auto"/empty -> language detection, no <|xx|> token; task transcribe|translate).
  - vad_energy_causal(): fixed-threshold + noise-floor energy VAD (safe on pure silence & streaming).
  - CTranslate2Decoder: wraps `ctranslate2.models.Whisper` to decode external NPU encoder outputs
    via StorageView with INT8 KV-cache (eliminates the 67-74% PyTorch FP32 decoder bottleneck!).
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional
import os
import re
import unicodedata

import numpy as np


def split_audio_smart(
    audio: np.ndarray,
    sr: int = 16000,
    max_sec: float = 10.0,
    min_sec: float = 6.0,
) -> list[np.ndarray]:
    """Pure-NumPy silence-aware chunker: splits into <=max_sec chunks on lowest RMS pause."""
    if max_sec <= 0:
        raise ValueError(f"max_sec must be > 0, got {max_sec}")
    max_n = max(1, int(max_sec * sr))
    min_n = max(0, min(max_n, int(min_sec * sr)))
    win = max(1, int(0.05 * sr))
    chunks: list[np.ndarray] = []
    pos = 0
    total = len(audio)
    if total == 0:
        return []
    while pos < total:
        if total - pos <= max_n:
            seg = audio[pos:total]
            if len(seg) >= int(0.15 * sr) or not chunks:
                chunks.append(seg)
            break
        best_cut = pos + max_n
        span_start = pos + min_n
        n_wins = (pos + max_n - win - span_start) // win + 1
        if n_wins > 0:
            block = np.asarray(audio[span_start : span_start + n_wins * win], dtype=np.float32).reshape(n_wins, win)
            energies = np.mean(block * block, axis=1)
            best_i = int(np.argmin(energies))
            best_cut = span_start + best_i * win + win // 2
        chunks.append(audio[pos:best_cut])
        pos = best_cut
    return chunks


def _norm_word(w: str) -> str:
    """Fold case, accents, punctuation and simple trailing Latin plural 's' for dedup (Unicode-safe, S-09)."""
    s = unicodedata.normalize("NFKD", w.lower())
    s = "".join(ch for ch in s if not unicodedata.combining(ch) and ch.isalnum())
    if len(s) > 3 and s.endswith("s") and not s.endswith("ss") and s.isascii():
        s = s[:-1]
    return s


def _dedup_consecutive_ngrams(words: list[str], min_n: int = 3, max_n: int = 12) -> list[str]:
    """Remove immediate fuzzy-duplicate consecutive clauses (ignores empty punct tokens, 6-C10)."""
    if len(words) < 2 * min_n:
        return words
    norm = [_norm_word(w) for w in words]
    # Build stream of non-empty normalized tokens with their original indices
    out: list[str] = []
    out_n: list[str] = []
    i = 0
    L = len(words)
    while i < L:
        if not norm[i]:
            out.append(words[i])
            i += 1
            continue
        # Collect up to max_n non-empty normalized tokens starting at i
        cand_n: list[str] = []
        j = i
        while j < L and len(cand_n) < max_n:
            if norm[j]:
                cand_n.append(norm[j])
            j += 1
        skipped = False
        for n in range(min(len(cand_n), len(out_n)), min_n - 1, -1):
            if out_n[-n:] == cand_n[:n]:
                # Advance i past the n-th non-empty token
                seen = 0
                k = i
                while k < L and seen < n:
                    if norm[k]:
                        seen += 1
                    k += 1
                i = k
                skipped = True
                break
        if not skipped:
            out.append(words[i])
            out_n.append(norm[i])
            i += 1
    return out


def join_windows_dedup(texts: list[str], max_words: int = 14, min_overlap: int = 2) -> str:
    """Join per-window transcripts dropping fuzzy cross-window and consecutive repeats (6-C10)."""
    words: list[str] = []
    words_n: list[str] = []
    for t in texts:
        w = t.split()
        if not w:
            continue
        wn = [_norm_word(x) for x in w]
        wn_nz = [x for x in wn if x]
        if words and wn_nz:
            best_nz = 0
            for n in range(min(max_words, len(words_n), len(wn_nz)), min_overlap - 1, -1):
                if words_n[-n:] == wn_nz[:n]:
                    best_nz = n
                    break
            if best_nz > 0:
                seen = 0
                cut = 0
                while cut < len(w) and seen < best_nz:
                    if wn[cut]:
                        seen += 1
                    cut += 1
                w = w[cut:]
                wn_nz = wn_nz[best_nz:]
        words.extend(w)
        words_n.extend(wn_nz)
    return " ".join(_dedup_consecutive_ngrams(words, min_n=3, max_n=max_words))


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


def normalize_language(language: Optional[str]) -> Optional[str]:
    """8-C10: normalize a requested STT language.

    None / "" / "auto" (any case) -> None (language detection: faster-whisper language=None,
    no <|xx|> token on ct2, firmware auto-detect on native Speech2Text). Anything else is
    returned stripped and lowercase ("fr", "en", "zh" two-letter codes as is).
    """
    if language is None:
        return None
    lang = str(language).strip()
    if not lang or lang.lower() == "auto":
        return None
    return lang.lower()


def validate_task(task: str) -> str:
    """8-C10: accept only 'transcribe' / 'translate' (case-insensitive), else ValueError.

    The returned task is lowercase, ready for the decoders (hf.generate, ct2, Speech2Text).
    Note: Whisper `translate` always decodes INTO ENGLISH regardless of the language.
    """
    t = str(task or "").strip().lower()
    if t not in ("transcribe", "translate"):
        raise ValueError(f"unsupported task {task!r}: expected 'transcribe' or 'translate'")
    return t


class CTranslate2WhisperDecoder:
    """Fast INT8 KV-cached Whisper decoder accepting external NPU encoder_outputs via StorageView."""

    def __init__(self, ct2_model_dir: str | Path, compute_type: str = "int8") -> None:
        import ctranslate2
        from tokenizers import Tokenizer

        self.model_dir = Path(ct2_model_dir)
        # UGEN_CT2_THREADS: explicit intra threads; 0 (default) = library default, which
        # bench_host_stt_threads.json shows is already optimal on Windows (explicit values lose)
        threads = 0
        try:
            threads = max(0, int(os.environ.get("UGEN_CT2_THREADS", "0")))
        except ValueError:
            pass
        kwargs = {"intra_threads": threads, "inter_threads": 1} if threads > 0 else {}
        self.model = ctranslate2.models.Whisper(str(self.model_dir), device="cpu",
                                                compute_type=compute_type, **kwargs)
        tok_path = self.model_dir / "tokenizer.json"
        self.tokenizer = Tokenizer.from_file(str(tok_path)) if tok_path.exists() else None
        self.sot_id = self._tok_id("<|startoftranscript|>", 50258)
        self.translate_id = self._tok_id("<|translate|>", 50358)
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
        task: str = "transcribe",
    ) -> str:
        """Decode [1, T, D] or [T, D] float32 encoder output to text (with anti-loop guards).

        8-D04: language ""/"auto"/None -> NO <|xx|> language token in the prompt (Whisper
        detects the language itself) instead of forcing a `<|auto|>` id; task "translate"
        always decodes into English regardless of the language.
        """
        import ctranslate2

        enc = np.ascontiguousarray(encoder_output, dtype=np.float32)
        if enc.ndim == 2:
            enc = enc[None, :, :]
        lang = normalize_language(language)
        task_id = self.translate_id if task == "translate" else self.transcribe_id
        prompt = [self.sot_id]
        if lang is not None:
            prompt.append(self._tok_id(f"<|{lang}|>", 50265))
        prompt += [task_id, self.notimestamps_id]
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
