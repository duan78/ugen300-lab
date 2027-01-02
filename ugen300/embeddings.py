"""ugen300.embeddings - Zero-PyTorch NPU text embedder using exported NumPy embedding tables.

Supports BOTH BERT (all-MiniLM-L6-v2: pad_id=0, pos_offset=0) and XLM-RoBERTa
(multilingual-e5-small: pad_id=1, pos_offset=2, pad position=1), plus BOTH 2D (1, L, L)
and 4D (1, L, H, L) bounded additive masks (-30.0).
"""
from __future__ import annotations

import collections
import hashlib
import os
import sys
import time
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from .device import UGenDevice, get_device
from .dma import dma_array, quantize_f32_to_u8


def build_attention_mask(
    mask_1d: np.ndarray,
    seq_len: int = 128,
    heads: int = 12,
    pad_val: float = -30.0,
    target_shape: Optional[tuple[int, ...]] = None,
) -> np.ndarray:
    """Build the bounded additive mask (-30.0) for compiled BERT/E5 Hailo-10H HEFs."""
    m = mask_1d.astype(np.float32)[:seq_len]
    m2 = np.where(m[None, :] > 0.5, 0.0, pad_val).astype(np.float32)
    if target_shape is not None and int(np.prod(target_shape)) == seq_len * seq_len:
        return np.broadcast_to(m2, (seq_len, seq_len)).reshape(target_shape)
    out = np.broadcast_to(m2[None, :, None, :], (1, seq_len, heads, seq_len))
    return out.reshape(target_shape) if target_shape is not None else out


def resolve_native_u8(mode: str, platform: str) -> bool:
    """Native-UINT8 embedder I/O gate (2.3). mode: auto|on|off|0|1|true|false.
    auto = ON on EVERY platform since the 2027-01-01 Windows re-test with the fixed async
    callback: minilm u8 async 247.6 vs f32 182.3 chunks/s (+36 %), e5 neutral, cos vs f32
    1.0 on both models, both OS (`embed_native_uint8_ab*.json`). platform kept for
    future per-OS gating; UGEN_EMBED_NATIVE_U8=0 forces the FLOAT32 path."""
    m = str(mode).strip().lower()
    if m in ("on", "1", "true", "yes"):
        return True
    if m in ("off", "0", "false", "no"):
        return False
    return True


def compute_position_ids(
    input_ids: np.ndarray,
    pad_id: int = 0,
    pos_offset: int = 0,
) -> np.ndarray:
    """Compute position IDs matching BERT (0..L-1) or XLM-RoBERTa (offset=2, pad->pad_id)."""
    seq_len = len(input_ids)
    if pos_offset == 0:
        return np.arange(seq_len, dtype=np.int64)
    # RoBERTa/XLM-R: non-pad tokens count starting at padding_idx + 1 (=2), pad tokens stay at pad_id (=1)
    mask = (input_ids != pad_id).astype(np.int64)
    pos = np.cumsum(mask) * mask + pad_id
    return pos


def mean_pool_l2(hidden: np.ndarray, mask_1d: np.ndarray) -> np.ndarray:
    """Mean-pool token representations over valid mask positions and L2-normalize."""
    m = mask_1d.astype(np.float32)
    denom = max(1.0, float(m.sum()))
    pooled = (hidden * m[:, None]).sum(axis=0) / denom
    norm = float(np.linalg.norm(pooled)) + 1e-12
    return (pooled / norm).astype(np.float32)


def export_embedding_tables(model_id: str, out_npz: str | Path, out_tokenizer: Optional[str | Path] = None) -> Path:
    """One-time export of HF BERT/E5/XLM-R static embedding layer weights + metadata to .npz."""
    import torch
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    out_path = Path(out_npz)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cfg = AutoConfig.from_pretrained(model_id)
    tok = AutoTokenizer.from_pretrained(model_id)
    emb = AutoModel.from_pretrained(model_id).eval().embeddings
    pad_id = int(getattr(cfg, "pad_token_id", 0) or 0)
    is_roberta = getattr(cfg, "model_type", "").lower() in ("xlm-roberta", "roberta", "camembert")
    pos_offset = (pad_id + 1) if is_roberta else 0

    with torch.no_grad():
        arrays = {
            "word_embeddings": emb.word_embeddings.weight.cpu().numpy().astype(np.float16),
            "position_embeddings": emb.position_embeddings.weight.cpu().numpy().astype(np.float32),
            "token_type_embeddings": emb.token_type_embeddings.weight.cpu().numpy().astype(np.float32),
            "ln_weight": emb.LayerNorm.weight.cpu().numpy().astype(np.float32),
            "ln_bias": emb.LayerNorm.bias.cpu().numpy().astype(np.float32),
            "ln_eps": np.array([emb.LayerNorm.eps], dtype=np.float32),
            "pad_id": np.array([pad_id], dtype=np.int64),
            "pos_offset": np.array([pos_offset], dtype=np.int64),
        }
    np.savez_compressed(out_path, **arrays)
    if out_tokenizer:
        tok_path = Path(out_tokenizer)
        tok_path.parent.mkdir(parents=True, exist_ok=True)
        tok.backend_tokenizer.save(str(tok_path))
    return out_path


class NpuEmbedder:
    """Pure-NumPy + Hailo-10H transformer body embedder (no torch/transformers at runtime)."""

    def __init__(
        self,
        hef_path: str | Path,
        tables_npz: Optional[str | Path] = None,
        tokenizer_json: Optional[str | Path] = None,
        device: Optional[UGenDevice] = None,
        seq_len: int = 128,
        heads: int = 12,
        dim: int = 384,
        native_u8: str = "auto",
    ) -> None:
        self.hef_path = Path(hef_path).resolve()
        self.device = device or get_device()
        self.mock = self.device.mock
        # resolved BEFORE the mock early-return so the flag is testable without hardware
        # (2.3: auto = ON on Linux / OFF elsewhere, env UGEN_EMBED_NATIVE_U8 overrides)
        self.native_u8 = resolve_native_u8(
            os.environ.get("UGEN_EMBED_NATIVE_U8", str(native_u8)), sys.platform)
        self.seq_len = seq_len
        self.heads = heads
        self.dim = dim
        self.pad_id = 0
        self.pos_offset = 0
        self.load_s = 0.0

        t0 = time.perf_counter()
        if self.mock:
            self.load_s = time.perf_counter() - t0
            return

        if tables_npz is None or not Path(tables_npz).exists():
            raise FileNotFoundError(
                f"Embedding tables not found: {tables_npz}. "
                "Generate once with: ugen300 export-embed <hf-model-id> <out.npz> <tokenizer.json>"
            )
        if tokenizer_json is None or not Path(tokenizer_json).exists():
            raise FileNotFoundError(f"Tokenizer JSON not found: {tokenizer_json}")

        from tokenizers import Tokenizer
        from hailo_platform import FormatType

        data = np.load(str(tables_npz))
        self._word = data["word_embeddings"]  # float16 saves 50% RAM
        self._pos = data["position_embeddings"].astype(np.float32)
        self._type = data["token_type_embeddings"].astype(np.float32)
        self._ln_w = data["ln_weight"].astype(np.float32)
        self._ln_b = data["ln_bias"].astype(np.float32)
        self._ln_eps = float(data["ln_eps"][0])

        # Infer BERT vs XLM-RoBERTa automatically even for older .npz exports without metadata
        if "pad_id" in data and "pos_offset" in data:
            self.pad_id = int(data["pad_id"][0])
            self.pos_offset = int(data["pos_offset"][0])
        elif self._word.shape[0] > 100000 or "e5" in self.hef_path.stem.lower() or "xlm" in self.hef_path.stem.lower():
            self.pad_id = 1
            self.pos_offset = 2

        self._tok = Tokenizer.from_file(str(tokenizer_json))
        self._tok.enable_truncation(max_length=seq_len)
        self._tok.enable_padding(length=seq_len, pad_id=self.pad_id)

        self.device.check_oom_guard(self.hef_path)
        im = self.device.vdevice.create_infer_model(str(self.hef_path))
        # 2.3 (REMAINING_WORKSTREAMS): native UINT8 I/O — measured on BOTH OS with the fixed
        # async callback: minilm u8 async 247.6-247.7 chunks/s vs f32 182.3/169.9 (+36/+46 %),
        # e5 neutral, cos vs f32 = 1.0; NpuEmbedder implementation itself validated on Windows
        # (246.9 vs 183.4, x1.35, cos 1.000000). auto = ON everywhere; UGEN_EMBED_NATIVE_U8=0/1
        # overrides on any platform.
        if self.native_u8:
            self._in_q = {
                i.name: (float(i.quant_infos[0].qp_scale), float(i.quant_infos[0].qp_zp))
                for i in im.inputs
            }
            oq = im.output().quant_infos[0]
            self._out_q = (float(oq.qp_scale), float(oq.qp_zp))
        else:
            for i in im.inputs:
                i.set_format_type(FormatType.FLOAT32)
            im.output().set_format_type(FormatType.FLOAT32)
        cm = im.configure()
        self.device.keep(im, cm)
        self.device.note_loaded_hef(self.hef_path)

        self._im = im
        self._cm = cm
        buf_dtype = np.uint8 if self.native_u8 else np.float32
        self._h_in = [i for i in im.inputs if i.shape[-1] == dim][0]
        self._m_in = [i for i in im.inputs if i.shape[-1] != dim][0]
        self._h_shape = tuple(int(d) for d in self._h_in.shape)
        self._m_shape = tuple(int(d) for d in self._m_in.shape)
        if self.native_u8:
            hs, hz = self._in_q[self._h_in.name]
            ms, mz = self._in_q[self._m_in.name]
            self._h_inv_s = np.float32(1.0 / hs)
            self._h_zp = np.float32(hz)
            self._m_q_valid = np.uint8(np.clip(np.round(0.0 / ms + mz), 0, 255))
            self._m_q_pad = np.uint8(np.clip(np.round(-30.0 / ms + mz), 0, 255))
            self._m_is_2d = int(np.prod(self._m_shape)) == self.seq_len * self.seq_len
        self._h_buf = dma_array(self._h_shape, buf_dtype)
        self._m_buf = dma_array(self._m_shape, buf_dtype)
        self._out_buf = dma_array(tuple(int(d) for d in im.output().shape), buf_dtype)
        self._b = cm.create_bindings(
            input_buffers={self._h_in.name: self._h_buf, self._m_in.name: self._m_buf},
            output_buffers={im.output().name: self._out_buf},
        )
        self.device.keep(self._b, self._h_buf, self._m_buf, self._out_buf)
        self._pool = [(self._b, self._h_buf, self._m_buf, self._out_buf)]
        self.load_s = time.perf_counter() - t0

    def _ensure_pool(self, size: int) -> None:
        if self.mock or len(self._pool) >= size:
            return
        buf_dtype = np.uint8 if self.native_u8 else np.float32
        for _ in range(size - len(self._pool)):
            hb = dma_array(self._h_shape, buf_dtype)
            mb = dma_array(self._m_shape, buf_dtype)
            ob = dma_array(tuple(int(d) for d in self._im.output().shape), buf_dtype)
            b = self._cm.create_bindings(
                input_buffers={self._h_in.name: hb, self._m_in.name: mb},
                output_buffers={self._im.output().name: ob},
            )
            self.device.keep(b, hb, mb, ob)
            self._pool.append((b, hb, mb, ob))

    def _lookup_and_norm(self, input_ids: np.ndarray, type_ids: np.ndarray) -> np.ndarray:
        """P8: reuse a preallocated float32 scratch buffer to avoid per-doc allocations."""
        pos_ids = compute_position_ids(input_ids, pad_id=self.pad_id, pos_offset=self.pos_offset)
        pos_ids = np.clip(pos_ids, 0, self._pos.shape[0] - 1)
        tids_c = np.clip(type_ids, 0, self._type.shape[0] - 1)
        n = len(input_ids)
        buf = getattr(self, "_ln_scratch", None)
        if buf is None or buf.shape != (n, self.dim):
            buf = np.empty((n, self.dim), dtype=np.float32)
            self._ln_scratch = buf
        np.copyto(buf, self._word[input_ids])
        buf += self._pos[pos_ids]
        buf += self._type[tids_c]
        mean = buf.mean(axis=-1, keepdims=True)
        buf -= mean
        var = np.square(buf).mean(axis=-1, keepdims=True)
        buf /= np.sqrt(var + self._ln_eps)
        buf *= self._ln_w
        buf += self._ln_b
        return buf

    def embed_one(self, text: str) -> np.ndarray:
        if self.mock:
            h = hashlib.sha256(text.encode("utf-8")).digest()
            rng = np.random.default_rng(int.from_bytes(h[:8], "little"))
            v = rng.standard_normal(self.dim).astype(np.float32)
            return v / (float(np.linalg.norm(v)) + 1e-12)

        enc = self._tok.encode(text)
        ids = np.array(enc.ids, dtype=np.int64)
        tids = np.array(enc.type_ids, dtype=np.int64)
        mask = np.array(enc.attention_mask, dtype=np.float32)

        emb = self._lookup_and_norm(ids, tids)
        self._fill_inputs(self._h_buf, self._m_buf, emb, mask)
        self._cm.run([self._b], 10000)
        return self._pool_output(self._out_buf, mask)

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        return np.stack([self.embed_one(t) for t in texts], axis=0)

    def embed_async(self, texts: Sequence[str], depth: int = 8, timeout_ms: int = 30000) -> np.ndarray:
        """Embed a batch of texts using sliding-window async NPU execution (zero PyTorch)."""
        n = len(texts)
        if n == 0:
            return np.empty((0, self.dim), dtype=np.float32)
        if self.mock:
            return self.embed(texts)

        d = max(1, min(int(depth), n))
        self._ensure_pool(d)
        encs = self._tok.encode_batch(list(texts))
        results: list[Optional[np.ndarray]] = [None] * n
        q: collections.deque[tuple[int, int, np.ndarray, object]] = collections.deque()
        sub = 0
        done = 0
        job_errors: list[Exception] = []  # run_async reports failures ONLY via completion_info.exception

        def on_done(completion_info=None, **_kw):
            if completion_info is not None and completion_info.exception is not None:
                job_errors.append(completion_info.exception)

        while done < n:
            while sub < n and len(q) < d:
                slot = sub % d
                b, hb, mb, _ = self._pool[slot]
                enc = encs[sub]
                ids = np.array(enc.ids, dtype=np.int64)
                tids = np.array(enc.type_ids, dtype=np.int64)
                mask = np.array(enc.attention_mask, dtype=np.float32)
                emb = self._lookup_and_norm(ids, tids)
                self._fill_inputs(hb, mb, emb, mask)
                self._cm.wait_for_async_ready(timeout_ms=timeout_ms)
                job = self._cm.run_async([b], on_done)
                q.append((sub, slot, mask, job))
                sub += 1
            idx, slot, mask, job = q.popleft()
            job.wait(timeout_ms)
            if job_errors:
                # Drain any remaining in-flight DMA jobs so pool buffers are never written after return
                while q:
                    _, _, _, pending_job = q.popleft()
                    try:
                        pending_job.wait(min(timeout_ms, 5000))
                    except Exception:  # noqa: BLE001
                        pass
                raise RuntimeError(f"async embedding job failed: {job_errors[0]}")
            _, _, _, ob = self._pool[slot]
            results[idx] = self._pool_output(ob, mask)
            done += 1
        return np.stack(results, axis=0)  # type: ignore[arg-type]

    def _fill_inputs(self, hb, mb, emb: np.ndarray, mflat: np.ndarray) -> None:
        """FLOAT32: straight copy. Native UINT8: in-place affine quantize + direct binary
        mask broadcast (avoids allocating a 786 KB float32 mask per text)."""
        if self.native_u8:
            if hasattr(self, "_h_inv_s") and mflat.ndim == 1:
                # P7 (DEEP-AUDIT): one AVX2 pass straight into the bound buffer (13x faster than
                # the 5-pass numpy path, bit-identical); numpy fallback on the stock binding.
                quantize_f32_to_u8(emb, self._h_inv_s, self._h_zp, hb)
                m_row = np.where(mflat[:self.seq_len] > 0.5, self._m_q_valid, self._m_q_pad)
                if self._m_is_2d:
                    mb.reshape(self.seq_len, self.seq_len)[:] = m_row[None, :]
                else:
                    mb.reshape(1, self.seq_len, self.heads, self.seq_len)[:] = m_row[None, None, None, :]
            else:
                hs, hz = self._in_q[self._h_in.name]
                ms, mz = self._in_q[self._m_in.name]
                np.copyto(hb, np.clip(np.round(emb / hs + hz), 0, 255).astype(np.uint8))
                np.copyto(mb, np.clip(np.round(mflat / ms + mz), 0, 255).astype(np.uint8))
        else:
            if mflat.ndim == 1:
                mflat = build_attention_mask(
                    mflat, seq_len=self.seq_len, heads=self.heads, pad_val=-30.0, target_shape=self._m_shape
                )
            np.copyto(hb, emb.reshape(self._h_shape))
            np.copyto(mb, mflat)

    def _pool_output(self, ob: np.ndarray, mask_1d: np.ndarray) -> np.ndarray:
        """Mean-pool over valid tokens, dequantizing AFTER pooling (128x less float work)."""
        if self.native_u8:
            os_, oz = self._out_q
            h = ob.reshape(self.seq_len, self.dim)
            m = mask_1d.astype(np.float32)
            denom = max(1.0, float(m.sum()))
            pooled = ((h.astype(np.float32) * m[:, None]).sum(axis=0) / denom - np.float32(oz)) * np.float32(os_)
            norm = float(np.linalg.norm(pooled)) + 1e-12
            return (pooled / norm).astype(np.float32)
        return mean_pool_l2(ob.reshape(self.seq_len, self.dim), mask_1d)

    def _read_output(self, ob: np.ndarray) -> np.ndarray:
        if self.native_u8:
            os_, oz = self._out_q
            h = (ob.astype(np.float32) - np.float32(oz)) * np.float32(os_)
        else:
            h = ob
        return h.reshape(self.seq_len, self.dim)
