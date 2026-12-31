"""ugen300.embeddings - Zero-PyTorch NPU text embedder using exported NumPy embedding tables.

Eliminates torch/transformers (~1 GB RAM, ~10 s import) at inference time by storing the static
BERT/E5 embedding lookup tables + LayerNorm parameters in a compact `.npz` file and running the
12 transformer layers on the Hailo-10H NPU with the verified 12-head -30.0 additive mask.
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from .device import UGenDevice, get_device


def build_attention_mask(mask_1d: np.ndarray, seq_len: int = 128, heads: int = 12, pad_val: float = -30.0) -> np.ndarray:
    """Build the bounded additive mask (-30.0) expected by compiled BERT/E5 Hailo-10H HEFs."""
    m = mask_1d.astype(np.float32)[:seq_len]
    m2 = np.where(m[None, :] > 0.5, 0.0, pad_val).astype(np.float32)
    return np.broadcast_to(m2[None, :, None, :], (1, seq_len, heads, seq_len))


def mean_pool_l2(hidden: np.ndarray, mask_1d: np.ndarray) -> np.ndarray:
    """Mean-pool token representations over valid mask positions and L2-normalize."""
    m = mask_1d.astype(np.float32)
    denom = max(1.0, float(m.sum()))
    pooled = (hidden * m[:, None]).sum(axis=0) / denom
    norm = float(np.linalg.norm(pooled)) + 1e-12
    return (pooled / norm).astype(np.float32)


def export_embedding_tables(model_id: str, out_npz: str | Path, out_tokenizer: Optional[str | Path] = None) -> Path:
    """One-time export of HF BERT/E5 static embedding layer weights to compact NumPy .npz."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    out_path = Path(out_npz)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    emb = AutoModel.from_pretrained(model_id).eval().embeddings
    with torch.no_grad():
        arrays = {
            "word_embeddings": emb.word_embeddings.weight.cpu().numpy().astype(np.float16),
            "position_embeddings": emb.position_embeddings.weight.cpu().numpy().astype(np.float32),
            "token_type_embeddings": emb.token_type_embeddings.weight.cpu().numpy().astype(np.float32),
            "ln_weight": emb.LayerNorm.weight.cpu().numpy().astype(np.float32),
            "ln_bias": emb.LayerNorm.bias.cpu().numpy().astype(np.float32),
            "ln_eps": np.array([emb.LayerNorm.eps], dtype=np.float32),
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
    ) -> None:
        self.hef_path = Path(hef_path).resolve()
        self.device = device or get_device()
        self.mock = self.device.mock
        self.seq_len = seq_len
        self.heads = heads
        self.dim = dim
        self.load_s = 0.0
        self._pos_ids = np.arange(seq_len, dtype=np.int64)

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

        self._tok = Tokenizer.from_file(str(tokenizer_json))
        self._tok.enable_truncation(max_length=seq_len)
        self._tok.enable_padding(length=seq_len, pad_id=0)

        self.device.check_oom_guard(self.hef_path)
        im = self.device.vdevice.create_infer_model(str(self.hef_path))
        for i in im.inputs:
            i.set_format_type(FormatType.FLOAT32)
        im.output().set_format_type(FormatType.FLOAT32)
        cm = im.configure()
        self.device.keep(im, cm)

        self._im = im
        self._cm = cm
        self._h_in = [i for i in im.inputs if i.shape[-1] == dim][0]
        self._m_in = [i for i in im.inputs if i.shape[-1] != dim][0]
        self._h_shape = tuple(int(d) for d in self._h_in.shape)
        self._m_shape = tuple(int(d) for d in self._m_in.shape)
        self._h_buf = np.empty(self._h_shape, dtype=np.float32)
        self._m_buf = np.empty(self._m_shape, dtype=np.float32)
        self._out_buf = np.empty(tuple(int(d) for d in im.output().shape), dtype=np.float32)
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
        for _ in range(size - len(self._pool)):
            hb = np.empty(self._h_shape, dtype=np.float32)
            mb = np.empty(self._m_shape, dtype=np.float32)
            ob = np.empty(tuple(int(d) for d in self._im.output().shape), dtype=np.float32)
            b = self._cm.create_bindings(
                input_buffers={self._h_in.name: hb, self._m_in.name: mb},
                output_buffers={self._im.output().name: ob},
            )
            self.device.keep(b, hb, mb, ob)
            self._pool.append((b, hb, mb, ob))

    def _lookup_and_norm(self, input_ids: np.ndarray, type_ids: np.ndarray) -> np.ndarray:
        x = (
            self._word[input_ids].astype(np.float32)
            + self._pos[self._pos_ids]
            + self._type[type_ids]
        )
        mean = x.mean(axis=-1, keepdims=True)
        var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
        x = (x - mean) / np.sqrt(var + self._ln_eps)
        return x * self._ln_w + self._ln_b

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
        mflat = build_attention_mask(mask, seq_len=self.seq_len, heads=self.heads, pad_val=-30.0)
        np.copyto(self._h_buf, emb.reshape(self._h_shape))
        np.copyto(self._m_buf, mflat.reshape(self._m_shape))
        self._cm.run([self._b], 10000)
        hidden = self._out_buf.reshape(self.seq_len, self.dim)
        return mean_pool_l2(hidden, mask)

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        return np.stack([self.embed_one(t) for t in texts], axis=0)

    def embed_async(self, texts: Sequence[str], depth: int = 8, timeout_ms: int = 30000) -> np.ndarray:
        """Embed a batch of texts using sliding-window async NPU execution (zero PyTorch)."""
        n = len(texts)
        if n == 0:
            return np.empty((0, self.dim), dtype=np.float32)
        if self.mock:
            return self.embed(texts)
        import collections

        d = max(1, min(int(depth), n))
        self._ensure_pool(d)
        results: list[Optional[np.ndarray]] = [None] * n
        q: collections.deque[tuple[int, int, np.ndarray, object]] = collections.deque()
        sub = 0
        done = 0
        while done < n:
            while sub < n and len(q) < d:
                slot = sub % d
                b, hb, mb, _ = self._pool[slot]
                enc = self._tok.encode(texts[sub])
                ids = np.array(enc.ids, dtype=np.int64)
                tids = np.array(enc.type_ids, dtype=np.int64)
                mask = np.array(enc.attention_mask, dtype=np.float32)
                emb = self._lookup_and_norm(ids, tids)
                mflat = build_attention_mask(mask, seq_len=self.seq_len, heads=self.heads, pad_val=-30.0)
                np.copyto(hb, emb.reshape(self._h_shape))
                np.copyto(mb, mflat.reshape(self._m_shape))
                self._cm.wait_for_async_ready(timeout_ms=timeout_ms)
                job = self._cm.run_async([b], lambda completion_info: None)
                q.append((sub, slot, mask, job))
                sub += 1
            idx, slot, mask, job = q.popleft()
            job.wait(timeout_ms)
            _, _, _, ob = self._pool[slot]
            hidden = ob.reshape(self.seq_len, self.dim)
            results[idx] = mean_pool_l2(hidden, mask)
            done += 1
        return np.stack(results, axis=0)  # type: ignore[arg-type]
