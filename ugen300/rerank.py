"""ugen300.rerank - Zero-PyTorch-capable Cross-encoder reranker on the NPU (E6: /v1/rerank).

ms-marco MiniLM-L6 cross-encoder: token/pair embeddings (lookup + LayerNorm) on the host,
transformer body on the NPU (ms_marco_reranker.hef), score = classification logit of [CLS].
Uses exported NumPy `.npz` tables + `tokenizers` (zero PyTorch!) when available under
custom_models/embed_tables/ms_marco_reranker_{tables.npz,tokenizer.json}, falling back to
torch/transformers otherwise.
"""
from __future__ import annotations

import collections
import os
from pathlib import Path
from typing import Optional

import numpy as np

from .device import ROOT
from .dma import dma_array, quantize_f32_to_u8

DEFAULT_HEF = ("custom_models/_downloads/ms_marco_reranker/build/"
               "ms_marco_reranker.hef")
BATCHED_HEF = ("custom_models/_downloads/ms_marco_reranker/build/"
               "ms_marco_reranker_b8.hef")
DEFAULT_TABLES = ROOT / "custom_models" / "embed_tables" / "ms_marco_reranker_tables.npz"
DEFAULT_TOKENIZER = ROOT / "custom_models" / "embed_tables" / "ms_marco_reranker_tokenizer.json"
DEFAULT_MODEL_ID = "cross-encoder/ms-marco-MiniLM-L-6-v2"
MAX_LEN = 128
HEADS = 12
BATCH = 8


def resolve_rerank_hef(root: Path = ROOT) -> tuple[Path, int]:
    """(hef_path, batch) for the reranker: the batch-8 HEF when present, the base one otherwise.

    Env override UGEN_RERANK_BATCH: "0" forces the base HEF, "1" requires the batched one.
    """
    base = root / DEFAULT_HEF
    b8 = root / BATCHED_HEF
    env = os.environ.get("UGEN_RERANK_BATCH")
    if env == "0":
        return base, 1
    if env == "1":
        return b8, BATCH
    if b8.exists():
        return b8, BATCH
    return base, 1


def export_reranker_tables(
    model_id: str = DEFAULT_MODEL_ID,
    out_npz: Path | str = DEFAULT_TABLES,
    out_tokenizer: Path | str = DEFAULT_TOKENIZER,
) -> Path:
    """One-time export of HF cross-encoder static embedding tables to compact .npz."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    out_path = Path(out_npz)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    hf = AutoModelForSequenceClassification.from_pretrained(model_id).eval()
    emb = hf.bert.embeddings
    with torch.no_grad():
        np.savez_compressed(
            out_path,
            word_embeddings=emb.word_embeddings.weight.cpu().numpy().astype(np.float16),
            position_embeddings=emb.position_embeddings.weight.cpu().numpy().astype(np.float32),
            token_type_embeddings=emb.token_type_embeddings.weight.cpu().numpy().astype(np.float32),
            ln_weight=emb.LayerNorm.weight.cpu().numpy().astype(np.float32),
            ln_bias=emb.LayerNorm.bias.cpu().numpy().astype(np.float32),
            ln_eps=np.array([emb.LayerNorm.eps], dtype=np.float32),
        )
    tok_path = Path(out_tokenizer)
    tok_path.parent.mkdir(parents=True, exist_ok=True)
    tok.backend_tokenizer.save(str(tok_path))
    return out_path


class NpuReranker:
    def __init__(
        self,
        hef_path: Path | str | None = None,
        model_id: str = DEFAULT_MODEL_ID,
        device=None,
        tables_npz: Path | str = DEFAULT_TABLES,
        tokenizer_json: Path | str = DEFAULT_TOKENIZER,
        batched: str = "auto",
        native_u8: str = "auto",
    ) -> None:
        self.mock = device is not None and getattr(device, "mock", False)
        self.zero_pt = False
        self.batch = 1
        self.hef_name = "ms_marco_reranker"
        env_u8 = os.environ.get("UGEN_RERANK_NATIVE_U8", str(native_u8)).strip().lower()
        self.native_u8 = env_u8 not in ("off", "0", "false", "no")
        if self.mock:
            return  # CI stub: no tokenizer/HF download, no VDevice

        if hef_path is None:
            hef_path, self.batch = resolve_rerank_hef()
        else:
            hef_path = Path(hef_path)
            self.batch = BATCH if "b8" in Path(hef_path).stem else 1
        self.hef_path = Path(hef_path)
        self.hef_name = self.hef_path.stem
        self._cm = None
        if not self.hef_path.exists():
            self.mock = True
            return

        tp, kp = Path(tables_npz), Path(tokenizer_json)
        if tp.exists() and kp.exists():
            from tokenizers import Tokenizer

            z = np.load(tp)
            self._w_emb = z["word_embeddings"].astype(np.float16)  # float16 halves RAM (-23.5 MB)
            self._p_emb = z["position_embeddings"].astype(np.float32)
            self._t_emb = z["token_type_embeddings"].astype(np.float32)
            self._ln_w = z["ln_weight"].astype(np.float32)
            self._ln_b = z["ln_bias"].astype(np.float32)
            self._ln_eps = float(z["ln_eps"][0])
            self._ftok = Tokenizer.from_file(str(kp))
            self._ftok.enable_padding(pad_id=0, pad_token="[PAD]", length=MAX_LEN)
            self._ftok.enable_truncation(max_length=MAX_LEN)
            self.zero_pt = True
        else:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            self.tok = AutoTokenizer.from_pretrained(model_id)
            hf = AutoModelForSequenceClassification.from_pretrained(model_id).eval()
            self.emb = hf.bert.embeddings

        from hailo_platform import FormatType

        self.device = device
        device.check_oom_guard(self.hef_path)
        vd = device.vdevice
        m = vd.create_infer_model(str(self.hef_path))
        if self.native_u8:
            self._in_q = {
                i.name: (float(i.quant_infos[0].qp_scale), float(i.quant_infos[0].qp_zp))
                for i in m.inputs
            }
            oq = m.output().quant_infos[0]
            self._out_q = (float(oq.qp_scale), float(oq.qp_zp))
        else:
            for i in m.inputs:
                i.set_format_type(FormatType.FLOAT32)
            m.output().set_format_type(FormatType.FLOAT32)
        self.cm = m.configure()
        device.keep(m, self.cm)
        device.note_loaded_hef(self.hef_path)
        self.m = m
        self.h_in = [i for i in m.inputs if i.shape[-1] == 384][0]
        self.m_in = [i for i in m.inputs if i.shape[-1] != 384][0]
        buf_dt = np.uint8 if self.native_u8 else np.float32
        if self.native_u8:
            hs, hz = self._in_q[self.h_in.name]
            ms, mz = self._in_q[self.m_in.name]
            self._h_inv_s = np.float32(1.0 / hs)
            self._h_zp = np.float32(hz)
            self._m_q_valid = np.uint8(np.clip(np.round(0.0 / ms + mz), 0, 255))
            self._m_q_pad = np.uint8(np.clip(np.round(-30.0 / ms + mz), 0, 255))
        self._h_buf = dma_array(tuple(int(d) for d in self.h_in.shape), buf_dt)
        self._m_buf = dma_array(tuple(int(d) for d in self.m_in.shape), buf_dt)
        self.out = dma_array(m.output().shape, buf_dt)
        self.b = self.cm.create_bindings(
            input_buffers={self.h_in.name: self._h_buf, self.m_in.name: self._m_buf},
            output_buffers={m.output().name: self.out},
        )
        device.keep(self.b, self._h_buf, self._m_buf, self.out)
        self._pool: list[tuple[object, np.ndarray, np.ndarray, np.ndarray]] = [
            (self.b, self._h_buf, self._m_buf, self.out)
        ]

    def _ensure_pool(self, size: int) -> None:
        if self.mock or len(self._pool) >= size:
            return
        buf_dt = np.uint8 if self.native_u8 else np.float32
        h_sh = tuple(int(d) for d in self.h_in.shape)
        m_sh = tuple(int(d) for d in self.m_in.shape)
        o_sh = tuple(int(d) for d in self.m.output().shape)
        for _ in range(size - len(self._pool)):
            hb = dma_array(h_sh, buf_dt)
            mb = dma_array(m_sh, buf_dt)
            ob = dma_array(o_sh, buf_dt)
            b = self.cm.create_bindings(
                input_buffers={self.h_in.name: hb, self.m_in.name: mb},
                output_buffers={self.m.output().name: ob},
            )
            self.device.keep(b, hb, mb, ob)
            self._pool.append((b, hb, mb, ob))

    def _fill_pair(self, hb: np.ndarray, mb: np.ndarray, e: np.ndarray, m1: np.ndarray) -> None:
        if self.native_u8:
            # P7 (DEEP-AUDIT): one AVX2 pass straight into the bound buffer (bit-identical to the
            # 6-pass numpy path it replaces); numpy fallback on the stock binding.
            quantize_f32_to_u8(e, self._h_inv_s, self._h_zp, hb)
            m_row = np.where(m1[:MAX_LEN] > 0.5, self._m_q_valid, self._m_q_pad)
            mb.reshape(1, MAX_LEN, HEADS, MAX_LEN)[:] = m_row[None, None, None, :]
        else:
            m2 = np.where(m1[None, :] > 0.5, 0.0, -30.0).astype(np.float32)
            mflat = np.broadcast_to(m2[None, :, None, :], (1, MAX_LEN, HEADS, MAX_LEN))
            np.copyto(hb, e.reshape(hb.shape))
            np.copyto(mb, mflat.reshape(mb.shape))

    def _read_score(self, ob: np.ndarray) -> float:
        v = float(ob.reshape(-1)[0])
        if self.native_u8:
            os_, oz = self._out_q
            return (v - oz) * os_
        return v

    def _features(self, q: str, p: str) -> tuple[np.ndarray, np.ndarray]:
        """Per-pair [MAX_LEN,384] embeddings + [MAX_LEN,HEADS*MAX_LEN] mask (batch dropped)."""
        if self.zero_pt:
            enc = self._ftok.encode(q, p)
            ids = np.asarray(enc.ids, dtype=np.int64)[:MAX_LEN]
            tids = np.asarray(enc.type_ids, dtype=np.int64)[:MAX_LEN]
            m1 = np.asarray(enc.attention_mask, dtype=np.float32)[:MAX_LEN]
            e = self._embed_numpy(ids, tids)
        else:
            import torch

            enc = self.tok(q, p, padding="max_length", truncation=True,
                           max_length=MAX_LEN, return_tensors="pt")
            with torch.no_grad():
                e = self.emb(input_ids=enc["input_ids"],
                             token_type_ids=enc.get("token_type_ids")).numpy()[0]
            m1 = enc["attention_mask"][0].numpy().astype(np.float32)
        m2 = np.where(m1[None, :] > 0.5, 0.0, -30.0).astype(np.float32)
        mflat = np.broadcast_to(m2[None, :, None, :], (1, MAX_LEN, HEADS, MAX_LEN))
        return (np.ascontiguousarray(e.reshape(MAX_LEN, 384), np.float32),
                np.ascontiguousarray(mflat.reshape(MAX_LEN, HEADS * MAX_LEN), np.float32))

    def _prepare_pair(self, q: str, p: str) -> tuple[np.ndarray, np.ndarray]:
        e, mflat = self._features(q, p)
        return e.reshape(self.h_in.shape), mflat.reshape(self.m_in.shape)

    def _score_batch(self, q: str, docs: list[str]) -> list[float]:
        """Score docs in chunks of `self.batch` pairs per inference (padded by duplication)."""
        out_scores: list[float] = []
        for i in range(0, len(docs), self.batch):
            chunk = list(docs[i: i + self.batch])
            n_real = len(chunk)
            if n_real < self.batch:
                chunk = chunk + [chunk[0]] * (self.batch - n_real)
            feats = [self._features(q, d) for d in chunk]
            h = np.stack([f[0] for f in feats]).reshape(self.h_in.shape)
            m = np.stack([f[1] for f in feats]).reshape(self.m_in.shape)
            self.b.input(self.h_in.name).set_buffer(np.ascontiguousarray(h, np.float32))
            self.b.input(self.m_in.name).set_buffer(np.ascontiguousarray(m, np.float32))
            self.cm.run([self.b], 10000)
            out_scores.extend(self.out.reshape(self.batch, -1)[:, 0].tolist()[:n_real])
        return out_scores

    def _embed_numpy(self, input_ids: np.ndarray, token_type_ids: np.ndarray) -> np.ndarray:
        from .embeddings import compute_position_ids

        pad_id = getattr(self, "pad_id", 0)
        pos_offset = getattr(self, "pos_offset", 0)
        pos = np.clip(
            compute_position_ids(input_ids, pad_id=pad_id, pos_offset=pos_offset),
            0, self._p_emb.shape[0] - 1,
        )
        n = len(input_ids)
        buf = getattr(self, "_ln_scratch", None)
        if buf is None or buf.shape != (n, self._w_emb.shape[1]):
            buf = np.empty((n, self._w_emb.shape[1]), dtype=np.float32)
            self._ln_scratch = buf
        np.copyto(buf, self._w_emb[input_ids])
        buf += self._p_emb[pos]
        buf += self._t_emb[np.clip(token_type_ids, 0, self._t_emb.shape[0] - 1)]
        mu = buf.mean(axis=-1, keepdims=True)
        buf -= mu
        var = np.square(buf).mean(axis=-1, keepdims=True)
        buf /= np.sqrt(var + self._ln_eps)
        buf *= self._ln_w
        buf += self._ln_b
        return buf

    def _run_pair(self, q: str, p: str) -> None:
        if self.zero_pt:
            enc = self._ftok.encode(q, p)
            ids = np.asarray(enc.ids, dtype=np.int64)[:MAX_LEN]
            tids = np.asarray(enc.type_ids, dtype=np.int64)[:MAX_LEN]
            m1 = np.asarray(enc.attention_mask, dtype=np.float32)[:MAX_LEN]
            e = self._embed_numpy(ids, tids)
        else:
            import torch

            enc = self.tok(q, p, padding="max_length", truncation=True,
                           max_length=MAX_LEN, return_tensors="pt")
            with torch.no_grad():
                e = self.emb(input_ids=enc["input_ids"],
                             token_type_ids=enc.get("token_type_ids")).numpy()
            m1 = enc["attention_mask"][0].numpy().astype(np.float32)

        self._fill_pair(self._h_buf, self._m_buf, e, m1)
        self.cm.run([self.b], 10000)

    def _run_encoded(self, enc) -> float:
        ids = np.asarray(enc.ids, dtype=np.int64)[:MAX_LEN]
        tids = np.asarray(enc.type_ids, dtype=np.int64)[:MAX_LEN]
        m1 = np.asarray(enc.attention_mask, dtype=np.float32)[:MAX_LEN]
        e = self._embed_numpy(ids, tids)
        self._fill_pair(self._h_buf, self._m_buf, e, m1)
        self.cm.run([self.b], 10000)
        return self._read_score(self.out)

    def score(self, q: str, p: str) -> float:
        if self.mock:
            overlap = len(set(q.lower().split()) & set(p.lower().split())) / max(len(q.split()), 1)
            return round(overlap, 4)
        self._run_pair(q, p)
        return self._read_score(self.out)

    @property
    def model_name(self) -> str:
        return self.hef_name

    def rank(self, q: str, docs: list[str], top_n: Optional[int] = None) -> list[dict]:
        if self.mock:
            scored = [{"index": i, "score": round(self.score(q, d), 4)} for i, d in enumerate(docs)]
        elif self.batch > 1:
            scored = [{"index": i, "score": round(float(s), 4)}
                      for i, s in enumerate(self._score_batch(q, docs))]
        elif self.zero_pt:
            encs = self._ftok.encode_batch([(q, d) for d in docs])
            scored = [{"index": i, "score": round(self._run_encoded(enc), 4)} for i, enc in enumerate(encs)]
        else:
            scored = [{"index": i, "score": round(self.score(q, d), 4)} for i, d in enumerate(docs)]
        scored.sort(key=lambda x: -x["score"])
        return scored[:top_n] if top_n else scored

    def rank_async(self, q: str, docs: list[str], top_n: Optional[int] = None,
                   depth: int = 8, timeout_ms: int = 30000) -> list[dict]:
        """Async sliding-window reranking (native UINT8 I/O by default, keyword-safe callback).

        Measured 2027-01-01 after fixing the pyhailort 5.5.0 callback signature
        (`on_done(completion_info=None, **_kw)`): async8 UINT8 = 24.9 ms/doc vs sync FLOAT32
        = 35.9 ms/doc (1.44x speedup, bit-identical scores).
        """
        if self.mock or self.batch > 1 or not self.zero_pt or len(docs) <= 1:
            return self.rank(q, docs, top_n)
        n = len(docs)
        d = max(1, min(int(depth), n))
        self._ensure_pool(d)
        encs = self._ftok.encode_batch([(q, doc) for doc in docs])
        scores = [0.0] * n
        q_jobs: collections.deque[tuple[int, int, object]] = collections.deque()
        sub = 0
        done = 0
        job_errors: list[Exception] = []

        def on_done(completion_info=None, **_kw):
            if completion_info is not None and completion_info.exception is not None:
                job_errors.append(completion_info.exception)

        while done < n:
            while sub < n and len(q_jobs) < d:
                slot = sub % d
                b, hb, mb, _ = self._pool[slot]
                enc = encs[sub]
                ids = np.asarray(enc.ids, dtype=np.int64)[:MAX_LEN]
                tids = np.asarray(enc.type_ids, dtype=np.int64)[:MAX_LEN]
                m1 = np.asarray(enc.attention_mask, dtype=np.float32)[:MAX_LEN]
                e = self._embed_numpy(ids, tids)
                self._fill_pair(hb, mb, e, m1)
                self.cm.wait_for_async_ready(timeout_ms=timeout_ms)
                job = self.cm.run_async([b], on_done)
                q_jobs.append((sub, slot, job))
                sub += 1
            idx, slot, job = q_jobs.popleft()
            job.wait(timeout_ms)
            if job_errors:
                # Drain any remaining in-flight DMA jobs so pool buffers are never written after return
                while q_jobs:
                    _, _, pending_job = q_jobs.popleft()
                    try:
                        pending_job.wait(min(timeout_ms, 5000))
                    except Exception:  # noqa: BLE001
                        pass
                raise RuntimeError(f"async rerank job failed: {job_errors[0]}")
            scores[idx] = round(self._read_score(self._pool[slot][3]), 4)
            done += 1
        scored = [{"index": i, "score": scores[i]} for i in range(n)]
        scored.sort(key=lambda x: -x["score"])
        return scored[:top_n] if top_n else scored
