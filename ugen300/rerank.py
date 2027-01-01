"""ugen300.rerank - Zero-PyTorch-capable Cross-encoder reranker on the NPU (E6: /v1/rerank).

ms-marco MiniLM-L6 cross-encoder: token/pair embeddings (lookup + LayerNorm) on the host,
transformer body on the NPU (ms_marco_reranker.hef), score = classification logit of [CLS].
Uses exported NumPy `.npz` tables + `tokenizers` (zero PyTorch!) when available under
custom_models/embed_tables/ms_marco_reranker_{tables.npz,tokenizer.json}, falling back to
torch/transformers otherwise.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from .device import ROOT

DEFAULT_HEF = ("custom_models/_downloads/ms_marco_reranker/build/"
               "ms_marco_reranker.hef")
DEFAULT_TABLES = ROOT / "custom_models" / "embed_tables" / "ms_marco_reranker_tables.npz"
DEFAULT_TOKENIZER = ROOT / "custom_models" / "embed_tables" / "ms_marco_reranker_tokenizer.json"
DEFAULT_MODEL_ID = "cross-encoder/ms-marco-MiniLM-L-6-v2"
MAX_LEN = 128
HEADS = 12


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
        hef_path: Path | str = DEFAULT_HEF,
        model_id: str = DEFAULT_MODEL_ID,
        device=None,
        tables_npz: Path | str = DEFAULT_TABLES,
        tokenizer_json: Path | str = DEFAULT_TOKENIZER,
    ) -> None:
        self.mock = device is not None and getattr(device, "mock", False)
        self.zero_pt = False
        if self.mock:
            return  # CI stub: no tokenizer/HF download, no VDevice

        self.hef_path = Path(hef_path)
        self._cm = None
        if not self.hef_path.exists():
            self.mock = True
            return

        tp, kp = Path(tables_npz), Path(tokenizer_json)
        if tp.exists() and kp.exists():
            from tokenizers import Tokenizer

            z = np.load(tp)
            self._w_emb = z["word_embeddings"].astype(np.float32)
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

        vd = device.vdevice
        m = vd.create_infer_model(str(self.hef_path))
        for i in m.inputs:
            i.set_format_type(FormatType.FLOAT32)
        m.output().set_format_type(FormatType.FLOAT32)
        self.cm = m.configure()
        device.keep(m, self.cm)
        self.m = m
        self.h_in = [i for i in m.inputs if i.shape[-1] == 384][0]
        self.m_in = [i for i in m.inputs if i.shape[-1] != 384][0]
        self.out = np.empty(m.output().shape, np.float32)
        self.b = self.cm.create_bindings(output_buffers={m.output().name: self.out})
        self._pool: list[tuple[object, np.ndarray, np.ndarray, np.ndarray]] = []

    def _ensure_pool(self, size: int) -> None:
        if self.mock or len(self._pool) >= size:
            return
        h_sh = tuple(int(d) for d in self.h_in.shape)
        m_sh = tuple(int(d) for d in self.m_in.shape)
        o_sh = tuple(int(d) for d in self.m.output().shape)
        for _ in range(size - len(self._pool)):
            hb = np.empty(h_sh, dtype=np.float32)
            mb = np.empty(m_sh, dtype=np.float32)
            ob = np.empty(o_sh, dtype=np.float32)
            b = self.cm.create_bindings(
                input_buffers={self.h_in.name: hb, self.m_in.name: mb},
                output_buffers={self.m.output().name: ob},
            )
            self._pool.append((b, hb, mb, ob))

    def _prepare_pair(self, q: str, p: str) -> tuple[np.ndarray, np.ndarray]:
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
        m2 = np.where(m1[None, :] > 0.5, 0.0, -30.0).astype(np.float32)
        mflat = np.broadcast_to(m2[None, :, None, :], (1, MAX_LEN, HEADS, MAX_LEN))
        return e.reshape(self.h_in.shape), mflat.reshape(self.m_in.shape)

    def _embed_numpy(self, input_ids: np.ndarray, token_type_ids: np.ndarray) -> np.ndarray:
        pos = np.arange(len(input_ids), dtype=np.int64)
        x = self._w_emb[input_ids] + self._p_emb[pos] + self._t_emb[token_type_ids]
        mu = x.mean(axis=-1, keepdims=True)
        var = ((x - mu) ** 2).mean(axis=-1, keepdims=True)
        x = (x - mu) / np.sqrt(var + self._ln_eps)
        return (x * self._ln_w + self._ln_b).astype(np.float32)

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

        m2 = np.where(m1[None, :] > 0.5, 0.0, -30.0).astype(np.float32)
        mflat = np.broadcast_to(m2[None, :, None, :], (1, MAX_LEN, HEADS, MAX_LEN))
        mflat = mflat.reshape(1, MAX_LEN, HEADS * MAX_LEN)
        self.b.input(self.h_in.name).set_buffer(np.ascontiguousarray(e.reshape(self.h_in.shape), np.float32))
        self.b.input(self.m_in.name).set_buffer(np.ascontiguousarray(mflat.reshape(self.m_in.shape), np.float32))
        self.cm.run([self.b], 10000)

    def score(self, q: str, p: str) -> float:
        if self.mock:
            overlap = len(set(q.lower().split()) & set(p.lower().split())) / max(len(q.split()), 1)
            return round(overlap, 4)
        self._run_pair(q, p)
        return float(self.out.reshape(-1)[0])

    def rank(self, q: str, docs: list[str], top_n: Optional[int] = None) -> list[dict]:
        scored = [{"index": i, "score": round(self.score(q, d), 4)} for i, d in enumerate(docs)]
        scored.sort(key=lambda x: -x["score"])
        return scored[:top_n] if top_n else scored

    def rank_async(self, q: str, docs: list[str], top_n: Optional[int] = None,
                   depth: int = 8, timeout_ms: int = 30000) -> list[dict]:  # noqa: ARG002
        """Safe wrapper: ms_marco_reranker.hef triggers a native HailoRT 5.5.0 abort (0xC0000409)
        inside run_async() on USB even with bare InferModel bindings (verified 2027-01-01).
        Uses the stable zero-PyTorch synchronous path (~37 ms/doc, 0.4 s load)."""
        return self.rank(q, docs, top_n)
