"""ugen300.rerank - Cross-encoder reranker on the NPU (E6: /v1/rerank, RAG 100% NPU).

ms-marco MiniLM-L6 cross-encoder: token/pair embeddings (lookup + LN) on the host via
torch, transformer body on the NPU (ms_marco_reranker.hef, compiled with the same
host-stem recipe as the embedders), score = classification logit of [CLS].
Ported from bench/bench_rag_hybrid.py (NpuBertEncoder kind="rerank").
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

DEFAULT_HEF = ("custom_models/_downloads/ms_marco_reranker/build/"
               "ms_marco_reranker.hef")
DEFAULT_MODEL_ID = "cross-encoder/ms-marco-MiniLM-L-6-v2"
MAX_LEN = 128
HEADS = 12


class NpuReranker:
    def __init__(self, hef_path: Path | str = DEFAULT_HEF,
                 model_id: str = DEFAULT_MODEL_ID, device=None) -> None:
        self.mock = device is not None and getattr(device, "mock", False)
        if self.mock:
            return  # CI stub: no tokenizer/HF download, no VDevice
        from hailo_platform import FormatType

        import torch  # noqa: F401 — the embeddings forward runs under torch.no_grad
        from transformers import (AutoModelForSequenceClassification, AutoTokenizer)

        self.tok = AutoTokenizer.from_pretrained(model_id)
        hf = AutoModelForSequenceClassification.from_pretrained(model_id).eval()
        self.emb = hf.bert.embeddings
        self.hef_path = Path(hef_path)
        self._cm = None
        if self.mock or not self.hef_path.exists():
            self.mock = True
            return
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

    def _run(self, enc) -> np.ndarray:
        import torch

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
        return m1

    def score(self, q: str, p: str) -> float:
        if self.mock:
            # deterministic pseudo-score: exact substring hits rank higher
            overlap = len(set(q.lower().split()) & set(p.lower().split())) / max(len(q.split()), 1)
            return round(overlap, 4)
        enc = self.tok(q, p, padding="max_length", truncation=True,
                       max_length=MAX_LEN, return_tensors="pt")
        self._run(enc)
        return float(self.out.reshape(-1)[0])

    def rank(self, q: str, docs: list[str], top_n: Optional[int] = None) -> list[dict]:
        scored = [{"index": i, "score": round(self.score(q, d), 4)} for i, d in enumerate(docs)]
        scored.sort(key=lambda x: -x["score"])
        return scored[:top_n] if top_n else scored
