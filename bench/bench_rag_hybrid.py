"""bench_rag_hybrid.py - production-pattern RAG retrieval quality on the UGen300 (AUDIT §14, challenge #11).

Corpus = all project markdown docs (README, JOURNAL, AMELIORATIONS, AUDIT, reports, notes).
20 questions; the ground truth is defined objectively: a chunk is relevant iff it matches
all the answer regexes of the question. Retrievers compared (embeddings 100 % on the module):
  bm25          : Okapi BM25 on the host (pure Python, trivial even on a Pi-class host)
  minilm_npu    : minilm_l6_v2_fixed.hef (custom, cos 0.9646) dense cosine
  e5_npu        : multilingual_e5_small.hef (custom, cos 0.9886) dense cosine
  rrf_bm25_e5   : Reciprocal Rank Fusion (k=60) of bm25 + e5
  rrf+rerank    : top-K of rrf re-scored by ms_marco_reranker.hef (cross-encoder on NPU)
Metrics: Recall@5, MRR@10, NDCG@5, per-query latency (host + NPU).
"""
from __future__ import annotations

import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import bench.bench_common as bc  # noqa: E402
from hailo_platform import FormatType  # noqa: E402

DL = ROOT / "custom_models" / "_downloads"
DOCS = ["README.md", "JOURNAL.md", "AMELIORATIONS.md", "AUDIT_APPROFONDI.md", "bench/results/MASTER_UGEN300_REPORT.md",
        "bench/results/REPORT.md", "bench/results/FRONTIER_REPORT.md", "custom_models/README.md",
        "custom_models/whisper_turbo/README.md", "custom_models/llm_compiler/DISSECTION_REPORT.md",
        "notes/memoire/ugen300-usb-setup-facts.md", "notes/memoire/ugen300-hailo-doc-sources.md"]

QUESTIONS = [
    ("Combien de modèles hétérogènes peuvent résider simultanément sur un seul VDevice ?", [r"17 mod[eè]les"]),
    ("Quelle est la latence de l'encodeur Whisper large-v3-turbo 32 couches par fenêtre de 10 s ?", [r"505[,.]2"]),
    ("Quelle est la vitesse et le WER anglais de Parakeet TDT (fluid-speech-pro) sur le module ?", [r"fluid-speech-pro|Parakeet", r"11[.,]33|8[.,]98"]),
    ("Quelle similarité cosinus obtient la recompilation custom de all-MiniLM-L6-v2 ?", [r"0[.,]9646"]),
    ("Pourquoi le bloc 20 de Whisper turbo détruit-il la quantification INT8 ?", [r"bloc 20|block 20", r"278|279|sink"]),
    ("Quel réglage d'alimentation USB provoquait les crashs du module ?", [r"Link Power Management"]),
    ("Combien de contextes ou frame sets la table de context-switch USB accepte-t-elle ?", [r"64 (contextes|frame sets)|~64"]),
    ("Combien de tokens de contexte maximum pour les LLM GenAI officiels ?", [r"2[  ]?048"]),
    ("Quelle est la mémoire occupée par Qwen3-VL-4B sur le module ?", [r"6[  ]?523[.,]9"]),
    ("Quel est le dernier firmware officiel ASUS pour l'UGen300 ?", [r"firmware", r"5\.3\.0"]),
    ("De combien QuaRot améliore-t-il la similarité du bloc 20 de Whisper turbo ?", [r"QuaRot", r"0[.,]990"]),
    ("Quelle est la consommation électrique typique du module Hailo-10H ?", [r"2,5 W|2\.5 W"]),
    ("What is the fastest object detector measured on the UGen300?", [r"yolox_tiny"]),
    ("Quel VLM calcule correctement le rendu de monnaie sur le ticket de caisse ?", [r"22[.,]50"]),
    ("Quel LLM réussit le mieux les tests de code Python exécutables ?", [r"Qwen2\.5-Coder|Qwen3-1\.7B", r"4/5"]),
    ("Quel est le surcoût du transfert FLOAT32 par rapport à UINT8 sur yolo26n_sem ?", [r"97[.,]8"]),
    ("Quel TTFT obtient-on avec un KV-cache chaud sur Qwen2.5-1.5B ?", [r"0[.,]368"]),
    ("Que se passe-t-il quand on charge un VLM et un LLM sur le même VDevice ?", [r"StatusException: 6|exclusif"]),
    ("Combien de contextes au total pour les 4 chunks de l'encodeur turbo ?", [r"88 contextes"]),
    ("Quel débit atteint SqueezeNet en batch ou pipeline sur le module ?", [r"squeezenet", r"13[0-9]{2}(\.\d)?"]),
]


def chunk_docs(chunk_chars=600):
    chunks = []
    for rel in DOCS:
        p = ROOT / rel
        if not p.exists():
            continue
        lines = [l.rstrip() for l in p.read_text(encoding="utf-8", errors="ignore").splitlines()]
        buf, prev = [], ""
        for ln in lines:
            if not ln.strip():
                continue
            if sum(len(x) for x in buf) + len(ln) > chunk_chars and buf:
                chunks.append({"source": rel, "text": "\n".join(buf)})
                buf = [buf[-1]] if len(buf[-1]) < 200 else []  # 1-line overlap
            buf.append(ln[:1200])
        if buf:
            chunks.append({"source": rel, "text": "\n".join(buf)})
    return chunks


TOKEN_RE = re.compile(r"[a-zà-ÿ0-9_.\-]+", re.I)


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.toks = [self.tok(d) for d in docs]
        self.k1, self.b = k1, b
        self.avg = np.mean([len(t) for t in self.toks])
        df = Counter(w for t in self.toks for w in set(t))
        n = len(docs)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}
        self.tf = [Counter(t) for t in self.toks]

    @staticmethod
    def tok(s):
        return [w.lower().strip(".-") for w in TOKEN_RE.findall(s) if len(w) > 1]

    def scores(self, q):
        qt = self.tok(q)
        out = np.zeros(len(self.toks))
        for i, (tf, t) in enumerate(zip(self.tf, self.toks)):
            dl = len(t)
            s = 0.0
            for w in qt:
                if w in tf:
                    f = tf[w]
                    s += self.idf.get(w, 0) * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avg))
            out[i] = s
        return out


class NpuBertEncoder:
    """Body on the NPU, embeddings (lookup + LN) on the host."""

    def __init__(self, vd, hef, model_id, kind="embed", heads=12):
        self.tok = AutoTokenizer.from_pretrained(model_id)
        if kind == "rerank":
            hf = AutoModelForSequenceClassification.from_pretrained(model_id).eval()
            self.emb = hf.bert.embeddings
        else:
            self.emb = AutoModel.from_pretrained(model_id).eval().embeddings
        self.heads, self.kind = heads, kind
        m = vd.create_infer_model(str(hef))
        for i in m.inputs:
            i.set_format_type(FormatType.FLOAT32)
        m.output().set_format_type(FormatType.FLOAT32)
        self.cm = m.configure()
        bc.keep(m, self.cm)
        self.m = m
        self.h_in = [i for i in m.inputs if i.shape[-1] == 384][0]
        self.m_in = [i for i in m.inputs if i.shape[-1] != 384][0]
        self.out = np.empty(m.output().shape, np.float32)
        self.b = self.cm.create_bindings(output_buffers={m.output().name: self.out})

    def _run(self, enc):
        with torch.no_grad():
            e = self.emb(input_ids=enc["input_ids"], token_type_ids=enc.get("token_type_ids")).numpy()
        m1 = enc["attention_mask"][0].numpy().astype(np.float32)
        m2 = np.where(m1[None, :] > 0.5, 0.0, -30.0).astype(np.float32)
        mflat = np.broadcast_to(m2[None, :, None, :], (1, 128, self.heads, 128)).reshape(1, 128, self.heads * 128)
        self.b.input(self.h_in.name).set_buffer(np.ascontiguousarray(e.reshape(self.h_in.shape), np.float32))
        self.b.input(self.m_in.name).set_buffer(np.ascontiguousarray(mflat.reshape(self.m_in.shape), np.float32))
        self.cm.run([self.b], 10000)
        return m1

    def embed(self, text):
        enc = self.tok(text, padding="max_length", truncation=True, max_length=128, return_tensors="pt")
        m1 = self._run(enc)
        h = self.out.reshape(128, 384)
        v = (h * m1[:, None]).sum(0) / max(m1.sum(), 1.0)
        return v / (np.linalg.norm(v) + 1e-12)

    def score(self, q, p):
        enc = self.tok(q, p, padding="max_length", truncation=True, max_length=128, return_tensors="pt")
        self._run(enc)
        return float(self.out.reshape(-1)[0])


def metrics(ranking, rel):
    r5 = len(set(ranking[:5]) & rel) / max(len(rel), 1) if rel else 0.0
    hit5 = float(bool(set(ranking[:5]) & rel))
    mrr = next((1.0 / (i + 1) for i, d in enumerate(ranking[:10]) if d in rel), 0.0)
    dcg = sum(1.0 / math.log2(i + 2) for i, d in enumerate(ranking[:5]) if d in rel)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(rel), 5)))
    return {"recall5": r5, "hit5": hit5, "mrr10": mrr, "ndcg5": dcg / idcg if idcg else 0.0}


def rrf(*rankings, k=60):
    s = Counter()
    for r in rankings:
        for i, d in enumerate(r[:100]):
            s[d] += 1.0 / (k + i + 1)
    return [d for d, _ in s.most_common()]


def main():
    vd = bc.get_vdevice()
    try:
        chunks = chunk_docs()
        texts = [c["text"] for c in chunks]
        print(f"[rag] {len(chunks)} chunks from {len(DOCS)} docs", flush=True)
        qs = []
        for q, pats in QUESTIONS:
            rel = {i for i, t in enumerate(texts) if all(re.search(p, t, re.I) for p in pats)}
            qs.append((q, rel))
        dropped = [q for q, rel in qs if not rel]
        qs = [(q, rel) for q, rel in qs if rel]
        print(f"[rag] {len(qs)} questions with ground truth (dropped {len(dropped)}: {dropped})", flush=True)

        t0 = time.perf_counter()
        bm25 = BM25(texts)
        t_bm25_idx = time.perf_counter() - t0
        mini = NpuBertEncoder(vd, DL / "minilm_l6_v2_fixed/build/minilm_l6_v2_fixed.hef", "sentence-transformers/all-MiniLM-L6-v2")
        e5 = NpuBertEncoder(vd, DL / "multilingual_e5_small/build/multilingual_e5_small.hef", "intfloat/multilingual-e5-small")
        rr = NpuBertEncoder(vd, DL / "ms_marco_reranker/build/ms_marco_reranker.hef", "cross-encoder/ms-marco-MiniLM-L-6-v2", kind="rerank")

        t0 = time.perf_counter()
        V_mini = np.stack([mini.embed(t) for t in texts])
        t_mini_idx = time.perf_counter() - t0
        t0 = time.perf_counter()
        V_e5 = np.stack([e5.embed("passage: " + t) for t in texts])
        t_e5_idx = time.perf_counter() - t0
        print(f"[rag] index: bm25 {t_bm25_idx*1e3:.0f} ms | minilm NPU {t_mini_idx:.1f}s | e5 NPU {t_e5_idx:.1f}s", flush=True)

        methods = ["bm25", "minilm_npu", "e5_npu", "rrf_bm25_e5", "rrf_bm25_e5_minilm", "rrf+rerank_top20"]
        agg = {m: [] for m in methods}
        lat = {m: [] for m in methods}
        per_q = []
        for q, rel in qs:
            row = {"q": q, "n_rel": len(rel)}
            t = time.perf_counter(); r_bm = list(np.argsort(-bm25.scores(q))); lat["bm25"].append(time.perf_counter() - t)
            t = time.perf_counter(); r_mi = list(np.argsort(-(V_mini @ mini.embed(q)))); lat["minilm_npu"].append(time.perf_counter() - t)
            t = time.perf_counter(); r_e5 = list(np.argsort(-(V_e5 @ e5.embed("query: " + q)))); lat["e5_npu"].append(time.perf_counter() - t)
            r_f = rrf(r_bm, r_e5)
            lat["rrf_bm25_e5"].append(lat["bm25"][-1] + lat["e5_npu"][-1])
            r_f3 = rrf(r_bm, r_e5, r_mi)
            lat["rrf_bm25_e5_minilm"].append(lat["bm25"][-1] + lat["e5_npu"][-1] + lat["minilm_npu"][-1])
            t = time.perf_counter()
            cand = r_f[:20]
            sc = [rr.score(q, texts[d]) for d in cand]
            r_rr = [cand[i] for i in np.argsort(-np.array(sc))] + r_f[20:]
            lat["rrf+rerank_top20"].append(lat["rrf_bm25_e5"][-1] + time.perf_counter() - t)
            for m, r in zip(methods, [r_bm, r_mi, r_e5, r_f, r_f3, r_rr]):
                mm = metrics([int(x) for x in r], rel)
                agg[m].append(mm)
                row[m] = round(mm["ndcg5"], 3)
            per_q.append(row)

        summary = {}
        for m in methods:
            summary[m] = {k: round(float(np.mean([x[k] for x in agg[m]])), 3) for k in ("recall5", "hit5", "mrr10", "ndcg5")}
            summary[m]["latency_ms_mean"] = round(float(np.mean(lat[m])) * 1e3, 1)
            print(f"[rag] {m:20s} NDCG@5={summary[m]['ndcg5']:.3f} Hit@5={summary[m]['hit5']:.3f} "
                  f"MRR@10={summary[m]['mrr10']:.3f} R@5={summary[m]['recall5']:.3f} lat={summary[m]['latency_ms_mean']} ms", flush=True)
        out = {"chunks": len(chunks), "questions": len(qs), "dropped_questions": dropped,
               "index_s": {"bm25": round(t_bm25_idx, 3), "minilm_npu": round(t_mini_idx, 2), "e5_npu": round(t_e5_idx, 2)},
               "summary": summary, "per_question_ndcg5": per_q}
        (ROOT / "bench" / "results" / "rag_hybrid_ndcg.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    except Exception:  # noqa: BLE001
        import traceback
        traceback.print_exc()
    finally:
        bc.exit_now(0)


if __name__ == "__main__":
    main()
