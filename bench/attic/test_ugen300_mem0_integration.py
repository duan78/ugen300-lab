"""Test d'intégration UGen300 × mem0 : comparatif embeddings NPU vs Ollama.

Question posée par Arnaud : l'UGen300 peut-il servir mem0 (embeddings) ?
- mem0 utilise aujourd'hui Ollama qwen3-embedding:0.6b-q8_0 (1024 dims, CPU NUC)
- L'UGen300 a un HEF multilingual-e5-small (384 dims, NPU)

Mesures : dimensions, latence/texte, débit (textes/s), qualité de recherche
sémantique sur les vraies mémoires mem0 + docs RAG du repo.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import requests

ROOT = Path("/home/mini/ugen300-lab")
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT))

import bench_common as bc  # noqa: E402
from hailo_platform import FormatType  # noqa: E402
from transformers import AutoModel, AutoTokenizer  # noqa: E402
import torch  # noqa: E402

OUT = Path("/home/mini/qwen3-asr-test/ugen300_mem0_integration.json")

# --- Corpus de test : mémoires mem0 réelles + textes variés ---
MEM0_QUERIES = [
    "projet ugen300 hailo carte",
    "modèle stt français whisper",
    "embedding recherche sémantique",
    "configuration llm lapilli v100",
    "mem0 mémoire persistente arnaud",
]
TEST_TEXTS = [
    "L'UGen300 est une carte USB avec puces Hailo-10H offrant 40 TOPS en INT4.",
    "Le modèle Whisper Small traduit l'audio en texte avec un WER de 25% en français.",
    "Les embeddings permettent la recherche sémantique dans une base vectorielle.",
    "La V100 sert les LLM via Lapilli avec 131 tokens par seconde en production.",
    "mem0 est un système de mémoire persistente pour agents IA avec pgvector.",
    "Le batch processing améliore le débit de génération jusqu'à 2 fois.",
    "BM25 reste imbattable en latence pour la recherche documentaire.",
    "Hailo ne supporte pas les modèles de diffusion pour la génération d'images.",
]


class NpuE5:
    """Encodeur E5 sur NPU UGen300 (pattern bench_rag_hybrid.py)."""

    def __init__(self):
        self.tok = AutoTokenizer.from_pretrained("intfloat/multilingual-e5-small")
        self.emb = AutoModel.from_pretrained("intfloat/multilingual-e5-small").eval().embeddings
        hef = ROOT / "custom_models/_downloads/multilingual_e5_small/build/multilingual_e5_small.hef"
        vd = bc.get_vdevice()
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
        self.vd = vd

    def embed(self, text):
        enc = self.tok(text, padding="max_length", truncation=True, max_length=128, return_tensors="pt")
        with torch.no_grad():
            e = self.emb(input_ids=enc["input_ids"], token_type_ids=enc.get("token_type_ids")).numpy()
        m1 = enc["attention_mask"][0].numpy().astype(np.float32)
        m2 = np.where(m1[None, :] > 0.5, 0.0, -30.0).astype(np.float32)
        mflat = np.broadcast_to(m2[None, :, None, :], (1, 128, 12, 128)).reshape(1, 128, 12 * 128)
        self.b.input(self.h_in.name).set_buffer(np.ascontiguousarray(e.reshape(self.h_in.shape), np.float32))
        self.b.input(self.m_in.name).set_buffer(np.ascontiguousarray(mflat.reshape(self.m_in.shape), np.float32))
        self.cm.run([self.b], 10000)
        h = self.out.reshape(128, 384)
        v = (h * m1[:, None]).sum(0) / max(m1.sum(), 1.0)
        return v / (np.linalg.norm(v) + 1e-12)


class OllamaEmbedder:
    """Embedder actuel de mem0 : Ollama qwen3-embedding via API OpenAI-compatible."""

    def __init__(self, base_url="http://192.168.0.38:11434/v1", model="qwen3-embedding:0.6b-q8_0"):
        self.base_url = base_url
        self.model = model

    def embed(self, text):
        r = requests.post(
            f"{self.base_url}/embeddings",
            json={"model": self.model, "input": text},
            timeout=30,
        )
        r.raise_for_status()
        return np.array(r.json()["data"][0]["embedding"], dtype=np.float32)

    def embed_batch(self, texts):
        r = requests.post(
            f"{self.base_url}/embeddings",
            json={"model": self.model, "input": texts},
            timeout=60,
        )
        r.raise_for_status()
        data = sorted(r.json()["data"], key=lambda d: d["index"])
        return [np.array(d["embedding"], dtype=np.float32) for d in data]


def bench(name, embedder, texts, batch_size=None):
    """Mesure latence unitaire + débit."""
    # warmup
    embedder.embed(texts[0])
    # latence unitaire
    lats = []
    for t in texts:
        t0 = time.perf_counter()
        embedder.embed(t)
        lats.append(time.perf_counter() - t0)
    lat_mean = float(np.mean(lats))
    # débit (batch si possible)
    t0 = time.perf_counter()
    if batch_size and hasattr(embedder, "embed_batch"):
        vecs = embedder.embed_batch(texts)
    else:
        vecs = [embedder.embed(t) for t in texts]
    total_s = time.perf_counter() - t0
    dim = int(len(vecs[0]))
    return {
        "name": name,
        "dim": dim,
        "latence_ms": round(lat_mean * 1000, 1),
        "debit_textes_s": round(len(texts) / total_s, 1),
        "total_s": round(total_s, 2),
    }


def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def main():
    results = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}

    # 1. Ollama (embedder mem0 actuel)
    print("=== Ollama qwen3-embedding (embedder mem0 actuel) ===", flush=True)
    oll = OllamaEmbedder()
    results["ollama"] = bench("ollama_qwen3_embed", oll, TEST_TEXTS, batch_size=8)
    print(json.dumps(results["ollama"], indent=1), flush=True)

    # 2. UGen300 E5 NPU
    print("\n=== UGen300 E5 NPU ===", flush=True)
    npu = NpuE5()
    results["ugen300_e5"] = bench("ugen300_e5_npu", npu, TEST_TEXTS)
    print(json.dumps(results["ugen300_e5"], indent=1), flush=True)

    # 3. Qualité : recherche sémantique sur les mémoires mem0
    print("\n=== Recherche sémantique (mémoires mem0 réelles) ===", flush=True)
    import subprocess
    key_out = subprocess.run(
        ["bash", "-c", "set -a; source /home/mini/mem0/server/.env; set +a; printf %s ${ADMIN_API_KEY}"],
        capture_output=True, text=True, timeout=10,
    )
    api_key = key_out.stdout.strip()
    r = requests.get(
        "http://localhost:8888/memories",
        headers={"X-API-Key": api_key},
        params={"user_id": "arnaud", "limit": 100},
        timeout=15,
    )
    memories = [m["memory"] for m in r.json().get("results", [])]
    results["nb_memories"] = len(memories)
    print(f"{len(memories)} mémoires récupérées", flush=True)

    if memories:
        # Embedder les mémoires avec les 2 moteurs
        mem_vecs_oll = oll.embed_batch(memories) if len(memories) <= 32 else [oll.embed(m) for m in memories]
        mem_vecs_npu = [npu.embed(m) for m in memories]

        # Pour chaque requête : top-3 des 2 moteurs
        search_cmp = []
        for q in MEM0_QUERIES:
            qo = oll.embed(q)
            qn = npu.embed(q)
            scores_o = [(cosine(qo, v), i) for i, v in enumerate(mem_vecs_oll)]
            scores_n = [(cosine(qn, v), i) for i, v in enumerate(mem_vecs_npu)]
            top_o = sorted(scores_o, reverse=True)[:3]
            top_n = sorted(scores_n, reverse=True)[:3]
            search_cmp.append({
                "query": q,
                "top3_ollama": [memories[i][:80] for _, i in top_o],
                "top3_ugen300": [memories[i][:80] for _, i in top_n],
                "scores_ollama": [round(s, 3) for s, _ in top_o],
                "scores_ugen300": [round(s, 3) for s, _ in top_n],
            })
            print(f"\nQuery: {q}", flush=True)
            print(f"  Ollama  top: {memories[top_o[0][1]][:70]}... ({top_o[0][0]:.3f})", flush=True)
            print(f"  UGen300 top: {memories[top_n[0][1]][:70]}... ({top_n[0][0]:.3f})", flush=True)
        results["search_comparison"] = search_cmp

    OUT.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nRésultats: {OUT}", flush=True)


if __name__ == "__main__":
    main()
