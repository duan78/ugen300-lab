"""
npu_rag.py - 100% On-NPU Local RAG Engine on ASUS UGen300 (Hailo-10H, 8 GB DRAM).

Runs BOTH models simultaneously on ONE shared VDevice:
  1. Embedder : models/vision/all_minilm_l6_v2_v2a.hef (12.3 MB, ~9 ms / chunk)
  2. Generator: models/genai/Qwen3-4B-Instruct-2507.hef (or Qwen2.5-1.5B-Instruct.hef)

Indexes real workspace documentation, verifies NPU embedding cosine similarity vs PyTorch,
and answers French/English technical questions end-to-end on the UGen300.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))


def chunk_markdown(paths, chunk_chars=550, overlap=80):
    chunks = []
    for p in paths:
        if not p.exists():
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        paras = [x.strip() for x in text.split("\n\n") if len(x.strip()) > 40]
        buf = ""
        for para in paras:
            if len(buf) + len(para) + 2 <= chunk_chars:
                buf = (buf + "\n\n" + para).strip()
            else:
                if buf:
                    chunks.append({"source": p.name, "text": buf})
                    tail = buf[-overlap:] if overlap > 0 else ""
                else:
                    tail = ""
                buf = (tail + "\n\n" + para).strip() if tail else para[:chunk_chars]
                if len(buf) > chunk_chars:
                    buf = buf[:chunk_chars]
        if buf:
            chunks.append({"source": p.name, "text": buf})
    return chunks


class NpuMiniLMEmbedder:
    """Zero-PyTorch embedder (ugen300.embeddings.NpuEmbedder). The torch/transformers
    reference check is optional (--torch-ref): transformers is imported lazily so the
    default run has no torch dependency at all.

    8-N06: the UGenDevice object is passed AS IS to NpuEmbedder — no `dev._vdevice = vd`
    hand-assignment. main() opens ONE VDevice via ugen300.device.get_device().vdevice and
    shares it between the embedder and the LLM (bench_common.get_vdevice is not used)."""

    def __init__(self, hef_path, device=None, tables_npz=None, tokenizer_json=None):
        from ugen300.device import UGenDevice, get_device
        from ugen300.embeddings import NpuEmbedder

        tables_npz = tables_npz or ROOT / "custom_models/embed_tables/minilm_l6_v2_tables.npz"
        tokenizer_json = tokenizer_json or ROOT / "custom_models/embed_tables/minilm_l6_v2_tokenizer.json"
        dev = device if isinstance(device, UGenDevice) else get_device()
        t0 = time.perf_counter()
        self.eng = NpuEmbedder(hef_path, tables_npz=tables_npz, tokenizer_json=tokenizer_json,
                               device=dev)
        self.load_s = time.perf_counter() - t0

    def embed_one(self, text: str):
        return self.eng.embed([text])[0]

    def embed_many(self, texts, depth=8):
        return self.eng.embed_async(texts, depth=depth)

    def embed_one_pytorch(self, text: str):
        import torch  # lazy: only for the optional --torch-ref fidelity check
        from transformers import AutoModel, AutoTokenizer

        if not hasattr(self, "_ref"):
            self._tok = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
            self._ref = AutoModel.from_pretrained("sentence-transformers/all-MiniLM-L6-v2").eval()
        enc = self._tok(text, padding="max_length", truncation=True, max_length=128, return_tensors="pt")
        with torch.no_grad():
            out = self._ref(**enc).last_hidden_state[0].numpy()
        mask_1d = enc["attention_mask"].numpy()[0].astype(np.float32)
        pooled = (out * mask_1d[:, None]).sum(axis=0) / max(1.0, float(mask_1d.sum()))
        return pooled / (float(np.linalg.norm(pooled)) + 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm-hef", default=str(ROOT / "models/genai/Qwen3-4B-Instruct-2507.hef"))
    default_emb = ROOT / "custom_models/_downloads/minilm_l6_v2_fixed/build/minilm_l6_v2_fixed.hef"
    if not default_emb.exists():
        default_emb = ROOT / "models/vision/all_minilm_l6_v2_v2a.hef"
    ap.add_argument("--emb-hef", default=str(default_emb))
    ap.add_argument("--torch-ref", action="store_true",
                    help="also run the torch/transformers reference to report a cosine fidelity")
    ap.add_argument("--save", default=str(ROOT / "bench/results/npu_rag_benchmark.json"))
    a = ap.parse_args()

    import bench_common as bc
    from hailo_platform.genai import LLM
    from ugen300.device import get_device

    # 8-N06: ONE VDevice opened via ugen300.device (bench/.LOCK acquired there), shared by
    # the embedder and the LLM — no second VDevice and no dev._vdevice hand-assignment.
    dev = get_device()
    vd = dev.vdevice
    embedder = NpuMiniLMEmbedder(a.emb_hef, device=dev)
    print(f"[rag] MiniLM-L6-v2 loaded on UGen300 in {embedder.load_s:.2f}s", flush=True)

    # Load LLM onto the EXACT SAME VDevice!
    t_llm0 = time.perf_counter()
    llm = LLM(vd, str(Path(a.llm_hef).resolve()), optimize_memory_on_device=True)
    bc.keep(llm)
    llm_load_s = time.perf_counter() - t_llm0
    print(f"[rag] LLM ({Path(a.llm_hef).name}) loaded on SAME VDevice in {llm_load_s:.2f}s", flush=True)

    # 1. Index real workspace docs on NPU (async depth=8)
    doc_paths = [
        ROOT / "README.md",
        ROOT / "custom_models/whisper_turbo/README.md",
        ROOT / "custom_models/llm_compiler/DISSECTION_REPORT.md",
        ROOT / "bench/results/REPORT.md",
    ]
    chunks = chunk_markdown(doc_paths)
    t_idx0 = time.perf_counter()
    vecs = np.asarray(embedder.embed_many([c["text"] for c in chunks], depth=8), dtype=np.float32)
    idx_s = time.perf_counter() - t_idx0
    docs_per_s = len(chunks) / idx_s

    # Check NPU vs PyTorch embedding cosine similarity on first 5 chunks (optional, --torch-ref)
    mean_emb_cos = None
    if a.torch_ref:
        cos_checks = []
        for i in range(min(5, len(chunks))):
            pt_v = embedder.embed_one_pytorch(chunks[i]["text"])
            cos_checks.append(float(np.dot(vecs[i], pt_v)))
        mean_emb_cos = float(np.mean(cos_checks))
    print(f"[rag] Indexed {len(chunks)} chunks on NPU in {idx_s:.2f}s ({docs_per_s:.1f} chunks/s)"
          + (f" | vs PyTorch cos={mean_emb_cos:.4f}" if mean_emb_cos is not None else " (zéro torch)"), flush=True)

    # 2. Answer 5 real technical questions end-to-end (retrieve on NPU -> generate on NPU)
    questions = [
        "Quelle est la latence mesurée de l'encodeur Whisper large-v3-turbo 32 couches sur l'ASUS UGen300 ?",
        "Pourquoi les blocs 20 à 31 de Whisper large-v3-turbo posent-ils un problème en INT8 ?",
        "How does qwen2_1.5b_instruct_compilation.alls compile 28 transformer layers efficiently?",
        "What is the latency and cosine similarity of proto_tiny_4k.hef on the UGen300?",
        "Combien de modèles hétérogènes peuvent tenir en parallèle et quelle est la mémoire DRAM de l'UGen300 ?",
    ]
    qa_rows = []
    for q in questions:
        tr0 = time.perf_counter()
        qv = embedder.embed_one(q)
        sims = vecs @ qv
        top_idx = np.argsort(-sims)[:3]
        ret_ms = (time.perf_counter() - tr0) * 1000
        ctx = "\n---\n".join(f"[{chunks[i]['source']}] {chunks[i]['text']}" for i in top_idx)

        prompt = [
            {"role": "system", "content": "You are a precise technical assistant. Answer concisely in the same language as the question using ONLY the provided context."},
            {"role": "user", "content": f"Context:\n{ctx}\n\nQuestion: {q}"},
        ]
        llm.clear_context()
        tg0 = time.perf_counter()
        ans = llm.generate_all(prompt=prompt, max_generated_tokens=120, temperature=0.1)
        gen_s = time.perf_counter() - tg0
        ans_clean = str(ans).replace("<|im_end|>", "").strip()
        qa_rows.append({
            "question": q,
            "retrieve_ms": round(ret_ms, 2),
            "top_sources": [chunks[i]["source"] for i in top_idx],
            "top_scores": [round(float(sims[i]), 3) for i in top_idx],
            "gen_s": round(gen_s, 2),
            "answer": ans_clean,
        })
        print(f"\nQ: {q}\n  [ret={ret_ms:.1f}ms, top={qa_rows[-1]['top_sources']} ({qa_rows[-1]['top_scores']}), gen={gen_s:.2f}s]\n  A: {ans_clean[:240]}", flush=True)

    summary = {
        "embedder_hef": Path(a.emb_hef).name,
        "llm_hef": Path(a.llm_hef).name,
        "shared_vdevice": True,
        "embedder_load_s": round(embedder.load_s, 2),
        "llm_load_s": round(llm_load_s, 2),
        "chunks_indexed": len(chunks),
        "index_time_s": round(idx_s, 2),
        "embed_throughput_chunks_per_s": round(docs_per_s, 1),
        "embed_cosine_sim_vs_pytorch": round(mean_emb_cos, 4) if mean_emb_cos is not None else None,
        "qa_results": qa_rows,
    }
    Path(a.save).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[saved] {a.save}", flush=True)
    bc.exit_now(0)


if __name__ == "__main__":
    main()
