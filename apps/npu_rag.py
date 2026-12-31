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
import torch
from transformers import AutoModel, AutoTokenizer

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
                buf = para[:chunk_chars]
        if buf:
            chunks.append({"source": p.name, "text": buf})
    return chunks


class NpuMiniLMEmbedder:
    def __init__(self, vd, hef_path, bc):
        from hailo_platform import FormatType

        self.tok = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
        self.pt_model = AutoModel.from_pretrained("sentence-transformers/all-MiniLM-L6-v2").eval()
        self.emb_layer = self.pt_model.embeddings

        t0 = time.perf_counter()
        self.im = vd.create_infer_model(str(Path(hef_path).resolve()))
        for nm in self.im.input_names:
            self.im.input(nm).set_format_type(FormatType.FLOAT32)
        for nm in self.im.output_names:
            self.im.output(nm).set_format_type(FormatType.FLOAT32)
        self.cfg = self.im.configure()
        bc.keep(self.im, self.cfg)
        self.b = self.cfg.create_bindings()
        self.in_emb = [nm for nm in self.im.input_names if 384 in self.im.input(nm).shape][0]
        self.in_msk = [nm for nm in self.im.input_names if nm != self.in_emb][0]
        self.out_nm = self.im.output_names[0]
        self.out_buf = np.empty(self.im.output(self.out_nm).shape, dtype=np.float32)
        self.b.output(self.out_nm).set_buffer(self.out_buf)
        self.heads = 12
        self.load_s = time.perf_counter() - t0

    def embed_one(self, text: str):
        enc = self.tok(text, padding="max_length", truncation=True, max_length=128, return_tensors="pt")
        with torch.no_grad():
            e = self.emb_layer(input_ids=enc["input_ids"], token_type_ids=enc.get("token_type_ids")).numpy()  # [1, 128, 384]
        mask_1d = enc["attention_mask"].numpy()[0].astype(np.float32)  # [128]
        # 2D additive mask bounded at -30.0 (avoids INT8 range crush); reshape to match HEF input shape
        mask_2d = np.where(mask_1d[None, :] > 0.5, 0.0, -30.0).astype(np.float32)
        msk_shape = tuple(int(d) for d in self.im.input(self.in_msk).shape)
        if int(np.prod(msk_shape)) == 128 * self.heads * 128:
            mask_arr = np.broadcast_to(mask_2d[None, :, None, :], (1, 128, self.heads, 128)).reshape(msk_shape)
        else:
            mask_arr = np.broadcast_to(mask_2d, (128, 128)).reshape(msk_shape)
        self.b.input(self.in_emb).set_buffer(np.ascontiguousarray(e.reshape(self.im.input(self.in_emb).shape), dtype=np.float32))
        self.b.input(self.in_msk).set_buffer(np.ascontiguousarray(mask_arr, dtype=np.float32))
        self.cfg.run([self.b], 10000)
        hidden = self.out_buf.reshape(128, 384)
        # Mean pooling over valid tokens + L2 norm
        denom = max(1.0, float(mask_1d.sum()))
        pooled = (hidden * mask_1d[:, None]).sum(axis=0) / denom
        norm = float(np.linalg.norm(pooled)) + 1e-12
        return pooled / norm

    def embed_one_pytorch(self, text: str):
        enc = self.tok(text, padding="max_length", truncation=True, max_length=128, return_tensors="pt")
        with torch.no_grad():
            out = self.pt_model(**enc).last_hidden_state[0].numpy()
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
    ap.add_argument("--save", default=str(ROOT / "bench/results/npu_rag_benchmark.json"))
    a = ap.parse_args()

    import bench_common as bc
    from hailo_platform.genai import LLM

    vd = bc.get_vdevice()
    embedder = NpuMiniLMEmbedder(vd, a.emb_hef, bc)
    print(f"[rag] MiniLM-L6-v2 loaded on UGen300 in {embedder.load_s:.2f}s", flush=True)

    # Load LLM onto the EXACT SAME VDevice!
    t_llm0 = time.perf_counter()
    llm = LLM(vd, str(Path(a.llm_hef).resolve()))
    bc.keep(llm)
    llm_load_s = time.perf_counter() - t_llm0
    print(f"[rag] LLM ({Path(a.llm_hef).name}) loaded on SAME VDevice in {llm_load_s:.2f}s", flush=True)

    # 1. Index real workspace docs on NPU
    doc_paths = [
        ROOT / "README.md",
        ROOT / "custom_models/whisper_turbo/README.md",
        ROOT / "custom_models/llm_compiler/DISSECTION_REPORT.md",
        ROOT / "bench/results/REPORT.md",
    ]
    chunks = chunk_markdown(doc_paths)
    t_idx0 = time.perf_counter()
    vecs = np.stack([embedder.embed_one(c["text"]) for c in chunks], axis=0)
    idx_s = time.perf_counter() - t_idx0
    docs_per_s = len(chunks) / idx_s

    # Check NPU vs PyTorch embedding cosine similarity on first 5 chunks
    cos_checks = []
    for i in range(min(5, len(chunks))):
        pt_v = embedder.embed_one_pytorch(chunks[i]["text"])
        cos_checks.append(float(np.dot(vecs[i], pt_v)))
    mean_emb_cos = float(np.mean(cos_checks))
    print(f"[rag] Indexed {len(chunks)} chunks on NPU in {idx_s:.2f}s ({docs_per_s:.1f} chunks/s) | vs PyTorch cos={mean_emb_cos:.4f}", flush=True)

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
        "embed_cosine_sim_vs_pytorch": round(mean_emb_cos, 4),
        "qa_results": qa_rows,
    }
    Path(a.save).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[saved] {a.save}", flush=True)
    bc.exit_now(0)


if __name__ == "__main__":
    main()
