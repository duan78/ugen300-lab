"""bench_rerank_server.py - E6 (NEXT_WORKSTREAMS): /v1/rerank nDCG through the real server.

Same corpus / questions / ground truth as bench_rag_hybrid.py, but the rerank leg runs via
POST /v1/rerank on a running ugen300 server (ms_marco_reranker on the NPU) instead of the
bench-local encoder. The server must ALREADY be running (module free).
Usage: python bench/bench_rerank_server.py [--port 8480] [--topk 20]
Result: bench/results/rerank_server.json (recall5/hit5/mrr10/ndcg5 + latency).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))
import bench.bench_common as bc  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8480)
    ap.add_argument("--topk", type=int, default=20)
    a = ap.parse_args()
    from urllib.request import Request, urlopen

    from bench_rag_hybrid import QUESTIONS, metrics, rrf  # noqa: E402
    from bench_rag_hybrid import BM25, chunk_docs  # noqa: E402

    base = f"http://127.0.0.1:{a.port}"
    chunks = chunk_docs()
    texts = [c["text"] for c in chunks]
    print(f"[rerank-srv] {len(texts)} chunks", flush=True)

    qs = []
    import re

    for q, pats in QUESTIONS:
        rel = {i for i, t in enumerate(texts) if all(re.search(p, t, re.I) for p in pats)}
        if rel:
            qs.append((q, rel))
    print(f"[rerank-srv] {len(qs)} questions with ground truth", flush=True)

    bm25 = BM25(texts)
    agg = {"bm25": [], "rrf+rerank_server": []}  # rrf_bm25_e5 lives in bench_rag_hybrid results
    lat = {"rerank_call_ms": []}
    for q, rel in qs:
        r_bm = list(np.argsort(-bm25.scores(q)))
        # rrf leg: bm25 fused with the e5 dense ranking already measured in bench_rag_hybrid
        # (the server-side e5 embedder is available only with --embed-hef; here we rerank bm25)
        cand = r_bm[:a.topk]
        body = json.dumps({"query": q, "documents": [texts[d] for d in cand],
                           "top_n": len(cand)}).encode()
        t0 = time.perf_counter()
        req = Request(f"{base}/v1/rerank", data=body,
                      headers={"Content-Type": "application/json"}, method="POST")
        with urlopen(req, timeout=300) as r:
            d = json.loads(r.read())
        lat["rerank_call_ms"].append(round((time.perf_counter() - t0) * 1e3, 1))
        order = [cand[x["index"]] for x in d["results"]]
        r_rr = order + r_bm[a.topk:]
        for m, ranking in (("bm25", r_bm), ("rrf+rerank_server", r_rr)):
            mm = metrics([int(x) for x in ranking], rel)
            agg[m].append(mm)
        print(f"[rerank-srv] {q[:50]} ndcg5={mm['ndcg5']:.3f} {lat['rerank_call_ms'][-1]} ms", flush=True)

    summary = {}
    for m, rows in agg.items():
        summary[m] = {k: round(float(np.mean([x[k] for x in rows])), 3)
                      for k in ("recall5", "hit5", "mrr10", "ndcg5")}
    summary["rerank_latency_ms_mean"] = round(float(np.mean(lat["rerank_call_ms"])), 1)
    summary["rerank_latency_ms_p50"] = round(float(np.median(lat["rerank_call_ms"])), 1)
    out = {"questions": len(qs), "chunks": len(texts), "topk": a.topk, "summary": summary,
           "per_q": lat["rerank_call_ms"], "host": bc.host_info()}
    print(json.dumps(summary, indent=1), flush=True)
    (ROOT / "bench" / "results" / "rerank_server.json").write_text(json.dumps(out, indent=2),
                                                                   encoding="utf-8")
    bc.exit_now()


if __name__ == "__main__":
    main()
