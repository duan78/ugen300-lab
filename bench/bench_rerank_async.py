"""bench_rerank_async.py - Measure NpuReranker sync vs async (depth=8) on the UGen300."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ugen300.device import UGenDevice, exit_now  # noqa: E402
from ugen300.rerank import NpuReranker  # noqa: E402


def main() -> None:
    dev = UGenDevice()
    dev.open()
    rr = NpuReranker(device=dev)
    docs = (
        ["USB 3 link power management caused disconnects on Windows"] * 10
        + ["Chocolate cake recipe with flour butter sugar"] * 10
    )
    rr.rank("USB disconnect", docs[:2])

    t0 = time.perf_counter()
    rs = rr.rank("USB disconnect", docs)
    sync_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    ra = rr.rank_async("USB disconnect", docs, depth=8)
    async_ms = (time.perf_counter() - t0) * 1000.0

    out = {
        "model": "ms_marco_reranker",
        "status": "ok",
        "n_docs": len(docs),
        "zero_pt": rr.zero_pt,
        "torch_loaded": "torch" in sys.modules,
        "sync_ms": round(sync_ms, 1),
        "async8_ms": round(async_ms, 1),
        "speedup": round(sync_ms / max(0.1, async_ms), 2),
        "ms_per_doc_sync": round(sync_ms / len(docs), 2),
        "ms_per_doc_async8": round(async_ms / len(docs), 2),
        "top3_sync": rs[:3],
        "top3_async8": ra[:3],
    }
    p = ROOT / "bench" / "results" / "rerank_async_unlock.json"
    p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2), flush=True)
    exit_now(0)


if __name__ == "__main__":
    main()
