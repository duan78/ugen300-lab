"""bench_embed_depth_sweep.py - async depth sweep for the native UINT8 embedders (perf follow-up 2027-01-02).

Reuses the u8 child of bench_embed_native.py (same subprocess isolation) and sweeps the
run_async depth: 4 / 8 / 16 / 32 / 64 for minilm_l6_v2_fixed, 8 / 32 for multilingual_e5_small.
Question: is 247.7 ch/s @ depth 8 the USB round-trip ceiling or a submission-overhead ceiling?

Usage: python bench/bench_embed_depth_sweep.py
Output: bench/results/embed_depth_sweep.json
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from bench.bench_embed_native import MODELS, run_phase  # noqa: E402

RES = ROOT / "bench" / "results"

PLAN = {
    "minilm_l6_v2_fixed": [4, 8, 16, 32, 64],
    "multilingual_e5_small": [8, 32],
}


def main() -> None:
    rows: dict = {}
    for name, depths in PLAN.items():
        hef, tables, tok = MODELS[name]
        ref = ROOT / "_tmp" / f"embed_native_ref_{name}.npy"
        ref.parent.mkdir(parents=True, exist_ok=True)
        per_depth = {}
        for depth in depths:
            res = run_phase("u8", name, ref, 64, depth)
            per_depth[str(depth)] = {
                "chunks_s": res.get("uint8_async_chunks_s"),
                "sync_chunks_s": res.get("uint8_sync_chunks_s"),
                "status": res.get("status"),
            }
            print(f"[depth-sweep] {name} depth={depth} -> {per_depth[str(depth)]}", flush=True)
        rows[name] = per_depth

    out = {
        "status": "ok",
        "hailo_rt": "5.5.0",
        "note": "vision-side sweep already done (bench/results/async_pipeline.json): "
                "depth 8-16 plateau, deeper ~0 gain. This file is the embedder side.",
        "rows": rows,
    }
    RES.mkdir(exist_ok=True)
    (RES / "embed_depth_sweep.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
