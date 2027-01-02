"""Benchmark 6-O08: KVCacheStore read_bytes() vs zero-copy mmap open_buffer() on a real 48 MB KV blob."""
from __future__ import annotations

import json
import tempfile
import time
import tracemalloc
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ugen300.llm import KVCacheStore, LLMEngine  # noqa: E402


def main() -> None:
    eng = LLMEngine("models/genai/Llama3.2-1B-Instruct.hef")
    list(eng.stream([{"role": "user", "content": "Hello"}], max_tokens=4, temperature=0.0))
    raw_blob = bytes(eng.save_context())
    blob_mb = round(len(raw_blob) / (1024 * 1024), 2)

    with tempfile.TemporaryDirectory() as td:
        disk = Path(td)
        store = KVCacheStore(max_items=4, max_ram_mb=256.0, disk_dir=disk, compress_disk=False)
        store.put("k1", raw_blob, async_disk=False)
        # Evict RAM entry to force disk reads
        store._mem.clear()
        store._ram_bytes = 0

        # 1. Legacy read_bytes() -> Python bytes copy -> load_context()
        tracemalloc.start()
        t0 = time.perf_counter()
        b = store.get("k1")
        eng.clear_context()
        eng.load_context(b)
        legacy_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        _, legacy_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        del b

        # Evict RAM entry again for mmap test
        store._mem.clear()
        store._ram_bytes = 0

        # 2. 6-O08 zero-copy mmap open_buffer() -> load_context(py::buffer)
        tracemalloc.start()
        t0 = time.perf_counter()
        with store.open_buffer("k1") as mm:
            eng.clear_context()
            eng.load_context(mm)
        mmap_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        _, mmap_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

    out = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "model": "Llama3.2-1B-Instruct.hef",
        "blob_mb": blob_mb,
        "read_bytes": {"load_total_ms": legacy_ms, "tracemalloc_peak_mb": round(legacy_peak / (1024 * 1024), 2)},
        "mmap_open_buffer": {"load_total_ms": mmap_ms, "tracemalloc_peak_mb": round(mmap_peak / (1024 * 1024), 2)},
        "peak_ram_saved_mb": round((legacy_peak - mmap_peak) / (1024 * 1024), 2),
        "speedup_ms": round(legacy_ms - mmap_ms, 1),
    }
    res_path = ROOT / "bench" / "results" / "o08_kv_mmap_ab.json"
    res_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
