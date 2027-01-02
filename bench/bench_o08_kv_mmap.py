"""Benchmark 6-O08 / 8-N02: KVCacheStore read_bytes() vs zero-copy mmap open_buffer().

Runs 5+ alternating samples per arm, measuring both ``tracemalloc`` peak allocations and
process resident memory (``psutil.Process().memory_info().rss`` peak via a sampler thread),
and asserts output equivalence by comparing 8 greedy tokens generated after a legacy load
against 8 greedy tokens generated after an mmap load (``tokens_equal``).

NOTE (8-N02 / 8-C13): the currently committed ``bench/results/o08_kv_mmap_ab.json`` was
produced by the earlier n=1 version without RSS sampling or token-equivalence checking.
Re-run on hardware to refresh it.

Usage:
    .venv/Scripts/python.exe bench/bench_o08_kv_mmap.py --samples 5
"""
from __future__ import annotations

import argparse
import gc
import json
import statistics
import sys
import tempfile
import threading
import time
import tracemalloc
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SAMPLES = 5
EQUIV_PROMPT = [{"role": "user", "content": "List eight short words in English."}]
MB = 1024.0 * 1024.0


class RssPeakSampler:
    """Sample ``psutil.Process().memory_info().rss`` in a background thread to capture peak RSS."""

    def __init__(self, interval_s: float = 0.002, rss_fn: Callable[[], int] | None = None) -> None:
        self.interval_s = max(0.0005, float(interval_s))
        self._rss_fn = rss_fn
        self.rss_before: int = 0
        self.rss_after: int = 0
        self.rss_peak: int = 0
        self.samples_count: int = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _read_rss(self) -> int:
        if self._rss_fn is not None:
            return int(self._rss_fn())
        import psutil

        return int(psutil.Process().memory_info().rss)

    def __enter__(self) -> "RssPeakSampler":
        gc.collect()
        self.rss_before = self._read_rss()
        self.rss_peak = self.rss_before
        self.samples_count = 1
        self._stop.clear()

        def _poll() -> None:
            while not self._stop.is_set():
                cur = self._read_rss()
                self.samples_count += 1
                if cur > self.rss_peak:
                    self.rss_peak = cur
                self._stop.wait(self.interval_s)

        self._thread = threading.Thread(target=_poll, daemon=True, name="rss-peak-sampler")
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self.rss_after = self._read_rss()
        if self.rss_after > self.rss_peak:
            self.rss_peak = self.rss_after
        return False

    @property
    def rss_peak_delta_bytes(self) -> int:
        return max(0, self.rss_peak - self.rss_before)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rss_before_mb": round(self.rss_before / MB, 2),
            "rss_peak_mb": round(self.rss_peak / MB, 2),
            "rss_after_mb": round(self.rss_after / MB, 2),
            "rss_peak_delta_mb": round(self.rss_peak_delta_bytes / MB, 2),
            "rss_samples": self.samples_count,
        }


def _evict_ram(store: Any) -> None:
    store._mem.clear()
    if hasattr(store, "_mem_bytes"):
        store._mem_bytes = 0
    if hasattr(store, "_ram_bytes"):
        store._ram_bytes = 0
    if hasattr(store, "_disk_hits"):
        store._disk_hits.clear()


def _measure_arm(arm: str, store: Any, eng: Any, key: str = "k1") -> dict[str, Any]:
    _evict_ram(store)
    gc.collect()
    with RssPeakSampler() as rss:
        tracemalloc.start()
        t0 = time.perf_counter()
        if arm == "read_bytes":
            b = store.get(key)
            eng.clear_context()
            eng.load_context(b)
            del b
        elif arm == "mmap_open_buffer":
            with store.open_buffer(key) as mm:
                eng.clear_context()
                eng.load_context(mm)
        else:
            tracemalloc.stop()
            raise ValueError(f"Unknown arm: {arm!r}")
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        _, tm_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
    row = {
        "load_total_ms": elapsed_ms,
        "tracemalloc_peak_mb": round(tm_peak / MB, 2),
    }
    row.update(rss.to_dict())
    return row


def _generate_8_tokens_after_load(eng: Any, store: Any, arm: str, key: str = "k1") -> list[str]:
    _evict_ram(store)
    if arm == "read_bytes":
        b = store.get(key)
        eng.clear_context()
        eng.load_context(b)
        del b
    elif arm == "mmap_open_buffer":
        with store.open_buffer(key) as mm:
            eng.clear_context()
            eng.load_context(mm)
    else:
        raise ValueError(f"Unknown arm: {arm!r}")
    return list(
        eng.stream(
            EQUIV_PROMPT,
            max_tokens=8,
            temperature=0.0,
            do_sample=False,
            clear=False,
        )
    )


def run_ab_samples(
    store: Any,
    eng: Any,
    samples: int = DEFAULT_SAMPLES,
    key: str = "k1",
    measure_fn: Callable[[str, Any, Any, str], dict[str, Any]] = _measure_arm,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """Run *samples* (>= 5) alternating measurements of ``read_bytes`` vs ``mmap_open_buffer``."""
    if samples < 5:
        raise ValueError(f"samples must be >= 5, got {samples}")
    arms_order = ("read_bytes", "mmap_open_buffer")
    legacy_rows: list[dict[str, Any]] = []
    mmap_rows: list[dict[str, Any]] = []
    for idx in range(samples):
        order = arms_order if idx % 2 == 0 else tuple(reversed(arms_order))
        for arm in order:
            row = measure_fn(arm, store, eng, key)
            row["sample"] = idx
            if arm == "read_bytes":
                legacy_rows.append(row)
            else:
                mmap_rows.append(row)
    return legacy_rows, mmap_rows, [idx_order for idx in range(samples) for idx_order in (
        list(arms_order) if idx % 2 == 0 else list(reversed(arms_order))
    )]


def _mean_med(rows: list[dict[str, Any]], field: str) -> dict[str, float]:
    vals = [float(r[field]) for r in rows]
    return {
        "mean": round(statistics.fmean(vals), 2),
        "median": round(statistics.median(vals), 2),
        "min": round(min(vals), 2),
        "max": round(max(vals), 2),
    }


def summarize_results(
    legacy_rows: list[dict[str, Any]],
    mmap_rows: list[dict[str, Any]],
    blob_mb: float,
    samples: int,
    legacy_tokens: list[str],
    mmap_tokens: list[str],
    model: str = "Llama3.2-1B-Instruct.hef",
) -> dict[str, Any]:
    tokens_equal = legacy_tokens == mmap_tokens
    leg_ms = _mean_med(legacy_rows, "load_total_ms")
    mm_ms = _mean_med(mmap_rows, "load_total_ms")
    leg_tm = _mean_med(legacy_rows, "tracemalloc_peak_mb")
    mm_tm = _mean_med(mmap_rows, "tracemalloc_peak_mb")
    leg_rss_delta = _mean_med(legacy_rows, "rss_peak_delta_mb")
    mm_rss_delta = _mean_med(mmap_rows, "rss_peak_delta_mb")
    leg_rss_peak = _mean_med(legacy_rows, "rss_peak_mb")
    mm_rss_peak = _mean_med(mmap_rows, "rss_peak_mb")
    return {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "model": model,
        "blob_mb": blob_mb,
        "samples_per_arm": samples,
        "alternating_order": True,
        "read_bytes": {
            "n": len(legacy_rows),
            "load_total_ms": leg_ms,
            "tracemalloc_peak_mb": leg_tm,
            "rss_peak_mb": leg_rss_peak,
            "rss_peak_delta_mb": leg_rss_delta,
            "samples": legacy_rows,
        },
        "mmap_open_buffer": {
            "n": len(mmap_rows),
            "load_total_ms": mm_ms,
            "tracemalloc_peak_mb": mm_tm,
            "rss_peak_mb": mm_rss_peak,
            "rss_peak_delta_mb": mm_rss_delta,
            "samples": mmap_rows,
        },
        "peak_ram_saved_mb": round(leg_tm["median"] - mm_tm["median"], 2),
        "rss_peak_delta_saved_mb": round(leg_rss_delta["median"] - mm_rss_delta["median"], 2),
        "speedup_ms": round(leg_ms["median"] - mm_ms["median"], 2),
        "tokens_equal": tokens_equal,
        "equivalence": {
            "prompt": EQUIV_PROMPT,
            "legacy_tokens": legacy_tokens,
            "mmap_tokens": mmap_tokens,
            "tokens_equal": tokens_equal,
        },
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="6-O08 / 8-N02 KV mmap vs read_bytes benchmark.")
    ap.add_argument("--samples", type=int, default=DEFAULT_SAMPLES,
                    help=f"Samples per arm, alternating order (must be >= 5, default: {DEFAULT_SAMPLES}).")
    args = ap.parse_args(argv)
    if args.samples < 5:
        ap.error("--samples must be >= 5")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from ugen300.llm import KVCacheStore, LLMEngine

    eng = LLMEngine(ROOT / "models" / "genai" / "Llama3.2-1B-Instruct.hef")
    list(eng.stream([{"role": "user", "content": "Hello"}], max_tokens=4, temperature=0.0, do_sample=False))
    raw_blob = bytes(eng.save_context())
    blob_mb = round(len(raw_blob) / MB, 2)

    with tempfile.TemporaryDirectory() as td:
        disk = Path(td)
        store = KVCacheStore(max_items=4, max_ram_mb=256.0, disk_dir=disk, compress_disk=False)
        store.put("k1", raw_blob, async_disk=False)
        if hasattr(store, "flush"):
            store.flush()

        legacy_rows, mmap_rows, _order = run_ab_samples(store, eng, samples=args.samples, key="k1")

        # Output equivalence: generate 8 greedy tokens after legacy load vs mmap load
        legacy_tokens = _generate_8_tokens_after_load(eng, store, "read_bytes", key="k1")
        mmap_tokens = _generate_8_tokens_after_load(eng, store, "mmap_open_buffer", key="k1")

    out = summarize_results(
        legacy_rows=legacy_rows,
        mmap_rows=mmap_rows,
        blob_mb=blob_mb,
        samples=args.samples,
        legacy_tokens=legacy_tokens,
        mmap_tokens=mmap_tokens,
    )
    res_path = ROOT / "bench" / "results" / "o08_kv_mmap_ab.json"
    res_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    assert out["tokens_equal"], (
        f"KV output equivalence FAILED: legacy_tokens={legacy_tokens!r} != mmap_tokens={mmap_tokens!r}"
    )


if __name__ == "__main__":
    main()
