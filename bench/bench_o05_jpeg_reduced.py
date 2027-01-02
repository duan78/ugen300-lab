"""Benchmark 6-O05 / P-06: OpenCV JPEG decode speed for full /2 /4 /8 on a 5120x3840 (20 MP) JPEG."""
from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    rng = np.random.default_rng(42)
    # Realistic 20 MP photo size (5120x3840)
    img = rng.integers(0, 255, (3840, 5120, 3), dtype=np.uint8)
    ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    assert ok
    raw = np.frombuffer(enc.tobytes(), dtype=np.uint8)
    jpeg_kb = round(len(enc) / 1024.0, 1)

    results = {}
    for name, flag in (
        ("full", cv2.IMREAD_COLOR),
        ("reduced_2", cv2.IMREAD_REDUCED_COLOR_2),
        ("reduced_4", cv2.IMREAD_REDUCED_COLOR_4),
        ("reduced_8", cv2.IMREAD_REDUCED_COLOR_8),
    ):
        # warmup
        d = cv2.imdecode(raw, flag)
        assert d is not None
        times = []
        for _ in range(5):
            t0 = time.perf_counter()
            d = cv2.imdecode(raw, flag)
            times.append((time.perf_counter() - t0) * 1000.0)
        results[name] = {
            "shape": list(d.shape),
            "median_ms": round(sorted(times)[len(times) // 2], 2),
            "min_ms": round(min(times), 2),
        }

    full_ms = results["full"]["median_ms"]
    for name, row in results.items():
        row["speedup_vs_full"] = round(full_ms / max(0.01, row["median_ms"]), 2)

    out = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "source_shape": [3840, 5120, 3],
        "jpeg_kb": jpeg_kb,
        "modes": results,
    }
    res_path = ROOT / "bench" / "results" / "o05_jpeg_reduced_decode.json"
    res_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
