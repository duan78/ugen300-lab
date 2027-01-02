"""Benchmark 6-O05 / P-06 / 8-N02: OpenCV JPEG decode speed & quality for full /2 /4 /8.

Evaluates both:
  - real photo ``bench/assets/zidane.jpg`` upscaled to 5120 px wide (2880x5120), and
  - synthetic 20 MP noise image (3840x5120).

Computes PSNR (reduced decode resized to 640x640 vs full decode resized to 640x640) and
asserts PSNR > 35 dB on the real-photo reduced modes (6-O05 acceptance criterion).

NOTE (8-N02 / 8-C13): the currently committed ``bench/results/o05_jpeg_reduced_decode.json``
was produced by the earlier noise-only version without PSNR checks. Re-run on hardware/host
to refresh it.

Usage:
    .venv/Scripts/python.exe bench/bench_o05_jpeg_reduced.py
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REAL_PHOTO_PATH = ROOT / "bench" / "assets" / "zidane.jpg"
MIN_PSNR_DB = 35.0
TARGET_PSNR_SIDE = 640


def compute_psnr(a: np.ndarray, b: np.ndarray) -> float:
    """Compute Peak Signal-to-Noise Ratio (dB) between two uint8 BGR images of identical shape."""
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    if mse == 0.0:
        return 99.0
    return round(10.0 * math.log10((255.0 ** 2) / mse), 2)


def benchmark_jpeg_buffer(
    jpeg_bytes: bytes,
    source_shape: list[int],
    jpeg_kb: float,
    target_side: int = TARGET_PSNR_SIDE,
    runs: int = 5,
) -> dict[str, Any]:
    """Decode *jpeg_bytes* at full, /2, /4, /8; measure timing and PSNR vs full resized to *target_side*."""
    raw = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    decoded: dict[str, np.ndarray] = {}
    results: dict[str, dict[str, Any]] = {}
    for name, flag in (
        ("full", cv2.IMREAD_COLOR),
        ("reduced_2", cv2.IMREAD_REDUCED_COLOR_2),
        ("reduced_4", cv2.IMREAD_REDUCED_COLOR_4),
        ("reduced_8", cv2.IMREAD_REDUCED_COLOR_8),
    ):
        # warmup
        d = cv2.imdecode(raw, flag)
        assert d is not None, f"cv2.imdecode returned None for {name}"
        times: list[float] = []
        for _ in range(runs):
            t0 = time.perf_counter()
            d = cv2.imdecode(raw, flag)
            times.append((time.perf_counter() - t0) * 1000.0)
        decoded[name] = d
        results[name] = {
            "shape": list(d.shape),
            "median_ms": round(sorted(times)[len(times) // 2], 2),
            "min_ms": round(min(times), 2),
        }

    full_ms = results["full"]["median_ms"]
    for name, row in results.items():
        row["speedup_vs_full"] = round(full_ms / max(0.01, row["median_ms"]), 2)

    ref = cv2.resize(decoded["full"], (target_side, target_side), interpolation=cv2.INTER_AREA)
    results["full"]["psnr_vs_full_640_db"] = 99.0
    psnr_by_mode: dict[str, float] = {}
    for name in ("reduced_2", "reduced_4", "reduced_8"):
        cand = cv2.resize(decoded[name], (target_side, target_side), interpolation=cv2.INTER_AREA)
        val = compute_psnr(cand, ref)
        results[name]["psnr_vs_full_640_db"] = val
        psnr_by_mode[name] = val

    return {
        "source_shape": list(source_shape),
        "jpeg_kb": round(float(jpeg_kb), 1),
        "psnr_target_side": target_side,
        "psnr_vs_full_640_db": psnr_by_mode,
        "modes": results,
    }


def encode_upscaled_real_photo(
    src_path: Path = REAL_PHOTO_PATH,
    target_width: int = 5120,
    quality: int = 92,
) -> tuple[bytes, list[int]]:
    """Load a real photo and upscale it to *target_width* px wide, encoded as JPEG."""
    src = cv2.imread(str(src_path))
    assert src is not None, f"Failed to read real photo asset: {src_path}"
    h, w = src.shape[:2]
    target_height = int(round(target_width * h / w))
    big = cv2.resize(src, (target_width, target_height), interpolation=cv2.INTER_LANCZOS4)
    ok, enc = cv2.imencode(".jpg", big, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    assert ok
    return enc.tobytes(), list(big.shape)


def encode_synthetic_noise(shape: tuple[int, int, int] = (3840, 5120, 3), quality: int = 88) -> tuple[bytes, list[int]]:
    """Generate the deterministic synthetic 20 MP noise JPEG for comparison."""
    rng = np.random.default_rng(42)
    img = rng.integers(0, 255, shape, dtype=np.uint8)
    ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    assert ok
    return enc.tobytes(), list(img.shape)


def check_psnr_thresholds(datasets: dict[str, dict[str, Any]], min_psnr_db: float = MIN_PSNR_DB) -> tuple[bool, list[str]]:
    """Assert reduced decode PSNR > *min_psnr_db* for all reduced modes on real-photo datasets."""
    failures: list[str] = []
    for ds_name, ds in datasets.items():
        if not ds_name.startswith("real_photo"):
            continue
        for mode, db in ds.get("psnr_vs_full_640_db", {}).items():
            if float(db) <= min_psnr_db:
                failures.append(f"{ds_name}.{mode}: PSNR {db} dB <= {min_psnr_db} dB")
    return len(failures) == 0, failures


def main() -> None:
    real_bytes, real_shape = encode_upscaled_real_photo(REAL_PHOTO_PATH, target_width=5120, quality=92)
    noise_bytes, noise_shape = encode_synthetic_noise((3840, 5120, 3), quality=88)

    datasets = {
        "real_photo_zidane_5120": benchmark_jpeg_buffer(
            real_bytes, source_shape=real_shape, jpeg_kb=len(real_bytes) / 1024.0
        ),
        "synthetic_noise_5120": benchmark_jpeg_buffer(
            noise_bytes, source_shape=noise_shape, jpeg_kb=len(noise_bytes) / 1024.0
        ),
    }

    psnr_ok, psnr_failures = check_psnr_thresholds(datasets, MIN_PSNR_DB)
    out = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "min_psnr_db_threshold": MIN_PSNR_DB,
        "psnr_ok": psnr_ok,
        "psnr_failures": psnr_failures,
        "datasets": datasets,
    }
    res_path = ROOT / "bench" / "results" / "o05_jpeg_reduced_decode.json"
    res_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    assert psnr_ok, f"JPEG reduced decode PSNR check failed: {psnr_failures}"


if __name__ == "__main__":
    main()
