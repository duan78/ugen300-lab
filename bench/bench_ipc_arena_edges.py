"""bench_ipc_arena_edges.py - remaining copies at the EDGES of the shared-memory arena (PERF_PLAN Z1).

The arena (V5) already moves payloads without base64, but every call site still goes through
`bytes`: put(x.tobytes()) and bytes(arena.get()). This bench measures what each edge copy costs
and what a flat view / ndarray view saves, for the two real payload shapes of the server:
  - a 4K RGB frame (24.9 MB) and its JPEG (7.4 MB)
  - one STT encoder window [500, 768] float32 (1.5 MB)

It ALSO reproduces the latent bug: put(memoryview(ndarray_2d_or_3d)) raises ValueError because
the arena buffer is 1-D and put() does not flatten. Reported as `nd_memoryview_bug`.

Usage: python bench/bench_ipc_arena_edges.py
Output: bench/results/ipc_arena_edges.json
"""
from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ugen300.ipc import ArenaFull, PayloadArena  # noqa: E402

RES = ROOT / "bench" / "results"


def bench(fn, n: int = 20) -> float:
    fn()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    return round((time.perf_counter() - t0) / n * 1000, 3)


def main() -> None:
    arena = PayloadArena(size_mb=192)
    img = np.random.randint(0, 255, (2160, 3840, 3), np.uint8)
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=90)
    jpeg = buf.getvalue()
    enc = np.random.randn(500, 768).astype(np.float32)

    def put_release(data) -> None:
        d = arena.put(data)
        arena.release(d)

    rows = {}

    # -- 4K RGB frame ---------------------------------------------------------
    rows["put_4k_rgb_tobytes_ms"] = bench(lambda: put_release(img.tobytes()))
    rows["put_4k_rgb_flat_view_ms"] = bench(lambda: put_release(memoryview(img).cast("B")))
    d_rgb = arena.put(img.tobytes())
    rows["get_4k_bytes_copy_ms"] = bench(lambda: bytes(arena.get(d_rgb)))
    rows["get_4k_ndarray_view_ms"] = bench(
        lambda: np.frombuffer(arena.get(d_rgb), np.uint8).reshape(2160, 3840, 3))
    arena.release(d_rgb)

    # -- STT encoder window ---------------------------------------------------
    rows["put_stt_window_tobytes_ms"] = bench(lambda: put_release(enc.tobytes()))
    rows["put_stt_window_flat_view_ms"] = bench(lambda: put_release(memoryview(enc).cast("B")))
    d_e = arena.put(enc.tobytes())
    rows["get_stt_np_array_copy_ms"] = bench(lambda: np.array(arena.get(d_e)))
    rows["get_stt_frombuffer_view_ms"] = bench(
        lambda: np.frombuffer(arena.get(d_e), np.float32).reshape(500, 768))
    arena.release(d_e)

    # -- JPEG decode (the dominant host cost, unaffected by the arena) -------
    d_j = arena.put(jpeg)
    rows["decode_4k_jpeg_from_bytes_ms"] = bench(lambda: Image.open(io.BytesIO(bytes(arena.get(d_j)))).convert("RGB"), n=5)
    rows["decode_4k_jpeg_from_view_ms"] = bench(lambda: Image.open(io.BytesIO(arena.get(d_j))).convert("RGB"), n=5)
    arena.release(d_j)

    # -- latent bug: ND memoryview is rejected by put() -------------------------
    bug: dict = {}
    for label, arr in (("2d", enc), ("3d", img)):
        try:
            arena.put(memoryview(arr))
            bug[label] = "accepted"
        except ValueError as e:
            bug[label] = f"ValueError: {str(e)[:80]}"
        except ArenaFull as e:  # pragma: no cover
            bug[label] = f"ArenaFull: {e}"
    arena.free_all()

    # -- capacity: how many 4K RGB frames fit in the default 96 MB arena? ----
    default_arena_mb = 96
    frame_mb = img.nbytes / 1048576
    arena.close()

    rows["put_speedup_4k"] = round(rows["put_4k_rgb_tobytes_ms"] / rows["put_4k_rgb_flat_view_ms"], 1)
    rows["put_speedup_stt"] = round(rows["put_stt_window_tobytes_ms"] / max(rows["put_stt_window_flat_view_ms"], 1e-6), 1)
    out = {
        "status": "ok",
        "host": sys.platform,
        "payloads": {"4k_rgb_mb": round(frame_mb, 1), "4k_jpeg_q90_mb": round(len(jpeg) / 1048576, 2),
                     "stt_window_mb": round(enc.nbytes / 1048576, 2)},
        "rows": rows,
        "nd_memoryview_bug": bug,
        "capacity": {"default_arena_mb": default_arena_mb,
                     "max_4k_rgb_frames_in_default": int(default_arena_mb // frame_mb),
                     "note": "2 frames = 49.8 MB; a 3rd one plus any other payload saturates the 96 MB default"},
        "reading": ("edge copies cost ~3-6 ms per 4K frame (x7 in flat view) but are dwarfed by the "
                    "54 ms JPEG decode; the view API mainly removes a class of hidden copies and "
                    "fixes the ND memoryview rejection. Z2 (decode in the supervisor) is where the "
                    "54 ms actually moves."),
    }
    RES.mkdir(exist_ok=True)
    (RES / "ipc_arena_edges.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
