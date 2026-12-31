"""bench_server_ipc.py - V5 (NEXT_WORKSTREAMS): base64-JSON-lines vs shared-memory arena.

Phases:
  micro   Module-free. Round-trips payloads (STT window 1.5 MB, audio 8 MB, 4K image 25 MB)
          between two threads over (a) a JSON line with base64 on an OS pipe and (b) an
          arena descriptor on the same pipe with the bytes in multiprocessing.shared_memory.
          This is the transport cost itself (encode + write + read + decode), no NPU.
  server  Real server + module: POST /v1/vision/infer with a generated 4K frame, arena ON
          vs UGEN_IPC_SHM=0, wall + /v1/telemetry ipc stats. Run when the module is free.
  merge   Combine into bench/results/server_ipc.json.
Usage:
  python bench/bench_server_ipc.py micro
  python bench/bench_server_ipc.py server [--port 8480] [--reps 5]
  python bench/bench_server_ipc.py merge
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import bench.bench_common as bc  # noqa: E402

RES = ROOT / "bench" / "results"
SIZES_MB = {"stt_window": 1.5, "audio_8mb": 8.0, "image_4k": 25.0}


def _pipe_b64_roundtrip(data: bytes) -> float:
    """JSON line + base64 over an OS pipe, two threads (the pre-V5 transport)."""
    r_fd, w_fd = os.pipe()
    done = threading.Event()

    def reader():
        with os.fdopen(r_fd, "rb") as f:
            line = f.readline()
        blob = json.loads(line)["payload"]
        base64.b64decode(blob)
        done.set()

    t = threading.Thread(target=reader, daemon=True)
    t.start()
    t0 = time.perf_counter()
    with os.fdopen(w_fd, "wb") as f:
        f.write(json.dumps({"payload": base64.b64encode(data).decode("ascii")}).encode() + b"\n")
    done.wait(timeout=60)
    dt = time.perf_counter() - t0
    t.join(timeout=5)
    return dt


def _pipe_shm_roundtrip(data: bytes, arena) -> float:
    """Arena descriptor over the same pipe, bytes zero-copied from shared memory (V5)."""
    r_fd, w_fd = os.pipe()
    done = threading.Event()

    def reader():
        with os.fdopen(r_fd, "rb") as f:
            line = f.readline()
        d = json.loads(line)["payload"]
        view = arena.get(d)  # zero-copy view
        bytes(view)          # the worker-side consume (decode/copy)
        done.set()

    t = threading.Thread(target=reader, daemon=True)
    t.start()
    t0 = time.perf_counter()
    d = arena.put(data)
    with os.fdopen(w_fd, "wb") as f:
        f.write(json.dumps({"payload": d}).encode() + b"\n")
    done.wait(timeout=60)
    dt = time.perf_counter() - t0
    arena.release(d)
    t.join(timeout=5)
    return dt


def phase_micro(reps: int = 5) -> dict:
    from ugen300.ipc import PayloadArena

    arena = PayloadArena(size_mb=96.0)
    out: dict = {"reps": reps, "sizes_mb": SIZES_MB, "rows": []}
    rng = np.random.default_rng(11)
    try:
        for name, mb in SIZES_MB.items():
            data = rng.integers(0, 255, int(mb * 1024 * 1024), dtype=np.uint8).tobytes()
            b64_t, shm_t = [], []
            for _ in range(reps):
                b64_t.append(_pipe_b64_roundtrip(data))
                shm_t.append(_pipe_shm_roundtrip(data, arena))
            row = {
                "payload": name, "mb": mb,
                "b64_ms": round(min(b64_t) * 1000, 1),
                "shm_ms": round(min(shm_t) * 1000, 1),
                "b64_ms_med": round(sorted(b64_t)[len(b64_t) // 2] * 1000, 1),
                "shm_ms_med": round(sorted(shm_t)[len(shm_t) // 2] * 1000, 1),
            }
            row["gain_pct"] = round(100.0 * (1 - row["shm_ms"] / row["b64_ms"]), 1) if row["b64_ms"] else None
            out["rows"].append(row)
            print(f"[ipc-micro] {row}", flush=True)
    finally:
        arena.close()
    return out


def phase_server(port: int, reps: int) -> dict:
    """4K image through the real server; run twice (arena on / off) from the caller."""
    from urllib.request import Request, urlopen

    import cv2
    from PIL import Image

    # realistic 4K content (a real photo upscaled): a random-noise 4K JPEG can exceed the
    # server's 16 MB MAX_REQUEST_BYTES; a photo lands ~1-2 MB and matches production
    src = sorted((ROOT / "custom_models" / "_downloads" / "coco_val2017" / "val2017").glob("*.jpg"))
    assert src, "COCO val2017 not found"
    im = Image.open(src[0]).convert("RGB").resize((3840, 2160), Image.LANCZOS)
    img = np.asarray(im, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    assert ok
    raw = buf.tobytes()
    b64 = base64.b64encode(raw).decode("ascii")
    body = json.dumps({"task": "detect", "image_b64": b64}).encode()
    out: dict = {"jpg_mb": round(len(raw) / 1048576.0, 2), "reps": reps, "walls_s": [], "ipc": None}
    for i in range(reps):
        t0 = time.perf_counter()
        req = Request("http://127.0.0.1:%d/v1/vision/infer" % port, data=body,
                      headers={"Content-Type": "application/json"}, method="POST")
        with urlopen(req, timeout=300) as r:
            json.loads(r.read())
        out["walls_s"].append(round(time.perf_counter() - t0, 3))
        print(f"[ipc-server] rep{i}: {out['walls_s'][-1]}s", flush=True)
    tel = json.loads(urlopen("http://127.0.0.1:%d/v1/telemetry" % port, timeout=30).read())
    out["ipc"] = tel.get("ipc")
    return out


def merge() -> None:
    micro_p = RES / "server_ipc_micro.json"
    runs_p = RES / "server_ipc_server_runs.json"
    merged: dict = {}
    if micro_p.exists():
        merged["micro"] = json.loads(micro_p.read_text(encoding="utf-8"))
    if runs_p.exists():
        merged.update(json.loads(runs_p.read_text(encoding="utf-8")))
    merged["host"] = bc.host_info()
    (RES / "server_ipc.json").write_text(json.dumps(merged, indent=2), encoding="utf-8")
    print(f"[saved] {RES / 'server_ipc.json'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["micro", "server", "merge"])
    ap.add_argument("--port", type=int, default=8480)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--label", default="", help="output suffix (on/off); defaults to the arena env state")
    a = ap.parse_args()

    if a.phase == "micro":
        res = phase_micro(a.reps)
        (RES / "server_ipc_micro.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        bc.exit_now()
    if a.phase == "server":
        res = {"server": phase_server(a.port, a.reps),
               "ipc_disabled": os.environ.get("UGEN_IPC_SHM", "1") == "0"}
        label = a.label or ("off" if res["ipc_disabled"] else "on")
        (RES / ("server_ipc_run_%s.json" % label)).write_text(json.dumps(res, indent=2), encoding="utf-8")
        bc.exit_now()
    merge()
    bc.exit_now()


if __name__ == "__main__":
    main()
