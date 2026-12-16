"""Multi-stream async queue scaling & 30s heterogeneous concurrent NPU pipeline test."""
from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import bench.bench_common as bc
from hailo_platform import FormatType
RES = ROOT / "bench" / "results"


def find_hef(stem: str) -> Path:
    for d in (ROOT / "models" / "zoo_bench", ROOT / "models" / "vision"):
        p = d / f"{stem}.hef"
        if p.exists():
            return p
    raise FileNotFoundError(stem)


def bench_queue_depth(vd, stem: str, depths=(1, 2, 4, 8, 16), iters=80) -> dict:
    p = find_hef(stem)
    m = vd.create_infer_model(str(p))
    for i in m.inputs:
        i.set_format_type(FormatType.UINT8)
    for o in m.outputs:
        o.set_format_type(FormatType.FLOAT32)
    cm = m.configure()
    bc.keep(m, cm)

    in_sp = [(i.name, i.shape) for i in m.inputs]
    out_sp = [(o.name, o.shape) for o in m.outputs]
    x_map = {n: np.random.randint(0, 255, size=sh, dtype=np.uint8) for n, sh in in_sp}

    max_q = max(depths)
    pool_out = [{on: np.empty(osh, dtype=np.float32) for on, osh in out_sp} for _ in range(max_q)]
    pool_bind = []
    for q in range(max_q):
        b = cm.create_bindings(output_buffers=pool_out[q])
        for n, arr in x_map.items():
            b.input(n).set_buffer(arr)
        pool_bind.append(b)

    # Warmup
    cm.run([pool_bind[0]], 30000)

    out_rows = {}
    for q in depths:
        batches = max(4, iters // q)
        t0 = time.perf_counter()
        for _ in range(batches):
            cm.run(pool_bind[:q], 30000)
        el = time.perf_counter() - t0
        total_frames = batches * q
        out_rows[f"q{q}"] = {
            "fps": round(total_frames / el, 1),
            "ms_per_frame_eff": round((el / total_frames) * 1000.0, 2),
        }
    return out_rows


def bench_concurrent_streams(vd, stems: list[str], duration_s: float = 25.0) -> dict:
    loaded = []
    for st in stems:
        p = find_hef(st)
        m = vd.create_infer_model(str(p))
        for i in m.inputs:
            i.set_format_type(FormatType.UINT8)
        for o in m.outputs:
            o.set_format_type(FormatType.FLOAT32)
        cm = m.configure()
        bc.keep(m, cm)
        out_bufs = {o.name: np.empty(o.shape, dtype=np.float32) for o in m.outputs}
        b = cm.create_bindings(output_buffers=out_bufs)
        for i in m.inputs:
            b.input(i.name).set_buffer(np.random.randint(0, 255, size=i.shape, dtype=np.uint8))
        cm.run([b], 30000)
        loaded.append((st, cm, b))

    stop_evt = threading.Event()
    stats = {st: [] for st in stems}

    def worker(st, cm, b):
        while not stop_evt.is_set():
            ts = time.perf_counter()
            cm.run([b], 30000)
            stats[st].append((time.perf_counter() - ts) * 1000.0)

    threads = [threading.Thread(target=worker, args=item, daemon=True) for item in loaded]
    t0 = time.perf_counter()
    for th in threads:
        th.start()
    time.sleep(duration_s)
    stop_evt.set()
    for th in threads:
        th.join()
    elapsed = time.perf_counter() - t0

    per_stream = {}
    tot_inf = 0
    for st, lats in stats.items():
        n = len(lats)
        tot_inf += n
        # Compare first 20% vs last 20% to check sustained throttling
        k = max(1, n // 5)
        first_ms = float(np.mean(lats[:k]))
        last_ms = float(np.mean(lats[-k:]))
        per_stream[st] = {
            "frames": n,
            "fps": round(n / elapsed, 1),
            "mean_ms": round(float(np.mean(lats)), 2),
            "p95_ms": round(float(np.percentile(lats, 95)), 2),
            "early_ms": round(first_ms, 2),
            "late_ms": round(last_ms, 2),
            "drift_pct": round(((last_ms - first_ms) / first_ms) * 100.0, 2),
        }
    return {
        "duration_s": round(elapsed, 2),
        "total_inferences": tot_inf,
        "aggregate_fps": round(tot_inf / elapsed, 1),
        "streams": per_stream,
    }


def main():
    vd = bc.get_vdevice()
    bc.keep(vd)

    q_models = [
        "squeezenet_v1.1",
        "mobilenet_v2_1.0",
        "repvgg_a0_person_reid_512",
        "yolox_tiny",
        "nanodet_repvgg_a12",
        "lightface_slim",
        "paddle_ocr_v6_tiny_recognition",
    ]
    q_results = {}
    for st in q_models:
        q_results[st] = bench_queue_depth(vd, st, depths=(1, 2, 4, 8, 16), iters=96)
        print(f"[queue] {st}: {q_results[st]}", flush=True)

    # Run 25s continuous 5-stream heterogeneous pipeline on the same VDevice
    conc = bench_concurrent_streams(
        vd,
        [
            "nanodet_repvgg_a12",
            "lightface_slim",
            "repvgg_a0_person_reid_512",
            "paddle_ocr_v6_tiny_recognition",
            "yamnet",
        ],
        duration_s=25.0,
    )
    print("[concurrent 5-stream 25s]:", json.dumps(conc, indent=2), flush=True)

    out = {"queue_scaling": q_results, "concurrent_5stream_25s": conc}
    (RES / "multistream_scaling.json").write_text(json.dumps(out, indent=2))
    bc.exit_now(0)


if __name__ == "__main__":
    main()
