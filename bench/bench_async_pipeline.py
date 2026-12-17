"""bench_async_pipeline.py - deep async pipelining on the UGen300 (AMELIORATIONS Â§2 / AUDIT Â§5).

Compares, for several models, three submission modes with UINT8 inputs:
  sync      : run([b]) one frame at a time
  batch-N   : run([b1..bN]) blocking batch of N bindings
  async-D   : a sliding window of D in-flight run_async() jobs (D = 1..64); a new job is
              submitted as soon as the oldest completes, so USB transfers overlap compute.
Reports frames/s and the effective ms/frame; also host CPU time per frame (process time),
relevant for a minimal host (Pi 4 class).
"""
from __future__ import annotations

import collections
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import bench.bench_common as bc  # noqa: E402
from hailo_platform import FormatType  # noqa: E402

MODELS = [
    "squeezenet_v1.1", "mobilenet_v2_1.0", "repvgg_a0_person_reid_512", "yolox_tiny",
    "nanodet_repvgg_a12", "yolov8n", "yolov11n", "lightface_slim", "paddle_ocr_v6_tiny_recognition",
    "fast_depth", "yolo26n_sem",
]
DEPTHS = [1, 2, 4, 8, 16, 32, 64]


def find_hef(stem):
    for d in ("zoo_bench", "vision"):
        p = ROOT / "models" / d / f"{stem}.hef"
        if p.exists():
            return p
    raise FileNotFoundError(stem)


def main():
    vd = bc.get_vdevice()
    out = {}
    try:
        for stem in MODELS:
            p = find_hef(stem)
            m = vd.create_infer_model(str(p))
            for i in m.inputs:
                i.set_format_type(FormatType.UINT8)
            for o in m.outputs:
                try:
                    o.set_format_type(FormatType.FLOAT32)
                except Exception:  # noqa: BLE001
                    pass
            cm = m.configure()
            bc.keep(m, cm)
            n_pool = max(DEPTHS)
            pool = []
            for _ in range(n_pool):
                b = cm.create_bindings()
                for i in m.inputs:
                    b.input(i.name).set_buffer(np.random.randint(0, 255, i.shape, dtype=np.uint8))
                for o in m.outputs:
                    dt = np.uint8 if o.format.type == FormatType.UINT8 else np.float32
                    b.output(o.name).set_buffer(np.empty(o.shape, dtype=dt))
                pool.append(b)
            bc.keep(pool)
            for _ in range(5):
                cm.run([pool[0]], 30000)

            row = {"async_queue_size": cm.get_async_queue_size()}
            # sync
            n = 60
            t0, c0 = time.perf_counter(), time.process_time()
            for _ in range(n):
                cm.run([pool[0]], 30000)
            el, cpu = time.perf_counter() - t0, time.process_time() - c0
            row["sync"] = {"fps": round(n / el, 1), "ms": round(el / n * 1e3, 2), "host_cpu_ms": round(cpu / n * 1e3, 3)}
            # blocking batch 8 / 16
            for bs in (8, 16):
                reps = max(4, 160 // bs)
                t0, c0 = time.perf_counter(), time.process_time()
                for _ in range(reps):
                    cm.run(pool[:bs], 30000)
                el, cpu = time.perf_counter() - t0, time.process_time() - c0
                row[f"batch{bs}"] = {"fps": round(reps * bs / el, 1), "ms": round(el / (reps * bs) * 1e3, 2),
                                     "host_cpu_ms": round(cpu / (reps * bs) * 1e3, 3)}
            # sliding-window async
            for depth in DEPTHS:
                total = max(120, depth * 6)
                q = collections.deque()
                submitted = done = 0
                t0, c0 = time.perf_counter(), time.process_time()
                err = None
                try:
                    while done < total:
                        while submitted < total and len(q) < depth:
                            cm.wait_for_async_ready(timeout_ms=30000)
                            q.append(cm.run_async([pool[submitted % n_pool]], lambda completion_info: None))
                            submitted += 1
                        q.popleft().wait(30000)
                        done += 1
                except Exception as e:  # noqa: BLE001
                    err = f"{type(e).__name__}: {e}"
                el, cpu = time.perf_counter() - t0, time.process_time() - c0
                row[f"async{depth}"] = ({"fps": round(done / el, 1), "ms": round(el / max(done, 1) * 1e3, 2),
                                         "host_cpu_ms": round(cpu / max(done, 1) * 1e3, 3)} if not err else {"error": err})
                if err:
                    break
            best = max((v["fps"], k) for k, v in row.items() if isinstance(v, dict) and "fps" in v)
            row["best"] = {"mode": best[1], "fps": best[0], "speedup_vs_sync": round(best[0] / row["sync"]["fps"], 2)}
            out[stem] = {"hef_mb": round(p.stat().st_size / 1e6, 2), "input": [list(i.shape) for i in m.inputs], **row}
            print(f"[async] {stem}: sync {row['sync']['fps']} fps | b8 {row['batch8']['fps']} | "
                  + " ".join(f"a{d}={row.get(f'async{d}', {}).get('fps')}" for d in DEPTHS)
                  + f" | best {best[1]} x{row['best']['speedup_vs_sync']}", flush=True)
        (ROOT / "bench" / "results" / "async_pipeline.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    except Exception:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        if out:
            (ROOT / "bench" / "results" / "async_pipeline.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    finally:
        bc.exit_now(0)


if __name__ == "__main__":
    main()
