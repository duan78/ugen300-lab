"""Subprocess worker: run a pair of Whisper-turbo encoder HEFs on a batch [N, 500, 1280] on UGen300."""
import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "bench"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hefs", required=True, help="comma-separated HEF paths (1 or 2)")
    ap.add_argument("--in-npy", required=True)
    ap.add_argument("--out-npy", required=True)
    ap.add_argument("--stats-json", default="")
    ap.add_argument("--dim", type=int, default=1280)
    ap.add_argument("--center-between", action="store_true",
                    help="re-center the residual stream between chained HEFs (QuaRot chains: RMS is not mean-invariant)")
    a = ap.parse_args()

    import bench_common as bc
    from hailo_platform import FormatType

    hef_paths = [p.strip() for p in a.hefs.split(",") if p.strip()]
    x = np.load(a.in_npy).astype(np.float32)  # [N, 500, dim]
    n = x.shape[0]

    t0 = time.perf_counter()
    vd = bc.get_vdevice()
    stages = []
    for p in hef_paths:
        im = vd.create_infer_model(str(Path(p).resolve()))
        im.input().set_format_type(FormatType.FLOAT32)
        im.output().set_format_type(FormatType.FLOAT32)
        in_sh = tuple(int(d) for d in im.input().shape)
        out_sh = tuple(int(d) for d in im.output().shape)
        cfg = im.configure()
        bc.keep(im, cfg)
        b = cfg.create_bindings()
        ob = np.empty(out_sh, dtype=np.float32)
        b.output().set_buffer(ob)
        stages.append((in_sh, cfg, b, ob))
    load_s = time.perf_counter() - t0

    outs = np.empty((n, 500, a.dim), dtype=np.float32)
    per_win_s = []
    t1 = time.perf_counter()
    for i in range(n):
        ts = time.perf_counter()
        cur = x[i]
        for si, (in_sh, cfg, b, ob) in enumerate(stages):
            if a.center_between and si > 0:
                cur = cur - cur.mean(axis=-1, keepdims=True)
            b.input().set_buffer(np.ascontiguousarray(cur.reshape(in_sh), dtype=np.float32))
            cfg.run([b], 30000)
            cur = ob
        outs[i] = cur.reshape(500, a.dim)
        per_win_s.append(time.perf_counter() - ts)
    run_s = time.perf_counter() - t1

    np.save(a.out_npy, outs)
    stats = {"load_s": load_s, "run_s": run_s, "n_windows": n, "per_win_s": per_win_s}
    if a.stats_json:
        Path(a.stats_json).write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"[pair-worker] {len(hef_paths)} HEFs | load={load_s:.2f}s | {n} wins in {run_s:.2f}s ({run_s/n*1000:.1f} ms/win)", flush=True)
    bc.exit_now(0)


if __name__ == "__main__":
    main()
