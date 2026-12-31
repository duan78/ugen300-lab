"""bench_multinet.py - one HEF with 2 networks joined vs 2 separate HEFs (AUDIT §4, challenge #6).

joined_mnv4x2.hef : mobilenetv4_conv_small x2 joined into ONE network group (DFC join),
                    one inference call processes both inputs.
single_a.hef      : same model alone (same quantization recipe), loaded TWICE on the same
                    VDevice -> the scheduler switches between two network groups.
Measures pairs/s (one image through each of the two networks) in sync and async modes.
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

D = ROOT / "custom_models" / "_downloads" / "joined_mnv4x2"


def setup(vd, hef):
    m = vd.create_infer_model(str(hef))
    for i in m.inputs:
        i.set_format_type(FormatType.UINT8)
    for o in m.outputs:
        o.set_format_type(FormatType.FLOAT32)
    cm = m.configure()
    bc.keep(m, cm)
    binds = []
    for _ in range(16):
        b = cm.create_bindings()
        for i in m.inputs:
            b.input(i.name).set_buffer(np.random.randint(0, 255, i.shape, dtype=np.uint8))
        for o in m.outputs:
            b.output(o.name).set_buffer(np.empty(o.shape, np.float32))
        binds.append(b)
    bc.keep(binds)
    return m, cm, binds


def sync_rate(fn, n=200):
    for _ in range(10):
        fn()
    t = time.perf_counter()
    for _ in range(n):
        fn()
    return n / (time.perf_counter() - t)


def pick_depth(sync_fps: float, target_inflight_s: float = 0.2, cap: int = 32) -> int:
    """Per-model async depth: keep ~target_inflight_s of frames in flight, clamped [1, cap]."""
    if not sync_fps or sync_fps <= 0:
        return 8
    return max(1, min(cap, round(target_inflight_s * sync_fps)))


def async_rate(cms_binds, depth=8, n=400):
    q = collections.deque()
    t = time.perf_counter()
    done = sub = 0
    while done < n:
        while sub < n and len(q) < depth:
            for cm, binds in cms_binds:
                cm.wait_for_async_ready(timeout_ms=10000)
                q.append(cm.run_async([binds[sub % len(binds)]], lambda completion_info: None))
            sub += 1
        for _ in range(len(cms_binds)):
            q.popleft().wait(10000)
        done += 1
    return n / (time.perf_counter() - t)


def main():
    vd = bc.get_vdevice()
    try:
        mj, cmj, bj = setup(vd, D / "joined_mnv4x2.hef")
        m1, cm1, b1 = setup(vd, D / "single_a.hef")
        m2, cm2, b2 = setup(vd, D / "single_a.hef")
        res = {
            "joined_hef_mb": round((D / "joined_mnv4x2.hef").stat().st_size / 1e6, 2),
            "single_hef_mb": round((D / "single_a.hef").stat().st_size / 1e6, 2),
            "joined_inputs": [i.name for i in mj.inputs],
            "single_alone_sync_fps": round(sync_rate(lambda: cm1.run([b1[0]], 10000)), 1),
            "joined_sync_pairs_per_s": round(sync_rate(lambda: cmj.run([bj[0]], 10000)), 1),
            "two_hefs_alternating_sync_pairs_per_s": round(sync_rate(lambda: (cm1.run([b1[0]], 10000), cm2.run([b2[0]], 10000))), 1),
        }
        # per-model async depth instead of a fixed 8: each config is measured at its own
        # saturation point (~200 ms of frames in flight, derived from its sync rate)
        dj = pick_depth(res["joined_sync_pairs_per_s"])
        d2 = pick_depth(res["two_hefs_alternating_sync_pairs_per_s"])
        d1 = pick_depth(res["single_alone_sync_fps"])
        res[f"joined_async{dj}_pairs_per_s"] = round(async_rate([(cmj, bj)], depth=dj), 1)
        res[f"two_hefs_async{d2}_pairs_per_s"] = round(async_rate([(cm1, b1), (cm2, b2)], depth=d2), 1)
        res[f"single_alone_async{d1}_fps"] = round(async_rate([(cm1, b1)], depth=d1), 1)
        res["async_depths"] = {"joined": dj, "two_hefs": d2, "single_alone": d1}
        print(json.dumps(res, indent=2), flush=True)
        (ROOT / "bench" / "results" / "multinet_joined_vs_separate.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    except Exception:  # noqa: BLE001
        import traceback
        traceback.print_exc()
    finally:
        bc.exit_now()


if __name__ == "__main__":
    main()
