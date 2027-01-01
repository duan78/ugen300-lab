"""Repro 1 (3.3): ms_marco_reranker.hef run_async() -> native HailoRT 5.5.0 abort (0xC0000409).

LOCAL REPRO - do NOT publish externally without Arnaud's explicit approval.

Environment: Windows 11 / HailoRT 5.5.0 / ASUS UGen300 (Hailo-10H, USB-C, lcs=5).
Model: custom_models/_downloads/ms_marco_reranker/build/ms_marco_reranker.hef
       (MiniLM cross-encoder, float32 I/O, inputs [1,128,384] embeddings + [1,1536,128] mask).

Behaviour (verified 2027-01-01, see bench/results/rerank_async_unlock.json and
ugen300/rerank.py:rank_async):
  - configure() + sync run()  -> OK (~36 ms/doc)
  - run_async() on the same configured model -> process aborts natively (0xC0000409),
    even with one in-flight job and bare InferModel bindings.

Usage: python bench/repros/repro_reranker_run_async_crash.py
Exit 0 = sync path OK; the process is expected to DIE during the async step (that IS the repro).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

HEF = ROOT / "custom_models/_downloads/ms_marco_reranker/build/ms_marco_reranker.hef"


def main() -> None:
    import argparse

    import numpy as np
    from hailo_platform import FormatType

    from ugen300.device import UGenDevice, exit_now

    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=1,
                    help="in-flight run_async jobs before waiting (rank_async used depth 8)")
    a = ap.parse_args()

    assert HEF.exists(), f"missing {HEF}"
    dev = UGenDevice()
    dev.open()
    m = dev.vdevice.create_infer_model(str(HEF))
    for i in m.inputs:
        i.set_format_type(FormatType.FLOAT32)
    m.output().set_format_type(FormatType.FLOAT32)
    cm = m.configure()
    dev.keep(m, cm)

    h_in = [i for i in m.inputs if i.shape[-1] == 384][0]
    m_in = [i for i in m.inputs if i.shape[-1] != 384][0]
    pool = []
    for _ in range(max(1, a.jobs)):
        out = np.empty(m.output().shape, np.float32)
        b = cm.create_bindings(
            input_buffers={n: np.zeros([int(d) for d in i.shape], np.float32)
                           for n, i in ((h_in.name, h_in), (m_in.name, m_in))},
            output_buffers={m.output().name: out})
        pool.append((b, out))

    print("[repro] sync run() ...", flush=True)
    t0 = time.perf_counter()
    cm.run([pool[0][0]], 10000)
    print(f"[repro] sync OK in {(time.perf_counter()-t0)*1000:.1f} ms "
          f"(score logit {float(pool[0][1].reshape(-1)[0]):.4f})", flush=True)

    print(f"[repro] now {a.jobs} run_async() job(s) in flight -> expect native abort 0xC0000409",
          flush=True)
    jobs = []
    for b, _out in pool[:a.jobs]:
        jobs.append(cm.run_async([b], None))
    for j in jobs:
        j.wait(30000)
    print(f"[repro] async OK?! score {float(pool[0][1].reshape(-1)[0]):.4f} "
          "(crash did NOT reproduce on this run)", flush=True)
    exit_now(0)


if __name__ == "__main__":
    main()
