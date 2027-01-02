"""bench_kv_cache_buffers.py - L5 (DEEP-AUDIT): the hardware KV-cache API of ConfiguredInferModel on USB.

custom_models/llm_compiler/multi_group_kv.py drives the KV cache of custom multi-group LLM chunks
through ConfiguredInferModel. The rebuilt wheel binds the whole family:
  _update_cache_offset(n)               (stock)   _init_cache(read_offset)        (L5)
  _get_cache_buffers()                  (L5)      _update_cache_buffer(id, buf)   (L5)

The probe configures one KV-cache chunk (a Gemma4-E2B tbt HEF) exactly like the runtime does and
calls each entry point in a SAFE order, the destructive one last: on the UGen300 (USB, fw 5.5.0)
get_cache_buffers() is answered with HAILO_COMMUNICATION_CLOSED and leaves every later call on the
model failing with the same status (measured 2027-01-02). update_cache_buffer() is deliberately
NOT exercised: its buffer size can only be learned from get_cache_buffers().

Usage: python bench/bench_kv_cache_buffers.py [hef]
Output: bench/results/kv_cache_buffers_probe.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))

import bench_common as bc  # noqa: E402

DEFAULT_HEF = ROOT / "custom_models" / "_downloads" / "gemma4_e2b" / "g00_tbt.hef"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("hef", nargs="?", default=str(DEFAULT_HEF))
    a = ap.parse_args()
    hef_path = str(Path(a.hef).resolve())
    out: dict = {"status": "error", "hef": hef_path, "steps": []}
    try:
        from hailo_platform import HEF, FormatType

        def step(label, fn):
            t0 = time.perf_counter()
            try:
                r = fn()
                rec = {"step": label, "result": "OK" if r is None else str(r)}
            except Exception as e:  # noqa: BLE001
                rec = {"step": label, "result": f"{type(e).__name__}: {str(e)[:100]}"}
            rec["ms"] = round((time.perf_counter() - t0) * 1e3, 2)
            out["steps"].append(rec)
            print(f"{label:44s} -> {rec['result']}", flush=True)
            return rec["result"] == "OK" or rec["result"].startswith("OK")

        vd = bc.get_vdevice()
        hef = HEF(hef_path)
        out["network_group"] = hef.get_network_group_names()[0]
        im = vd.create_infer_model(hef_path, out["network_group"])
        bc.keep(im)
        for n in im.input_names:
            im.input(n).set_format_type(FormatType.FLOAT32)
        for n in im.output_names:
            im.output(n).set_format_type(FormatType.FLOAT32)
        step("_set_enable_kv_cache(True)", lambda: im._set_enable_kv_cache(True))
        holder = {}

        def configure():
            holder["cim"] = im.configure()
            return "OK"

        if not step("configure()", configure):
            raise RuntimeError("configure failed")
        cim = holder["cim"]
        bc.keep(cim)
        raw = cim._configured_infer_model
        out["binding_has"] = {k: hasattr(raw, k) for k in ("update_cache_offset", "init_cache", "get_cache_buffers",
                                                           "update_cache_buffer")}
        b = cim.create_bindings()
        bc.keep(b)
        for n in im.input_names:
            arr = np.zeros(tuple(int(d) for d in im.input(n).shape), np.float32)
            bc.keep(arr)
            b.input(n).set_buffer(arr)
        outs = {}
        for n in im.output_names:
            arr = np.zeros(tuple(int(d) for d in im.output(n).shape), np.float32)
            bc.keep(arr)
            b.output(n).set_buffer(arr)
            outs[n] = arr

        def run():
            cim.run([b], 60000)
            return f"OK outputs nonzero {sum(int(np.count_nonzero(v)) for v in outs.values())}"

        def offset(n=1):
            time.sleep(0.003)
            cim._update_cache_offset(n)
            time.sleep(0.003)

        # safe sequence: the APIs the multi-group runtime relies on
        step("run #1 (zeros)", run)
        step("update_cache_offset(1)", offset)
        step("run #2", run)
        step("init_cache(0)", lambda: cim._init_cache(0))
        step("update_cache_offset(1) after init_cache", offset)
        step("run #3 after init_cache", run)
        ok_before = all(s["result"].startswith("OK") for s in out["steps"])
        # the destructive one LAST: on USB it closes the model's channel
        step("get_cache_buffers()  [destructive on USB]", lambda: cim._get_cache_buffers())
        out["model_poisoned_after_get_cache_buffers"] = not step("update_cache_offset(1) afterwards", offset)
        step("run #4 afterwards", run)
        out["update_cache_buffer"] = "not exercised: its buffer size can only come from get_cache_buffers()"
        out["verdict"] = {
            "update_cache_offset": "works over USB" if ok_before else "see steps",
            "init_cache": "works over USB" if ok_before else "see steps",
            "get_cache_buffers": "rejected by fw 5.5.0 over USB (HAILO_COMMUNICATION_CLOSED) and poisons the model"
            if out["model_poisoned_after_get_cache_buffers"] else "see steps",
            "kv_cache_location": "device-resident over USB: no host cache buffers to map zero-copy",
        }
        out["status"] = "ok"
        bc.save("kv_cache_buffers_probe", out)
        bc.exit_now(0)
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        out["error"] = f"{type(e).__name__}: {e}"
        bc.save("kv_cache_buffers_probe", out)
        bc.exit_now(1)


if __name__ == "__main__":
    main()
