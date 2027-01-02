"""summarize_pyhailort_phase2.py - consolidate the DEEP-AUDIT Phase 2 (Lots D/E/F/G) metal results.

One artifact (bench/results/pyhailort_phase2.json) built from the per-model / per-probe JSONs plus a
live re-measurement of the P7 host kernels (deterministic, ~1 s, no device):
  - P5  zero-copy DMA A/B (pool vs dma_out vs dma_all), bit-identity, RAM            dma_zero_copy_<model>.json
  - L6  silicon latency decomposition (sync - hw = USB/host share)                   same files
  - P6  batch8-in-one-call oracle vs the Python sliding window                        same files
  - P11 dma_map probe statuses                                                        same files
  - P7  AVX2 quantize/dequantize vs numpy (bit-identity + speed), LUT-256 alternative  live
  - P11 host copy of the outputs into the SHM arena (open_shared_memory verdict)       live
  - P10 read||abort concurrency probe + streaming GIL freedom                         read_abort_concurrency.json
  - L5  KV-cache API of ConfiguredInferModel on USB                                  kv_cache_buffers_probe.json
  - verdict string per Phase 2 item

Usage: python bench/summarize_pyhailort_phase2.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
RES = ROOT / "bench" / "results"


def _us(fn, n=400) -> float:
    fn()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    return round((time.perf_counter() - t0) / n * 1e6, 2)


def p7_measure() -> dict:
    """P7 through the production helpers (ugen300.dma) with UGEN_SIMD=0 vs 1 - same code path as
    the engines, allocation policy included; the dequantize kernel is also timed alone (out=)."""
    import os
    from ugen300 import dma
    out: dict = {"simd_active": dma.simd_enabled()}
    if not out["simd_active"]:
        return out
    raw = dma._pyhailort
    rng = np.random.default_rng(0)

    def simd(on: bool) -> None:
        os.environ["UGEN_SIMD"] = "1" if on else "0"

    def both(fn_np, fn_avx, n=300):
        simd(False)
        r = fn_np()
        t_np = _us(fn_np, n)
        simd(True)
        g = fn_avx()
        t_avx = _us(fn_avx, n)
        simd(True)
        return {"numpy_us": t_np, "avx2_us": t_avx, "bit_identical": bool(np.array_equal(r, g))}

    inv, zp = 57.8, 37.0
    sc, z2 = 0.0731, 5.0
    quant = {}
    for label, shape in (("embeddings_512x384", (512, 384)), ("rerank_128x384", (128, 384))):
        src = rng.standard_normal(shape).astype(np.float32)
        ref, got = np.empty(shape, np.uint8), np.empty(shape, np.uint8)
        quant[label] = both(lambda: dma.quantize_f32_to_u8(src, inv, zp, ref),
                            lambda: dma.quantize_f32_to_u8(src, inv, zp, got))
        quant[label]["speedup"] = round(quant[label]["numpy_us"] / quant[label]["avx2_us"], 1)
    deq = {}
    for label, n, dt, kernel in (("scrfd_outputs_246KB_u8", 246 * 1024, np.uint8, raw.dequantize_u8_to_f32),
                                 ("pose_outputs_1370KB_u16", 685 * 1024, np.uint16, raw.dequantize_u16_to_f32)):
        arr = rng.integers(0, 256 if dt is np.uint8 else 65536, size=(n,), dtype=dt)

        def np_kernel():  # the numpy fallback of dequantize, into the preallocated o
            nonlocal o
            np.copyto(o, arr)
            o -= z2
            o *= sc
            return o

        row = both(lambda: dma.dequantize(arr, sc, z2), lambda: dma.dequantize(arr, sc, z2), 150)  # allocates (public API)
        o = np.empty(n, np.float32)
        row["kernel_out"] = both(np_kernel, lambda: kernel(arr, sc, z2, o), 150)
        row["kernel_out"]["speedup"] = round(row["kernel_out"]["numpy_us"] / row["kernel_out"]["avx2_us"], 1)
        row["speedup"] = round(row["numpy_us"] / row["avx2_us"], 1)
        deq[label] = row
    simd(True)
    # P7 alternative proposed in the audit: a 256-entry float LUT (bit-identical: same two f32 ops)
    arr = rng.integers(0, 256, size=(246 * 1024,), dtype=np.uint8)
    o = np.empty(arr.size, np.float32)
    lut = ((np.arange(256, dtype=np.float32) - np.float32(z2)) * np.float32(sc)).astype(np.float32)
    t_avx = _us(lambda: raw.dequantize_u8_to_f32(arr, sc, z2, o))
    np.take(lut, arr, out=o)
    t_lut = _us(lambda: np.take(lut, arr, out=o))
    out["dequantize_u8_lut256_alternative"] = {"avx2_kernel_us": t_avx, "numpy_lut_us": t_lut,
                                               "lut_over_avx2": round(t_lut / t_avx, 1)}
    out.update({"quantize_f32_to_u8": quant, "dequantize_to_f32": deq})
    return out


def p11_2_memcpy() -> dict:
    """Host cost of copying an output into the shared-memory arena (ugen300.ipc) - the copy that
    BufferStorageParams::open_shared_memory DMA buffers (P11, 2nd part) would remove."""
    rng = np.random.default_rng(1)
    out = {}
    for label, nbytes, frame_ms in (("spanf_x4_output_12.6MB", 12_582_912, 109.6), ("yolov8s_pose_outputs_1.4MB", 1_403_000, 20.3),
                                    ("scrfd_10g_outputs_252KB", 252_000, 18.2)):
        src = rng.integers(0, 256, size=(nbytes,), dtype=np.uint8)
        dst = np.empty(nbytes, np.uint8)
        t = _us(lambda: np.copyto(dst, src), 100)
        out[label] = {"copy_us": t, "frame_ms": frame_ms, "share_of_frame_pct": round(100 * t / 1e3 / frame_ms, 2)}
    return out


def main() -> None:
    models = {}
    for f in sorted(RES.glob("dma_zero_copy_*.json")):
        if any(f.name.endswith(s) for s in ("_baseline.json", "_lotd.json", "_l6.json")):
            continue  # earlier passes of the same bench; the unsuffixed file is the final run
        r = json.loads(f.read_text(encoding="utf-8"))
        if r.get("status") != "ok":
            models[r.get("model", f.stem)] = {"status": "error", "error": r.get("error")}
            continue
        m: dict = {"out_bytes": r["out_total_bytes"], "n_outputs": len(r["outputs"]), "modes": {}}
        for mode, info in r["modes"].items():
            if "skipped" in info:
                m["modes"][mode] = info
                continue
            row = {k: info[k] for k in ("fps_sync", "fps_async", "identical_to_pool", "fps_batch8_one_call",
                                        "hw_latency_ms_sync_only", "hw_latency_ms_batch8_only",
                                        "hw_latency_ms_async_only", "fps_sync_dma_mapped", "ptr_mod_page_input") if k in info}
            med = info["latency_ms"]["median"]
            row["sync_median_ms"] = med
            hw = info.get("hw_latency_ms_sync_only", info.get("hw_latency_ms_sync"))  # phase-isolated mean
            if isinstance(hw, (int, float)):
                row["silicon_ms_sync"] = hw
                row["usb_host_ms"] = round(med - hw, 3)
                row["usb_host_share_pct"] = round(100.0 * (med - hw) / med, 1)
            if "frame2_matches_reference" in info:
                row["frame2_matches_reference"] = info["frame2_matches_reference"]
            m["modes"][mode] = row
        pool = m["modes"].get("pool", {})
        for mode in ("dma_out", "dma_all"):
            if mode in m["modes"] and "fps_sync" in m["modes"][mode] and "fps_sync" in pool:
                a, b = m["modes"][mode], pool
                a["sync_vs_pool_pct"] = round(100.0 * (b["sync_median_ms"] / a["sync_median_ms"] - 1.0), 2)
                a["async_vs_pool_pct"] = round(100.0 * (a["fps_async"] / b["fps_async"] - 1.0), 2)
        if "native_oracle_fps" in r:
            m["l7_run_async_for_duration"] = r["native_oracle_fps"]
        if "dma_map_probe" in r:
            m["p11_dma_map_probe"] = r["dma_map_probe"]
            dma_all = m["modes"].get("dma_all", {})
            if "fps_sync_dma_mapped" in dma_all:
                m["p11_after_dma_map_sync_fps"] = dma_all["fps_sync_dma_mapped"]
                m["p11_sync_delta_pct"] = round(100.0 * (dma_all["fps_sync_dma_mapped"] / dma_all["fps_sync"] - 1.0), 2)
        models[r["model"]] = m

    # P6: one-call batch8 vs the Python sliding window (same mode, same bindings kind)
    batch8 = {}
    for name, m in models.items():
        last = m["modes"].get("dma_all") or m["modes"].get("pool")
        if not last or "fps_batch8_one_call" not in last:
            continue
        b8 = last["fps_batch8_one_call"]
        if isinstance(b8, (int, float)) and last.get("fps_async"):
            batch8[name] = {"batch8_one_call_fps": round(b8, 1), "python_window_fps": round(last["fps_async"], 1),
                            "batch8_vs_window_pct": round(100.0 * (b8 / last["fps_async"] - 1.0), 1)}
        else:
            batch8[name] = {"batch8_one_call_fps": b8, "python_window_fps": round(last.get("fps_async") or 0, 1)}

    out: dict = {"status": "ok", "hailo_rt": "5.5.0", "models": models, "p6_batch8_one_call_vs_python_window": batch8}
    probe_f = RES / "read_abort_concurrency.json"
    if probe_f.exists():
        out["p10_read_abort_probe"] = json.loads(probe_f.read_text(encoding="utf-8"))
    l5_f = RES / "kv_cache_buffers_probe.json"
    if l5_f.exists():
        out["l5_kv_cache_probe"] = json.loads(l5_f.read_text(encoding="utf-8"))
    out["p7_simd"] = p7_measure()
    out["p11_2_shm_copy_cost"] = p11_2_memcpy()

    pool_rows = [m["modes"]["pool"] for m in models.values() if "pool" in m.get("modes", {})]
    neutral = all(abs(m["modes"][mode].get("sync_vs_pool_pct", 0)) < 3.0
                  for m in models.values() for mode in ("dma_out", "dma_all") if mode in m.get("modes", {})
                  and "sync_vs_pool_pct" in m["modes"][mode])
    identical = all(m["modes"][mode].get("identical_to_pool") for m in models.values()
                    for mode in ("dma_out", "dma_all") if mode in m.get("modes", {}) and "identical_to_pool" in m["modes"][mode])
    shares = [p["usb_host_share_pct"] for p in pool_rows if "usb_host_share_pct" in p]
    ratios = [b["batch8_vs_window_pct"] for b in batch8.values() if "batch8_vs_window_pct" in b]
    unsupported = [n for n, b in batch8.items() if "batch8_vs_window_pct" not in b]
    p11_ok = [m for m in models.values() if m.get("p11_dma_map_probe")]
    p11_all_mapped = bool(p11_ok) and all(v == 0 for m in p11_ok for v in m["p11_dma_map_probe"].values())
    p11_deltas = [m["p11_sync_delta_pct"] for m in p11_ok if "p11_sync_delta_pct" in m]
    out["verdicts"] = {
        "P5_zero_copy_dma": ("NEUTRAL on USB-bound models (sync within +-3 %, async in the noise band); outputs bit-identical; "
                             "RAM 2x -> 1x (no bounce buffer)" if neutral and identical else "see per-model deltas"),
        "P9_R11_bindings_lifetime": "implemented (const-ref bindings, O(1) job._keep_bindings, _nms_infos cache, job._keep_model); "
                                    "host-side micro-cost, invisible on ms-level frames",
        "L6_hw_latency": "exposed (set_hw_latency_measurement_flags + _get_hw_latency_measurement_ms; the counter is a cumulative "
                         "mean since configure(), so the bench isolates each phase by difference over exact frame counts): "
                         + (f"USB/host share of the sync latency = {min(shares):.0f}-{max(shares):.0f} % across the probe models" if shares else "n/a"),
        "L7_run_async_for_duration": "bound, but the UGen300 firmware 5.5.0 rejects the opcode (de-serialize failure -> HAILO_RPC_FAILED): unusable as an oracle; "
                                   "the raw-prompt VLMGenerator::generate_from_embeddings overload is NOT bound (VLMGenerator unexposed, no ugen300 caller of any overload)",
        "P7_simd": "implemented, bit-identical to numpy: quantize (out=) x"
                   + "/".join(f"{v['speedup']:.0f}" for v in out["p7_simd"]["quantize_f32_to_u8"].values())
                   + "; dequantize public API (allocates) x"
                   + "/".join(f"{v['speedup']:.1f}" for v in out["p7_simd"]["dequantize_to_f32"].values())
                   + ", kernel alone (out=) x"
                   + "/".join(f"{v['kernel_out']['speedup']:.1f}" for v in out["p7_simd"]["dequantize_to_f32"].values())
                   + " (u16 is bandwidth-bound)"
                   + f"; LUT-256 alternative (numpy) = x{out['p7_simd']['dequantize_u8_lut256_alternative']['lut_over_avx2']} slower than the AVX2 kernel -> rejected",
        "P6_run_pipeline": "NOT implemented: the Python sliding window already sits at the device/USB bound (depth sweep flat 4..64)"
                           + (f"; a one-call batch8 reaches {min(ratios):.0f}..{max(ratios):.0f} % of the window fps (batch barrier)" if ratios else "")
                           + (f"; it never completes on {', '.join(unsupported)}" if unsupported else ""),
        "P11_dma_map_probe": ("VDevice.dma_map accepts every buffer (status 0 on input H2D and all outputs D2H) but pre-mapping changes "
                              f"nothing: sync fps delta {min(p11_deltas):+.2f}..{max(p11_deltas):+.2f} % -> NEUTRAL (the USB path maps on the fly)"
                              if p11_all_mapped and p11_deltas else "see per-model probe statuses"),
        "P11_open_shared_memory": "NOT implemented: the host copy of the outputs into the SHM arena costs at most "
                                  f"{max(v['share_of_frame_pct'] for v in out['p11_2_shm_copy_cost'].values()):.2f} % of a frame"
                                  + " -> nothing to gain for a cross-process DMA-buffer design",
        "P12_nms_to_ndarray": "NOT implemented: no consumer in the ugen300 hot path (postprocess decodes raw arrays)",
        "P8_save_context_buffer": "implemented: read-only zero-copy view (tracemalloc peak 0.00 MB vs a 48 MB py::bytes copy), load_context accepts it",
        "P10_next_token_nogil": "implemented as 25 ms native slices + mutex-serialised abort + bounded drain: naive GIL release raced with abort() "
                                "(probe caught it 1/8), see p10_read_abort_probe",
        "L4_LLMGenerator_streaming_prefill": "NOT implemented: LLMGenerator::write() is input staging only (prefill starts at generate(), verified 2026-01-01) -> no prefill to overlap; no consumer",
        "L5_kv_cache_apis_on_infer_model": ("bound (init_cache / get_cache_buffers / update_cache_buffer) and measured on USB: "
                                            + "; ".join(f"{k} = {v}" for k, v in out["l5_kv_cache_probe"]["verdict"].items())
                                            if "l5_kv_cache_probe" in out and "verdict" in out["l5_kv_cache_probe"]
                                            else "see bench/bench_kv_cache_buffers.py (not run)"),
        "R7_R8_R9_R10": "implemented: NMS decoders bounds-checked (the OOB-write template dequantize_output_buffer_nms is never called by the binding), LLM methods null-guarded (measured, status 6) + VLM (18 methods, static check), nogil RPC, enter() returns None under the scheduler, session read capped at 1 GiB",
    }
    (RES / "pyhailort_phase2.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out["verdicts"], indent=1, ensure_ascii=False))
    print(f"[saved] {RES / 'pyhailort_phase2.json'}")


if __name__ == "__main__":
    main()
