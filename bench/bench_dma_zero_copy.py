"""bench_dma_zero_copy.py - true zero-copy DMA output buffers vs the DmaBufferPool bounce path.

DEEP-AUDIT Lot D (P5/P9): a numpy array built with _pyhailort.create_dma_array() is page
aligned AND padded to a page multiple (the infer_model.hpp:89-100 contract), so the binding
can hand it to libhailort directly: 0 pool acquire, 0 stream->set_buffer, 0 memcpy per frame.

Per model, the SAME process measures (one model per process, bench rule):
  pool     : np.empty / np.zeros buffers          -> DmaBufferPool + memcpy (Lots A+B+C)
  dma_out  : page-aligned outputs only            -> zero-copy on the output side
  dma_all  : page-aligned inputs + outputs        -> zero-copy everywhere
Each mode: sync latency (ms p50/mean/min) + sliding-window async fps. Modes that the
installed binding does not support are reported as skipped (baseline run on the old wheel).

Integrity: outputs of every mode are compared bitwise with the pool mode on the SAME input
frame (deterministic model) - equality proves no truncation/corruption at the end of the
last page. Output sizes are reported with their page alignment so a non-multiple-of-4096
tensor is visible in the artifact.

Probes riding on the same run (rebuilt binding only):
  L6  silicon latency per phase (HwLatency: the firmware counter is a cumulative mean since
      configure(), each phase is isolated by difference over exact frame counts)
  P6  batch8-in-one-call oracle vs the Python sliding window - LAST, it never completes on
      big outputs (spanf_x4) and leaves a pending job in the device
  P11 VDevice.dma_map_probe() status codes + a sync re-measure after pre-mapping (dma_all)
  L7  run_async_for_duration oracle - last of all, the firmware rejects the opcode

Usage: python bench/bench_dma_zero_copy.py <hef> [--frames 200] [--warmup 20] [--async-depth 8]
                                          [--float-output] [--tag baseline] [--modes pool,dma_out,dma_all]
Output: bench/results/dma_zero_copy_<model>[_<tag>].json
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))
import bench_common as bc  # noqa: E402

NP_DTYPE = {"UINT8": np.uint8, "UINT16": np.uint16, "INT8": np.int8, "INT16": np.int16,
            "INT32": np.int32, "FLOAT16": np.float16, "FLOAT32": np.float32}
PAGE = 4096


def _dma_array(_pyhailort, shape, dtype):
    """Page aligned + padded numpy array owned by a hailort DMA Buffer (None if unsupported)."""
    if not hasattr(_pyhailort, "create_dma_array"):
        return None
    return _pyhailort.create_dma_array(list(shape), dtype)


def _ptr_mod_page(arr: np.ndarray) -> int:
    return arr.__array_interface__["data"][0] % PAGE


class HwLatency:
    """L6: the firmware counter is a CUMULATIVE mean over every frame run since configure() (sync,
    batch and async frames alike, shared by all the modes of one run) - a raw read is therefore
    inflated by whatever ran before (an NPU-bound model at depth 8 sits ~depth x longer inside the
    device). Each phase is isolated by difference over exact frame counts:
    phase_avg = (n1 * hw1 - n0 * hw0) / (n1 - n0)."""

    def __init__(self, configured, enabled: bool):
        self.c, self.ok, self.n, self.hw = configured, enabled, 0, None

    def add(self, frames: int) -> None:
        self.n += frames

    def mark(self):
        if not self.ok:
            return (self.n, None)
        try:
            self.hw = round(self.c._get_hw_latency_measurement_ms(), 4)
        except Exception:  # noqa: BLE001
            self.hw = None  # counter not readable yet (no frame measured since configure())
        return (self.n, self.hw)

    @staticmethod
    def phase(s0, s1):
        """Mean silicon latency of the frames run between two marks (None when unavailable)."""
        n0, h0 = s0 if s0 else (None, None)
        n1, h1 = s1 if s1 else (None, None)
        if not isinstance(h1, float) or not n1 or (n0 and n1 <= n0):
            return None
        if not n0:  # nothing measured before the phase: the reading IS the phase mean
            return h1
        if not isinstance(h0, float):
            return None
        return round((n1 * h1 - n0 * h0) / (n1 - n0), 4)


def run_model(hef: str, frames: int, warmup: int, async_depth: int, float_output: bool,
              modes_wanted: tuple = ("pool", "dma_out", "dma_all")) -> dict:
    from hailo_platform import FormatType
    from hailo_platform.pyhailort import _pyhailort

    hef = str(Path(hef).resolve())
    name = Path(hef).stem
    dma_supported = hasattr(_pyhailort, "create_dma_array")

    infer_model = bc.get_vdevice().create_infer_model(hef)
    bc.keep(infer_model)
    # L6 (DEEP-AUDIT): silicon-only latency counter (must be armed before configure())
    from hailo_platform.pyhailort import _pyhailort
    hw_latency_ok = hasattr(infer_model, "_set_hw_latency_measurement_flags") and hasattr(_pyhailort, "LatencyMeasurementFlags")
    if hw_latency_ok:
        try:
            infer_model._set_hw_latency_measurement_flags(_pyhailort.LatencyMeasurementFlags.MEASURE)
        except Exception:  # noqa: BLE001
            hw_latency_ok = False

    image_input = None
    extra_inputs = []
    for nm in infer_model.input_names:
        stream = infer_model.input(nm)
        shape = tuple(int(d) for d in stream.shape)
        dtype = NP_DTYPE.get(stream.format.type.name, np.float32)
        if len(shape) == 3 and shape[2] == 3 and image_input is None:
            for fmt in (FormatType.UINT8, FormatType.FLOAT32):
                try:
                    stream.set_format_type(fmt)
                    break
                except Exception:  # noqa: BLE001
                    continue
            image_input = (nm, stream)
        else:
            extra_inputs.append((nm, shape, dtype))
    in_shape = tuple(int(d) for d in (image_input[1] if image_input else infer_model.input(infer_model.input_names[0])).shape)

    names = list(infer_model.output_names)
    outs, out_dtypes = [], []
    for nm in names:
        o = infer_model.output(nm)
        if float_output:
            try:
                o.set_format_type(FormatType.FLOAT32)
            except Exception:  # noqa: BLE001
                pass
        outs.append(tuple(int(d) for d in o.shape))
        out_dtypes.append(NP_DTYPE.get(o.format.type.name, np.float32))

    configured = infer_model.configure()
    bc.keep(configured)
    hw = HwLatency(configured, hw_latency_ok)

    # nearest-neighbour resize in pure numpy (no cv2 dependency: the clean wheeltest venv lacks it;
    # the input content is irrelevant to the timing)
    src = np.random.default_rng(0).integers(0, 256, size=(1080, 1920, 3), dtype=np.uint8)

    def _resize(img: np.ndarray, h: int, w: int) -> np.ndarray:
        return np.ascontiguousarray(img[np.ix_(np.linspace(0, img.shape[0] - 1, h).astype(int),
                                               np.linspace(0, img.shape[1] - 1, w).astype(int))])

    frame_np = _resize(src, in_shape[0], in_shape[1])
    frame0 = frame_np.copy()  # pristine copy: the frame2 guard overwrites the bound input array in place
    frame_dma = _dma_array(_pyhailort, frame_np.shape, np.uint8) if dma_supported else None
    if frame_dma is not None:
        frame_dma[...] = frame_np
    bc.keep(frame_np, frame_dma)

    def make_bindings(mode: str):
        b = configured.create_bindings()
        bc.keep(b)
        if image_input:
            if mode == "dma_all" and frame_dma is not None:
                b.input(image_input[0]).set_buffer(frame_dma)
            else:
                b.input(image_input[0]).set_buffer(frame_np)
        for nm, shape, dtype in extra_inputs:
            arr = _dma_array(_pyhailort, shape, dtype) if mode == "dma_all" else np.zeros(shape, dtype=dtype)
            bc.keep(arr)
            b.input(nm).set_buffer(arr)
        outs_kept = {}
        for nm, shape, odt in zip(names, outs, out_dtypes):
            if mode in ("dma_out", "dma_all"):
                arr = _dma_array(_pyhailort, shape, odt)
            else:
                arr = np.empty(shape, dtype=odt)
            if arr is None:
                return None, None
            bc.keep(arr)
            b.output(nm).set_buffer(arr)
            outs_kept[nm] = arr
        return b, outs_kept

    modes = [m for m in ("pool", "dma_out", "dma_all") if m in modes_wanted]
    results: dict = {"model": name, "status": "ok", "hef": hef, "dma_supported": dma_supported,
                     "float_output": float_output,
                     "input_shape": in_shape,
                     "outputs": [{"name": nm, "shape": list(sh), "dtype": str(dt),
                                  "nbytes": int(np.prod(sh)) * np.dtype(dt).itemsize}
                                 for nm, sh, dt in zip(names, outs, out_dtypes)],
                     "out_total_bytes": int(sum(int(np.prod(sh)) * np.dtype(dt).itemsize for sh, dt in zip(outs, out_dtypes))),
                     "modes": {}}

    ref_outputs = None
    ref_outputs2 = None
    frame2 = _resize(src[::-1, ::-1], in_shape[0], in_shape[1])
    for mode in modes:
        if mode != "pool" and not dma_supported:
            results["modes"][mode] = {"skipped": "binding has no create_dma_array"}
            continue
        b, outs_kept = make_bindings(mode)
        if b is None:
            results["modes"][mode] = {"skipped": "binding has no create_dma_array"}
            continue
        info = {"ptr_mod_page_input": _ptr_mod_page(frame_dma if (mode == "dma_all" and frame_dma is not None) else frame_np),
                "ptr_mod_page_outputs": {nm: _ptr_mod_page(a) for nm, a in outs_kept.items()},
                "output_fills": {}}
        # warmup + sync latency
        s0 = hw.mark()
        for _ in range(warmup):
            configured.run([b], 10000)
        hw.add(warmup)
        lat = []
        t_all = time.perf_counter()
        for _ in range(frames):
            t = time.perf_counter()
            configured.run([b], 10000)
            lat.append((time.perf_counter() - t) * 1000.0)
        hw.add(frames)
        total = time.perf_counter() - t_all
        info["latency_ms"] = bc.summarize(lat)
        info["fps_sync"] = frames / total
        s1 = hw.mark()  # after the sync loop: sync-only silicon latency of this mode
        info["hw_latency_ms_sync"] = s1[1] if s1 else None                 # cumulative since configure()
        info["hw_latency_ms_sync_only"] = HwLatency.phase(s0, s1)          # the number to quote (L6)
        # P11 probe (vdevice.hpp recommends pre-mapping reused buffers): status codes, then a
        # re-measure of the sync path when the mapping is accepted (0 = HAILO_SUCCESS).
        raw_vd = getattr(bc.get_vdevice(), "_vdevice", None)
        if mode == "dma_all" and raw_vd is not None and hasattr(raw_vd, "dma_map_probe"):
            probe = {"input_H2D": raw_vd.dma_map_probe(frame_dma, 0)}
            for nm, arr in outs_kept.items():
                probe[f"output_D2H_{nm.split('/')[-1]}"] = raw_vd.dma_map_probe(arr, 1)
            results["dma_map_probe"] = probe
            print(f"[dma] {name} dma_map_probe: {probe}", flush=True)
            if all(v == 0 for v in probe.values()):
                for _ in range(warmup):
                    configured.run([b], 10000)
                lat2 = []
                t2 = time.perf_counter()
                for _ in range(frames):
                    s = time.perf_counter()
                    configured.run([b], 10000)
                    lat2.append((time.perf_counter() - s) * 1000.0)
                hw.add(warmup + frames)
                info["fps_sync_dma_mapped"] = frames / (time.perf_counter() - t2)
                info["latency_ms_dma_mapped"] = bc.summarize(lat2)
                print(f"[dma] {name} after dma_map: sync {info['fps_sync_dma_mapped']:.2f} fps "
                      f"(p50 {info['latency_ms_dma_mapped']['median']:.3f} ms)", flush=True)
        # snapshot the outputs (bitwise reference comparison between modes)
        snap = {nm: arr.copy() for nm, arr in outs_kept.items()}
        if ref_outputs is None:
            ref_outputs = snap
            info["identical_to_pool"] = True
        else:
            ident = all(np.array_equal(snap[nm], ref_outputs[nm]) for nm in names)
            info["identical_to_pool"] = bool(ident)
            # how many bytes differ on the first mismatching output (0 = identical)
            info["mismatch_bytes"] = int(sum(int(np.count_nonzero(snap[nm] != ref_outputs[nm])) for nm in names)) if not ident else 0

        # stale-buffer guard: a DIFFERENT frame written into the bound input of the SAME bindings
        # must refresh every output array (the bounce path copies back into the user's arrays,
        # the zero-copy path must not leave a stale page behind).
        if image_input is not None:
            bound_in = b.input(image_input[0]).get_buffer()
            bound_in[...] = frame2
            configured.run([b], 10000)
            snap2 = {nm: arr.copy() for nm, arr in outs_kept.items()}
            bound_in[...] = frame0
            frame_np[...] = frame0  # shared input array of the pool / dma_out modes
            configured.run([b], 10000)  # restore state
            hw.add(2)
            if ref_outputs2 is None:
                ref_outputs2 = snap2
                info["frame2_differs_from_frame1"] = bool(all(np.count_nonzero(snap2[nm] != ref_outputs[nm]) > 0 for nm in names))
            else:
                # the real guard: frame2 on reused bindings == frame2 on the reference bindings
                info["frame2_matches_reference"] = bool(all(np.array_equal(snap2[nm], ref_outputs2[nm]) for nm in names))

        # sliding-window async fps at the requested depth
        if async_depth > 0:
            pool = []
            for _ in range(async_depth):
                pb, pouts = make_bindings(mode)
                bc.keep(pb, pouts)
                pool.append((pb, pouts))
            q = collections.deque()
            sub = done = 0
            n_total = max(frames, async_depth * 12)
            job_errors = []  # run_async only reports failures via completion_info.exception

            def on_done(completion_info):
                if completion_info is not None and completion_info.exception is not None:
                    job_errors.append(completion_info.exception)

            for i in range(async_depth):  # warm the async pipeline
                configured.wait_for_async_ready(timeout_ms=30000)
                q.append(configured.run_async([pool[i % async_depth][0]], on_done))
            hw.add(async_depth)
            while q:
                q.popleft().wait(30000)
            job_errors.clear()
            ta0 = time.perf_counter()
            s3 = hw.mark()
            while done < n_total:
                while sub < n_total and len(q) < async_depth:
                    configured.wait_for_async_ready(timeout_ms=30000)
                    q.append(configured.run_async([pool[sub % async_depth][0]], on_done))
                    hw.add(1)
                    sub += 1
                q.popleft().wait(30000)
                if job_errors:
                    raise RuntimeError(f"async job failed: {job_errors[0]}")
                done += 1
            info["fps_async"] = done / (time.perf_counter() - ta0)
            info["async_depth"] = async_depth
            s4 = hw.mark()
            info["hw_latency_ms_after_async"] = s4[1] if s4 else None  # cumulative since configure()
            info["hw_latency_ms_async_only"] = HwLatency.phase(s3, s4)  # in-device time per frame at this depth
            # output fill check: the output tensors of every slot must equal the sync reference
            info["output_fills"] = {nm: bool(np.array_equal(pool[0][1][nm], ref_outputs[nm])) for nm in names}
        results["modes"][mode] = info
        print(f"[dma] {name} {mode}: sync {info['fps_sync']:.1f} fps "
              f"(p50 {info['latency_ms']['median']:.2f} ms, silicon {info.get('hw_latency_ms_sync_only')} ms) "
              f"async{async_depth} {info.get('fps_async', 0) or 0:.1f} fps identical={info['identical_to_pool']}", flush=True)
        if mode == modes[-1]:
            # P6 oracle: ONE call carrying 8 bindings (libhailort loops internally, no Python per
            # frame) vs the Python sliding window above -> quantifies the host-loop overhead. LAST
            # (before the L7 oracle): a batch that never completes leaves a pending job in the device
            # (spanf_x4, 8 x 12.6 MB of outputs: HAILO_TIMEOUT) and breaks everything after it.
            try:
                batch = [b] + [make_bindings(mode)[0] for _ in range(7)]
                for _ in range(2):
                    configured.run(batch, 30000)
                hw.add(2 * len(batch))
                tb = time.perf_counter()
                sb0 = hw.mark()
                for _ in range(10):
                    configured.run(batch, 30000)
                hw.add(10 * len(batch))
                info["fps_batch8_one_call"] = 80 / (time.perf_counter() - tb)
                info["hw_latency_ms_batch8_only"] = HwLatency.phase(sb0, hw.mark())  # in-device time per frame, 8 in flight
            except Exception as e:  # noqa: BLE001
                info["fps_batch8_one_call"] = f"unsupported: {type(e).__name__}: {str(e)[:80]}"
                hw.ok = False
            print(f"[dma] {name} batch8_one_call: {info['fps_batch8_one_call']}", flush=True)
        if mode == modes[-1] and hasattr(configured, "_run_async_for_duration"):
            # L7 native throughput oracle - LAST, because an unsupported firmware opcode aborts the stream
            try:
                results["native_oracle_fps"] = round(configured._run_async_for_duration([b], 2000, 0), 2)
            except Exception as e:  # noqa: BLE001
                results["native_oracle_fps"] = f"unsupported: {type(e).__name__}: {str(e)[:80]}"
            print(f"[dma] {name} native_oracle: {results['native_oracle_fps']}", flush=True)
            break

    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("hef")
    ap.add_argument("--frames", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--async-depth", type=int, default=8)
    ap.add_argument("--float-output", action="store_true")
    ap.add_argument("--tag", default="", help="suffix for the result json (e.g. baseline)")
    ap.add_argument("--modes", default="pool,dma_out,dma_all", help="comma list: pool,dma_out,dma_all")
    a = ap.parse_args()

    try:
        row = run_model(a.hef, a.frames, a.warmup, a.async_depth, a.float_output,
                        tuple(m.strip() for m in a.modes.split(",") if m.strip()))
    except Exception as e:  # noqa: BLE001
        bc.fail(f"dma_zero_copy_{Path(a.hef).stem}", a.hef, e)
        bc.exit_now(1)
    out_name = f"dma_zero_copy_{row['model']}" + (f"_{a.tag}" if a.tag else "")
    bc.save(out_name, row)
    bc.exit_now(0)


if __name__ == "__main__":
    main()
