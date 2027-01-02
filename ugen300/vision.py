"""ugen300.vision - High-throughput vision engine with pre-allocated async ring buffers.

Key optimizations & safety rules from HailoRT 5.5.0 & ASUS demos:
  - Thread-safe reusable bindings pool (no per-frame C++ binding or numpy allocations).
  - DMA safety: on timeout/abort, mark engine `broken = True` and retire buffers (in-flight
    USB DMA may still write into the numpy buffer).
  - Sliding-window async pipeline (run_async + wait_for_async_ready + callback).
  - Native output format option (FormatType.AUTO) + vectorized NumPy dequantization.
  - HailoPowerMode.ULTRA_PERFORMANCE by default.
  - Cached-canvas letterbox resize.
"""
from __future__ import annotations

import collections
import threading
import time
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from .device import UGenDevice, get_device

_NP_DTYPE = {
    "UINT8": np.uint8,
    "UINT16": np.uint16,
    "INT8": np.int8,
    "INT16": np.int16,
    "INT32": np.int32,
    "FLOAT16": np.float16,
    "FLOAT32": np.float32,
}


def dequantize(arr: np.ndarray, qp_scale: float, qp_zp: float, out: Optional[np.ndarray] = None) -> np.ndarray:
    """Vectorized affine dequantization: (x - zp) * scale on a float32 array.

    One AVX2 pass through the rebuilt pyhailort (DEEP-AUDIT P7, bit-identical to the numpy
    3-pass path), numpy fallback on the stock binding / ``UGEN_SIMD=0``. ``out`` = optional
    preallocated float32 buffer (skips the allocation that dominates on multi-MB outputs)."""
    from .dma import dequantize as _fast
    return _fast(arr, qp_scale, qp_zp, out)


def letterbox(
    image: np.ndarray,
    target_hw: tuple[int, int],
    canvas: Optional[np.ndarray] = None,
    pad_value: int = 114,
) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Resize HxWx3 uint8 image preserving aspect ratio onto a reusable canvas."""
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 image, got shape {image.shape}")
    th, tw = target_hw
    ih, iw = image.shape[:2]
    scale = min(tw / max(1, iw), th / max(1, ih))
    nw, nh = max(1, int(round(iw * scale))), max(1, int(round(ih * scale)))
    if canvas is None or canvas.shape != (th, tw, 3) or canvas.dtype != np.uint8:
        canvas = np.full((th, tw, 3), pad_value, dtype=np.uint8)
    else:
        pl = (tw - nw) // 2
        pt = (th - nh) // 2
        # Only fill padding bands instead of zeroing/filling the whole image area
        if pt > 0:
            canvas[:pt, :] = pad_value
            canvas[pt + nh :, :] = pad_value
        if pl > 0:
            canvas[pt : pt + nh, :pl] = pad_value
            canvas[pt : pt + nh, pl + nw :] = pad_value
    pl = (tw - nw) // 2
    pt = (th - nh) // 2
    try:
        import cv2
        cv2.resize(image, (nw, nh), dst=canvas[pt : pt + nh, pl : pl + nw], interpolation=cv2.INTER_LINEAR)
    except (ImportError, Exception):
        try:
            import cv2
            canvas[pt : pt + nh, pl : pl + nw] = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
        except ImportError:
            ys = (np.arange(nh) * (ih / nh)).astype(np.int32)
            xs = (np.arange(nw) * (iw / nw)).astype(np.int32)
            canvas[pt : pt + nh, pl : pl + nw] = image[np.ix_(ys, xs)]
    return canvas, scale, (pl, pt)


class NmsVStreamEngine:
    """On-chip-NMS HEF inference through the public vstreams API (ASUS-demo style).

    ConfiguredInferModel raw buffers expose the NMS output in an undocumented packed
    layout (per-class count + quintuplets, deduced empirically 2026-12-31); the
    InferVStreams API instead returns the OFFICIAL object array — one (N, 5) box array
    per class — which decode_yolo_nms consumes directly. Use this engine for detection
    HEFs whose output name contains "nms".
    """

    def __init__(self, hef_path: str | Path, device: Optional[UGenDevice] = None,
                 batch_size: int = 1) -> None:
        import numpy as np

        from hailo_platform import (ConfigureParams, FormatType, HEF, HailoStreamInterface,
                                    InputVStreamParams, InferVStreams, OutputVStreamParams)

        self.device = device or get_device()
        self.mock = self.device.mock
        self.hef_path = Path(hef_path).resolve()
        self._np = np
        self._InferVStreams = InferVStreams
        self.load_s = 0.0
        t0 = time.perf_counter()
        if self.mock:
            self.input_shape = (640, 640, 3)
            self.load_s = time.perf_counter() - t0
            return
        hef = HEF(str(self.hef_path))
        params_by_name = ConfigureParams.create_from_hef(hef, interface=HailoStreamInterface.PCIe)
        configured = self.device.vdevice.configure(hef, params_by_name)
        if isinstance(configured, dict):
            configured = next(iter(configured.values()))
        elif isinstance(configured, (list, tuple)):
            configured = configured[0]
        self._configured = configured
        self.device.keep(self._configured)
        self._in_params = InputVStreamParams.make(conf_net=self._configured, format_type=FormatType.UINT8)
        self._out_params = OutputVStreamParams.make(conf_net=self._configured, format_type=FormatType.FLOAT32)
        self.device.keep(self._in_params, self._out_params)
        self.input_shape = tuple(int(d) for d in hef.get_input_vstream_infos()[0].shape)
        self.load_s = time.perf_counter() - t0

    def prepare_image(self, image: "np.ndarray") -> "np.ndarray":
        """Letterbox to the model input (canvas rebuilt per call: vstreams copies it)."""
        ih, iw = image.shape[:2]
        th, tw = self.input_shape[:2]
        canvas, _, _ = letterbox(image, (th, tw))
        return canvas

    def infer(self, prepared: "np.ndarray") -> list:
        """Run one image; returns the raw NMS object array (list per class of (N, 5) arrays)."""
        if self.mock:
            return []
        np = self._np
        batch = np.ascontiguousarray(prepared[None, ...])
        with self._InferVStreams(self._configured, self._in_params, self._out_params) as pipeline:
            outs = pipeline.run(batch)
        # outs: list of outputs; the NMS output is an object array (classes,)+ (N,5)
        out = outs[0]
        return out[0] if isinstance(out, list) else out


class VisionEngine:
    """Configured Hailo-10H vision model with sync, batch, and async-pipelined inference."""

    def __init__(
        self,
        hef_path: str | Path,
        device: Optional[UGenDevice] = None,
        pool_size: int = 16,
        native_output: bool = True,
        ultra_performance: bool = True,
        scheduler_priority: Optional[int] = None,
        scheduler_threshold: Optional[int] = None,
        scheduler_timeout_ms: Optional[int] = None,
    ) -> None:
        self.hef_path = Path(hef_path).resolve()
        self.device = device or get_device()
        self.pool_size = max(1, int(pool_size))
        self.native_output = native_output
        self.mock = self.device.mock
        self.broken = False
        self._lock = threading.Lock()
        self.load_s = 0.0
        self.input_names: list[str] = []
        self.output_names: list[str] = []
        self.input_shapes: dict[str, tuple[int, ...]] = {}
        self.output_shapes: dict[str, tuple[int, ...]] = {}
        self.input_dtypes: dict[str, np.dtype] = {}
        self.output_dtypes: dict[str, np.dtype] = {}
        self.output_quant: dict[str, tuple[float, float]] = {}
        self._canvas: Optional[np.ndarray] = None
        self._f32_out: dict[str, np.ndarray] = {}
        self._pool: list[tuple[Any, dict[str, np.ndarray], dict[str, np.ndarray]]] = []

        t0 = time.perf_counter()
        if self.mock:
            self.input_names = ["input"]
            self.output_names = ["output"]
            self.input_shapes = {"input": (224, 224, 3)}
            self.output_shapes = {"output": (1000,)}
            self.input_dtypes = {"input": np.dtype(np.uint8)}
            self.output_dtypes = {"output": np.dtype(np.float32)}
            self.output_quant = {"output": (1.0, 0.0)}
            self._pool = [
                (None, {"input": np.zeros((224, 224, 3), np.uint8)}, {"output": np.zeros((1000,), np.float32)})
                for _ in range(self.pool_size)
            ]
            self.load_s = time.perf_counter() - t0
            return

        from hailo_platform import FormatType, HailoPowerMode

        self.device.check_oom_guard(self.hef_path)
        vd = self.device.vdevice
        im = vd.create_infer_model(str(self.hef_path))
        if ultra_performance:
            try:
                im.set_power_mode(HailoPowerMode.ULTRA_PERFORMANCE)
            except Exception:  # noqa: BLE001
                pass
        # L6 (DEEP-AUDIT): optional silicon latency counter armed before configure()
        import os as _os
        self._hw_lat_armed = False
        if _os.environ.get("UGEN_HW_LATENCY", "0") == "1" and hasattr(im, "_set_hw_latency_measurement_flags"):
            try:
                from hailo_platform.pyhailort import _pyhailort as _ph
                im._set_hw_latency_measurement_flags(_ph.LatencyMeasurementFlags.MEASURE)
                self._hw_lat_armed = True
            except Exception:  # noqa: BLE001
                pass

        for nm in im.input_names:
            s = im.input(nm)
            sh = tuple(int(d) for d in s.shape)
            if len(sh) == 3 and sh[2] == 3:
                try:
                    s.set_format_type(FormatType.UINT8)
                except Exception:  # noqa: BLE001
                    pass
            self.input_names.append(nm)
            self.input_shapes[nm] = sh
            self.input_dtypes[nm] = np.dtype(_NP_DTYPE.get(s.format.type.name, np.float32))

        for nm in im.output_names:
            o = im.output(nm)
            if not native_output:
                try:
                    o.set_format_type(FormatType.FLOAT32)
                except Exception:  # noqa: BLE001
                    pass
            sh = tuple(int(d) for d in o.shape)
            self.output_names.append(nm)
            self.output_shapes[nm] = sh
            self.output_dtypes[nm] = np.dtype(_NP_DTYPE.get(o.format.type.name, np.float32))
            qi = getattr(o, "quant_info", None)
            if qi is None:
                qis = getattr(o, "quant_infos", None)  # newer binding: list of QuantInfo
                qi = qis[0] if qis else None
            if qi is not None and hasattr(qi, "qp_scale") and hasattr(qi, "qp_zp"):
                self.output_quant[nm] = (float(qi.qp_scale), float(qi.qp_zp))

        cm = im.configure()
        if scheduler_priority is not None:
            try:
                cm.set_scheduler_priority(int(scheduler_priority))
            except Exception:  # noqa: BLE001
                pass
        if scheduler_threshold is not None:
            try:
                cm.set_scheduler_threshold(int(scheduler_threshold))
            except Exception:  # noqa: BLE001
                pass
        if scheduler_timeout_ms is not None:
            try:
                cm.set_scheduler_timeout(int(scheduler_timeout_ms))
            except Exception:  # noqa: BLE001
                pass

        self._im = im
        self._cm = cm
        self.device.keep(im, cm)
        self.device.note_loaded_hef(self.hef_path)

        # P5 (DEEP-AUDIT): page-aligned DMA arrays -> the rebuilt binding skips the DmaBufferPool
        # bounce + memcpy (measured NEUTRAL on USB-bound models, 1x RAM, cleaner path); numpy
        # buffers on the stock binding / UGEN_DMA_ARRAYS=0.
        from .dma import dma_array
        for _ in range(self.pool_size):
            in_bufs = {nm: dma_array(self.input_shapes[nm], self.input_dtypes[nm]) for nm in self.input_names}
            out_bufs = {nm: dma_array(self.output_shapes[nm], self.output_dtypes[nm]) for nm in self.output_names}
            b = cm.create_bindings(input_buffers=in_bufs, output_buffers=out_bufs)
            self.device.keep(b, in_bufs, out_bufs)
            self._pool.append((b, in_bufs, out_bufs))

        self.load_s = time.perf_counter() - t0

    def dequantize_outputs(self, outs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Dequantize native outputs into reusable per-layer float32 buffers (zero double-copy, O2)."""
        res: dict[str, np.ndarray] = {}
        for nm, arr in outs.items():
            a = np.asarray(arr)
            if a.dtype == object:
                continue
            qp = self.output_quant.get(nm)
            if qp is not None and a.dtype in (np.uint8, np.uint16):
                buf = self._f32_out.get(nm)
                if buf is None or buf.shape != a.shape:
                    buf = np.empty(a.shape, dtype=np.float32)
                    self._f32_out[nm] = buf
                res[nm] = dequantize(a, qp[0], qp[1], out=buf)
            elif a.dtype == np.float32:
                res[nm] = a
            else:
                res[nm] = a.astype(np.float32)
        return res

    def hw_latency_ms(self) -> Optional[float]:
        """Cumulative firmware-measured average NPU silicon latency in ms (L6), if armed."""
        if self.mock or not getattr(self, "_hw_lat_armed", False):
            return None
        try:
            return round(float(self._cm._get_hw_latency_measurement_ms()), 4)
        except Exception:  # noqa: BLE001
            return None

    def prepare_image(self, image: np.ndarray) -> np.ndarray:
        """Letterbox image into the cached canvas matching the primary image input (thread-safe)."""
        nm = self.input_names[0]
        sh = self.input_shapes[nm]
        if len(sh) == 3 and sh[2] == 3:
            with self._lock:
                self._canvas, _, _ = letterbox(image, (sh[0], sh[1]), canvas=self._canvas)
                return self._canvas
        return image

    def infer(self, inputs: np.ndarray | dict[str, np.ndarray], timeout_ms: int = 10000) -> dict[str, np.ndarray]:
        """Thread-safe synchronous inference using pre-allocated buffers."""
        if self.broken:
            raise RuntimeError("VisionEngine retired after USB DMA timeout; recreate engine/worker")
        with self._lock:
            b, in_bufs, out_bufs = self._pool[0]
            if isinstance(inputs, np.ndarray):
                target = in_bufs[self.input_names[0]]
                if inputs is not target:
                    np.copyto(target, inputs)
            else:
                for nm, arr in inputs.items():
                    target = in_bufs[nm]
                    if arr is not target:
                        np.copyto(target, arr)
            if self.mock:
                out_bufs["output"][:] = float(in_bufs["input"].mean()) / 255.0
                return {nm: buf.copy() for nm, buf in out_bufs.items()}
            try:
                self._cm.run([b], timeout_ms)
            except Exception as e:
                emsg = f"{type(e).__name__}: {e}".lower()
                if "timeout" in emsg or "abort" in emsg or "hailo_timeout" in emsg:
                    self.broken = True
                raise
            return {nm: buf.copy() for nm, buf in out_bufs.items()}

    def infer_batch_async(
        self,
        frames: Sequence[np.ndarray | dict[str, np.ndarray]],
        depth: Optional[int] = None,
        timeout_ms: int = 30000,
    ) -> list[dict[str, np.ndarray]]:
        """Run a sequence of frames (single or multi-input dicts) through a sliding-window async pipeline."""
        if self.broken:
            raise RuntimeError("VisionEngine retired after USB DMA timeout; recreate engine/worker")
        n = len(frames)
        if n == 0:
            return []
        d = min(self.pool_size, depth or self.pool_size, n)
        if self.mock:
            return [self.infer(f, timeout_ms=timeout_ms) for f in frames]

        results: list[Optional[dict[str, np.ndarray]]] = [None] * n
        q: collections.deque[tuple[int, int, Any]] = collections.deque()
        sub = 0
        done = 0
        primary = self.input_names[0]
        job_errors: list[Exception] = []  # run_async reports failures ONLY via completion_info.exception

        def on_done(completion_info):
            if completion_info is not None and completion_info.exception is not None:
                job_errors.append(completion_info.exception)

        with self._lock:
            try:
                while done < n:
                    while sub < n and len(q) < d:
                        slot = sub % self.pool_size
                        b, in_bufs, _ = self._pool[slot]
                        item = frames[sub]
                        if isinstance(item, dict):
                            for nm, arr in item.items():
                                np.copyto(in_bufs[nm], arr)
                        else:
                            np.copyto(in_bufs[primary], item)
                        self._cm.wait_for_async_ready(timeout_ms=timeout_ms)
                        job = self._cm.run_async([b], on_done)
                        q.append((sub, slot, job))
                        sub += 1
                    idx, slot, job = q.popleft()
                    job.wait(timeout_ms)
                    if job_errors:
                        if q:
                            # Other DMA jobs are still in flight against _pool buffers: retire engine
                            self.broken = True
                        raise RuntimeError(f"async vision job failed: {job_errors[0]}")
                    _, _, out_bufs = self._pool[slot]
                    results[idx] = {nm: buf.copy() for nm, buf in out_bufs.items()}
                    done += 1
            except Exception as e:
                emsg = f"{type(e).__name__}: {e}".lower()
                if "timeout" in emsg or "abort" in emsg or "hailo_timeout" in emsg:
                    self.broken = True
                raise
        return results  # type: ignore[return-value]

    def benchmark(self, frames: int = 60, warmup: int = 10, async_depth: int = 16) -> dict[str, Any]:
        """Measure sync latency and async-pipelined throughput."""
        primary = self.input_names[0]
        dummy = np.zeros(self.input_shapes[primary], dtype=self.input_dtypes[primary])
        for _ in range(warmup):
            self.infer(dummy)

        lats = []
        t0 = time.perf_counter()
        for _ in range(frames):
            ts = time.perf_counter()
            if self.mock:
                self.infer(dummy)
            else:
                self._cm.run([self._pool[0][0]], 10000)
            lats.append((time.perf_counter() - ts) * 1000.0)
        sync_s = time.perf_counter() - t0
        sync_fps = frames / max(1e-6, sync_s)

        async_fps = None
        if not self.mock and async_depth > 0:
            d = min(self.pool_size, async_depth)
            n_total = max(frames, d * 6)
            q: collections.deque[Any] = collections.deque()
            sub = done = 0
            job_errors: list[Exception] = []

            def on_done(completion_info):
                if completion_info is not None and completion_info.exception is not None:
                    job_errors.append(completion_info.exception)

            ta0 = time.perf_counter()
            while done < n_total:
                while sub < n_total and len(q) < d:
                    self._cm.wait_for_async_ready(timeout_ms=30000)
                    q.append(self._cm.run_async([self._pool[sub % d][0]], on_done))
                    sub += 1
                q.popleft().wait(30000)
                if job_errors:
                    raise RuntimeError(f"async benchmark job failed: {job_errors[0]}")
                done += 1
            async_fps = round(done / max(1e-6, time.perf_counter() - ta0), 1)

        s = sorted(lats)
        p95 = s[max(0, min(len(s) - 1, round(0.95 * (len(s) - 1))))]
        return {
            "model": self.hef_path.stem,
            "native_output": self.native_output,
            "load_s": round(self.load_s, 3),
            "sync_ms_mean": round(float(np.mean(lats)), 3),
            "sync_ms_p95": round(float(p95), 3),
            "fps_sync": round(sync_fps, 1),
            "fps_async": async_fps,
            "async_depth": min(self.pool_size, async_depth),
        }
