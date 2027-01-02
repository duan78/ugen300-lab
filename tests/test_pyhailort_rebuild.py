"""Rebuilt pyhailort binding (DEEP-AUDIT Lots D/E/F/G) - host-only acceptance tests.

Runs with whatever hailort wheel is installed: the ugen300.dma helpers must be bit-identical to
the numpy reference in BOTH modes (rebuilt binding = AVX2 path, stock binding = fallback), and
the rebuilt primitives themselves are checked when present (skipped otherwise). No NPU needed.
"""
from __future__ import annotations

import os
import unittest

import numpy as np

from ugen300 import dma  # noqa: E402
from ugen300.vision import dequantize  # noqa: E402

try:  # the binding is optional for the pure-numpy part of this suite
    from hailo_platform.pyhailort import _pyhailort
except Exception:  # noqa: BLE001
    _pyhailort = None

REBUILT = _pyhailort is not None and hasattr(_pyhailort, "create_dma_array")


def numpy_quantize_u8(src: np.ndarray, inv_scale: float, zp: float) -> np.ndarray:
    q = src.astype(np.float32, copy=True)
    q *= np.float32(inv_scale)
    q += np.float32(zp)
    np.rint(q, out=q)
    np.clip(q, 0.0, 255.0, out=q)
    return q.astype(np.uint8)


def numpy_dequantize(arr: np.ndarray, scale: float, zp: float) -> np.ndarray:
    out = arr.astype(np.float32, copy=True)
    out -= np.float32(zp)
    out *= np.float32(scale)
    return out


class TestDmaHelpers(unittest.TestCase):
    def test_quantize_matches_numpy_bitwise(self):
        rng = np.random.default_rng(7)
        for shape in [(512, 384), (128, 384), (17, 5), (3,), (1, 1)]:
            for inv_s, zp in [(1 / 0.0173, 37.0), (1 / 0.5, 128.0), (1.0, 0.0)]:
                src = (rng.standard_normal(shape) * rng.uniform(0.3, 4.0)).astype(np.float32)
                ref = numpy_quantize_u8(src, inv_s, zp)
                out = np.empty(shape, np.uint8)
                self.assertIs(dma.quantize_f32_to_u8(src, inv_s, zp, out), out)
                self.assertTrue(np.array_equal(out, ref), f"{shape} {inv_s} {zp}")
                self.assertTrue(np.array_equal(dma.quantize_f32_to_u8(src, inv_s, zp), ref))
                self.assertEqual(src.dtype, np.float32)  # src untouched

    def test_quantize_saturates_and_handles_edges(self):
        src = np.array([[-1e30, -5.0, -0.4999, 0.4999, 127.5, 128.5, 254.5, 255.4, 300.0, 1e30]], np.float32)
        self.assertTrue(np.array_equal(dma.quantize_f32_to_u8(src, 1.0, 0.0), numpy_quantize_u8(src, 1.0, 0.0)))
        # non-contiguous / non-f32 input still works through the fallback
        big = np.arange(24, dtype=np.float32).reshape(4, 6)
        view = big[:, ::2]
        self.assertTrue(np.array_equal(dma.quantize_f32_to_u8(view, 0.5, 1.0), numpy_quantize_u8(view, 0.5, 1.0)))

    def test_dequantize_matches_numpy_bitwise(self):
        rng = np.random.default_rng(11)
        for dt in (np.uint8, np.uint16):
            arr = rng.integers(0, 256 if dt is np.uint8 else 65536, size=(37, 9), dtype=dt)
            for scale, zp in [(0.0731, 5.0), (1.0, 0.0), (0.001, 128.0)]:
                self.assertTrue(np.array_equal(dequantize(arr, scale, zp), numpy_dequantize(arr, scale, zp)),
                                f"{dt} {scale} {zp}")
        # float input falls back to the generic path
        f = np.array([0.5, 1.5], np.float32)
        self.assertTrue(np.array_equal(dequantize(f, 2.0, 0.5), numpy_dequantize(f, 2.0, 0.5)))

    def test_dequantize_out_buffer_matches_allocation(self):
        # out= (preallocated float32) must give the same values as the allocating call, on both paths
        rng = np.random.default_rng(12)
        old = os.environ.get("UGEN_SIMD")
        try:
            for simd in ("1", "0"):
                os.environ["UGEN_SIMD"] = simd
                for dt in (np.uint8, np.uint16):
                    arr = rng.integers(0, 256 if dt is np.uint8 else 65536, size=(37, 9), dtype=dt)
                    ref = dequantize(arr, 0.0731, 5.0)
                    buf = np.full(arr.size, -1.0, np.float32)
                    res = dequantize(arr, 0.0731, 5.0, buf)
                    self.assertTrue(np.array_equal(np.ravel(res), np.ravel(ref)), f"simd={simd} {dt}")
                    self.assertTrue(np.array_equal(buf, np.ravel(ref)), f"buffer not filled simd={simd} {dt}")
        finally:
            os.environ.pop("UGEN_SIMD") if old is None else os.environ.__setitem__("UGEN_SIMD", old)

    def test_dma_array_shape_dtype_and_env_kill_switch(self):
        arr = dma.dma_array((80, 80, 2), np.uint8)
        self.assertEqual(arr.shape, (80, 80, 2))
        self.assertEqual(arr.dtype, np.uint8)
        self.assertTrue(arr.flags.c_contiguous and arr.flags.writeable)
        old = os.environ.get("UGEN_DMA_ARRAYS")
        os.environ["UGEN_DMA_ARRAYS"] = "0"
        try:
            self.assertFalse(dma.dma_arrays_enabled())
            plain = dma.dma_array((4, 4), np.float32)
            self.assertEqual(plain.shape, (4, 4))
        finally:
            os.environ.pop("UGEN_DMA_ARRAYS") if old is None else os.environ.__setitem__("UGEN_DMA_ARRAYS", old)
        self.assertEqual(dma.dma_arrays_enabled(), REBUILT)


@unittest.skipUnless(REBUILT, "rebuilt pyhailort wheel not installed")
class TestRebuiltBindingPrimitives(unittest.TestCase):
    def test_create_dma_array_is_page_aligned_and_view_keeps_capsule(self):
        page = 4096
        for shape, dt in [((80, 80, 2), np.uint8), ((40080,), np.float32), ((1,), np.uint8), ((0,), np.uint8)]:
            arr = _pyhailort.create_dma_array(list(shape), dt)
            self.assertEqual(arr.shape, tuple(shape))
            self.assertEqual(arr.dtype, np.dtype(dt))
            self.assertEqual(arr.__array_interface__["data"][0] % page, 0)
        arr = _pyhailort.create_dma_array([80, 80, 20], np.uint8)
        arr[...] = 7
        view = arr.reshape(-1)[4096:8192]
        del arr
        self.assertTrue((view == 7).all())  # the capsule root kept the DMA mapping alive
        self.assertEqual(type(view.base.base).__name__, "PyCapsule")
        with self.assertRaises(ValueError):
            _pyhailort.create_dma_array([-1], np.uint8)
        with self.assertRaises(TypeError):
            _pyhailort.create_dma_array([4], "notadtype")

    def test_simd_primitives_bit_identical(self):
        rng = np.random.default_rng(3)
        src = rng.standard_normal((512, 384)).astype(np.float32) * 2.0
        inv, zp = np.float32(57.8), np.float32(37.0)
        self.assertTrue(np.array_equal(_pyhailort.quantize_f32_to_u8(src, float(inv), float(zp)), numpy_quantize_u8(src, inv, zp)))
        u16_ref = src.copy()
        u16_ref *= np.float32(1 / 0.7)
        u16_ref += np.float32(30000.0)
        np.rint(u16_ref, out=u16_ref)
        np.clip(u16_ref, 0, 65535, out=u16_ref)
        self.assertTrue(np.array_equal(_pyhailort.quantize_f32_to_u16(src, 1 / 0.7, 30000.0), u16_ref.astype(np.uint16)))
        for dt, fn in [(np.uint8, _pyhailort.dequantize_u8_to_f32), (np.uint16, _pyhailort.dequantize_u16_to_f32)]:
            arr = rng.integers(0, 256 if dt is np.uint8 else 65536, size=(1000,), dtype=dt)
            self.assertTrue(np.array_equal(fn(arr, 0.0731, 5.0), numpy_dequantize(arr, 0.0731, 5.0)))
        with self.assertRaises(ValueError):
            _pyhailort.quantize_f32_to_u8(src.astype(np.float64), 1.0, 0.0)
        with self.assertRaises(ValueError):
            _pyhailort.dequantize_u8_to_f32(src, 1.0, 0.0)

    def test_r7_nms_decoders_reject_corrupt_buffers(self):
        # a buffer full of 0xFF reads as 65535 detections: must raise, never read out of bounds
        junk = np.full(4096, 0xFF, np.uint8)
        with self.assertRaises(ValueError):
            _pyhailort.convert_nms_by_score_buffer_to_detections(junk)
        with self.assertRaises(ValueError):
            _pyhailort.convert_nms_with_byte_mask_buffer_to_detections(junk)
        with self.assertRaises(ValueError):
            _pyhailort.convert_nms_by_score_buffer_to_detections(np.zeros((0,), np.uint8))
        # a valid 0-detection buffer still decodes to an empty list
        self.assertEqual(_pyhailort.convert_nms_by_score_buffer_to_detections(np.zeros(16, np.uint8)), [])
        # non-contiguous input is refused instead of read linearly
        with self.assertRaises(ValueError):
            _pyhailort.convert_nms_by_score_buffer_to_detections(np.zeros((4, 8), np.uint8)[:, ::2])

    def test_completion_wrapper_exposes_next_token_and_read_sliced(self):
        cls = _pyhailort.LLMGeneratorCompletionWrapper
        for name in ("next_token", "read_sliced", "read", "abort", "generation_status"):
            self.assertTrue(hasattr(cls, name), name)
        self.assertTrue(hasattr(_pyhailort.LLMWrapper, "save_context_buffer"))
        self.assertTrue(hasattr(_pyhailort.VLMWrapper, "save_context_buffer"))
        self.assertTrue(hasattr(_pyhailort.VDevice, "dma_map_probe"))
        self.assertTrue(hasattr(_pyhailort.ConfiguredInferModel, "get_hw_latency_measurement_ms"))
        self.assertTrue(hasattr(_pyhailort.InferModel, "set_hw_latency_measurement_flags"))

    def test_l5_kv_cache_apis_are_bound(self):
        # hasattr only, never called: on the UGen300 (USB, fw 5.5.0) get_cache_buffers() is answered
        # with HAILO_COMMUNICATION_CLOSED and every later call on the model fails the same way
        from hailo_platform.pyhailort.pyhailort import ConfiguredInferModel
        for name in ("update_cache_offset", "init_cache", "get_cache_buffers", "update_cache_buffer"):
            self.assertTrue(hasattr(_pyhailort.ConfiguredInferModel, name), name)
            self.assertTrue(hasattr(ConfiguredInferModel, "_" + name), "_" + name)
        self.assertIn("Do not call on the UGen300", __import__("inspect").getdoc(ConfiguredInferModel._get_cache_buffers))

    def test_bindings_keep_model_alive_on_async_job(self):
        from hailo_platform.pyhailort.pyhailort import AsyncInferJob, ConfiguredInferModel
        # P9/R11 are pure Python-side pins; the attributes must be documented parts of the job
        src = __import__("inspect").getsource(ConfiguredInferModel.run_async)
        self.assertIn("_keep_model", src)
        self.assertIn("keep = list(bindings)", src)
        self.assertNotIn("get_buffer(None)", src)
        self.assertTrue(hasattr(AsyncInferJob, "wait"))


if __name__ == "__main__":
    unittest.main()
