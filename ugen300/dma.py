"""ugen300.dma - host-side fast primitives from the rebuilt ``pyhailort`` binding (DEEP-AUDIT Lots D/E).

The stock hailort 5.5.0 wheel has none of them; every helper degrades to its numpy equivalent, so
the package keeps working (and stays bit-identical) on the stock binding and under ``UGEN_SIMD=0``.

  dma_array(shape, dtype)            page-aligned + page-padded numpy array -> zero-copy
                                     InferStream buffers (P5, ``_pyhailort.create_dma_array``).
  quantize_f32_to_u8(src, inv, zp, out)
                                     one-pass AVX2 affine quantization into a preallocated u8 buffer,
                                     bit-identical to the numpy ``*=`` / ``+=`` / rint / clip path (P7).
  dequantize(arr, scale, zp)         one-pass AVX2 affine dequantization to float32 (P7).
"""
from __future__ import annotations

import os
from typing import Optional

import numpy as np

_pyhailort = None
_resolved = False


def _binding():
    """The loaded ``_pyhailort`` module when it carries the rebuilt primitives, else None."""
    global _pyhailort, _resolved
    if not _resolved:
        _resolved = True
        try:
            from hailo_platform.pyhailort import _pyhailort as m
        except Exception:  # noqa: BLE001
            m = None
        _pyhailort = m if (m is not None and hasattr(m, "create_dma_array")) else None
    return _pyhailort


def dma_arrays_enabled() -> bool:
    """Zero-copy DMA buffers need the rebuilt binding; ``UGEN_DMA_ARRAYS=0`` forces numpy ones."""
    return _binding() is not None and os.environ.get("UGEN_DMA_ARRAYS", "1") != "0"


def simd_enabled() -> bool:
    return _binding() is not None and os.environ.get("UGEN_SIMD", "1") != "0"


def dma_array(shape, dtype) -> np.ndarray:
    """``np.empty(shape, dtype)`` living in a page-aligned, page-padded hailort DMA buffer.

    Binding such an array to an InferStream lets the rebuilt pyhailort hand it to libhailort as
    is (0 pool acquire, 0 set_buffer, 0 memcpy). Falls back to ``np.empty`` elsewhere.
    """
    if dma_arrays_enabled():
        return _pyhailort.create_dma_array(list(shape), dtype)
    return np.empty(shape, dtype=dtype)


def quantize_f32_to_u8(src: np.ndarray, inv_scale: float, zp: float, out: Optional[np.ndarray] = None) -> np.ndarray:
    """``out = clip(rint(src * inv_scale + zp), 0, 255).astype(uint8)`` in one pass (AVX2).

    Same two float32 roundings as the numpy path -> identical bytes. ``out`` may be the bound
    InferStream buffer (zero allocation per call).
    """
    inv = np.float32(inv_scale)
    z = np.float32(zp)
    if simd_enabled() and src.flags.c_contiguous and src.dtype == np.float32:
        return _pyhailort.quantize_f32_to_u8(src, float(inv), float(z), out) if out is not None \
            else _pyhailort.quantize_f32_to_u8(src, float(inv), float(z))
    q = src.astype(np.float32, copy=True)
    q *= inv
    q += z
    np.rint(q, out=q)
    np.clip(q, 0.0, 255.0, out=q)
    if out is None:
        return q.astype(np.uint8)
    np.copyto(out, q.astype(np.uint8, copy=False).reshape(out.shape))
    return out


def quantize_f32_to_u16(src: np.ndarray, inv_scale: float, zp: float, out: Optional[np.ndarray] = None) -> np.ndarray:
    """``out = clip(rint(src * inv_scale + zp), 0, 65535).astype(uint16)`` in one pass (AVX2)."""
    inv = np.float32(inv_scale)
    z = np.float32(zp)
    if simd_enabled() and hasattr(_pyhailort, "quantize_f32_to_u16") and src.flags.c_contiguous and src.dtype == np.float32:
        return _pyhailort.quantize_f32_to_u16(src, float(inv), float(z), out) if out is not None \
            else _pyhailort.quantize_f32_to_u16(src, float(inv), float(z))
    q = src.astype(np.float32, copy=True)
    q *= inv
    q += z
    np.rint(q, out=q)
    np.clip(q, 0.0, 65535.0, out=q)
    if out is None:
        return q.astype(np.uint16)
    np.copyto(out, q.astype(np.uint16, copy=False).reshape(out.shape))
    return out


def dequantize(arr: np.ndarray, qp_scale: float, qp_zp: float, out: Optional[np.ndarray] = None) -> np.ndarray:
    """``(arr - zp) * scale`` as float32 (one AVX2 pass on the rebuilt binding).

    ``out`` (optional preallocated float32 C-array of ``arr.size`` elements) skips the output
    allocation, which dominates on big outputs (measured P7: a 5.5 MB u16 output costs ~364 us with
    the allocation, ~36 us for the kernel alone).
    """
    scale = np.float32(qp_scale)
    zp = np.float32(qp_zp)
    if simd_enabled() and arr.flags.c_contiguous and arr.dtype in (np.uint8, np.uint16):
        fn = _pyhailort.dequantize_u8_to_f32 if arr.dtype == np.uint8 else _pyhailort.dequantize_u16_to_f32
        return fn(arr, float(scale), float(zp), out) if out is not None else fn(arr, float(scale), float(zp))
    o = out.reshape(-1) if out is not None else np.empty(arr.size, np.float32)
    np.copyto(o, arr.reshape(-1))
    o -= zp
    o *= scale
    return o.reshape(arr.shape)
