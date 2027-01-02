"""ugen300.multimodal - Zero-PyTorch SigLIP-2 dual-tower multimodal search (promoted from apps/multimodal_search.py, F4).

Uses the rebuilt pyhailort AVX2 ``quantize_f32_to_u16`` / ``dequantize`` and page-aligned DMA arrays
when available (numpy fallback on stock binding).
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from .device import ROOT, UGenDevice, get_device
from .dma import dequantize, dma_array, quantize_f32_to_u16

DEFAULT_IMG_HEF = ROOT / "models" / "vision" / "siglip2_b_32_256_image_encoder.hef"
DEFAULT_TXT_HEF = ROOT / "models" / "zoo_bench" / "siglip2_b_32_256_text_encoder.hef"
DEFAULT_TABLES = ROOT / "custom_models" / "embed_tables" / "siglip2_b32_text_tables.npz"
DEFAULT_TOKJSON = ROOT / "custom_models" / "embed_tables" / "siglip2_b32_tokenizer.json"


def _l2(v: np.ndarray) -> np.ndarray:
    return (v / max(1e-12, float(np.linalg.norm(v)))).astype(np.float32)


class SigLIP2Embedder:
    """Dual-tower SigLIP-2 (image + text) running natively on the Hailo-10H NPU, zero PyTorch."""

    def __init__(
        self,
        device: Optional[UGenDevice] = None,
        img_hef: str | Path = DEFAULT_IMG_HEF,
        txt_hef: str | Path = DEFAULT_TXT_HEF,
        tables_npz: str | Path = DEFAULT_TABLES,
        tokenizer_json: str | Path = DEFAULT_TOKJSON,
    ) -> None:
        self.device = device or get_device()
        self.mock = self.device.mock
        self.dim = 768
        if self.mock:
            return

        from hailo_platform import FormatType
        from tokenizers import Tokenizer

        z = np.load(str(tables_npz))
        self._tok_emb = z["token_embeddings"].astype(np.float32)
        self._pos_emb = z["position_embeddings"].astype(np.float32)
        self._pad_id = int(z["pad_id"][0])
        self._tok = Tokenizer.from_file(str(tokenizer_json))
        self._tok.enable_padding(length=64, pad_id=self._pad_id)
        self._tok.enable_truncation(max_length=64)

        img_path, txt_path = Path(img_hef), Path(txt_hef)
        # R-27: verify both HEFs exist before configuring img_hef (avoids 103 MB leak on error)
        if not img_path.exists():
            raise FileNotFoundError(f"SigLIP2 image HEF not found: {img_path}")
        if not txt_path.exists():
            raise FileNotFoundError(f"SigLIP2 text HEF not found: {txt_path}")
        self.device.check_oom_guard(img_path)
        im = self.device.vdevice.create_infer_model(str(img_path))
        im.input().set_format_type(FormatType.UINT8)
        im.output().set_format_type(FormatType.UINT16)
        self._img_cm = im.configure()
        self._img_in = im.input()
        self._img_out = im.output()
        qi_o = self._img_out.quant_infos[0]
        self._img_os, self._img_oz = float(qi_o.qp_scale), float(qi_o.qp_zp)
        self._img_in_buf = dma_array(tuple(int(d) for d in self._img_in.shape), np.uint8)
        self._img_out_buf = dma_array(tuple(int(d) for d in self._img_out.shape), np.uint16)
        self._img_b = self._img_cm.create_bindings(
            input_buffers={self._img_in.name: self._img_in_buf},
            output_buffers={self._img_out.name: self._img_out_buf},
        )
        self.device.keep(im, self._img_cm, self._img_b, self._img_in_buf, self._img_out_buf)
        self.device.note_loaded_hef(img_path)

        self.device.check_oom_guard(txt_path)
        tm = self.device.vdevice.create_infer_model(str(txt_path))
        tm.input().set_format_type(FormatType.UINT16)
        tm.output().set_format_type(FormatType.UINT16)
        self._txt_cm = tm.configure()
        self._txt_in = tm.input()
        self._txt_out = tm.output()
        qi_i = self._txt_in.quant_infos[0]
        self._txt_inv_is, self._txt_iz = float(1.0 / qi_i.qp_scale), float(qi_i.qp_zp)
        qi_o2 = self._txt_out.quant_infos[0]
        self._txt_os, self._txt_oz = float(qi_o2.qp_scale), float(qi_o2.qp_zp)
        self._txt_in_buf = dma_array(tuple(int(d) for d in self._txt_in.shape), np.uint16)
        self._txt_out_buf = dma_array(tuple(int(d) for d in self._txt_out.shape), np.uint16)
        self._txt_b = self._txt_cm.create_bindings(
            input_buffers={self._txt_in.name: self._txt_in_buf},
            output_buffers={self._txt_out.name: self._txt_out_buf},
        )
        self.device.keep(tm, self._txt_cm, self._txt_b, self._txt_in_buf, self._txt_out_buf)
        self.device.note_loaded_hef(txt_path)

    def embed_image(self, image_rgb: np.ndarray) -> np.ndarray:
        if self.mock:
            return _l2(np.ones(self.dim, dtype=np.float32))
        import cv2
        arr = np.asarray(image_rgb)
        # S-11: normalize non-RGB / non-uint8 inputs so cv2.resize never discards its return array
        if arr.ndim == 2:
            arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
        elif arr.ndim == 3 and arr.shape[2] == 4:
            arr = cv2.cvtColor(arr, cv2.COLOR_RGBA2RGB)
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        arr = np.ascontiguousarray(arr)
        th, tw = int(self._img_in.shape[0]), int(self._img_in.shape[1])
        if arr.shape[0] == th and arr.shape[1] == tw:
            np.copyto(self._img_in_buf, arr)
        else:
            resized = cv2.resize(arr, (tw, th), interpolation=cv2.INTER_LINEAR)
            np.copyto(self._img_in_buf, resized)
        self._img_cm.run([self._img_b], 20000)
        return _l2(dequantize(self._img_out_buf, self._img_os, self._img_oz).reshape(-1))

    def embed_text(self, text: str) -> np.ndarray:
        if self.mock:
            return _l2(np.ones(self.dim, dtype=np.float32))
        enc = self._tok.encode(text)
        ids = np.array(enc.ids, np.int64)
        mask = np.array(enc.attention_mask, np.int64)
        e = self._tok_emb[ids] + self._pos_emb[np.arange(len(ids))]
        e[mask == 0] = self._tok_emb[self._pad_id]
        quantize_f32_to_u16(np.ascontiguousarray(e, np.float32), self._txt_inv_is, self._txt_iz, self._txt_in_buf)
        self._txt_cm.run([self._txt_b], 20000)
        return _l2(dequantize(self._txt_out_buf, self._txt_os, self._txt_oz).reshape(-1))

    def embed_texts(self, texts: Sequence[str]) -> list[np.ndarray]:
        return [self.embed_text(t) for t in texts]
