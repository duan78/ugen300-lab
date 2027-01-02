"""Image decoding helpers shared by the HTTP server and CLI.

Native libraries are imported lazily: this module must remain safe to import in the
supervisor process, where DLL ordering and the Hailo/VDevice coexistence rules matter.
"""
from __future__ import annotations

from typing import Optional


def _decode_image_raw(raw: bytes, max_dim: Optional[int] = None) -> "np.ndarray":
    """Decode raw image bytes (PNG/JPEG) to RGB uint8 via cv2, with a PIL/EXIF fallback."""
    from io import BytesIO

    import numpy as np

    try:
        import cv2
        buf = np.frombuffer(raw, dtype=np.uint8)
        flags = cv2.IMREAD_COLOR
        if max_dim is not None and max_dim <= 640 and raw[:2] == b"\xff\xd8":
            wh = _jpeg_header_hw(raw)
            if wh is not None:
                dim = max(wh[0], wh[1])
                if dim // 8 >= max_dim:
                    flags = cv2.IMREAD_REDUCED_COLOR_8
                elif dim // 4 >= max_dim:
                    flags = cv2.IMREAD_REDUCED_COLOR_4
                elif dim // 2 >= max_dim:
                    flags = cv2.IMREAD_REDUCED_COLOR_2
        bgr = cv2.imdecode(buf, flags)
        if bgr is not None:
            return np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    except Exception:  # noqa: BLE001
        pass
    from PIL import Image, ImageOps

    img = Image.open(BytesIO(raw))
    try:
        img = ImageOps.exif_transpose(img)
    except Exception:  # noqa: BLE001
        pass
    return np.ascontiguousarray(np.array(img.convert("RGB"), dtype=np.uint8))


def _jpeg_header_hw(raw: bytes) -> Optional[tuple[int, int]]:
    """Fast JPEG SOF parser returning ``(height, width)`` without decoding pixels."""
    i = 2
    n = len(raw)
    while i + 9 < n:
        if raw[i] != 0xFF:
            break
        while i < n and raw[i] == 0xFF:
            i += 1
        if i >= n:
            break
        marker = raw[i]
        i += 1
        if marker in (0xD8, 0xD9) or (0xD0 <= marker <= 0xD7):
            continue
        if i + 2 > n:
            break
        seglen = (raw[i] << 8) | raw[i + 1]
        if marker in (0xC0, 0xC1, 0xC2) and i + 7 <= n:
            h = (raw[i + 3] << 8) | raw[i + 4]
            w = (raw[i + 5] << 8) | raw[i + 6]
            return h, w
        i += seglen
    return None


def _decode_image_b64(b64: str) -> "np.ndarray":
    """Decode base64 image bytes (PNG/JPEG) to an RGB uint8 numpy array."""
    import base64

    return _decode_image_raw(base64.b64decode(b64))
