"""ugen300.postprocess - Production vision post-processors ported from ASUS UGen300 demos.

Pure NumPy (zero PyTorch), ready to pair with VisionEngine native uint8/float32 outputs:
  - decode_yolo_nms(): handles all 3 Hailo on-chip NMS layouts (object array, 4D, 3D).
  - ctc_greedy_decode(): PaddleOCR CTC greedy decoder with blank collapse.
  - l2_normalize(): vector L2 normalization for ArcFace / ReID / CLIP / E5.
  - tile_blend(): linear-ramp overlapping tile blender for DnCNN / ESRGAN / Zero-DCE.
"""
from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np


def l2_normalize(x: np.ndarray, axis: int = -1, eps: float = 1e-12) -> np.ndarray:
    norm = np.linalg.norm(x, axis=axis, keepdims=True)
    return (x / np.maximum(norm, eps)).astype(np.float32)


def _decode_flat_hailo_nms(
    flat: "np.ndarray",
    h: float,
    w: float,
    score_thresh: float,
    labels: Sequence[str] | None,
) -> list[dict[str, Any]]:
    """Decode the packed on-chip NMS layout of a ConfiguredInferModel raw buffer.

    Layout (documented by the ASUS demos, hailo_detect.py case D, verified on a
    yolov8n.hef 2026-12-31): flat vector of size n_classes * 501; per class row =
    [count(float), then count * (y_min, x_min, y_max, x_max, score) packed floats,
    coordinates normalised to [0,1] of the model input (letterbox canvas); the tail
    beyond count*5 is padding]. Verified on zidane.jpg: count 2.0 then two boxes
    scoring 0.818 (right player) and 0.758 (left player) in that exact order.
    """
    dets: list[dict[str, Any]] = []
    per = flat.size // 501
    rows = flat.reshape(per, 501)
    for cls_id in range(per):
        row = rows[cls_id]
        count = int(row[0])
        if count <= 0:
            continue
        payload = row[1 : 1 + 5 * count]
        for b in payload.reshape(-1, 5):
            score = float(b[4])
            if score < score_thresh:
                continue
            y1, x1, y2, x2 = float(b[0]) * h, float(b[1]) * w, float(b[2]) * h, float(b[3]) * w
            dets.append({
                "class_id": cls_id,
                "label": labels[cls_id] if labels and cls_id < len(labels) else str(cls_id),
                "score": round(score, 4),
                "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
            })
    dets.sort(key=lambda d: d["score"], reverse=True)
    return dets


def decode_yolo_nms(
    raw: Any,
    img_hw: tuple[int, int],
    score_thresh: float = 0.25,
    labels: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Decode Hailo on-chip NMS outputs (object-array, 4D (B,C,D,5) or 3D (C,D,5)).

    Returns detections with pixel-space [x1, y1, x2, y2], score, class_id, label.
    """
    h, w = img_hw
    dets: list[dict[str, Any]] = []
    if isinstance(raw, dict):
        # VisionEngine.infer() returns {output_name: array}: pick the output that looks like
        # on-chip NMS boxes (object array or (..., 5)); fall back to the first array.
        arr = None
        for v in raw.values():
            if isinstance(v, np.ndarray) and v.dtype == object:
                arr = v
                break
        if arr is None:
            for v in raw.values():
                if isinstance(v, np.ndarray) and v.ndim >= 2 and v.shape[-1] >= 5:
                    arr = v
                    break
        if arr is None:
            arr = next((v for v in raw.values() if isinstance(v, np.ndarray) and v.ndim >= 2), None)
            if arr is None:
                flat = next((v for v in raw.values() if isinstance(v, np.ndarray) and v.ndim == 1), None)
                if flat is not None and flat.size % 501 == 0:
                    return _decode_flat_hailo_nms(flat, h, w, score_thresh, labels)
                return []  # no box-shaped output (e.g. a plain class-vector output)
    else:
        arr = raw[0] if isinstance(raw, (list, tuple)) else raw

    if isinstance(arr, np.ndarray) and arr.dtype != object:
        if arr.ndim == 4:
            arr = arr[0]
        # Hailo on-chip NMS emits (C, 5, N) [y1,x1,y2,x2,score per COLUMN]; the loop below
        # wants (C, N, 5) — transpose when the channel axis holds the 5 box values.
        if arr.ndim == 3 and arr.shape[1] == 5 and arr.shape[-1] != 5:
            arr = arr.transpose(0, 2, 1)
        if arr.ndim == 3 and arr.shape[-1] >= 5:
            for cls_id in range(arr.shape[0]):
                for box in arr[cls_id]:
                    score = float(box[4])
                    if score < score_thresh:
                        continue
                    y1, x1, y2, x2 = float(box[0]) * h, float(box[1]) * w, float(box[2]) * h, float(box[3]) * w
                    dets.append({
                        "class_id": cls_id,
                        "label": labels[cls_id] if labels and cls_id < len(labels) else str(cls_id),
                        "score": round(score, 4),
                        "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                    })
            dets.sort(key=lambda d: d["score"], reverse=True)
            return dets

    # Ragged object array: one (N_c, 5) array per class
    for cls_id, cls_boxes in enumerate(arr):
        if cls_boxes is None or len(cls_boxes) == 0:
            continue
        for box in np.asarray(cls_boxes):
            if len(box) < 5:
                continue
            score = float(box[4])
            if score < score_thresh:
                continue
            y1, x1, y2, x2 = float(box[0]) * h, float(box[1]) * w, float(box[2]) * h, float(box[3]) * w
            dets.append({
                "class_id": cls_id,
                "label": labels[cls_id] if labels and cls_id < len(labels) else str(cls_id),
                "score": round(score, 4),
                "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
            })
    dets.sort(key=lambda d: d["score"], reverse=True)
    return dets


def ctc_greedy_decode(logits: np.ndarray, alphabet: Sequence[str], blank_id: int = 0) -> str:
    """Collapse repeated indices and drop blank tokens for CTC OCR recognition."""
    ids = np.argmax(logits, axis=-1).reshape(-1)
    chars: list[str] = []
    prev = -1
    for idx in ids:
        i = int(idx)
        if i != prev and i != blank_id:
            if 0 <= i < len(alphabet):
                chars.append(alphabet[i])
        prev = i
    return "".join(chars)


def tile_blend(
    image: np.ndarray,
    tile_fn: Callable[[np.ndarray], np.ndarray],
    tile_hw: tuple[int, int],
    overlap: int = 16,
) -> np.ndarray:
    """Run an image restoration HEF (DnCNN/ESRGAN/Zero-DCE) over overlapping tiles with linear blending."""
    ih, iw = image.shape[:2]
    th, tw = tile_hw
    step_h = max(1, th - overlap)
    step_w = max(1, tw - overlap)

    # Probe scale factor on first tile
    sample = np.zeros((th, tw, image.shape[2]), dtype=image.dtype)
    sh = min(ih, th)
    sw = min(iw, tw)
    sample[:sh, :sw] = image[:sh, :sw]
    out0 = tile_fn(sample)
    scale_h = out0.shape[0] / th
    scale_w = out0.shape[1] / tw
    oh, ow = int(round(ih * scale_h)), int(round(iw * scale_w))

    acc = np.zeros((oh, ow, out0.shape[2]), dtype=np.float32)
    wgt = np.zeros((oh, ow, 1), dtype=np.float32)

    wy = np.ones(out0.shape[0], dtype=np.float32)
    wx = np.ones(out0.shape[1], dtype=np.float32)
    ov_y = int(round(overlap * scale_h))
    ov_x = int(round(overlap * scale_w))
    if ov_y > 0:
        ramp_y = np.linspace(0.0, 1.0, ov_y, endpoint=False, dtype=np.float32)
        wy[:ov_y] = ramp_y
        wy[-ov_y:] = ramp_y[::-1]
    if ov_x > 0:
        ramp_x = np.linspace(0.0, 1.0, ov_x, endpoint=False, dtype=np.float32)
        wx[:ov_x] = ramp_x
        wx[-ov_x:] = ramp_x[::-1]
    mask = (wy[:, None] * wx[None, :])[:, :, None]

    ys = list(range(0, max(1, ih - th + 1), step_h))
    if ys[-1] + th < ih:
        ys.append(max(0, ih - th))
    xs = list(range(0, max(1, iw - tw + 1), step_w))
    if xs[-1] + tw < iw:
        xs.append(max(0, iw - tw))

    for y in ys:
        for x in xs:
            tile = image[y : y + th, x : x + tw]
            if tile.shape[0] < th or tile.shape[1] < tw:
                pad = np.zeros((th, tw, image.shape[2]), dtype=image.dtype)
                pad[: tile.shape[0], : tile.shape[1]] = tile
                tile = pad
            res = tile_fn(tile).astype(np.float32)
            oy, ox = int(round(y * scale_h)), int(round(x * scale_w))
            rh = min(res.shape[0], oh - oy)
            rw = min(res.shape[1], ow - ox)
            acc[oy : oy + rh, ox : ox + rw] += res[:rh, :rw] * mask[:rh, :rw]
            wgt[oy : oy + rh, ox : ox + rw] += mask[:rh, :rw]

    blended = acc / np.maximum(wgt, 1e-6)
    return np.clip(blended, 0, 255).astype(np.uint8)
