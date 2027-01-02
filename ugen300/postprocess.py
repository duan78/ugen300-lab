"""ugen300.postprocess - Production vision post-processors ported from ASUS UGen300 demos.

Pure NumPy (zero PyTorch), ready to pair with VisionEngine native uint8/float32 outputs:
  - decode_yolo_nms(): handles all 3 Hailo on-chip NMS layouts (object array, 4D, 3D).
  - ctc_greedy_decode(): PaddleOCR CTC greedy decoder with blank collapse.
  - l2_normalize(): vector L2 normalization for ArcFace / ReID / CLIP / E5.
  - tile_blend(): linear-ramp overlapping tile blender for DnCNN / ESRGAN / Zero-DCE.
"""
from __future__ import annotations

import functools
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
            cls_ids, box_ids = np.where(arr[:, :, 4] >= score_thresh)
            if cls_ids.size:
                matched = arr[cls_ids, box_ids]
                scores_m = matched[:, 4]
                order = np.argsort(-scores_m)
                for k in order:
                    cid = int(cls_ids[k])
                    box = matched[k]
                    y1, x1, y2, x2 = float(box[0]) * h, float(box[1]) * w, float(box[2]) * h, float(box[3]) * w
                    dets.append({
                        "class_id": cid,
                        "label": labels[cid] if labels and cid < len(labels) else str(cid),
                        "score": round(float(box[4]), 4),
                        "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                    })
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
    batch_tile_fn: Callable[[list[np.ndarray]], list[np.ndarray]] | None = None,
) -> np.ndarray:
    """Run an image restoration HEF (DnCNN/ESRGAN/Zero-DCE/SPANF) over overlapping tiles with linear blending.

    When ``batch_tile_fn`` is supplied (e.g. ``VisionEngine.infer_batch_async``), all remaining tiles
    are dispatched through the async sliding-window pipeline instead of sequentially (+69 % on spanf_x4).
    """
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
        ramp_y = np.linspace(1.0 / (ov_y + 1), 1.0, ov_y, endpoint=False, dtype=np.float32)
        wy[:ov_y] = ramp_y
        wy[-ov_y:] = ramp_y[::-1]
    if ov_x > 0:
        ramp_x = np.linspace(1.0 / (ov_x + 1), 1.0, ov_x, endpoint=False, dtype=np.float32)
        wx[:ov_x] = ramp_x
        wx[-ov_x:] = ramp_x[::-1]
    mask = (wy[:, None] * wx[None, :])[:, :, None]

    ys = list(range(0, max(1, ih - th + 1), step_h))
    if ys[-1] + th < ih:
        ys.append(max(0, ih - th))
    xs = list(range(0, max(1, iw - tw + 1), step_w))
    if xs[-1] + tw < iw:
        xs.append(max(0, iw - tw))

    coords = [(y, x) for y in ys for x in xs]
    results_map: dict[tuple[int, int], np.ndarray] = {(0, 0): out0}
    pending_coords: list[tuple[int, int]] = []
    pending_tiles: list[np.ndarray] = []
    for y, x in coords:
        if y == 0 and x == 0:
            continue
        tile = image[y : y + th, x : x + tw]
        if tile.shape[0] < th or tile.shape[1] < tw:
            pad = np.zeros((th, tw, image.shape[2]), dtype=image.dtype)
            pad[: tile.shape[0], : tile.shape[1]] = tile
            tile = pad
        pending_coords.append((y, x))
        pending_tiles.append(tile)

    if pending_tiles:
        if batch_tile_fn is not None:
            for c, r in zip(pending_coords, batch_tile_fn(pending_tiles)):
                results_map[c] = r
        else:
            for c, t in zip(pending_coords, pending_tiles):
                results_map[c] = tile_fn(t)

    for y, x in coords:
        oy, ox = int(round(y * scale_h)), int(round(x * scale_w))
        res = results_map[(y, x)].astype(np.float32, copy=False)
        rh = min(res.shape[0], oh - oy)
        rw = min(res.shape[1], ow - ox)
        acc[oy : oy + rh, ox : ox + rw] += res[:rh, :rw] * mask[:rh, :rw]
        wgt[oy : oy + rh, ox : ox + rw] += mask[:rh, :rw]

    blended = acc / np.maximum(wgt, 1e-6)
    return np.clip(np.rint(blended), 0, 255).astype(np.uint8)




# ---------------------------------------------------------------------------
# V1 business-vision decoders (ported from the ASUS demos, verified on metal
# 2026-12-31 against the probe in bench/results/vision_tasks.json):
#   - yolov8s_pose: 3 scales x {box DFL 64, cls 1, kpts 51}  (Classroom/hailo_pose.py)
#   - scrfd_10g:    3 strides x {score 2, bbox 8, kps 20}    (FaceCheckIn/face_engine.py)
#   - arcface_mobilefacenet: 512-d embedding, 5-point alignment
#   - paddle_ocr v5: DB prob map + CTC 18385 (Traffic/ocr_engine.py)
#   - depth/restore/hand_landmark: dequant + normalize / passthrough
# All decoders expect DEQUANTIZED float32 arrays (use VisionEngine.output_quant
# + dequantize()) in the HEF's (H, W, C) layout.
# ---------------------------------------------------------------------------

_ARCFACE_TEMPLATE = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                              [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)

_POSE_STRIDES = [8, 16, 32]
_POSE_REG_MAX = 15  # DFL bins = _POSE_REG_MAX + 1
_POSE_NKEYPOINTS = 17


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def _nms_boxes(boxes: np.ndarray, scores: np.ndarray, thr: float = 0.4) -> list:
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        order = order[1:][iou <= thr]
    return keep


_POSE_GRID_CACHE: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
_POSE_DFL_BINS = np.arange(_POSE_REG_MAX + 1, dtype=np.float32)


def _pose_grid(s_grid: int, stride: int) -> tuple[np.ndarray, np.ndarray]:
    key = (s_grid, stride)
    g = _POSE_GRID_CACHE.get(key)
    if g is None:
        grid = np.arange(s_grid, dtype=np.float32) + 0.5
        gx, gy = np.meshgrid(grid, grid)
        g = (gx.ravel() * stride, gy.ravel() * stride)
        _POSE_GRID_CACHE[key] = g
    return g


def decode_yolov8_pose(outputs: dict, img_hw: tuple[int, int], conf_thresh: float = 0.5,
                       nms_iou: float = 0.45, labels: Sequence[str] | None = None,
                       quant: dict[str, tuple[float, float]] | None = None) -> list[dict]:
    """yolov8s_pose raw heads -> persons with 17 keypoints.

    Supports both dequantized float32 arrays and native uint8 arrays (when ``quant`` is passed,
    only cells surviving ``conf_thresh`` are dequantized — O3, ~15x less CPU).
    """
    by_shape: dict[tuple, tuple[str, np.ndarray]] = {}
    for nm, a in outputs.items():
        by_shape[tuple(a.shape)] = (nm, a)
    scales = sorted({sh[0] for sh in by_shape if len(sh) == 3 and sh[2] == 64}, reverse=True)
    if not scales:
        raise ValueError(f"pose: no DFL scale (H, W, 64) in shapes {list(by_shape)}")

    def _dq(nm: str, arr: np.ndarray) -> np.ndarray:
        qp = quant.get(nm) if quant else None
        if qp is not None and arr.dtype != np.float32:
            return (arr.astype(np.float32) - np.float32(qp[1])) * np.float32(qp[0])
        return np.asarray(arr, dtype=np.float32)

    # C6: decide logits vs probs across ALL scales (old `max > 1.5` missed logits in (0, 1.5])
    need_sigmoid = False
    for s_grid in scales:
        cls_nm, cls_raw = by_shape[(s_grid, s_grid, 1)]
        cmin, cmax = float(cls_raw.min()), float(cls_raw.max())
        qp = quant.get(cls_nm) if quant else None
        if qp is not None and cls_raw.dtype != np.float32:
            cmin = (cmin - qp[1]) * qp[0]
            cmax = (cmax - qp[1]) * qp[0]
        if cmin < 0.0 or cmax > 1.0:
            need_sigmoid = True
            break

    det_boxes, det_scores, det_kpts = [], [], []
    for s_grid in scales:
        box_nm, box_raw = by_shape[(s_grid, s_grid, 64)]
        cls_nm, cls_raw = by_shape[(s_grid, s_grid, 1)]
        kpts_nm, kpts_raw = by_shape[(s_grid, s_grid, 51)]
        stride = _POSE_STRIDES[[8, 16, 32].index(640 // s_grid)] if 640 // s_grid in _POSE_STRIDES else 640 // s_grid
        cx, cy = _pose_grid(s_grid, stride)

        cls_flat = _dq(cls_nm, cls_raw.reshape(-1))
        scores = _sigmoid(cls_flat) if need_sigmoid else cls_flat
        idx = np.where(scores >= conf_thresh)[0]
        if idx.size == 0:
            continue
        cx_k = cx[idx]
        cy_k = cy[idx]
        d = _dq(box_nm, box_raw.reshape(-1, 4, _POSE_REG_MAX + 1)[idx])
        dist = _softmax(d, axis=-1) * _POSE_DFL_BINS
        dist = dist.sum(axis=-1) * stride  # (K, 4) l,t,r,b
        l, t, r, b = dist[:, 0], dist[:, 1], dist[:, 2], dist[:, 3]
        xyxy = np.stack([cx_k - l, cy_k - t, cx_k + r, cy_k + b], axis=1)

        k = _dq(kpts_nm, kpts_raw.reshape(-1, _POSE_NKEYPOINTS, 3)[idx]).copy()
        if float(np.abs(k[:, :, :2]).max()) > 2.0:
            k[:, :, :2] = _sigmoid(k[:, :, :2])
        # S-17: convert keypoint visibility/conf channel from logits to [0, 1] when outside [0, 1]
        if float(k[:, :, 2].min()) < 0.0 or float(k[:, :, 2].max()) > 1.0:
            k[:, :, 2] = _sigmoid(k[:, :, 2])
        k[:, :, 0] = stride * (2.0 * k[:, :, 0] - 0.5) + cx_k[:, None]
        k[:, :, 1] = stride * (2.0 * k[:, :, 1] - 0.5) + cy_k[:, None]

        det_boxes.append(xyxy)
        det_scores.append(scores[idx])
        det_kpts.append(k)
    if not det_boxes:
        return []
    boxes = np.concatenate(det_boxes)
    scores = np.concatenate(det_scores)
    kpts = np.concatenate(det_kpts)
    keep = _nms_boxes(boxes, scores, nms_iou)
    out = []
    for i in keep:
        if scores[i] < conf_thresh:
            continue
        x1, y1, x2, y2 = boxes[i]
        out.append({
            "label": labels[0] if labels else "person",
            "score": round(float(scores[i]), 4),
            "bbox": [round(float(x1), 1), round(float(y1), 1), round(float(x2), 1), round(float(y2), 1)],
            "keypoints": [[round(float(p[0]), 1), round(float(p[1]), 1), round(float(p[2]), 3)] for p in kpts[i]],
        })
    out.sort(key=lambda d: -d["score"])
    return out


_SCRFD_STRIDES = (8, 16, 32)
_SCRFD_ANCHORS = 2
_SCRFD_ANCHOR_CACHE: dict[tuple[int, int, int], np.ndarray] = {}


def _scrfd_anchors(in_h: int, in_w: int, s: int) -> np.ndarray:
    key = (in_h, in_w, s)
    ac = _SCRFD_ANCHOR_CACHE.get(key)
    if ac is None:
        h, w = in_h // s, in_w // s
        ys, xs = np.mgrid[0:h, 0:w]
        ac = np.stack([xs, ys], -1).reshape(-1, 2).astype(np.float32) * s
        ac = np.repeat(ac, _SCRFD_ANCHORS, axis=0)
        _SCRFD_ANCHOR_CACHE[key] = ac
    return ac


def decode_scrfd(outputs: dict, img_hw: tuple[int, int], input_hw: tuple[int, int],
                 conf_thresh: float = 0.5, nms_iou: float = 0.4, max_faces: int = 20,
                 quant: dict[str, tuple[float, float]] | None = None) -> list[dict]:
    """scrfd_10g raw heads -> faces with 5 keypoints (original-image pixels).

    outputs: {name: float32 or native uint8 array}; per stride one (H, W, 2) score,
    (H, W, 8) bbox and (H, W, 20) kps tensor. When ``quant`` is passed, only anchors
    surviving ``conf_thresh`` are dequantized (P4, zero full-tensor float conversion).
    """
    in_h, in_w = input_hw
    layers: dict[tuple[int, str], tuple[str, np.ndarray]] = {}
    for name, a in outputs.items():
        arr = np.asarray(a)
        h, c = arr.shape[0], arr.shape[-1]
        kind = {2: "score", 8: "bbox", 20: "kps"}.get(int(c))
        if kind is not None:
            layers[(in_h // h, kind)] = (name, arr)
    if not layers:
        raise ValueError(f"scrfd: no (score, bbox, kps) outputs recognised in {[(n, a.shape) for n, a in outputs.items()]}")

    def _dq(nm: str, arr: np.ndarray) -> np.ndarray:
        qp = quant.get(nm) if quant else None
        if qp is not None and arr.dtype != np.float32:
            return (arr.astype(np.float32) - np.float32(qp[1])) * np.float32(qp[0])
        return np.asarray(arr, dtype=np.float32)

    strides_present = sorted({s for s, _ in layers}, reverse=True)
    logits = False
    for s in strides_present:
        sc_nm, sc_raw = layers[(s, "score")]
        cmin, cmax = float(sc_raw.min()), float(sc_raw.max())
        qp = quant.get(sc_nm) if quant else None
        if qp is not None and sc_raw.dtype != np.float32:
            cmin = (cmin - qp[1]) * qp[0]
            cmax = (cmax - qp[1]) * qp[0]
        if cmin < 0.0 or cmax > 1.0:
            logits = True
            break

    boxes, scores, kpss = [], [], []
    for s in strides_present:
        sc_nm, sc_raw = layers[(s, "score")]
        bb_nm, bb_raw = layers[(s, "bbox")]
        kp_nm, kp_raw = layers[(s, "kps")]
        sc_flat = sc_raw.reshape(-1)
        qp = quant.get(sc_nm) if quant else None
        if qp is not None and sc_raw.dtype != np.float32:
            thr_f = float(np.log(max(1e-6, conf_thresh) / max(1e-6, 1.0 - conf_thresh))) if logits else conf_thresh
            raw_thr = thr_f / qp[0] + qp[1]
            idx = np.where(sc_flat >= raw_thr)[0]
            if idx.size == 0:
                continue
            sc_k = _dq(sc_nm, sc_flat[idx])
            if logits:
                sc_k = _sigmoid(sc_k)
        else:
            sc_f = np.asarray(sc_flat, dtype=np.float32)
            if logits:
                sc_f = _sigmoid(sc_f)
            idx = np.where(sc_f >= conf_thresh)[0]
            if idx.size == 0:
                continue
            sc_k = sc_f[idx]
        ac = _scrfd_anchors(in_h, in_w, s)
        bb = _dq(bb_nm, bb_raw.reshape(-1, 4)[idx]) * s
        kp = _dq(kp_nm, kp_raw.reshape(-1, 5, 2)[idx]) * s
        a = ac[idx]
        b = np.stack([a[:, 0] - bb[:, 0], a[:, 1] - bb[:, 1],
                      a[:, 0] + bb[:, 2], a[:, 1] + bb[:, 3]], axis=1)
        boxes.append(b)
        scores.append(sc_k)
        kpss.append(kp + a[:, None, :])
    if not boxes:
        return []
    boxes = np.concatenate(boxes)
    scores = np.concatenate(scores)
    kpss = np.concatenate(kpss)
    keep = _nms_boxes(boxes, scores, nms_iou)[:max_faces]
    scale_x = img_hw[1] / in_w
    scale_y = img_hw[0] / in_h
    out = []
    for i in keep:
        x1, y1, x2, y2 = boxes[i]
        out.append({
            "label": "face",
            "score": round(float(scores[i]), 4),
            "bbox": [round(float(x1 * scale_x), 1), round(float(y1 * scale_y), 1),
                     round(float(x2 * scale_x), 1), round(float(y2 * scale_y), 1)],
            "kps": [[round(float(p[0] * scale_x), 1), round(float(p[1] * scale_y), 1)] for p in kpss[i]],
        })
    out.sort(key=lambda d: -(d["bbox"][2] - d["bbox"][0]) * (d["bbox"][3] - d["bbox"][1]))
    return out


def ocr_deskew_crop(image: np.ndarray, quad: Sequence[Sequence[float]]) -> np.ndarray:
    """Perspective-rectify a 4-point tilted text polygon for higher OCR recognition accuracy (X4)."""
    import cv2

    pts = np.asarray(quad, dtype=np.float32).reshape(4, 2)
    # Order points: tl, tr, br, bl
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).reshape(-1)
    tl, br = pts[int(np.argmin(s))], pts[int(np.argmax(s))]
    tr, bl = pts[int(np.argmin(diff))], pts[int(np.argmax(diff))]
    src = np.array([tl, tr, br, bl], dtype=np.float32)
    w = int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl), 1))
    h = int(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr), 1))
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    crop = cv2.warpPerspective(image, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    if h > w * 1.5:
        crop = cv2.rotate(crop, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return crop


def arcface_align(image_rgb: "np.ndarray", kps: Sequence[Sequence[float]]) -> "np.ndarray | None":
    """5-point similarity transform to the 112x112 ArcFace template (None if degenerate)."""
    try:
        import cv2
    except ImportError:
        return None
    M, _ = cv2.estimateAffinePartial2D(np.asarray(kps, np.float32), _ARCFACE_TEMPLATE,
                                       method=cv2.RANSAC, ransacReprojThreshold=1e4, refineIters=10)
    if M is None:
        return None
    return cv2.warpAffine(image_rgb, M, (112, 112), borderValue=0)


@functools.lru_cache(maxsize=4)
def _load_ocr_dict_cached(path_str: str) -> tuple[str, ...]:
    with open(path_str, encoding="utf-8") as f:
        chars = [line.rstrip("\n") for line in f]
    return ("<blank>", *chars, " ")


def load_ocr_dict(path) -> list:
    """PaddleOCR charset: index 0 = CTC blank, then the dict lines, last = space (cached)."""
    return list(_load_ocr_dict_cached(str(path)))


def ocr_db_boxes(prob: "np.ndarray", thresh: float = 0.3, box_thresh: float = 0.5,
                 unclip: float = 1.6, min_size: int = 4, max_boxes: int = 50) -> list:
    """DB probability map -> [(x1, y1, x2, y2, score)] at the prob-map scale."""
    import cv2
    binary = (prob > thresh).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in contours[: max_boxes * 4]:
        if len(c) < 3:
            continue
        x, y, w, h = cv2.boundingRect(c)
        if min(w, h) < min_size:
            continue
        score = float(prob[y:y + h, x:x + w].mean())
        if score < box_thresh:
            continue
        area, peri = w * h, 2 * (w + h)
        d = area * unclip / max(peri, 1) * 0.5
        x1, y1 = max(0, int(x - d)), max(0, int(y - d))
        x2, y2 = min(prob.shape[1] - 1, int(x + w + d)), min(prob.shape[0] - 1, int(y + h + d))
        out.append((x1, y1, x2, y2, score))
    out.sort(key=lambda b: -b[4])
    return out[:max_boxes]


def ocr_ctc_decode(logits: "np.ndarray", charset: Sequence[str],
                   quant: tuple[float, float] | None = None) -> tuple:
    """(T, C) logits -> (text, mean_conf): greedy, dedup, blank-drop (single pass).

    When ``quant=(scale, zp)`` is provided (native UINT8 HEF output), only the <=T winning
    logits are dequantized so ``mean_conf`` is in [0, 1] instead of [0, 255] (C6).
    """
    arr = np.asarray(logits)
    idx = arr.argmax(axis=1)
    probs = arr[np.arange(idx.shape[0]), idx].astype(np.float32)
    if quant is not None and arr.dtype != np.float32:
        sc, zp = float(quant[0]), float(quant[1])
        probs = (probs - zp) * sc
    chars, confs, prev = [], [], -1
    for i, p in zip(idx, probs):
        if int(i) != prev and int(i) != 0:
            chars.append(charset[int(i)] if int(i) < len(charset) else "")
            confs.append(float(p))
        prev = int(i)
    return "".join(chars), (float(np.mean(confs)) if confs else 0.0)


def decode_yolo_instance_seg(outputs: dict, img_hw: tuple[int, int], conf_thresh: float = 0.25,
                             nms_iou: float = 0.45, labels: Sequence[str] | None = None,
                             max_det: int = 50) -> list[dict]:
    """F4: generic YOLOv8/v11/v26 instance-segmentation decoder (boxes DFL + cls + 32 coeffs + protos)."""
    by_shape: dict[tuple, np.ndarray] = {}
    proto = None
    proto_area = -1
    for a in outputs.values():
        arr = np.asarray(a, dtype=np.float32)
        sh = tuple(arr.shape)
        by_shape[sh] = arr
        if arr.ndim == 3 and arr.shape[-1] == 32 and arr.shape[0] * arr.shape[1] > proto_area:
            proto = arr  # largest (Hp, Wp, 32) tensor = prototype masks (e.g. 160x160x32)
            proto_area = arr.shape[0] * arr.shape[1]
    if proto is None:
        raise ValueError(f"instance_seg: no prototype mask tensor (H, W, 32) in {list(outputs)}")
    by_shape.pop(tuple(proto.shape), None)

    in_h, in_w = img_hw
    scales = sorted({sh[0] for sh in by_shape if len(sh) == 3 and sh[2] == 64}, reverse=True)
    if not scales:
        raise ValueError(f"instance_seg: no DFL box head (H, W, 64) in {list(by_shape)}")
    ph, pw, n_proto = proto.shape
    proto_flat = proto.reshape(-1, n_proto)  # (Hp*Wp, 32)

    det_boxes, det_scores, det_cls, det_coeffs = [], [], [], []
    for s_grid in scales:
        box_d = by_shape[(s_grid, s_grid, 64)]
        stride = max(1, in_h // s_grid)
        cls_cands = [sh for sh in by_shape if len(sh) == 3 and sh[0] == s_grid and sh[2] not in (64, n_proto)]
        if not cls_cands:
            continue
        cls_s = by_shape[cls_cands[0]]
        coeff_key = (s_grid, s_grid, n_proto)
        coeffs = by_shape.get(coeff_key)
        if coeffs is None:
            continue
        cx, cy = _pose_grid(s_grid, stride)
        cls_mat = cls_s.reshape(-1, cls_s.shape[-1])
        if float(cls_mat.min()) < 0.0 or float(cls_mat.max()) > 1.0:
            cls_mat = _sigmoid(cls_mat)
        best_cls = cls_mat.argmax(axis=1)
        best_sc = cls_mat[np.arange(cls_mat.shape[0]), best_cls]
        idx = np.where(best_sc >= conf_thresh)[0]
        if idx.size == 0:
            continue
        d = box_d.reshape(-1, 4, _POSE_REG_MAX + 1)[idx]
        dist = (_softmax(d, axis=-1) * _POSE_DFL_BINS).sum(axis=-1) * stride
        cx_k, cy_k = cx[idx], cy[idx]
        xyxy = np.stack([cx_k - dist[:, 0], cy_k - dist[:, 1], cx_k + dist[:, 2], cy_k + dist[:, 3]], axis=1)
        det_boxes.append(xyxy)
        det_scores.append(best_sc[idx])
        det_cls.append(best_cls[idx])
        det_coeffs.append(coeffs.reshape(-1, n_proto)[idx])
    if not det_boxes:
        return []
    boxes = np.concatenate(det_boxes)
    scores = np.concatenate(det_scores)
    clss = np.concatenate(det_cls)
    coeffs_all = np.concatenate(det_coeffs)
    # S-17: class-aware NMS via coordinate offset per class id
    max_wh = float(max(in_w, in_h)) + 1.0
    offset = (clss.astype(np.float32) * max_wh)[:, None]
    keep = _nms_boxes(boxes + offset, scores, nms_iou)[:max_det]
    results = []
    for i in keep:
        x1, y1, x2, y2 = boxes[i]
        mask_logits = (proto_flat @ coeffs_all[i]).reshape(ph, pw)
        m = _sigmoid(mask_logits) > 0.5
        # Crop mask to predicted box at prototype scale
        sx, sy = pw / max(1, in_w), ph / max(1, in_h)
        px1, py1 = max(0, int(x1 * sx)), max(0, int(y1 * sy))
        px2, py2 = min(pw, int(np.ceil(x2 * sx))), min(ph, int(np.ceil(y2 * sy)))
        mask_area = int(m[py1:py2, px1:px2].sum())
        cid = int(clss[i])
        results.append({
            "class_id": cid,
            "label": labels[cid] if labels and cid < len(labels) else str(cid),
            "score": round(float(scores[i]), 4),
            "bbox": [round(float(x1), 1), round(float(y1), 1), round(float(x2), 1), round(float(y2), 1)],
            "mask_area_proto": mask_area,
            "proto_hw": [int(ph), int(pw)],
        })
    return results


def decode_hand_landmark(outputs: dict, img_hw: tuple[int, int],
                         letterbox_params: tuple[int, int, int, int] | None = None) -> list:
    """hand_landmark_lite: the 63-value output = 21 (x, y, z) keypoints, normalised.

    When ``letterbox_params=(pl, pt, nw, nh)`` is provided (S-07), keypoints are remapped
    through the centered letterbox onto the original image coordinates.
    """
    pts = None
    for name, a in outputs.items():
        arr = np.asarray(a, dtype=np.float32).ravel()
        if arr.size == 63:
            pts = arr
            break
    if pts is None:
        raise ValueError(f"hand_landmark: no 63-value output in {list(outputs)}")
    kpts = pts.reshape(21, 3)
    h, w = img_hw
    if letterbox_params is not None:
        pl, pt, nw, nh = letterbox_params
        cw, ch = max(1, nw + 2 * pl), max(1, nh + 2 * pt)
        xs = np.clip((kpts[:, 0] * cw - pl) * w / max(1, nw), 0.0, float(w))
        ys = np.clip((kpts[:, 1] * ch - pt) * h / max(1, nh), 0.0, float(h))
    else:
        xs = kpts[:, 0] * w
        ys = kpts[:, 1] * h
    return [{
        "label": "hand",
        "score": 1.0,
        "bbox": [round(float(xs.min()), 1), round(float(ys.min()), 1),
                 round(float(xs.max()), 1), round(float(ys.max()), 1)],
        "keypoints": [[round(float(x), 1), round(float(y), 1), round(float(p[2]), 3)] for x, y, p in zip(xs, ys, kpts)],
    }]


def semantic_argmax(logits: "np.ndarray", num_classes: int | None = None) -> tuple:
    """(H, W, C) or (C, H, W) semantic logits -> (class map (H, W) int32, class histogram).

    P-09: avoids full float32 cast when input is already integer quantized (argmax is affine-invariant).
    """
    a = np.asarray(logits)
    if a.ndim == 3 and a.shape[0] <= 256 and a.shape[0] < a.shape[1]:
        a = a.transpose(1, 2, 0)
    if num_classes is not None:
        a = a[..., :num_classes]
    cls_map = a.argmax(axis=-1).astype(np.int32)
    uniq, cnt = np.unique(cls_map, return_counts=True)
    return cls_map, {int(u): int(c) for u, c in zip(uniq, cnt)}
