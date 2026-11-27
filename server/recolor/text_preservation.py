"""Text detector for the text-safe recolour fallback.

PP-OCRv6 is used only to locate text polygons. Recognition is disabled: no
characters are transcribed. If text is found inside the SAM2 selection, the
caller should avoid generative editing and use deterministic local recolouring
instead. That prevents FLUX from rewriting logos, labels, and button legends.
"""
from __future__ import annotations

import threading

import cv2
import numpy as np

_DETECTOR = None
_DETECTOR_LOCK = threading.Lock()


def _get_detector():
    global _DETECTOR
    if _DETECTOR is None:
        with _DETECTOR_LOCK:
            if _DETECTOR is None:
                from rapidocr import RapidOCR

                # RapidOCR 3.10+ defaults to PP-OCRv6 small detection.
                # ONNX Runtime CPU is intentional: light, predictable, and
                # independent of the CUDA/PyTorch stack used by SAM2.
                _DETECTOR = RapidOCR(params={
                    "Det.limit_side_len": 1920,
                    "Det.limit_type": "max",
                    "Det.thresh": 0.20,
                    "Det.box_thresh": 0.35,
                    "Det.unclip_ratio": 1.8,
                })
    return _DETECTOR


def _rotate(image: np.ndarray, rotation: int) -> np.ndarray:
    if rotation == 90:
        return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    if rotation == 180:
        return cv2.rotate(image, cv2.ROTATE_180)
    if rotation == 270:
        return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return image


def _map_back(points: np.ndarray, rotation: int, width: int, height: int, scale: float) -> np.ndarray:
    p = np.asarray(points, dtype=np.float32).reshape(-1, 2).copy()
    x, y = p[:, 0].copy(), p[:, 1].copy()
    if rotation == 90:       # inverse of clockwise rotation
        p[:, 0] = y
        p[:, 1] = (height - 1) - x
    elif rotation == 180:
        p[:, 0] = (width - 1) - x
        p[:, 1] = (height - 1) - y
    elif rotation == 270:    # inverse of counter-clockwise rotation
        p[:, 0] = (width - 1) - y
        p[:, 1] = x
    p /= float(scale)
    return p


def _iou(a, b) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    if inter <= 0:
        return 0.0
    area_a = max(1, (ax1 - ax0) * (ay1 - ay0))
    area_b = max(1, (bx1 - bx0) * (by1 - by0))
    return inter / max(1, area_a + area_b - inter)


def detect_words(source: np.ndarray, mask: np.ndarray):
    """Return text bounding boxes intersecting the selected SAM2 mask.

    Returns ``(boxes, status)`` where each box is ``(x0, y0, x1, y1)`` in
    original-image coordinates. Four orientations cover sideways product
    labels. Text recognition is explicitly disabled.
    """
    src = np.asarray(source, dtype=np.uint8)
    selected_mask = np.asarray(mask, dtype=bool)
    if src.ndim != 3 or src.shape[2] != 3 or selected_mask.shape != src.shape[:2]:
        return [], "invalid_input"
    if not selected_mask.any():
        return [], "empty_mask"

    h, w = selected_mask.shape
    scale = min(1.6, 1920.0 / float(max(h, w)))
    if scale <= 0:
        return [], "invalid_scale"
    if abs(scale - 1.0) > 1e-3:
        work = cv2.resize(
            src, None, fx=scale, fy=scale,
            interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA,
        )
    else:
        work = src
    work_h, work_w = work.shape[:2]
    work_bgr = cv2.cvtColor(work, cv2.COLOR_RGB2BGR)

    # Permit a few pixels of SAM2 boundary mismatch while rejecting text in
    # the background or on neighbouring objects.
    selected_near = cv2.dilate(
        selected_mask.astype(np.uint8), np.ones((7, 7), np.uint8)
    ).astype(bool)

    try:
        detector = _get_detector()
        candidates: list[tuple[tuple[int, int, int, int], float]] = []
        with _DETECTOR_LOCK:
            for rotation in (0, 90, 180, 270):
                view = _rotate(work_bgr, rotation)
                result = detector(view, use_det=True, use_cls=False, use_rec=False)
                polygons = getattr(result, "boxes", None)
                scores = getattr(result, "scores", None)
                if polygons is None:
                    continue
                for index, polygon in enumerate(np.asarray(polygons)):
                    try:
                        score = float(scores[index]) if scores is not None else 0.5
                        if score < 0.30:
                            continue
                        points = _map_back(polygon, rotation, work_w, work_h, scale)
                        points[:, 0] = np.clip(points[:, 0], 0, w - 1)
                        points[:, 1] = np.clip(points[:, 1], 0, h - 1)
                        x0 = int(np.floor(points[:, 0].min()))
                        y0 = int(np.floor(points[:, 1].min()))
                        x1 = int(np.ceil(points[:, 0].max())) + 1
                        y1 = int(np.ceil(points[:, 1].max())) + 1
                        bw, bh = x1 - x0, y1 - y0
                        if bw < 3 or bh < 3 or max(bw, bh) > 520:
                            continue
                        if bw * bh > 0.18 * w * h:
                            continue

                        polygon_mask = np.zeros((h, w), np.uint8)
                        cv2.fillPoly(polygon_mask, [np.rint(points).astype(np.int32)], 1)
                        area = int(polygon_mask.sum())
                        if area < 6:
                            continue
                        overlap = int((polygon_mask.astype(bool) & selected_near).sum()) / area
                        if overlap < 0.35:
                            continue
                        candidates.append(((x0, y0, x1, y1), score))
                    except (ValueError, TypeError, IndexError, cv2.error):
                        continue

        # Merge duplicate boxes found in multiple orientations.
        candidates.sort(key=lambda item: item[1], reverse=True)
        boxes: list[tuple[int, int, int, int]] = []
        for box, _score in candidates:
            match = next((i for i, old in enumerate(boxes) if _iou(box, old) >= 0.30), None)
            if match is None:
                boxes.append(box)
            else:
                old = boxes[match]
                boxes[match] = (
                    min(box[0], old[0]), min(box[1], old[1]),
                    max(box[2], old[2]), max(box[3], old[3]),
                )
            if len(boxes) >= 120:
                break
        return boxes, "ok"
    except Exception as exc:  # detector must never take down a valid recolour
        return [], f"detector_error:{type(exc).__name__}"
