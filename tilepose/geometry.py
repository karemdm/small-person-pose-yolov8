"""Box and keypoint geometry: coordinate shifts, IoU, NMS and crop padding.

Boxes are ``xyxy`` pixel coordinates. Keypoints are arrays of shape ``(N, K, 2)`` (x, y) or
``(N, K, 3)`` (x, y, confidence). A keypoint whose x and y are both 0 is "missing".
"""

from __future__ import annotations

import math

import numpy as np


def shift_boxes(boxes: np.ndarray, x_offset: float, y_offset: float) -> np.ndarray:
    """Shift ``xyxy`` boxes from tile/crop coordinates to frame coordinates.

    Args:
        boxes: Array ``(N, >=4)``; the first four columns are x1, y1, x2, y2.
        x_offset: Horizontal origin of the tile in the frame.
        y_offset: Vertical origin of the tile in the frame.

    Returns:
        A shifted copy; other columns (confidence, class) are unchanged.
    """
    out = np.array(boxes, dtype=np.float32, copy=True)
    if out.size:
        out[:, [0, 2]] += x_offset
        out[:, [1, 3]] += y_offset
    return out


def shift_keypoints(keypoints: np.ndarray, x_offset: float, y_offset: float) -> np.ndarray:
    """Shift keypoints to frame coordinates, leaving missing ones (x == 0 and y == 0) at zero.

    Args:
        keypoints: Array ``(N, K, 2)`` or ``(N, K, 3)``.
        x_offset: Horizontal origin of the tile in the frame.
        y_offset: Vertical origin of the tile in the frame.

    Returns:
        A shifted copy; the confidence channel is unchanged.
    """
    out = np.array(keypoints, dtype=np.float32, copy=True)
    if out.size:
        present = (out[..., 0] != 0) | (out[..., 1] != 0)
        out[..., 0] = np.where(present, out[..., 0] + x_offset, out[..., 0])
        out[..., 1] = np.where(present, out[..., 1] + y_offset, out[..., 1])
    return out


def visible_keypoint_counts(keypoints: np.ndarray, kpt_conf: float = 0.0) -> np.ndarray:
    """Count the visible keypoints of each person.

    A keypoint is visible when it is not (0, 0) and, if a confidence channel exists,
    its confidence is greater than ``kpt_conf``.

    Args:
        keypoints: Array ``(N, K, 2)`` or ``(N, K, 3)``.
        kpt_conf: Confidence a keypoint must exceed (ignored for xy-only arrays).

    Returns:
        Integer array of length N.
    """
    kpts = np.asarray(keypoints)
    if kpts.size == 0:
        return np.zeros(len(kpts), dtype=int)
    visible = (kpts[..., 0] != 0) | (kpts[..., 1] != 0)
    if kpts.shape[-1] >= 3:
        visible &= kpts[..., 2] > kpt_conf
    return visible.sum(axis=1).astype(int)


def iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Pairwise IoU of two ``xyxy`` box sets.

    Args:
        boxes_a: Array ``(N, >=4)``.
        boxes_b: Array ``(M, >=4)``.

    Returns:
        Array ``(N, M)``; 0 where the union is empty.
    """
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)))
    a = np.asarray(boxes_a, dtype=np.float64)[:, :4]
    b = np.asarray(boxes_b, dtype=np.float64)[:, :4]
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = np.clip(a[:, 2] - a[:, 0], 0, None) * np.clip(a[:, 3] - a[:, 1], 0, None)
    area_b = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    union = area_a[:, None] + area_b[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> np.ndarray:
    """Class-agnostic greedy non-maximum suppression.

    Args:
        boxes: Array ``(N, >=4)`` of ``xyxy`` boxes.
        scores: Array ``(N,)``.
        iou_threshold: Boxes whose IoU with a kept box is greater than this are dropped.

    Returns:
        Indices of the kept boxes, highest score first.
    """
    scores = np.asarray(scores, dtype=np.float64)
    if len(scores) == 0:
        return np.zeros(0, dtype=int)
    order = np.argsort(-scores, kind="stable")
    iou = iou_matrix(np.asarray(boxes), np.asarray(boxes))
    keep: list[int] = []
    suppressed = np.zeros(len(scores), dtype=bool)
    for i in order:
        if suppressed[i]:
            continue
        keep.append(int(i))
        suppressed |= iou[i] > iou_threshold
    return np.array(keep, dtype=int)


def padded_crop_box(box: np.ndarray, padding: int, width: int, height: int) -> tuple[int, int, int, int] | None:
    """Pad a box and clip it to the frame, rounding outwards to whole pixels.

    Args:
        box: ``x1, y1, x2, y2`` of the detection (floats allowed).
        padding: Pixels added on every side before clipping (>= 0).
        width: Frame width.
        height: Frame height.

    Returns:
        ``(x1, y1, x2, y2)`` integer crop rectangle inside the frame, or ``None`` if it is empty
        (box outside the frame, degenerate or non-finite).
    """
    x1, y1, x2, y2 = (float(v) for v in box[:4])
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
        return None
    cx1 = max(int(math.floor(x1)) - padding, 0)
    cy1 = max(int(math.floor(y1)) - padding, 0)
    cx2 = min(int(math.ceil(x2)) + padding, width)
    cy2 = min(int(math.ceil(y2)) + padding, height)
    if cx2 <= cx1 or cy2 <= cy1:
        return None
    return cx1, cy1, cx2, cy2
