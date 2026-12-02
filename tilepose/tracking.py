"""SORT tracking on top of merged detections."""

from __future__ import annotations

import numpy as np

from sort import KalmanBoxTracker, Sort
from tilepose import geometry
from tilepose.detections import Detections


def match_tracks(det_boxes: np.ndarray, track_rows: np.ndarray, min_iou: float = 0.3) -> np.ndarray:
    """Assign each SORT track to at most one detection (greedy by IoU, one-to-one).

    SORT returns Kalman-filtered boxes rather than the detections themselves, so they have to be
    matched back to the detections.

    Args:
        det_boxes: ``(N, >=4)`` detection boxes ``xyxy``.
        track_rows: ``(M, 5)`` rows ``[x1, y1, x2, y2, track_id]`` returned by ``Sort.update``.
        min_iou: Minimum IoU for a match.

    Returns:
        Array of length N with the track ID of each detection, ``-1`` if unmatched.
    """
    ids = np.full(len(det_boxes), -1, dtype=np.int64)
    if len(det_boxes) == 0 or len(track_rows) == 0:
        return ids
    iou = geometry.iou_matrix(np.asarray(det_boxes), np.asarray(track_rows))
    flat_order = np.argsort(-iou, axis=None, kind="stable")
    used_det: set[int] = set()
    used_trk: set[int] = set()
    for flat in flat_order:
        d, t = divmod(int(flat), iou.shape[1])
        if iou[d, t] < min_iou:
            break
        if d in used_det or t in used_trk:
            continue
        ids[d] = int(track_rows[t, 4])
        used_det.add(d)
        used_trk.add(t)
    return ids


class PersonTracker:
    """Thin wrapper over ``sort.Sort`` that works on ``Detections``.

    Args:
        max_age: Frames a track survives without a detection.
        min_hits: Detections needed before a track is reported (SORT also reports every
            track during the first ``min_hits`` frames of the video).
        iou_threshold: SORT association threshold.
        match_iou: IoU used to map SORT tracks back to the detections.
    """

    def __init__(self, max_age: int = 1, min_hits: int = 3, iou_threshold: float = 0.3, match_iou: float = 0.3):
        KalmanBoxTracker.count = 0  # SORT keeps a global ID counter; start every run at 1
        self.sort = Sort(max_age=max_age, min_hits=min_hits, iou_threshold=iou_threshold)
        self.match_iou = match_iou

    def update(self, detections: Detections) -> tuple[Detections, np.ndarray]:
        """Advance the tracker by one frame (call it for every frame, also when empty).

        Args:
            detections: Merged detections of the frame.

        Returns:
            The detections that belong to a confirmed track and their track IDs (boxes with no area or
            non-finite coordinates are ignored).
        """
        boxes = detections.boxes
        # SORT divides by the box height and width, so boxes without area (or non-finite) must not reach it
        valid = np.isfinite(boxes[:, :4]).all(axis=1) & (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
        detections = detections.select(valid) if len(detections) else detections
        if len(detections) == 0:
            self.sort.update(np.empty((0, 5)))  # still age the tracks
            return detections, np.zeros(0, dtype=np.int64)
        # SORT input format: [x1, y1, x2, y2, score]
        dets = detections.boxes[:, :5].astype(np.float64)
        rows = self.sort.update(dets)
        ids = match_tracks(detections.boxes, rows, self.match_iou)
        matched = ids >= 0
        return detections.select(matched), ids[matched]
