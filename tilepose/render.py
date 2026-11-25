"""Drawing of detections and boxes on frames."""

from __future__ import annotations

import cv2
import numpy as np
from ultralytics.engine.results import Results

from tilepose.detections import Detections

PERSON_NAMES = {0: "person"}
LINE_WIDTH = 1
"""Box line width in pixels: thin, so dense crowds stay readable."""
KEYPOINT_RADIUS = 2
"""Keypoint dot radius in pixels."""


def render_detections(frame: np.ndarray, detections: Detections, track_ids: np.ndarray | None = None) -> np.ndarray:
    """Draw boxes and skeletons on a frame.

    Args:
        frame: BGR frame (not modified).
        detections: Detections in frame coordinates.
        track_ids: Optional track ID per detection; drawn as the box label. Without IDs no label is drawn,
            because class names and scores hide small people in dense scenes.

    Returns:
        The annotated copy, or the input frame itself if there is nothing to draw.
    """
    if len(detections) == 0:
        return frame
    boxes = detections.boxes.astype(np.float32)
    if track_ids is not None:
        # Ultralytics layout with tracking: [x1, y1, x2, y2, track_id, conf, cls]
        ids = np.asarray(track_ids, dtype=np.float32).reshape(-1, 1)
        boxes = np.concatenate([boxes[:, :4], ids, boxes[:, 4:]], axis=1)
    results = Results(orig_img=frame, boxes=boxes, keypoints=detections.keypoints.astype(np.float32),
                      names=PERSON_NAMES, path="")
    return results.plot(conf=False, labels=track_ids is not None, line_width=LINE_WIDTH,
                        kpt_radius=KEYPOINT_RADIUS)


def draw_labeled_boxes(frame: np.ndarray, boxes: list[tuple[float, float, float, float]], labels: list[str],
                       color: tuple[int, int, int] = (56, 56, 255)) -> np.ndarray:
    """Draw labelled rectangles in place (used by the SAHI baseline, which has boxes only).

    Args:
        frame: BGR frame, modified in place.
        boxes: ``(x1, y1, x2, y2)`` boxes.
        labels: One label per box.
        color: BGR colour.

    Returns:
        The same frame.
    """
    for (x1, y1, x2, y2), label in zip(boxes, labels):
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(frame, p1, p2, color, 2)
        text_w, text_h = cv2.getTextSize(label, 0, fontScale=0.6, thickness=1)[0]
        cv2.rectangle(frame, (p1[0], p1[1] - text_h - 3), (p1[0] + text_w, p1[1] + 3), color, -1)
        cv2.putText(frame, label, (p1[0], p1[1] - 2), 0, 0.6, [255, 255, 255], thickness=1, lineType=cv2.LINE_AA)
    return frame
