"""Container for person detections (boxes + keypoints) and the operations on it."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from tilepose import geometry

NUM_KEYPOINTS = 17  # COCO person keypoints, as predicted by YOLOv8-pose


def _to_numpy(value: Any) -> np.ndarray:
    """Convert a torch tensor or array-like to a float32 numpy array.

    Args:
        value: Torch tensor or array-like.

    Returns:
        A float32 numpy array.
    """
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float32)


@dataclass
class Detections:
    """Detections of one image.

    Attributes:
        boxes: ``(N, 6)`` rows ``[x1, y1, x2, y2, conf, cls]`` in pixels.
        keypoints: ``(N, K, 3)`` rows ``[x, y, conf]`` in pixels; ``(0, 0)`` means missing.
    """

    boxes: np.ndarray = field(default_factory=lambda: np.zeros((0, 6), dtype=np.float32))
    keypoints: np.ndarray = field(default_factory=lambda: np.zeros((0, NUM_KEYPOINTS, 3), dtype=np.float32))

    def __len__(self) -> int:
        return len(self.boxes)

    @classmethod
    def from_result(cls, result: Any) -> "Detections":
        """Build detections from an Ultralytics pose ``Results`` object (or a look-alike).

        Args:
            result: Object with ``boxes`` (``xyxy``, ``conf``, ``cls``) and ``keypoints`` (``data``).

        Returns:
            The detections; empty if the result has no boxes or no keypoints.
        """
        if result.boxes is None or len(result.boxes) == 0 or result.keypoints is None:
            return cls()
        xyxy = _to_numpy(result.boxes.xyxy)
        conf = _to_numpy(result.boxes.conf).reshape(-1, 1)
        cls_id = _to_numpy(result.boxes.cls).reshape(-1, 1)
        keypoints = _to_numpy(result.keypoints.data)
        if keypoints.shape[-1] == 2:  # xy only: assume fully confident
            keypoints = np.concatenate([keypoints, np.ones_like(keypoints[..., :1])], axis=-1)
        return cls(np.concatenate([xyxy, conf, cls_id], axis=1), keypoints)

    def shifted(self, x_offset: float, y_offset: float) -> "Detections":
        """Return the detections moved from tile/crop coordinates to frame coordinates.

        Args:
            x_offset: Horizontal origin of the tile/crop in the frame.
            y_offset: Vertical origin of the tile/crop in the frame.

        Returns:
            New detections in frame coordinates.
        """
        return Detections(
            geometry.shift_boxes(self.boxes, x_offset, y_offset),
            geometry.shift_keypoints(self.keypoints, x_offset, y_offset),
        )

    def select(self, index: np.ndarray) -> "Detections":
        """Return the subset given by integer indices or a boolean mask.

        Args:
            index: Integer indices or boolean mask over the detections.

        Returns:
            The selected detections (boxes and keypoints together).
        """
        return Detections(self.boxes[index], self.keypoints[index])

    def with_min_keypoints(self, min_visible: int, kpt_conf: float = 0.0) -> "Detections":
        """Drop the people with fewer than ``min_visible`` visible keypoints (decided per person).

        Args:
            min_visible: Visible keypoints a person needs (0 or less keeps everyone).
            kpt_conf: A keypoint is visible only above this confidence.

        Returns:
            The kept detections.
        """
        if len(self) == 0 or min_visible <= 0:
            return self
        counts = geometry.visible_keypoint_counts(self.keypoints, kpt_conf)
        return self.select(counts >= min_visible)

    def best_match(self, box: np.ndarray, min_iou: float) -> "Detections":
        """Keep only the person whose box overlaps ``box`` the most.

        Used by the dynamic crop: a padded crop also shows parts of neighbours, and the pose model returns
        them as extra, partial people; only the pose of the person the crop was made for is kept.

        Args:
            box: Reference ``xyxy`` box (the detector box) in the same coordinates as the detections.
            min_iou: Minimum IoU with ``box``; below it nothing is kept.

        Returns:
            At most one detection.
        """
        if len(self) == 0:
            return self
        overlaps = geometry.iou_matrix(np.asarray(box, dtype=np.float32)[None, :4], self.boxes[:, :4])[0]
        best = int(np.argmax(overlaps))
        if overlaps[best] < min_iou:
            return self.select(np.zeros(len(self), dtype=bool))
        return self.select(np.array([best]))

    @staticmethod
    def concat(items: list["Detections"]) -> "Detections":
        """Concatenate several detection sets (an empty list gives an empty set).

        Args:
            items: Detection sets to join.

        Returns:
            One set with all the people.
        """
        items = [d for d in items if len(d) > 0]
        if not items:
            return Detections()
        return Detections(
            np.concatenate([d.boxes for d in items], axis=0),
            np.concatenate([d.keypoints for d in items], axis=0),
        )

    def nms(self, iou_threshold: float = 0.5) -> "Detections":
        """Remove duplicate people with class-agnostic NMS; keypoints follow their boxes.

        Args:
            iou_threshold: Boxes whose IoU with a kept box is greater than this are dropped.

        Returns:
            The kept detections, highest confidence first.
        """
        if len(self) == 0:
            return self
        keep = geometry.nms(self.boxes[:, :4], self.boxes[:, 4], iou_threshold)
        return self.select(keep)


def merge_detections(parts: list[Detections], iou_threshold: float = 0.5) -> Detections:
    """Concatenate the detections of all tiles/crops of a frame and remove duplicates.

    Args:
        parts: Detections already in frame coordinates.
        iou_threshold: NMS IoU threshold.

    Returns:
        The merged detections (empty if there are none).
    """
    return Detections.concat(parts).nms(iou_threshold)
