"""Per-frame people counts and run summaries for the ``--stats`` option (pure functions, no model or video)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path, PurePath
from typing import Any, Sequence

import numpy as np

from tilepose.detections import Detections

SMALL_HEIGHT_PX = 64.0
"""A person is "small" when the height of the box (``y2 - y1``, in frame pixels) is below this value."""

POSE_MIN_KEYPOINTS = 5
"""A person "has a pose" when at least this many keypoints reach ``POSE_KEYPOINT_CONF``."""

POSE_KEYPOINT_CONF = 0.5
"""Keypoint confidence needed for a keypoint to count towards ``POSE_MIN_KEYPOINTS``."""

COUNT_FIELDS = ("people", "small_people", "with_pose", "small_with_pose")
"""Counts of a frame record, in output order."""


def small_mask(boxes: np.ndarray) -> np.ndarray:
    """Tell which boxes are small.

    Args:
        boxes: ``(N, >=4)`` boxes ``xyxy`` in pixels.

    Returns:
        Boolean array of length N, True where the box height is below ``SMALL_HEIGHT_PX``.
    """
    boxes = np.asarray(boxes, dtype=np.float32).reshape(len(boxes), -1)
    return (boxes[:, 3] - boxes[:, 1]) < SMALL_HEIGHT_PX


def pose_mask(keypoints: np.ndarray) -> np.ndarray:
    """Tell which people have enough confident keypoints.

    Args:
        keypoints: ``(N, K, 3)`` rows ``[x, y, conf]``.

    Returns:
        Boolean array of length N, True where at least ``POSE_MIN_KEYPOINTS`` keypoints have
        confidence >= ``POSE_KEYPOINT_CONF``.
    """
    if len(keypoints) == 0:
        return np.zeros(0, dtype=bool)
    confident = np.asarray(keypoints)[..., 2] >= POSE_KEYPOINT_CONF
    return confident.sum(axis=1) >= POSE_MIN_KEYPOINTS


def frame_record(frame: int, detections: Detections) -> dict[str, int]:
    """Count the people of one frame.

    Args:
        frame: Absolute frame index.
        detections: Detections of the frame, in frame coordinates.

    Returns:
        ``{"frame", "people", "small_people", "with_pose", "small_with_pose"}``.
    """
    if len(detections) == 0:
        return {"frame": frame, "people": 0, "small_people": 0, "with_pose": 0, "small_with_pose": 0}
    small = small_mask(detections.boxes)
    pose = pose_mask(detections.keypoints)
    return {"frame": frame, "people": len(detections), "small_people": int(small.sum()),
            "with_pose": int(pose.sum()), "small_with_pose": int((small & pose).sum())}


def box_record(frame: int, boxes: Sequence[Sequence[float]]) -> dict[str, int]:
    """Count the people of one frame when only boxes are known (no keypoints).

    Args:
        frame: Absolute frame index.
        boxes: ``xyxy`` boxes in frame pixels.

    Returns:
        ``{"frame", "people", "small_people"}``.
    """
    if len(boxes) == 0:
        return {"frame": frame, "people": 0, "small_people": 0}
    return {"frame": frame, "people": len(boxes), "small_people": int(small_mask(np.asarray(boxes)).sum())}


def summarize(records: Sequence[dict[str, int]], settings: dict[str, Any], seconds: float,
              track_ids_seen: int | None = None) -> dict[str, Any]:
    """Summarize a run.

    Args:
        records: Per-frame records.
        settings: Script name and parsed arguments (see ``settings_from_args``).
        seconds: Wall-clock seconds of the processing loop.
        track_ids_seen: Distinct track IDs drawn (SORT run only; omitted when ``None``).

    Returns:
        ``frames``, ``seconds``, ``seconds_per_frame`` (0 without frames), ``settings`` and, for each count
        present in the records, ``{"mean", "max"}`` (0 without frames).
    """
    summary: dict[str, Any] = {"frames": len(records), "seconds": seconds,
                               "seconds_per_frame": seconds / len(records) if records else 0.0,
                               "settings": settings}
    for name in COUNT_FIELDS:
        if records and name in records[0]:
            values = [record[name] for record in records]
            summary[name] = {"mean": sum(values) / len(values), "max": max(values)}
    if track_ids_seen is not None:
        summary["track_ids_seen"] = track_ids_seen
    return summary


PATH_ARGS = ("source", "output", "stats", "weights", "det_weights", "pose_weights")
"""Arguments stored by file name only, so the JSON does not reveal local folders."""


def settings_from_args(script: str, args: argparse.Namespace) -> dict[str, Any]:
    """Describe a run as a JSON-safe dictionary.

    Args:
        script: Script name.
        args: Parsed arguments.

    Returns:
        ``{"script": ..., "args": {...}}`` where values that JSON cannot hold are replaced by their ``str``
        and the paths in ``PATH_ARGS`` are reduced to their file name.
    """
    safe = {key: value if value is None or isinstance(value, (bool, int, float, str)) else str(value)
            for key, value in vars(args).items()}
    for key in PATH_ARGS:
        if isinstance(safe.get(key), str):
            safe[key] = PurePath(safe[key].replace("\\", "/")).name
    return {"script": script, "args": safe}


def write_stats(path: str, summary: dict[str, Any], records: Sequence[dict[str, int]]) -> None:
    """Write ``{"summary": ..., "frames": [...]}`` as JSON (parent folders are created).

    Args:
        path: Output file.
        summary: Result of ``summarize``.
        records: Per-frame records.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps({"summary": summary, "frames": list(records)}, indent=2), encoding="utf-8")
    print(f"Stats -> {path}")
