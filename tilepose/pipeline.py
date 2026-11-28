"""Model-facing pipelines: pose on sliding-window tiles and on dynamic crops.

The model objects are only used through ``model.predict(list_of_bgr_images, ...)``, so tests can pass fakes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from tilepose import geometry, tiling
from tilepose.detections import Detections, merge_detections


@dataclass
class PoseConfig:
    """Parameters shared by the pose pipelines.

    Attributes:
        device: Device string for Ultralytics (``"cpu"``, ``"cuda:0"``).
        conf: Detection confidence threshold of the pose model.
        iou: IoU of the NMS inside the model (per tile / crop).
        merge_iou: IoU of the NMS that merges the tiles / crops of one frame.
        batch: Maximum number of tiles / crops sent to the model in one call.
        min_keypoints: A person needs this many visible keypoints to be kept (0 keeps all).
        kpt_conf: A keypoint is visible only when its confidence is above this value.
    """

    device: str = "cpu"
    conf: float = 0.3
    iou: float = 0.8
    merge_iou: float = 0.5
    batch: int = 32
    min_keypoints: int = 2
    kpt_conf: float = 0.0


CROP_MATCH_IOU = 0.3
"""Minimum IoU between a crop's pose box and the detector box it was cropped for."""


def predict_batches(model: Any, images: Sequence[np.ndarray], config: PoseConfig, **predict_kwargs: Any) -> list[Detections]:
    """Run ``model.predict`` on many images in chunks and convert the results.

    Args:
        model: Ultralytics pose model.
        images: BGR images.
        config: Pipeline parameters (``batch``, ``device``, ``conf``, ``iou``).
        **predict_kwargs: Extra arguments for ``predict`` (for example ``imgsz``); they override the defaults.

    Returns:
        One ``Detections`` per image, in tile/crop coordinates, in the input order.
    """
    out: list[Detections] = []
    kwargs = {"device": config.device, "verbose": False, "conf": config.conf, "iou": config.iou}
    kwargs.update(predict_kwargs)
    for chunk in tiling.chunked(images, config.batch):
        results = model.predict(list(chunk), **kwargs)
        if len(results) != len(chunk):
            raise RuntimeError(f"model returned {len(results)} results for {len(chunk)} images")
        out.extend(Detections.from_result(r) for r in results)
    return out


def detect_sliding_window(model: Any, frames: Sequence[np.ndarray], window_size: int, overlap: float,
                          config: PoseConfig) -> list[Detections]:
    """Pose detections of whole frames, computed on overlapping tiles and merged.

    All the tiles of all the given frames are sent to the model together (in chunks of ``config.batch``).

    Args:
        model: Ultralytics pose model.
        frames: BGR frames (may differ in size).
        window_size: Tile side in pixels.
        overlap: Tile overlap in ``[0, 1)``.
        config: Pipeline parameters.

    Returns:
        One merged ``Detections`` per frame, in frame coordinates.
    """
    tile_images: list[np.ndarray] = []
    owners: list[tuple[int, int, int]] = []  # (frame index, x offset, y offset) per tile
    for index, frame in enumerate(frames):
        height, width = frame.shape[:2]
        tiles = tiling.generate_tiles(height, width, window_size, overlap)
        tile_images.extend(tiling.crop_tiles(frame, tiles))
        owners.extend((index, x1, y1) for x1, y1, _, _ in tiles)

    per_frame: list[list[Detections]] = [[] for _ in frames]
    for (index, x_offset, y_offset), det in zip(owners, predict_batches(model, tile_images, config)):
        det = det.shifted(x_offset, y_offset).with_min_keypoints(config.min_keypoints, config.kpt_conf)
        per_frame[index].append(det)
    return [merge_detections(parts, config.merge_iou) for parts in per_frame]


def detect_dynamic_crops(pose_model: Any, frame: np.ndarray, person_boxes: np.ndarray, padding: int,
                         config: PoseConfig, imgsz: int | None = None) -> Detections:
    """Run the pose model on a padded crop around each detected person.

    Top-down: one pose per detector box. A padded crop also shows parts of neighbours, which the pose model
    returns as extra, partial people; only the pose that best matches the detector box (IoU >= ``CROP_MATCH_IOU``)
    is kept. Overlapping detector boxes can still give the same pose twice, so the results are merged with NMS.

    Args:
        pose_model: Ultralytics pose model.
        frame: BGR frame.
        person_boxes: ``(N, >=4)`` ``xyxy`` person boxes from the detector.
        padding: Pixels added around each box.
        config: Pipeline parameters.
        imgsz: Inference size of the crops (``None`` = model default).

    Returns:
        Merged pose detections in frame coordinates.
    """
    height, width = frame.shape[:2]
    origins: list[tuple[int, int]] = []
    targets: list[np.ndarray] = []
    crops: list[np.ndarray] = []
    for box in person_boxes:
        rect = geometry.padded_crop_box(box, padding, width, height)
        if rect is None:
            continue
        x1, y1, x2, y2 = rect
        origins.append((x1, y1))
        targets.append(np.asarray(box[:4], dtype=np.float32))
        crops.append(np.ascontiguousarray(frame[y1:y2, x1:x2]))
    kwargs = {} if imgsz is None else {"imgsz": imgsz}
    found = predict_batches(pose_model, crops, config, **kwargs)
    parts = [det.shifted(x, y).best_match(target, CROP_MATCH_IOU).with_min_keypoints(config.min_keypoints,
                                                                                       config.kpt_conf)
             for (x, y), target, det in zip(origins, targets, found)]
    return merge_detections(parts, config.merge_iou)
