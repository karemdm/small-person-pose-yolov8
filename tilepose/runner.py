"""Video loops that tie the pipelines, tracking, rendering and video IO together."""

from __future__ import annotations

import time
from itertools import islice
from typing import Any, Iterable, Iterator

import numpy as np

from tilepose import pipeline, stats, video
from tilepose.pipeline import PoseConfig
from tilepose.render import render_detections
from tilepose.tracking import PersonTracker


def frame_batches(frames: Iterable[np.ndarray], size: int) -> Iterator[list[np.ndarray]]:
    """Group a frame stream into lists of at most ``size`` frames.

    Args:
        frames: Frame iterator.
        size: Batch size (> 0).

    Yields:
        Lists of consecutive frames.

    Raises:
        ValueError: If ``size`` is not positive.
    """
    if size <= 0:
        raise ValueError(f"batch size must be > 0, got {size}")
    iterator = iter(frames)
    while batch := list(islice(iterator, size)):
        yield batch


def run_sliding_window(source: str, output: str, model: Any, window_size: int, overlap: float,
                       config: PoseConfig, start_frame: int = 0, max_frames: int | None = None,
                       batch_frames: int = 1, tracker: PersonTracker | None = None, stats_path: str | None = None,
                       stats_settings: dict[str, Any] | None = None) -> int:
    """Sliding-window pose estimation on a video file.

    Args:
        source: Input video.
        output: Output video.
        model: Ultralytics pose model.
        window_size: Tile side in pixels.
        overlap: Tile overlap in ``[0, 1)``.
        config: Pipeline parameters.
        start_frame: First frame to process.
        max_frames: Maximum number of frames to process (``None`` = until the end).
        batch_frames: Frames whose tiles are sent to the model together.
        tracker: If given, SORT is applied and track IDs are drawn.
        stats_path: If given, write per-frame counts and timing to this JSON file after the last frame
            (not written when an error stops the run). With a tracker the counts use the drawn (tracked) people.
        stats_settings: The ``settings`` entry of the stats summary (see ``stats.settings_from_args``).

    Returns:
        Number of frames written.
    """
    video.validate_frame_range(start_frame, max_frames)
    done = 0
    records: list[dict[str, int]] = []
    seen_ids: set[int] = set()
    started = time.perf_counter()
    with video.open_video(source, output, start_frame) as (cap, writer):
        for batch in frame_batches(video.iter_frames(cap, start_frame, max_frames), batch_frames):
            for frame, dets in zip(batch, pipeline.detect_sliding_window(model, batch, window_size, overlap, config)):
                if tracker is None:
                    writer.write(render_detections(frame, dets))
                else:
                    dets, ids = tracker.update(dets)
                    seen_ids.update(int(i) for i in ids)
                    writer.write(render_detections(frame, dets, ids))
                records.append(stats.frame_record(start_frame + done, dets))
                done += 1
            video.print_progress(done, max_frames)
    seconds = time.perf_counter() - started
    print(f"\nProcessed {done} frame(s) -> {output}")
    if stats_path is not None:
        summary = stats.summarize(records, stats_settings or {}, seconds,
                                  len(seen_ids) if tracker is not None else None)
        stats.write_stats(stats_path, summary, records)
    return done


def run_dynamic_crop(source: str, output: str, det_model: Any, pose_model: Any, config: PoseConfig,
                     padding: int = 50, det_conf: float = 0.25, det_iou: float = 0.5, det_imgsz: int = 1280,
                     crop_imgsz: int | None = 128, start_frame: int = 0, max_frames: int | None = None,
                     stats_path: str | None = None, stats_settings: dict[str, Any] | None = None) -> int:
    """Detector on the full frame, then the pose model on a padded crop around each person.

    Args:
        source: Input video.
        output: Output video.
        det_model: Ultralytics detection model (person class 0 is used).
        pose_model: Ultralytics pose model run on the crops.
        config: Pose-stage parameters (``conf`` / ``iou`` apply to the crops).
        padding: Pixels added around each detected person.
        det_conf: Detector confidence threshold.
        det_iou: Detector NMS IoU.
        det_imgsz: Detector inference size.
        crop_imgsz: Inference size of the crops.
        start_frame: First frame to process.
        max_frames: Maximum number of frames to process (``None`` = until the end).
        stats_path: If given, write per-frame counts and timing to this JSON file after the last frame
            (not written when an error stops the run).
        stats_settings: The ``settings`` entry of the stats summary (see ``stats.settings_from_args``).

    Returns:
        Number of frames written.
    """
    video.validate_frame_range(start_frame, max_frames)
    done = 0
    records: list[dict[str, int]] = []
    started = time.perf_counter()
    with video.open_video(source, output, start_frame) as (cap, writer):
        for frame in video.iter_frames(cap, start_frame, max_frames):
            found = det_model.predict(source=frame, conf=det_conf, iou=det_iou, classes=[0], imgsz=det_imgsz,
                                      verbose=False, device=config.device)
            person_boxes = found[0].boxes.xyxy.cpu().numpy()
            dets = pipeline.detect_dynamic_crops(pose_model, frame, person_boxes, padding, config, crop_imgsz)
            writer.write(render_detections(frame, dets))
            records.append(stats.frame_record(start_frame + done, dets))
            done += 1
            video.print_progress(done, max_frames)
    seconds = time.perf_counter() - started
    print(f"\nProcessed {done} frame(s) -> {output}")
    if stats_path is not None:
        stats.write_stats(stats_path, stats.summarize(records, stats_settings or {}, seconds), records)
    return done
