"""SAHI sliced-inference baseline: person boxes on a video (no keypoints)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import cv2
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction
from ultralytics.utils.files import increment_path

from tilepose import cli, stats, tiling, video
from tilepose.device import resolve_device
from tilepose.render import draw_labeled_boxes


def extract_boxes(predictions: list[Any]) -> tuple[list[tuple[float, float, float, float]], list[str]]:
    """Read boxes and class names from SAHI object predictions.

    Args:
        predictions: ``PredictionResult.object_prediction_list``.

    Returns:
        ``(boxes, labels)`` with ``xyxy`` boxes in frame coordinates.
    """
    boxes = [(p.bbox.minx, p.bbox.miny, p.bbox.maxx, p.bbox.maxy) for p in predictions]
    labels = [str(p.category.name) for p in predictions]
    return boxes, labels


def run(weights: str, source: str, device: str, slice_size: int, overlap: float, conf: float,
        start_frame: int = 0, max_frames: int | None = None, view_img: bool = False,
        save_img: bool = False, exist_ok: bool = False, stats_path: str | None = None,
        stats_settings: dict[str, Any] | None = None) -> int:
    """Run SAHI sliced inference on a video.

    Args:
        weights: Ultralytics weights (a pose or detection model; only the boxes are used).
        source: Input video.
        device: Resolved device string.
        slice_size: Slice height and width in pixels.
        overlap: Slice overlap ratio in ``[0, 1)``.
        conf: Confidence threshold.
        start_frame: First frame to process.
        max_frames: Maximum number of frames (``None`` = until the end).
        view_img: Show the frames in a window (press q to stop).
        save_img: Write ``ultralytics_results_with_pose/exp*/<name>.mp4``.
        exist_ok: Reuse ``exp`` instead of creating ``exp2``, ``exp3``...
        stats_path: If given, write per-frame people / small-people counts (boxes only) and timing to this
            JSON file after the last frame (not written when an error stops the run).
        stats_settings: The ``settings`` entry of the stats summary (see ``stats.settings_from_args``).

    Returns:
        Number of frames processed.
    """
    if not Path(source).exists():
        raise FileNotFoundError(f"source path '{source}' does not exist")
    tiling.validate_tiling(slice_size, overlap)
    video.validate_frame_range(start_frame, max_frames)
    model = AutoDetectionModel.from_pretrained(model_type="yolov8", model_path=weights,
                                               confidence_threshold=conf, device=device)
    output = None
    if save_img:
        save_dir = increment_path(Path("ultralytics_results_with_pose") / "exp", exist_ok)
        output = str(save_dir / f"{Path(source).stem}.mp4")

    done = 0
    records: list[dict[str, int]] = []
    started = time.perf_counter()
    try:
        with video.open_video(source, output, start_frame) as (cap, writer):
            for frame in video.iter_frames(cap, start_frame, max_frames):
                # SAHI takes RGB arrays (it flips them back to BGR for Ultralytics); OpenCV frames are BGR
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = get_sliced_prediction(rgb, model, slice_height=slice_size, slice_width=slice_size,
                                               overlap_height_ratio=overlap, overlap_width_ratio=overlap, verbose=0)
                boxes, labels = extract_boxes(result.object_prediction_list)
                draw_labeled_boxes(frame, boxes, labels)
                records.append(stats.box_record(start_frame + done, boxes))
                if view_img:
                    cv2.imshow(Path(source).stem, frame)
                if writer is not None:
                    writer.write(frame)
                done += 1
                video.print_progress(done, max_frames)
                if view_img and cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        if view_img:
            cv2.destroyAllWindows()  # also when an error stops the run
    seconds = time.perf_counter() - started
    print(f"\nProcessed {done} frame(s)" + (f" -> {output}" if output else ""))
    if stats_path is not None:
        stats.write_stats(stats_path, stats.summarize(records, stats_settings or {}, seconds), records)
    return done


def parse_opt(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line.

    Args:
        argv: Arguments (default: ``sys.argv[1:]``).

    Returns:
        The parsed namespace.
    """
    parser = argparse.ArgumentParser(description="SAHI sliced-inference baseline (person boxes) on a video.")
    parser.add_argument("--weights", type=str, default="yolov8n-pose.pt", help="weights (default: %(default)s)")
    parser.add_argument("--source", type=str, required=True, help="video file path")
    parser.add_argument("--slice-size", type=int, default=512, help="slice size in pixels (default: %(default)s)")
    parser.add_argument("--overlap", type=float, default=0.2, help="slice overlap, 0 <= x < 1 (default: %(default)s)")
    parser.add_argument("--conf", type=float, default=0.3, help="confidence threshold (default: %(default)s)")
    cli.add_frame_range_args(parser)
    cli.add_device_arg(parser)
    cli.add_stats_arg(parser)
    parser.add_argument("--view-img", action="store_true", help="show the frames in a window")
    parser.add_argument("--save-img", action="store_true", help="save the video to ultralytics_results_with_pose/")
    parser.add_argument("--exist-ok", action="store_true", help="reuse the exp folder instead of incrementing")
    return parser.parse_args(argv)


def execute(args: argparse.Namespace) -> None:
    """Run the baseline with parsed arguments (resolves ``--device``)."""
    run(args.weights, args.source, resolve_device(args.device), args.slice_size, args.overlap, args.conf,
        args.start_frame, args.max_frames, args.view_img, args.save_img, args.exist_ok,
        args.stats, stats.settings_from_args("sahi_sliced_detection", args))


def main(argv: list[str] | None = None) -> int:
    """Entry point.

    Args:
        argv: Arguments (default: ``sys.argv[1:]``).

    Returns:
        The process exit code (0 on success, 1 on a reported error).
    """
    return cli.run_main(execute, parse_opt(argv))


if __name__ == "__main__":
    sys.exit(main())
