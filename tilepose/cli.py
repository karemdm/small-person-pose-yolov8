"""Command-line options shared by the scripts."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Callable

from tilepose import tiling, video
from tilepose.device import resolve_device
from tilepose.pipeline import PoseConfig


def add_io_args(parser: argparse.ArgumentParser, default_output: str = "processed_video.mp4") -> None:
    """Add ``--source`` and ``--output``.

    Args:
        parser: Parser to extend.
        default_output: Default value of ``--output``.
    """
    parser.add_argument("--source", required=True, help="input video path")
    parser.add_argument("--output", default=default_output, help="output video path (default: %(default)s)")


def add_frame_range_args(parser: argparse.ArgumentParser) -> None:
    """Add ``--start-frame`` and ``--max-frames``."""
    parser.add_argument("--start-frame", type=int, default=0, help="first frame to process (default: %(default)s)")
    parser.add_argument("--max-frames", type=int, default=None,
                        help="number of frames to process (default: all frames from --start-frame)")


def add_stats_arg(parser: argparse.ArgumentParser) -> None:
    """Add ``--stats``."""
    parser.add_argument("--stats", metavar="PATH", default=None,
                        help="write per-frame people counts and timing to this JSON file (default: none)")


def add_device_arg(parser: argparse.ArgumentParser) -> None:
    """Add ``--device``."""
    parser.add_argument("--device", default="auto",
                        help="auto (CUDA if available, else CPU), cpu, cuda, cuda:N or a GPU index (default: %(default)s)")


def add_tile_args(parser: argparse.ArgumentParser) -> None:
    """Add the sliding-window options."""
    parser.add_argument("--window-size", type=int, default=640, help="tile size in pixels (default: %(default)s)")
    parser.add_argument("--overlap", type=float, default=0.2, help="overlap between tiles, 0 <= x < 1 (default: %(default)s)")


def add_pose_args(parser: argparse.ArgumentParser, conf: float, iou: float) -> None:
    """Add the pose-model options shared by all pose scripts.

    Args:
        parser: Parser to extend.
        conf: Default ``--conf``.
        iou: Default ``--iou``.
    """
    parser.add_argument("--conf", type=float, default=conf, help="pose confidence threshold (default: %(default)s)")
    parser.add_argument("--iou", type=float, default=iou, help="NMS IoU inside the model (default: %(default)s)")
    parser.add_argument("--merge-iou", type=float, default=0.5,
                        help="NMS IoU that merges the tiles/crops of a frame (default: %(default)s)")
    parser.add_argument("--min-keypoints", type=int, default=2,
                        help="visible keypoints a person needs to be kept, 0 keeps all (default: %(default)s)")
    parser.add_argument("--kpt-conf", type=float, default=0.0,
                        help="a keypoint counts as visible above this confidence (default: %(default)s)")
    parser.add_argument("--tile-batch", type=int, default=32,
                        help="tiles/crops sent to the model per call (default: %(default)s)")


def validate_common(args: argparse.Namespace) -> None:
    """Validate the options added by the ``add_*`` helpers that are present on ``args``.

    Args:
        args: Parsed arguments.

    Raises:
        ValueError: On the first invalid value.
    """
    if hasattr(args, "start_frame"):
        video.validate_frame_range(args.start_frame, args.max_frames)
    if hasattr(args, "output") and hasattr(args, "source"):
        video.check_output_path(args.source, args.output)
    stats_path = getattr(args, "stats", None)
    if stats_path is not None:
        for name in ("source", "output"):
            if hasattr(args, name) and Path(stats_path).resolve() == Path(getattr(args, name)).resolve():
                raise ValueError(f"the --stats path must differ from --{name}")
    if hasattr(args, "window_size"):
        tiling.validate_tiling(args.window_size, args.overlap)
    for name in ("conf", "iou", "merge_iou", "kpt_conf"):
        value = getattr(args, name, None)
        if value is not None and not 0 <= value <= 1:
            raise ValueError(f"--{name.replace('_', '-')} must be in [0, 1], got {value}")
    if getattr(args, "tile_batch", 1) <= 0:
        raise ValueError("--tile-batch must be > 0")
    if getattr(args, "min_keypoints", 0) < 0:
        raise ValueError("--min-keypoints must be >= 0")


def pose_config(args: argparse.Namespace) -> PoseConfig:
    """Build a ``PoseConfig`` from parsed arguments (resolves ``--device``).

    Args:
        args: Parsed arguments with the options of ``add_pose_args`` and ``add_device_arg``.

    Returns:
        The configuration.

    Raises:
        ValueError: If the device is invalid or unavailable.
    """
    return PoseConfig(device=resolve_device(args.device), conf=args.conf, iou=args.iou, merge_iou=args.merge_iou,
                      batch=args.tile_batch, min_keypoints=args.min_keypoints, kpt_conf=args.kpt_conf)


def run_main(main: Callable[[argparse.Namespace], None], args: argparse.Namespace) -> int:
    """Run a script body and turn expected errors into a message and a non-zero exit code.

    Args:
        main: Function that does the work.
        args: Parsed arguments.

    Returns:
        0 on success, 1 on a user-facing error (bad value, unreadable video, file that cannot be read or written, ...).
    """
    try:
        validate_common(args)
        main(args)
    except (ValueError, video.VideoError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0
