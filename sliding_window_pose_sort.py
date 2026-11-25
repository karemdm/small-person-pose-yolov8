"""Batched sliding-window YOLOv8 pose estimation with SORT tracking (persistent person IDs)."""

from __future__ import annotations

import argparse
import sys

from ultralytics import YOLO

from tilepose import cli, stats
from tilepose.runner import run_sliding_window
from tilepose.tracking import PersonTracker


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line.

    Args:
        argv: Arguments (default: ``sys.argv[1:]``).

    Returns:
        The parsed namespace.
    """
    parser = argparse.ArgumentParser(description="Batched sliding-window YOLOv8 pose estimation with SORT tracking.")
    cli.add_io_args(parser)
    parser.add_argument("--weights", default="yolov8n-pose.pt", help="YOLOv8 pose weights (default: %(default)s)")
    cli.add_tile_args(parser)
    parser.add_argument("--batch-size", type=int, default=16, help="frames buffered together (default: %(default)s)")
    parser.add_argument("--max-age", type=int, default=1,
                        help="frames a track survives without a detection (default: %(default)s)")
    parser.add_argument("--min-hits", type=int, default=3,
                        help="detections needed before a track is drawn (default: %(default)s)")
    cli.add_frame_range_args(parser)
    cli.add_device_arg(parser)
    cli.add_stats_arg(parser)
    cli.add_pose_args(parser, conf=0.3, iou=0.8)
    return parser.parse_args(argv)


def run(args: argparse.Namespace) -> None:
    """Process the video described by the parsed arguments."""
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be > 0")
    if args.max_age < 0 or args.min_hits < 0:
        raise ValueError("--max-age and --min-hits must be >= 0")
    config = cli.pose_config(args)
    tracker = PersonTracker(max_age=args.max_age, min_hits=args.min_hits)
    run_sliding_window(args.source, args.output, YOLO(args.weights), args.window_size, args.overlap, config,
                       args.start_frame, args.max_frames, batch_frames=args.batch_size, tracker=tracker,
                       stats_path=args.stats, stats_settings=stats.settings_from_args("sliding_window_pose_sort", args))


def main(argv: list[str] | None = None) -> int:
    """Entry point.

    Args:
        argv: Arguments (default: ``sys.argv[1:]``).

    Returns:
        The process exit code (0 on success, 1 on a reported error).
    """
    return cli.run_main(run, parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
