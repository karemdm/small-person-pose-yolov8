"""Sliding-window YOLOv8 pose estimation on a video (one frame at a time)."""

from __future__ import annotations

import argparse
import sys

from ultralytics import YOLO

from tilepose import cli, stats
from tilepose.runner import run_sliding_window


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line.

    Args:
        argv: Arguments (default: ``sys.argv[1:]``).

    Returns:
        The parsed namespace.
    """
    parser = argparse.ArgumentParser(description="Sliding-window YOLOv8 pose estimation on a video.")
    cli.add_io_args(parser)
    parser.add_argument("--weights", default="yolov8n-pose.pt", help="YOLOv8 pose weights (default: %(default)s)")
    cli.add_tile_args(parser)
    cli.add_frame_range_args(parser)
    cli.add_device_arg(parser)
    cli.add_stats_arg(parser)
    cli.add_pose_args(parser, conf=0.3, iou=0.8)
    return parser.parse_args(argv)


def run(args: argparse.Namespace) -> None:
    """Process the video described by the parsed arguments."""
    config = cli.pose_config(args)
    run_sliding_window(args.source, args.output, YOLO(args.weights), args.window_size, args.overlap, config,
                       args.start_frame, args.max_frames, batch_frames=1,
                       stats_path=args.stats, stats_settings=stats.settings_from_args("sliding_window_pose", args))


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
