"""Two-stage pose estimation: person detector on the full frame, pose model on a padded crop of each person."""

from __future__ import annotations

import argparse
import sys

from ultralytics import YOLO

from tilepose import cli, stats
from tilepose.runner import run_dynamic_crop


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line.

    Args:
        argv: Arguments (default: ``sys.argv[1:]``).

    Returns:
        The parsed namespace.
    """
    parser = argparse.ArgumentParser(description="Dynamic-crop YOLOv8 pose estimation on a video.")
    cli.add_io_args(parser, default_output="output_video.mp4")
    parser.add_argument("--det-weights", default="yolov8x.pt", help="YOLOv8 detection weights (default: %(default)s)")
    parser.add_argument("--pose-weights", default="yolov8n-pose.pt", help="YOLOv8 pose weights (default: %(default)s)")
    parser.add_argument("--padding", type=int, default=50, help="pixels added around each person (default: %(default)s)")
    parser.add_argument("--det-conf", type=float, default=0.25, help="detector confidence (default: %(default)s)")
    parser.add_argument("--det-imgsz", type=int, default=1280, help="detector inference size (default: %(default)s)")
    parser.add_argument("--crop-imgsz", type=int, default=128,
                        help="pose inference size of each crop (default: %(default)s)")
    cli.add_frame_range_args(parser)
    cli.add_device_arg(parser)
    cli.add_stats_arg(parser)
    cli.add_pose_args(parser, conf=0.2, iou=0.5)
    return parser.parse_args(argv)


def run(args: argparse.Namespace) -> None:
    """Process the video described by the parsed arguments."""
    if args.padding < 0:
        raise ValueError("--padding must be >= 0")
    if args.det_imgsz <= 0 or args.crop_imgsz <= 0:
        raise ValueError("--det-imgsz and --crop-imgsz must be > 0")
    if not 0 <= args.det_conf <= 1:
        raise ValueError("--det-conf must be in [0, 1]")
    config = cli.pose_config(args)
    run_dynamic_crop(args.source, args.output, YOLO(args.det_weights), YOLO(args.pose_weights), config,
                     padding=args.padding, det_conf=args.det_conf, det_imgsz=args.det_imgsz,
                     crop_imgsz=args.crop_imgsz, start_frame=args.start_frame, max_frames=args.max_frames,
                     stats_path=args.stats, stats_settings=stats.settings_from_args("dynamic_crop_pose", args))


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
