import argparse

import pytest

from tilepose import cli
from tilepose.video import VideoError


class Raiser:
    def __init__(self, error):
        self.error = error

    def __call__(self, args):
        raise self.error


def full_parser():
    parser = argparse.ArgumentParser()
    cli.add_io_args(parser)
    cli.add_tile_args(parser)
    cli.add_frame_range_args(parser)
    cli.add_device_arg(parser)
    cli.add_pose_args(parser, conf=0.3, iou=0.8)
    cli.add_stats_arg(parser)
    return parser


def test_defaults():
    args = full_parser().parse_args(["--source", "a.mp4"])
    assert (args.output, args.window_size, args.overlap) == ("processed_video.mp4", 640, 0.2)
    assert (args.start_frame, args.max_frames, args.device) == (0, None, "auto")
    assert (args.conf, args.iou, args.merge_iou, args.min_keypoints, args.tile_batch) == (0.3, 0.8, 0.5, 2, 32)


def test_custom_default_output():
    parser = argparse.ArgumentParser()
    cli.add_io_args(parser, default_output="x.mp4")
    assert parser.parse_args(["--source", "a"]).output == "x.mp4"


def test_pose_config_cpu():
    args = full_parser().parse_args(["--source", "a.mp4", "--device", "cpu", "--tile-batch", "4", "--kpt-conf", "0.4"])
    config = cli.pose_config(args)
    assert (config.device, config.batch, config.kpt_conf, config.conf) == ("cpu", 4, 0.4, 0.3)


@pytest.mark.parametrize("extra", [
    ["--overlap", "1"], ["--overlap", "-0.1"], ["--window-size", "0"], ["--start-frame", "-1"],
    ["--max-frames", "0"], ["--conf", "1.5"], ["--merge-iou", "-1"], ["--tile-batch", "0"],
    ["--min-keypoints", "-1"], ["--output", "a.mp4"],
])
def test_validate_common_rejects(extra):
    args = full_parser().parse_args(["--source", "a.mp4", *extra])
    with pytest.raises(ValueError):
        cli.validate_common(args)


def test_validate_common_accepts_defaults_and_partial_namespaces():
    cli.validate_common(full_parser().parse_args(["--source", "a.mp4"]))
    cli.validate_common(argparse.Namespace())


def test_run_main_exit_codes(capsys):
    ns = argparse.Namespace()
    assert cli.run_main(lambda a: None, ns) == 0

    for error in (ValueError("bad"), VideoError("no video"), FileNotFoundError("gone"), PermissionError("denied")):
        assert cli.run_main(Raiser(error), ns) == 1
    assert "Error: bad" in capsys.readouterr().err


def test_stats_default_and_value():
    assert full_parser().parse_args(["--source", "a.mp4"]).stats is None
    assert full_parser().parse_args(["--source", "a.mp4", "--stats", "s.json"]).stats == "s.json"


@pytest.mark.parametrize("extra", [["--stats", "a.mp4"], ["--stats", "o.mp4", "--output", "o.mp4"]])
def test_stats_path_equal_to_source_or_output_is_refused(extra):
    args = full_parser().parse_args(["--source", "a.mp4", *extra])
    with pytest.raises(ValueError, match="--stats"):
        cli.validate_common(args)


def test_stats_path_distinct_is_accepted():
    cli.validate_common(full_parser().parse_args(["--source", "a.mp4", "--stats", "s.json"]))
