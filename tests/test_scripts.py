"""Entry-point scripts: argument parsing, validation, exit codes and wiring (models are faked)."""

import json

import cv2
import pytest

import dynamic_crop_pose
import sliding_window_pose
import sliding_window_pose_batch
import sliding_window_pose_sort
from tests.tilepose.test_pipeline import BlobModel
from tests.tilepose.test_runner import DetModel, write_clip

SLIDING = [sliding_window_pose, sliding_window_pose_batch, sliding_window_pose_sort]
ALL = SLIDING + [dynamic_crop_pose]


def fail_loading(*args):
    pytest.fail("model loaded")


@pytest.mark.parametrize("module", SLIDING)
def test_sliding_defaults(module):
    args = module.parse_args(["--source", "v.mp4"])
    assert args.output == "processed_video.mp4" and args.weights == "yolov8n-pose.pt"
    assert (args.window_size, args.overlap, args.start_frame, args.max_frames, args.device) == (640, 0.2, 0, None, "auto")


def test_dynamic_defaults():
    args = dynamic_crop_pose.parse_args(["--source", "v.mp4"])
    assert args.output == "output_video.mp4" and args.det_weights == "yolov8x.pt"
    assert (args.padding, args.det_imgsz, args.crop_imgsz, args.conf, args.iou) == (50, 1280, 128, 0.2, 0.5)


@pytest.mark.parametrize("module", ALL)
def test_missing_source_is_a_usage_error(module):
    with pytest.raises(SystemExit) as exc:
        module.parse_args([])
    assert exc.value.code == 2


@pytest.mark.parametrize("module", ALL)
@pytest.mark.parametrize("extra", [["--overlap", "1.0"], ["--max-frames", "0"], ["--start-frame", "-2"]])
def test_invalid_values_exit_1_before_loading_models(module, extra, monkeypatch, capsys):
    if module is dynamic_crop_pose and extra[0] == "--overlap":
        pytest.skip("the dynamic-crop script has no tiles")
    monkeypatch.setattr(module, "YOLO", fail_loading)
    assert module.main(["--source", "v.mp4", "--device", "cpu", *extra]) == 1
    assert "Error" in capsys.readouterr().err


@pytest.mark.parametrize("module", ALL)
def test_output_equal_to_input_is_refused(module, tmp_path, monkeypatch):
    src = write_clip(tmp_path / "in.mp4")
    monkeypatch.setattr(module, "YOLO", fail_loading)
    assert module.main(["--source", src, "--output", src, "--device", "cpu"]) == 1


@pytest.mark.parametrize("module", ALL)
def test_unreadable_video_exits_1(module, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(module, "YOLO", lambda *a: BlobModel())
    code = module.main(["--source", str(tmp_path / "nope.mp4"), "--output", str(tmp_path / "o.mp4"), "--device", "cpu"])
    assert code == 1 and "cannot open video" in capsys.readouterr().err


def frames_in(path):
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return n


@pytest.mark.parametrize("module,extra", [
    (sliding_window_pose, []), (sliding_window_pose_batch, ["--batch-size", "2"]),
    (sliding_window_pose_sort, ["--batch-size", "2", "--min-hits", "1"]),
])
def test_sliding_scripts_end_to_end(module, extra, tmp_path, monkeypatch):
    src = write_clip(tmp_path / "in.mp4")
    out = tmp_path / "out.mp4"
    monkeypatch.setattr(module, "YOLO", lambda *a: BlobModel())
    code = module.main(["--source", src, "--output", str(out), "--window-size", "64", "--device", "cpu",
                        "--start-frame", "1", "--max-frames", "5", *extra])
    assert code == 0 and frames_in(out) == 5


def test_dynamic_script_end_to_end(tmp_path, monkeypatch):
    src = write_clip(tmp_path / "in.mp4")
    out = tmp_path / "out.mp4"
    monkeypatch.setattr(dynamic_crop_pose, "YOLO", lambda name: DetModel() if name == "det.pt" else BlobModel())
    code = dynamic_crop_pose.main(["--source", src, "--output", str(out), "--det-weights", "det.pt",
                                   "--device", "cpu", "--max-frames", "2"])
    assert code == 0 and frames_in(out) == 2


@pytest.mark.parametrize("extra", [["--batch-size", "0"], ["--max-age", "-1"]])
def test_sort_script_extra_validation(extra, monkeypatch):
    monkeypatch.setattr(sliding_window_pose_sort, "YOLO", fail_loading)
    assert sliding_window_pose_sort.main(["--source", "v.mp4", "--device", "cpu", *extra]) == 1


@pytest.mark.parametrize("extra", [["--padding", "-1"], ["--crop-imgsz", "0"], ["--det-conf", "2"]])
def test_dynamic_extra_validation(extra, monkeypatch):
    monkeypatch.setattr(dynamic_crop_pose, "YOLO", fail_loading)
    assert dynamic_crop_pose.main(["--source", "v.mp4", "--device", "cpu", *extra]) == 1


def test_batch_script_rejects_zero_batch(monkeypatch):
    monkeypatch.setattr(sliding_window_pose_batch, "YOLO", fail_loading)
    assert sliding_window_pose_batch.main(["--source", "v.mp4", "--device", "cpu", "--batch-size", "0"]) == 1


@pytest.mark.parametrize("module", ALL)
def test_stats_equal_to_source_is_refused(module, tmp_path, monkeypatch):
    src = write_clip(tmp_path / "in.mp4")
    monkeypatch.setattr(module, "YOLO", fail_loading)
    assert module.main(["--source", src, "--stats", src, "--device", "cpu"]) == 1


@pytest.mark.parametrize("module,extra", [
    (sliding_window_pose, []), (sliding_window_pose_batch, ["--batch-size", "2"]),
    (sliding_window_pose_sort, ["--min-hits", "1"]), (dynamic_crop_pose, []),
])
def test_scripts_write_stats_with_their_settings(module, extra, tmp_path, monkeypatch):
    src = write_clip(tmp_path / "in.mp4")
    path = tmp_path / "s.json"
    monkeypatch.setattr(module, "YOLO", lambda name: DetModel() if name == "yolov8x.pt" else BlobModel())
    code = module.main(["--source", src, "--output", str(tmp_path / "o.mp4"), "--device", "cpu", "--max-frames", "3",
                        "--stats", str(path), *extra])
    data = json.loads(path.read_text(encoding="utf-8"))
    assert code == 0 and data["summary"]["frames"] == 3 and len(data["frames"]) == 3
    assert data["summary"]["settings"]["script"] == module.__name__
    assert data["summary"]["settings"]["args"]["max_frames"] == 3
