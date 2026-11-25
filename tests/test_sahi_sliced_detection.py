import json
from types import SimpleNamespace

import pytest

import sahi_sliced_detection as sahi_script
from tests.tilepose.test_runner import write_clip


def prediction(box, name="person"):
    return SimpleNamespace(bbox=SimpleNamespace(minx=box[0], miny=box[1], maxx=box[2], maxy=box[3]),
                           category=SimpleNamespace(name=name))


class FakeSahi:
    """Records the calls made to the SAHI model loader and sliced predictor."""

    def __init__(self):
        self.model_kwargs = None
        self.slice_kwargs = []

    def from_pretrained(self, **kwargs):
        self.model_kwargs = kwargs
        return "model"

    def sliced(self, frame, model, **kwargs):
        self.slice_kwargs.append(kwargs)
        return SimpleNamespace(object_prediction_list=[prediction((10, 10, 40, 60))])


def test_extract_boxes():
    boxes, labels = sahi_script.extract_boxes([prediction((1, 2, 3, 4)), prediction((5, 6, 7, 8), "dog")])
    assert boxes == [(1, 2, 3, 4), (5, 6, 7, 8)] and labels == ["person", "dog"]
    assert sahi_script.extract_boxes([]) == ([], [])


def test_defaults():
    args = sahi_script.parse_opt(["--source", "v.mp4"])
    assert (args.weights, args.slice_size, args.overlap, args.conf) == ("yolov8n-pose.pt", 512, 0.2, 0.3)
    assert (args.start_frame, args.max_frames, args.device) == (0, None, "auto")
    assert not (args.view_img or args.save_img or args.exist_ok)


def test_missing_source_exits_1(capsys):
    assert sahi_script.main(["--source", "does-not-exist.mp4", "--device", "cpu"]) == 1
    assert "does not exist" in capsys.readouterr().err


@pytest.mark.parametrize("extra", [["--overlap", "1"], ["--slice-size", "0"], ["--max-frames", "0"]])
def test_invalid_values_exit_1(tmp_path, extra):
    src = write_clip(tmp_path / "in.mp4")
    assert sahi_script.main(["--source", src, "--device", "cpu", *extra]) == 1


@pytest.fixture
def fake_sahi(monkeypatch):
    fake = FakeSahi()
    monkeypatch.setattr(sahi_script.AutoDetectionModel, "from_pretrained", fake.from_pretrained)
    monkeypatch.setattr(sahi_script, "get_sliced_prediction", fake.sliced)
    return fake


def test_run_without_save_creates_no_output(tmp_path, monkeypatch, fake_sahi):
    src = write_clip(tmp_path / "in.mp4")
    monkeypatch.chdir(tmp_path)
    assert sahi_script.run("w.pt", src, "cpu", 64, 0.2, 0.3, start_frame=2, max_frames=3) == 3
    assert not (tmp_path / "ultralytics_results_with_pose").exists()
    assert fake_sahi.model_kwargs["device"] == "cpu" and fake_sahi.model_kwargs["model_path"] == "w.pt"
    assert fake_sahi.slice_kwargs[0]["slice_height"] == 64 and fake_sahi.slice_kwargs[0]["overlap_width_ratio"] == 0.2


def test_run_with_save_writes_video(tmp_path, monkeypatch, fake_sahi):
    src = write_clip(tmp_path / "in.mp4")
    monkeypatch.chdir(tmp_path)
    assert sahi_script.run("w.pt", src, "cpu", 64, 0.2, 0.3, save_img=True) == 8
    assert (tmp_path / "ultralytics_results_with_pose" / "exp" / "in.mp4").stat().st_size > 0


def test_run_writes_box_stats(tmp_path, monkeypatch, fake_sahi):
    src = write_clip(tmp_path / "in.mp4")
    path = tmp_path / "s.json"
    monkeypatch.chdir(tmp_path)
    sahi_script.run("w.pt", src, "cpu", 64, 0.2, 0.3, start_frame=1, max_frames=2, stats_path=str(path),
                    stats_settings={"script": "s"})
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["frames"] == [{"frame": 1, "people": 1, "small_people": 1}, {"frame": 2, "people": 1, "small_people": 1}]
    assert data["summary"]["frames"] == 2 and "with_pose" not in data["summary"]


def test_stats_equal_to_source_exits_1(tmp_path):
    src = write_clip(tmp_path / "in.mp4")
    assert sahi_script.main(["--source", src, "--stats", src, "--device", "cpu"]) == 1
