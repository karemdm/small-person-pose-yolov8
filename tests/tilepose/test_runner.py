from types import SimpleNamespace

import json

import cv2
import numpy as np
import pytest
import torch

from tests.tilepose.test_pipeline import BlobModel
from tilepose import runner
from tilepose.pipeline import PoseConfig
from tilepose.render import render_detections
from tilepose.tracking import PersonTracker
from tilepose.video import VideoError


def write_clip(path, n=8, size=(160, 120)):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, size)
    for i in range(n):
        frame = np.zeros((size[1], size[0], 3), np.uint8)
        frame[40:80, 20 + 4 * i:40 + 4 * i] = 255  # moving blob = "person"
        writer.write(frame)
    writer.release()
    return str(path)


def count_frames(path):
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return n


class DetModel:
    def __init__(self):
        self.kwargs = None

    def predict(self, source, **kwargs):
        self.kwargs = kwargs
        ys, xs = np.where(source[..., 0] > 128)
        box = torch.tensor([[xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]], dtype=torch.float32)
        return [SimpleNamespace(boxes=SimpleNamespace(xyxy=box))]


def test_frame_batches():
    assert [len(b) for b in runner.frame_batches(range(5), 2)] == [2, 2, 1]
    assert list(runner.frame_batches([], 2)) == []
    with pytest.raises(ValueError):
        list(runner.frame_batches([1], 0))


@pytest.mark.parametrize("batch_frames", [1, 3])
def test_sliding_window_run_frame_range(tmp_path, batch_frames):
    src = write_clip(tmp_path / "in.mp4")
    out = tmp_path / "out.mp4"
    done = runner.run_sliding_window(src, str(out), BlobModel(), 640, 0.2, PoseConfig(), start_frame=2, max_frames=4,
                                     batch_frames=batch_frames)
    assert done == 4 and count_frames(out) == 4


def test_sliding_window_run_all_frames_and_tracking(tmp_path):
    src = write_clip(tmp_path / "in.mp4", n=6)
    out = tmp_path / "out.mp4"
    done = runner.run_sliding_window(src, str(out), BlobModel(), 64, 0.2, PoseConfig(), batch_frames=4,
                                     tracker=PersonTracker(min_hits=1))
    assert done == 6 and count_frames(out) == 6


def test_run_rejects_bad_input_before_opening_anything(tmp_path):
    src = write_clip(tmp_path / "in.mp4")
    with pytest.raises(ValueError):
        runner.run_sliding_window(src, str(tmp_path / "o.mp4"), BlobModel(), 64, 0.2, PoseConfig(), start_frame=-1)
    with pytest.raises(ValueError):
        runner.run_sliding_window(src, src, BlobModel(), 64, 0.2, PoseConfig())
    with pytest.raises(VideoError):
        runner.run_sliding_window(src, str(tmp_path / "o.mp4"), BlobModel(), 64, 0.2, PoseConfig(), start_frame=999)


def test_dynamic_crop_run(tmp_path):
    src = write_clip(tmp_path / "in.mp4")
    out = tmp_path / "out.mp4"
    det = DetModel()
    done = runner.run_dynamic_crop(src, str(out), det, BlobModel(), PoseConfig(device="cpu"), padding=10,
                                   start_frame=1, max_frames=3)
    assert done == 3 and count_frames(out) == 3
    assert det.kwargs["device"] == "cpu" and det.kwargs["classes"] == [0] and det.kwargs["imgsz"] == 1280


def read_frames(path):
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    return frames


def test_batched_run_writes_the_same_video_as_the_unbatched_run(tmp_path):
    src = write_clip(tmp_path / "in.mp4", n=7)
    outs = []
    for name, batch_frames in (("a.mp4", 1), ("b.mp4", 3), ("c.mp4", 16)):
        out = tmp_path / name
        runner.run_sliding_window(src, str(out), BlobModel(), 64, 0.2, PoseConfig(), batch_frames=batch_frames)
        outs.append(read_frames(out))
    assert len(outs[0]) == 7
    for other in outs[1:]:
        assert len(other) == 7 and all(np.array_equal(a, b) for a, b in zip(outs[0], other))


DRAWN = []


def spy_render(frame, detections, track_ids=None):
    """Record the track IDs given to the renderer, then render normally."""
    DRAWN.append(None if track_ids is None else track_ids.tolist())
    return render_detections(frame, detections, track_ids)


def test_tracking_run_draws_the_same_track_id_on_every_frame(tmp_path, monkeypatch):
    DRAWN.clear()
    monkeypatch.setattr(runner, "render_detections", spy_render)
    src = write_clip(tmp_path / "in.mp4", n=5)
    runner.run_sliding_window(src, str(tmp_path / "o.mp4"), BlobModel(), 640, 0.2, PoseConfig(), batch_frames=2,
                              tracker=PersonTracker(min_hits=1))
    assert len(DRAWN) == 5 and all(ids == [1] for ids in DRAWN)  # one person, one ID, on all frames


def test_run_without_tracker_draws_no_track_ids(tmp_path, monkeypatch):
    DRAWN.clear()
    monkeypatch.setattr(runner, "render_detections", spy_render)
    src = write_clip(tmp_path / "in.mp4", n=3)
    runner.run_sliding_window(src, str(tmp_path / "o.mp4"), BlobModel(), 64, 0.2, PoseConfig())
    assert DRAWN == [None, None, None]


def read_stats(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_sliding_window_stats_json(tmp_path):
    src = write_clip(tmp_path / "in.mp4", n=6)
    path = tmp_path / "stats" / "s.json"
    runner.run_sliding_window(src, str(tmp_path / "o.mp4"), BlobModel(), 640, 0.2, PoseConfig(), start_frame=2,
                              max_frames=3, batch_frames=2, stats_path=str(path), stats_settings={"script": "t"})
    data = read_stats(path)
    assert [r["frame"] for r in data["frames"]] == [2, 3, 4]
    assert all(r["people"] == 1 and r["small_people"] == 1 and r["with_pose"] == 0 for r in data["frames"])
    summary = data["summary"]
    assert summary["frames"] == 3 and summary["settings"] == {"script": "t"} and summary["seconds"] >= 0
    assert summary["people"] == {"mean": 1.0, "max": 1} and "track_ids_seen" not in summary


def test_sort_stats_use_tracked_people_and_count_ids(tmp_path):
    src = write_clip(tmp_path / "in.mp4", n=5)
    path = tmp_path / "s.json"
    runner.run_sliding_window(src, str(tmp_path / "o.mp4"), BlobModel(), 640, 0.2, PoseConfig(),
                              tracker=PersonTracker(min_hits=1), stats_path=str(path))
    data = read_stats(path)
    assert data["summary"]["track_ids_seen"] == 1 and len(data["frames"]) == 5


def test_dynamic_crop_stats_json(tmp_path):
    src = write_clip(tmp_path / "in.mp4")
    path = tmp_path / "s.json"
    runner.run_dynamic_crop(src, str(tmp_path / "o.mp4"), DetModel(), BlobModel(), PoseConfig(), padding=10,
                            start_frame=1, max_frames=2, stats_path=str(path))
    data = read_stats(path)
    assert [r["frame"] for r in data["frames"]] == [1, 2] and data["summary"]["seconds_per_frame"] >= 0


class FailingModel:
    def predict(self, images, **kwargs):
        raise RuntimeError("boom")


def test_stats_not_written_on_error(tmp_path):
    src = write_clip(tmp_path / "in.mp4")
    path = tmp_path / "s.json"
    with pytest.raises(RuntimeError):
        runner.run_sliding_window(src, str(tmp_path / "o.mp4"), FailingModel(), 64, 0.2, PoseConfig(),
                                  stats_path=str(path))
    with pytest.raises(RuntimeError):
        runner.run_dynamic_crop(src, str(tmp_path / "o.mp4"), DetModel(), FailingModel(), PoseConfig(),
                                stats_path=str(path))
    assert not path.exists()
