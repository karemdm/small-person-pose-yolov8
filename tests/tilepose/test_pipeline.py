from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tilepose import pipeline
from tilepose.pipeline import PoseConfig


class BlobModel:
    """Fake pose model: 'detects' bright (255) pixels and reports a person box + 17 keypoints in image coordinates."""

    def __init__(self):
        self.calls = []

    def predict(self, images, **kwargs):
        self.calls.append((len(images), kwargs))
        return [self._detect(im) for im in images]

    @staticmethod
    def _detect(image):
        ys, xs = np.where(image[..., 0] > 128)
        if len(xs) == 0:
            boxes = SimpleNamespace(xyxy=torch.zeros((0, 4)), conf=torch.zeros(0), cls=torch.zeros(0))
            return SimpleNamespace(boxes=_Sized(boxes, 0), keypoints=SimpleNamespace(data=torch.zeros((0, 17, 3))))
        x1, y1, x2, y2 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
        kpts = np.zeros((1, 17, 3), dtype=np.float32)
        kpts[0, :4] = [[x1 + 1, y1 + 1, 0.9], [x2 - 1, y1 + 1, 0.9], [x1 + 1, y2 - 1, 0.9], [x2 - 1, y2 - 1, 0.9]]
        boxes = SimpleNamespace(xyxy=torch.tensor([[x1, y1, x2, y2]], dtype=torch.float32),
                                conf=torch.tensor([0.9]), cls=torch.zeros(1))
        return SimpleNamespace(boxes=_Sized(boxes, 1), keypoints=SimpleNamespace(data=torch.tensor(kpts)))


class _Sized:
    def __init__(self, inner, n):
        self.xyxy, self.conf, self.cls, self.n = inner.xyxy, inner.conf, inner.cls, n

    def __len__(self):
        return self.n


class Broken:
    def predict(self, images, **kwargs):
        return []


def frame_with_blob(x1, y1, x2, y2, h=1080, w=1920):
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    frame[y1:y2, x1:x2] = 255
    return frame


def test_sliding_window_recovers_frame_coordinates_and_merges_duplicates():
    # blob sits in the overlap of several tiles (x in 512..640, y in 512..640)
    frame = frame_with_blob(520, 520, 540, 560)
    model = BlobModel()
    (det,) = pipeline.detect_sliding_window(model, [frame], 640, 0.2, PoseConfig(batch=8))
    assert len(det) == 1
    assert det.boxes[0, :4].tolist() == [520, 520, 540, 560]
    assert det.keypoints[0, 0, :2].tolist() == [521, 521]
    assert det.keypoints[0, 3, :2].tolist() == [539, 559]
    assert det.keypoints[0, 10].tolist() == [0, 0, 0]


def test_sliding_window_covers_right_and_bottom_border():
    frame = frame_with_blob(1900, 1060, 1920, 1080)  # last pixels of the frame
    (det,) = pipeline.detect_sliding_window(BlobModel(), [frame], 640, 0.2, PoseConfig())
    assert det.boxes[0, :4].tolist() == [1900, 1060, 1920, 1080]


def test_sliding_window_chunks_and_passes_device():
    frames = [frame_with_blob(10, 10, 20, 20), frame_with_blob(1000, 500, 1020, 540)]
    model = BlobModel()
    out = pipeline.detect_sliding_window(model, frames, 640, 0.2, PoseConfig(device="cpu", batch=10, conf=0.25))
    assert [len(d) for d in out] == [1, 1]
    assert out[1].boxes[0, :4].tolist() == [1000, 500, 1020, 540]
    sizes = [c[0] for c in model.calls]
    assert sum(sizes) == 16 and max(sizes) <= 10  # 8 tiles per frame, chunked
    kwargs = model.calls[0][1]
    assert kwargs["device"] == "cpu" and kwargs["conf"] == 0.25 and kwargs["verbose"] is False


def test_sliding_window_empty_frame_and_no_frames():
    model = BlobModel()
    assert [len(d) for d in pipeline.detect_sliding_window(model, [np.zeros((100, 100, 3), np.uint8)], 64, 0.2, PoseConfig())] == [0]
    assert pipeline.detect_sliding_window(model, [], 64, 0.2, PoseConfig()) == []


def test_sliding_window_frame_smaller_than_window():
    frame = frame_with_blob(5, 5, 15, 25, h=40, w=50)
    (det,) = pipeline.detect_sliding_window(BlobModel(), [frame], 640, 0.2, PoseConfig())
    assert det.boxes[0, :4].tolist() == [5, 5, 15, 25]


def test_min_keypoints_filter_applies_per_person():
    frame = frame_with_blob(10, 10, 20, 20)
    (det,) = pipeline.detect_sliding_window(BlobModel(), [frame], 640, 0.2, PoseConfig(min_keypoints=5))
    assert len(det) == 0  # the fake person has 4 keypoints


def test_result_count_mismatch_is_an_error():
    with pytest.raises(RuntimeError, match="results"):
        pipeline.predict_batches(Broken(), [np.zeros((4, 4, 3), np.uint8)], PoseConfig())


def test_predict_kwargs_override_defaults():
    model = BlobModel()
    pipeline.predict_batches(model, [np.zeros((4, 4, 3), np.uint8)], PoseConfig(), imgsz=128, conf=0.1)
    assert model.calls[0][1]["imgsz"] == 128 and model.calls[0][1]["conf"] == 0.1


def test_dynamic_crops_shift_back_and_merge_neighbours():
    frame = frame_with_blob(100, 100, 120, 160)
    # two detector boxes around the same person: both crops contain it -> one merged result
    boxes = np.array([[95, 95, 125, 165], [98, 98, 122, 162]], dtype=np.float32)
    model = BlobModel()
    det = pipeline.detect_dynamic_crops(model, frame, boxes, 50, PoseConfig(), imgsz=128)
    assert len(det) == 1
    assert det.boxes[0, :4].tolist() == [100, 100, 120, 160]
    assert model.calls[0][1]["imgsz"] == 128


def test_dynamic_crops_at_frame_border_and_degenerate_boxes():
    frame = frame_with_blob(0, 0, 10, 10, h=200, w=200)
    boxes = np.array([[0, 0, 12, 12], [-50, -50, -10, -10], [300, 300, 310, 310]], dtype=np.float32)
    det = pipeline.detect_dynamic_crops(BlobModel(), frame, boxes, 20, PoseConfig())
    assert len(det) == 1 and det.boxes[0, :4].tolist() == [0, 0, 10, 10]


def test_dynamic_crops_no_people():
    model = BlobModel()
    det = pipeline.detect_dynamic_crops(model, np.zeros((50, 50, 3), np.uint8), np.zeros((0, 6)), 10, PoseConfig())
    assert len(det) == 0 and model.calls == []


@pytest.mark.parametrize("tile_batch", [1, 3, 32])
def test_batched_frames_give_the_same_detections_as_one_frame_at_a_time(tile_batch):
    frames = [frame_with_blob(500 + 30 * i, 500, 530 + 30 * i, 560) for i in range(5)]
    frames[2] = np.zeros_like(frames[2])  # a frame without people keeps its place
    config = PoseConfig(batch=tile_batch)
    single = [pipeline.detect_sliding_window(BlobModel(), [f], 640, 0.2, config)[0] for f in frames]
    joint = pipeline.detect_sliding_window(BlobModel(), frames, 640, 0.2, config)
    assert len(joint) == len(single) == 5
    for one, many in zip(single, joint):
        assert np.array_equal(one.boxes, many.boxes) and np.array_equal(one.keypoints, many.keypoints)
    assert [len(d) for d in joint] == [1, 1, 0, 1, 1]


def test_no_tiling_baseline_sends_the_whole_frame_once_with_default_imgsz():
    frame = np.zeros((120, 160, 3), np.uint8)
    frame[40:80, 20:40] = 255
    model = BlobModel()
    out = pipeline.detect_sliding_window(model, [frame], 160, 0.2, PoseConfig())
    assert [n for n, _ in model.calls] == [1] and "imgsz" not in model.calls[0][1]
    assert len(out) == 1 and out[0].boxes[0, :4].tolist() == [20, 40, 40, 80]


class CropModel:
    """Fake pose model returning, for every crop, the full person plus a partial neighbour at the crop edge."""

    def predict(self, images, **kwargs):
        out = []
        for image in images:
            h, w = image.shape[:2]
            xyxy = torch.tensor([[20, 20, w - 20, h - 20], [w - 12, 5, w, 30]], dtype=torch.float32)
            boxes = SimpleNamespace(xyxy=xyxy, conf=torch.tensor([0.5, 0.9]), cls=torch.zeros(2))
            kpts = torch.full((2, 17, 3), 0.9)
            kpts[:, :, 0], kpts[:, :, 1] = 25.0, 25.0
            out.append(SimpleNamespace(boxes=_Sized(boxes, 2), keypoints=SimpleNamespace(data=kpts)))
        return out


def test_dynamic_crops_keep_one_pose_per_detector_box():
    frame = np.zeros((400, 400, 3), np.uint8)
    boxes = np.array([[100, 100, 140, 200]], dtype=np.float32)
    det = pipeline.detect_dynamic_crops(CropModel(), frame, boxes, 20, PoseConfig())
    assert len(det) == 1
    assert det.boxes[0, :4].tolist() == [100, 100, 140, 200]
