from types import SimpleNamespace

import numpy as np
import torch

from tilepose.detections import Detections, merge_detections


class _Boxes:
    def __init__(self, xyxy, conf):
        self.xyxy = torch.tensor(xyxy, dtype=torch.float32).reshape(-1, 4)
        self.conf = torch.tensor(conf, dtype=torch.float32)
        self.cls = torch.zeros(len(conf))

    def __len__(self):
        return len(self.conf)


def make_result(xyxy, conf, kpt_data):
    return SimpleNamespace(boxes=_Boxes(xyxy, conf),
                           keypoints=SimpleNamespace(data=torch.tensor(np.asarray(kpt_data), dtype=torch.float32)))


def kpts(n_visible, n=17, offset=0):
    k = np.zeros((n, 3), dtype=np.float32)
    for i in range(n_visible):
        k[i] = [offset + i + 1, offset + i + 1, 0.9]
    return k


def test_from_result_layout():
    res = make_result([[1, 2, 3, 4]], [0.8], [kpts(3)])
    det = Detections.from_result(res)
    assert det.boxes.shape == (1, 6) and det.keypoints.shape == (1, 17, 3)
    assert det.boxes[0, :4].tolist() == [1, 2, 3, 4] and det.boxes[0, 4] == np.float32(0.8)


def test_from_result_empty_and_none():
    assert len(Detections.from_result(SimpleNamespace(boxes=None, keypoints=None))) == 0
    assert len(Detections.from_result(make_result(np.zeros((0, 4)), [], np.zeros((0, 17, 3))))) == 0
    no_kpts = SimpleNamespace(boxes=_Boxes([[0, 0, 1, 1]], [1.0]), keypoints=None)
    assert len(Detections.from_result(no_kpts)) == 0


def test_from_result_xy_only_keypoints_get_confidence():
    res = make_result([[0, 0, 5, 5]], [0.5], np.ones((1, 17, 2)))
    assert Detections.from_result(res).keypoints.shape == (1, 17, 3)


def test_shifted_moves_boxes_and_keypoints_together():
    det = Detections.from_result(make_result([[1, 1, 3, 3]], [0.8], [kpts(2)])).shifted(100, 50)
    assert det.boxes[0, :4].tolist() == [101, 51, 103, 53]
    assert det.keypoints[0, 0, :2].tolist() == [101, 51]
    assert det.keypoints[0, 5].tolist() == [0, 0, 0]


def test_min_keypoints_is_decided_per_person():
    det = Detections.from_result(make_result([[0, 0, 5, 5], [10, 10, 15, 15]], [0.9, 0.9], [kpts(1), kpts(4)]))
    kept = det.with_min_keypoints(2)
    assert len(kept) == 1 and kept.boxes[0, 0] == 10  # the 1-keypoint person goes, the other stays
    assert len(det.with_min_keypoints(0)) == 2
    assert len(Detections().with_min_keypoints(2)) == 0


def test_min_keypoints_respects_confidence():
    k = kpts(3)
    k[:, 2] = 0.2
    det = Detections.from_result(make_result([[0, 0, 5, 5]], [0.9], [k]))
    assert len(det.with_min_keypoints(2, kpt_conf=0.5)) == 0
    assert len(det.with_min_keypoints(2, kpt_conf=0.1)) == 1


def test_merge_removes_duplicates_and_keeps_keypoints_with_their_box():
    a = Detections.from_result(make_result([[0, 0, 10, 10]], [0.6], [kpts(2, offset=0)]))
    b = Detections.from_result(make_result([[1, 1, 11, 11], [100, 100, 120, 120]], [0.9, 0.7],
                                           [kpts(2, offset=50), kpts(2, offset=200)]))
    merged = merge_detections([a, b], 0.5)
    assert len(merged) == 2
    assert merged.boxes[0, 4] == np.float32(0.9)
    assert merged.keypoints[0, 0, 0] == 51  # keypoints of b's first person, not a's
    assert merged.keypoints[1, 0, 0] == 201


def test_merge_empty():
    assert len(merge_detections([])) == 0
    assert len(merge_detections([Detections(), Detections()])) == 0
    assert len(Detections().nms()) == 0


def two_people():
    boxes = np.array([[10, 10, 30, 70, 0.6, 0], [28, 10, 40, 40, 0.9, 0]], dtype=np.float32)
    keypoints = np.stack([kpts(17), kpts(17, offset=1)]).astype(np.float32)
    return Detections(boxes, keypoints)


def test_best_match_keeps_the_person_of_the_reference_box():
    kept = two_people().best_match(np.array([11, 11, 31, 69]), 0.3)
    assert len(kept) == 1 and kept.boxes[0, :4].tolist() == [10, 10, 30, 70]
    assert kept.keypoints.shape == (1, 17, 3)


def test_best_match_below_min_iou_keeps_nothing():
    assert len(two_people().best_match(np.array([200, 200, 220, 260]), 0.3)) == 0
    assert len(Detections().best_match(np.array([0, 0, 1, 1]), 0.3)) == 0
