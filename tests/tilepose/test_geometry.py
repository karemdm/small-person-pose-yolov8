import numpy as np
import pytest

from tilepose import geometry


def test_shift_boxes_moves_corners_only():
    boxes = np.array([[1, 2, 3, 4, 0.9, 0]], dtype=np.float32)
    out = geometry.shift_boxes(boxes, 10, 20)
    assert out.tolist() == [[11, 22, 13, 24, np.float32(0.9), 0]]
    assert boxes[0, 0] == 1  # input untouched


def test_shift_boxes_empty():
    assert geometry.shift_boxes(np.zeros((0, 6)), 5, 5).shape == (0, 6)


def test_shift_keypoints_keeps_missing_and_confidence():
    kpts = np.array([[[1, 2, 0.5], [0, 0, 0.0], [0, 7, 0.9]]], dtype=np.float32)
    out = geometry.shift_keypoints(kpts, 100, 200)
    assert out[0, 0].tolist() == [101, 202, 0.5]
    assert out[0, 1].tolist() == [0, 0, 0]           # missing stays at the origin
    assert out[0, 2].tolist() == [100, 207, pytest.approx(0.9)]  # x == 0 alone is still a real point
    assert kpts[0, 0, 0] == 1


def test_shift_keypoints_xy_only_and_empty():
    out = geometry.shift_keypoints(np.array([[[1, 1]]], dtype=np.float32), 1, 2)
    assert out.shape == (1, 1, 2) and out[0, 0].tolist() == [2, 3]
    assert geometry.shift_keypoints(np.zeros((0, 17, 3)), 1, 1).shape == (0, 17, 3)


def test_visible_counts_xy_and_conf():
    kpts = np.zeros((2, 4, 3), dtype=np.float32)
    kpts[0, :3] = [[1, 1, 0.9], [2, 2, 0.2], [3, 3, 0.6]]
    kpts[1, 0] = [0, 0, 0.99]  # missing despite confidence
    assert geometry.visible_keypoint_counts(kpts).tolist() == [3, 0]
    assert geometry.visible_keypoint_counts(kpts, 0.5).tolist() == [2, 0]
    assert geometry.visible_keypoint_counts(kpts[..., :2]).tolist() == [3, 0]
    assert geometry.visible_keypoint_counts(np.zeros((0, 17, 3))).tolist() == []


def test_iou_matrix_values_and_degenerate():
    a = np.array([[0, 0, 10, 10], [0, 0, 0, 0]], dtype=float)
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]], dtype=float)
    iou = geometry.iou_matrix(a, b)
    assert iou[0].tolist() == pytest.approx([1.0, 1 / 3, 0.0])
    assert iou[1].tolist() == [0.0, 0.0, 0.0]  # empty box: no division by zero
    assert geometry.iou_matrix(np.zeros((0, 4)), b).shape == (0, 3)


def test_nms_keeps_best_and_is_class_agnostic():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], dtype=float)
    keep = geometry.nms(boxes, np.array([0.5, 0.9, 0.4]), 0.5)
    assert keep.tolist() == [1, 2]
    assert geometry.nms(boxes, np.array([0.5, 0.9, 0.4]), 0.99).tolist() == [1, 0, 2]
    assert geometry.nms(np.zeros((0, 4)), np.zeros(0), 0.5).tolist() == []


@pytest.mark.parametrize("box,padding,expected", [
    ((100, 100, 200, 200), 50, (50, 50, 250, 250)),
    ((10, 10, 20, 20), 50, (0, 0, 70, 70)),                  # clipped at top-left
    ((1900, 1060, 1915, 1075), 50, (1850, 1010, 1920, 1080)),  # clipped at bottom-right
    ((10.4, 10.6, 20.2, 20.1), 0, (10, 10, 21, 21)),          # rounds outwards
    ((-30, -30, -10, -10), 5, None),                           # entirely outside
    ((2000, 10, 2100, 20), 10, None),
    ((float("nan"), 0, 1, 1), 5, None),
    ((0, 0, 1920, 1080), 50, (0, 0, 1920, 1080)),
])
def test_padded_crop_box(box, padding, expected):
    assert geometry.padded_crop_box(np.array(box), padding, 1920, 1080) == expected
