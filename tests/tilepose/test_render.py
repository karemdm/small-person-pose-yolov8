import numpy as np

from tilepose.detections import Detections
from tilepose.render import draw_labeled_boxes, render_detections


def one_person():
    boxes = np.array([[20, 20, 80, 100, 0.9, 0]], dtype=np.float32)
    kpts = np.zeros((1, 17, 3), dtype=np.float32)
    kpts[0, :5] = [[30, 30, 0.9], [40, 30, 0.9], [35, 40, 0.9], [30, 60, 0.9], [40, 60, 0.9]]
    return Detections(boxes, kpts)


def test_empty_detections_return_the_same_frame():
    frame = np.zeros((120, 120, 3), np.uint8)
    assert render_detections(frame, Detections()) is frame


def test_render_draws_without_touching_input():
    frame = np.zeros((120, 120, 3), np.uint8)
    out = render_detections(frame, one_person())
    assert out.shape == frame.shape and out.any()
    assert not frame.any()


def test_render_with_track_ids():
    frame = np.zeros((120, 120, 3), np.uint8)
    out = render_detections(frame, one_person(), np.array([7]))
    assert out.any()


def test_draw_labeled_boxes_in_place():
    frame = np.zeros((100, 100, 3), np.uint8)
    out = draw_labeled_boxes(frame, [(10, 20, 50, 60)], ["person"])
    assert out is frame and frame[20, 10:50].any()
    assert draw_labeled_boxes(np.zeros((10, 10, 3), np.uint8), [], []).sum() == 0


def test_no_label_without_track_ids():
    out = render_detections(np.zeros((120, 120, 3), np.uint8), one_person())
    assert not out[:18, 20:80].any()


def test_label_above_box_with_track_ids():
    out = render_detections(np.zeros((120, 120, 3), np.uint8), one_person(), np.array([7]))
    assert out[:18, 20:80].any()


def test_box_line_is_thin():
    out = render_detections(np.zeros((120, 120, 3), np.uint8), one_person())
    assert out[60, 20].any() and not out[60, 23].any()
