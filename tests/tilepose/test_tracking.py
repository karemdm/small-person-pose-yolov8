import numpy as np

from tilepose.detections import Detections
from tilepose.tracking import PersonTracker, match_tracks


def person(x, y=10, w=40, h=100, conf=0.9):
    box = np.array([[x, y, x + w, y + h, conf, 0]], dtype=np.float32)
    kpts = np.ones((1, 17, 3), dtype=np.float32)
    kpts[0, :, 0] += x
    return Detections(box, kpts)


def test_match_tracks_basic_and_unmatched():
    dets = np.array([[0, 0, 10, 10, 0.9, 0], [100, 100, 110, 110, 0.8, 0]], dtype=float)
    tracks = np.array([[101, 101, 111, 111, 7], [1, 1, 11, 11, 3]], dtype=float)
    assert match_tracks(dets, tracks).tolist() == [3, 7]
    far = np.array([[500, 500, 510, 510, 9]], dtype=float)
    assert match_tracks(dets, far).tolist() == [-1, -1]


def test_match_tracks_is_one_to_one():
    dets = np.array([[0, 0, 10, 10], [0, 0, 10, 9]], dtype=float)  # both overlap the single track
    tracks = np.array([[0, 0, 10, 10, 5]], dtype=float)
    ids = match_tracks(dets, tracks)
    assert sorted(ids.tolist()) == [-1, 5]
    assert ids[0] == 5  # the better overlap wins


def test_match_tracks_empty_inputs():
    assert match_tracks(np.zeros((0, 4)), np.zeros((0, 5))).tolist() == []
    assert match_tracks(np.zeros((2, 4)), np.zeros((0, 5))).tolist() == [-1, -1]


def test_min_iou_threshold():
    dets = np.array([[0, 0, 10, 10]], dtype=float)
    tracks = np.array([[5, 0, 15, 10, 1]], dtype=float)  # IoU 1/3
    assert match_tracks(dets, tracks, 0.3).tolist() == [1]
    assert match_tracks(dets, tracks, 0.5).tolist() == [-1]


def test_tracker_keeps_id_for_moving_person_and_separates_people():
    tracker = PersonTracker()
    seen = {}
    for frame in range(6):
        dets = Detections.concat([person(10 + frame * 2), person(300 - frame * 2)])
        kept, ids = tracker.update(dets)
        assert len(kept) == len(ids)
        for det_row, track_id in zip(kept.boxes, ids):
            seen.setdefault(det_row[0] < 150, set()).add(int(track_id))
    assert len(seen[True]) == 1 and len(seen[False]) == 1
    assert seen[True] != seen[False]
    assert min(seen[True] | seen[False]) == 1  # SORT ids start at 1 on a fresh tracker


def test_new_tracker_restarts_ids():
    for _ in range(2):
        tracker = PersonTracker(min_hits=1)
        _, ids = tracker.update(person(10))
        assert ids.tolist() == [1]


def test_empty_frame_returns_empty_and_ages_tracks():
    tracker = PersonTracker(max_age=1, min_hits=1)
    tracker.update(person(10))
    kept, ids = tracker.update(Detections())
    assert len(kept) == 0 and len(ids) == 0
    tracker.update(Detections())
    assert len(tracker.sort.trackers) == 0  # dropped after max_age frames without detections


def test_min_hits_delays_confirmation_after_the_first_frames():
    tracker = PersonTracker(min_hits=3)
    for frame in range(4):
        tracker.update(person(10 + frame))  # existing track, warm-up frames pass
    _, ids = tracker.update(Detections.concat([person(14), person(400)]))
    assert len(ids) == 1  # the new person at x=400 is not confirmed yet


def test_degenerate_boxes_are_ignored_and_do_not_break_sort():
    tracker = PersonTracker(min_hits=1)
    zero_height = np.array([[50, 20, 90, 20, 0.9, 0]], dtype=np.float32)
    inverted = np.array([[50, 20, 40, 80, 0.9, 0]], dtype=np.float32)
    not_finite = np.array([[np.nan, 20, 90, 80, 0.9, 0]], dtype=np.float32)
    bad = Detections(np.concatenate([zero_height, inverted, not_finite]), np.ones((3, 17, 3), dtype=np.float32))
    with np.errstate(all="raise"):  # a division by zero inside SORT would raise here
        kept, ids = tracker.update(Detections.concat([bad, person(10)]))
    assert len(kept) == 1 and ids.tolist() == [1]
    assert len(tracker.sort.trackers) == 1
    kept, ids = tracker.update(bad)  # only invalid boxes: behaves like an empty frame
    assert len(kept) == 0 and len(ids) == 0
