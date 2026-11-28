import argparse
import json

import numpy as np

from tilepose import stats
from tilepose.detections import Detections


def people(heights, confident):
    """Detections with one person per height; person i has ``confident[i]`` keypoints at confidence 0.9."""
    boxes = np.array([[10, 10, 30, 10 + h, 0.9, 0] for h in heights], dtype=np.float32)
    kpts = np.zeros((len(heights), 17, 3), dtype=np.float32)
    for i, n in enumerate(confident):
        kpts[i, :n, 2] = 0.9
        kpts[i, n:, 2] = 0.1
    return Detections(boxes, kpts)


def test_empty_frame():
    assert stats.frame_record(7, Detections()) == {"frame": 7, "people": 0, "small_people": 0, "with_pose": 0,
                                                   "small_with_pose": 0}


def test_small_versus_large_boundary():
    record = stats.frame_record(0, people([63.5, 64.0, 200], [0, 0, 0]))
    assert (record["people"], record["small_people"]) == (3, 1)


def test_keypoint_thresholds():
    record = stats.frame_record(0, people([100, 100, 100], [4, 5, 17]))
    assert record["with_pose"] == 2
    kpts = np.zeros((1, 17, 3), dtype=np.float32)
    kpts[0, :5, 2] = stats.POSE_KEYPOINT_CONF  # exactly the threshold counts
    assert stats.pose_mask(kpts).tolist() == [True]
    kpts[0, 4, 2] = stats.POSE_KEYPOINT_CONF - 0.01
    assert stats.pose_mask(kpts).tolist() == [False]


def test_small_with_pose_needs_both():
    record = stats.frame_record(3, people([30, 30, 100, 100], [6, 2, 6, 2]))
    assert record == {"frame": 3, "people": 4, "small_people": 2, "with_pose": 2, "small_with_pose": 1}


def test_box_record():
    assert stats.box_record(2, []) == {"frame": 2, "people": 0, "small_people": 0}
    assert stats.box_record(2, [(0, 0, 10, 20), (0, 0, 10, 100)]) == {"frame": 2, "people": 2, "small_people": 1}


def test_summary_math():
    records = [stats.frame_record(0, people([30], [6])), stats.frame_record(1, Detections()),
               stats.frame_record(2, people([30, 100, 100], [6, 6, 0]))]
    summary = stats.summarize(records, {"script": "x"}, 3.0)
    assert summary["frames"] == 3 and summary["seconds"] == 3.0 and summary["seconds_per_frame"] == 1.0
    assert summary["people"] == {"mean": 4 / 3, "max": 3}
    assert summary["small_people"] == {"mean": 2 / 3, "max": 1}
    assert summary["with_pose"] == {"mean": 1.0, "max": 2}
    assert summary["small_with_pose"] == {"mean": 2 / 3, "max": 1}
    assert summary["settings"] == {"script": "x"} and "track_ids_seen" not in summary


def test_summary_without_frames_and_with_tracks():
    summary = stats.summarize([], {}, 0.5, track_ids_seen=4)
    assert summary["frames"] == 0 and summary["seconds_per_frame"] == 0.0 and summary["track_ids_seen"] == 4
    assert "people" not in summary


def test_summary_of_box_records_has_only_box_counts():
    summary = stats.summarize([stats.box_record(0, [(0, 0, 5, 5)])], {}, 1.0)
    assert "small_people" in summary and "with_pose" not in summary


def test_settings_are_json_safe():
    args = argparse.Namespace(source="a.mp4", conf=0.3, max_frames=None, flag=True, odd=("a", 1))
    settings = stats.settings_from_args("tool", args)
    assert settings["script"] == "tool" and settings["args"]["odd"] == "('a', 1)"
    json.dumps(settings)


def test_settings_keep_only_file_names():
    args = argparse.Namespace(source=r"C:\Users\me\clip.mp4", output="/home/me/out/o.mp4", stats=None,
                              weights="w/yolov8n-pose.pt", window_size=640)
    saved = stats.settings_from_args("tool", args)["args"]
    assert saved == {"source": "clip.mp4", "output": "o.mp4", "stats": None, "weights": "yolov8n-pose.pt",
                     "window_size": 640}


def test_write_stats_creates_folders(tmp_path):
    path = tmp_path / "sub" / "s.json"
    stats.write_stats(str(path), {"frames": 1}, [{"frame": 0, "people": 1}])
    assert json.loads(path.read_text()) == {"summary": {"frames": 1}, "frames": [{"frame": 0, "people": 1}]}
