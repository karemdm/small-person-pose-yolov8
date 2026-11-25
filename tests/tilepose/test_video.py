import cv2
import numpy as np
import pytest

from tilepose import video


class FakeCap:
    """Capture stand-in that yields numbered frames."""

    def __init__(self, n_frames, total=None, can_seek=True):
        self.frames = [np.full((2, 2, 3), i, dtype=np.uint8) for i in range(n_frames)]
        self.pos = 0
        self.total = n_frames if total is None else total
        self.can_seek = can_seek

    def get(self, prop):
        return self.total if prop == cv2.CAP_PROP_FRAME_COUNT else 0

    def set(self, prop, value):
        if not self.can_seek:
            return False
        self.pos = int(value)
        return True

    def read(self):
        if self.pos >= len(self.frames):
            return False, None
        self.pos += 1
        return True, self.frames[self.pos - 1]


released = []


class ReleasingCapture:
    def __init__(self, path):
        pass

    def isOpened(self):
        return True

    def get(self, prop):
        return 64 if prop == cv2.CAP_PROP_FRAME_WIDTH else 48

    def release(self):
        released.append("cap")


class ReleasingWriter:
    sizes = []

    def __init__(self, path, fourcc, fps, size):
        self.sizes.append(size)

    def write(self, frame):
        pass

    def isOpened(self):
        return True

    def release(self):
        released.append("writer")


def ids(frames):
    return [int(f[0, 0, 0]) for f in frames]


@pytest.mark.parametrize("fps,expected", [(25.0, 25.0), (0, 30.0), (-1, 30.0), (float("nan"), 30.0),
                                          (None, 30.0), (float("inf"), 30.0), (59.94, 59.94)])
def test_resolve_fps(fps, expected):
    assert video.resolve_fps(fps) == expected


@pytest.mark.parametrize("start,max_frames", [(-1, None), (0, 0), (0, -3)])
def test_validate_frame_range_rejects(start, max_frames):
    with pytest.raises(ValueError):
        video.validate_frame_range(start, max_frames)


def test_validate_frame_range_accepts():
    video.validate_frame_range(0, None)
    video.validate_frame_range(500, 100)


def test_iter_frames_all_by_default():
    assert ids(video.iter_frames(FakeCap(5))) == [0, 1, 2, 3, 4]


def test_iter_frames_start_and_max():
    assert ids(video.iter_frames(FakeCap(10), 3, 4)) == [3, 4, 5, 6]


def test_iter_frames_max_larger_than_video_and_exact():
    assert ids(video.iter_frames(FakeCap(3), 0, 100)) == [0, 1, 2]
    assert ids(video.iter_frames(FakeCap(3), 0, 3)) == [0, 1, 2]


def test_iter_frames_does_not_read_past_max():
    cap = FakeCap(10)
    list(video.iter_frames(cap, 0, 2))
    assert cap.pos == 2  # the old loops read one frame too many


def test_iter_frames_start_beyond_end_is_an_error():
    with pytest.raises(video.VideoError, match="beyond the end"):
        list(video.iter_frames(FakeCap(3), 3))


def test_iter_frames_unknown_length_just_ends():
    assert ids(video.iter_frames(FakeCap(3, total=0), 5)) == []


def test_iter_frames_without_seek_reads_and_drops():
    assert ids(video.iter_frames(FakeCap(6, total=0, can_seek=False), 2, 2)) == [2, 3]
    assert ids(video.iter_frames(FakeCap(2, total=0, can_seek=False), 5)) == []


def test_check_output_path(tmp_path):
    src = tmp_path / "a.mp4"
    with pytest.raises(ValueError):
        video.check_output_path(str(src), str(tmp_path / "." / "a.mp4"))
    video.check_output_path(str(src), str(tmp_path / "b.mp4"))


def write_clip(path, n=6, size=(64, 48)):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, size)
    for i in range(n):
        writer.write(np.full((size[1], size[0], 3), i * 30, dtype=np.uint8))
    writer.release()
    return path


def test_open_video_roundtrip(tmp_path):
    src = write_clip(tmp_path / "in.mp4")
    out = tmp_path / "sub" / "dir" / "out.mp4"
    with video.open_video(str(src), str(out)) as (cap, writer):
        frames = list(video.iter_frames(cap, 2, 3))
        for f in frames:
            writer.write(f)
    assert len(frames) == 3 and frames[0].shape == (48, 64, 3)
    check = cv2.VideoCapture(str(out))
    assert int(check.get(cv2.CAP_PROP_FRAME_COUNT)) == 3
    check.release()


def test_open_video_without_output_has_no_writer(tmp_path):
    src = write_clip(tmp_path / "in.mp4")
    with video.open_video(str(src)) as (cap, writer):
        assert writer is None and cap.isOpened()


def test_open_video_unreadable_source(tmp_path):
    with pytest.raises(video.VideoError, match="cannot open video"):
        with video.open_video(str(tmp_path / "missing.mp4"), str(tmp_path / "o.mp4")):
            pass
    assert not (tmp_path / "o.mp4").exists()


def test_open_video_refuses_output_equal_input(tmp_path):
    src = write_clip(tmp_path / "in.mp4")
    before = src.stat().st_size
    with pytest.raises(ValueError):
        with video.open_video(str(src), str(src)):
            pass
    assert src.stat().st_size == before  # not overwritten


def test_open_video_releases_on_error(tmp_path, monkeypatch):
    released.clear()
    monkeypatch.setattr(video.cv2, "VideoCapture", ReleasingCapture)
    monkeypatch.setattr(video.cv2, "VideoWriter", ReleasingWriter)
    with pytest.raises(RuntimeError):
        with video.open_video("in.mp4", str(tmp_path / "o.mp4")) as (_, writer):
            writer.write(np.zeros((3, 3, 3), np.uint8))
            raise RuntimeError("boom")
    assert sorted(released) == ["cap", "writer"]


def test_writer_size_comes_from_the_first_frame_not_the_capture_properties(tmp_path, monkeypatch):
    released.clear()
    ReleasingWriter.sizes.clear()
    monkeypatch.setattr(video.cv2, "VideoCapture", ReleasingCapture)  # reports 64 x 48
    monkeypatch.setattr(video.cv2, "VideoWriter", ReleasingWriter)
    with video.open_video("in.mp4", str(tmp_path / "o.mp4")) as (_, writer):
        writer.write(np.zeros((64, 48, 3), np.uint8))  # a rotated frame: 48 wide, 64 high
    assert ReleasingWriter.sizes == [(48, 64)]


def test_start_frame_past_the_end_leaves_no_output_file(tmp_path):
    src = write_clip(tmp_path / "in.mp4", n=4)
    out = tmp_path / "sub" / "o.mp4"
    with pytest.raises(video.VideoError, match="beyond the end"):
        with video.open_video(str(src), str(out), start_frame=50):
            pass
    assert not out.exists() and not out.parent.exists()


def test_no_frame_read_raises_and_leaves_no_output_file(tmp_path):
    src = write_clip(tmp_path / "in.mp4", n=4)
    out = tmp_path / "o.mp4"
    with pytest.raises(video.VideoError, match="no frames"):
        with video.open_video(str(src), str(out)):
            pass  # the caller read nothing (for example an unknown length and a start past the end)
    assert not out.exists()


def test_print_progress(capsys):
    video.print_progress(3, 10)
    video.print_progress(4)
    out = capsys.readouterr().out
    assert "3/10" in out and "Processed frame: 4" in out
