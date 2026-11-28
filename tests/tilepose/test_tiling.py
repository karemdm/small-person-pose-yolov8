import numpy as np
import pytest

from tilepose import tiling


def covered(tiles, height, width):
    mask = np.zeros((height, width), bool)
    for x1, y1, x2, y2 in tiles:
        mask[y1:y2, x1:x2] = True
    return mask.all()


@pytest.mark.parametrize("height,width,window,overlap", [
    (1080, 1920, 640, 0.2), (1080, 1920, 640, 0.0), (1080, 1920, 640, 0.9),
    (100, 100, 64, 0.5), (641, 641, 640, 0.2), (1000, 37, 640, 0.3),
])
def test_tiles_cover_frame_and_stay_inside(height, width, window, overlap):
    tiles = tiling.generate_tiles(height, width, window, overlap)
    assert covered(tiles, height, width)
    for x1, y1, x2, y2 in tiles:
        assert 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height
        assert x2 - x1 == min(window, width) and y2 - y1 == min(window, height)


def test_last_tile_is_flush_with_borders():
    tiles = tiling.generate_tiles(1080, 1920, 640, 0.2)
    assert max(t[2] for t in tiles) == 1920
    assert max(t[3] for t in tiles) == 1080
    assert axis_ends(1920, 640, 0.2) == 1920


def axis_ends(length, window, overlap):
    starts = tiling.axis_starts(length, window, overlap)
    return starts[-1] + window


def test_known_starts_1920_640_overlap_02():
    # stride int(640 * 0.8) = 512
    assert tiling.axis_starts(1920, 640, 0.2) == [0, 512, 1024, 1280]


def test_exact_fit_has_no_extra_tile():
    assert tiling.axis_starts(1280, 640, 0.0) == [0, 640]


def test_overlap_zero_has_no_duplicates():
    tiles = tiling.generate_tiles(1280, 1280, 640, 0.0)
    assert len(tiles) == 4 and len(set(tiles)) == 4


def test_overlap_09_stride_is_positive_and_ordered():
    starts = tiling.axis_starts(1920, 640, 0.9)
    assert starts[1] - starts[0] == 64
    assert starts == sorted(set(starts))


def test_frame_smaller_than_window_gives_single_tile():
    assert tiling.generate_tiles(100, 200, 640, 0.2) == [(0, 0, 200, 100)]


@pytest.mark.parametrize("window", [1920, 2000, 5000])
@pytest.mark.parametrize("overlap", [0.0, 0.2, 0.9])
def test_window_at_least_the_longest_side_gives_one_full_frame_tile(window, overlap):
    assert tiling.generate_tiles(1080, 1920, window, overlap) == [(0, 0, 1920, 1080)]
    assert tiling.generate_tiles(1920, 1080, window, overlap) == [(0, 0, 1080, 1920)]


def test_window_below_the_longest_side_gives_several_tiles():
    assert len(tiling.generate_tiles(1080, 1920, 1919, 0.2)) > 1


def test_tiny_stride_never_zero():
    assert tiling.axis_starts(10, 2, 0.99) == list(range(0, 9))


@pytest.mark.parametrize("window,overlap", [(0, 0.2), (-5, 0.2), (640, 1.0), (640, -0.1), (640, 1.5)])
def test_invalid_parameters_raise(window, overlap):
    with pytest.raises(ValueError):
        tiling.generate_tiles(100, 100, window, overlap)


def test_crop_tiles_are_contiguous_and_correct():
    frame = np.arange(10 * 12 * 3, dtype=np.uint8).reshape(10, 12, 3)
    tiles = [(2, 1, 6, 5), (0, 0, 12, 10)]
    crops = tiling.crop_tiles(frame, tiles)
    assert crops[0].shape == (4, 4, 3) and crops[0].flags["C_CONTIGUOUS"]
    assert np.array_equal(crops[0], frame[1:5, 2:6])
    assert np.array_equal(crops[1], frame)


def test_chunked():
    assert [list(c) for c in tiling.chunked(list(range(5)), 2)] == [[0, 1], [2, 3], [4]]
    assert list(tiling.chunked([], 3)) == []
    with pytest.raises(ValueError):
        list(tiling.chunked([1], 0))
