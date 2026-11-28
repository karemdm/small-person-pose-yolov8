"""Sliding-window tile generation and batching helpers."""

from __future__ import annotations

from typing import Iterator, Sequence, TypeVar

import numpy as np

T = TypeVar("T")


def validate_tiling(window_size: int, overlap: float) -> None:
    """Check the sliding-window parameters.

    Args:
        window_size: Tile side in pixels (> 0).
        overlap: Fraction of the tile shared with its neighbour, in ``[0, 1)``.

    Raises:
        ValueError: If a value is out of range.
    """
    if window_size <= 0:
        raise ValueError(f"window size must be > 0, got {window_size}")
    if not 0 <= overlap < 1:
        raise ValueError(f"overlap must be in [0, 1), got {overlap}")


def axis_starts(length: int, window: int, overlap: float) -> list[int]:
    """Start positions of the tiles along one axis.

    The stride is ``max(floor(window * (1 - overlap)), 1)``. The last tile is moved back so that it ends
    exactly at the border (it overlaps its neighbour more instead of being a thin sliver).
    If ``length <= window`` a single tile at 0 is returned.

    Args:
        length: Frame size along the axis.
        window: Tile size.
        overlap: Fraction in ``[0, 1)``.

    Returns:
        Sorted list of start coordinates.
    """
    if length <= window:
        return [0]
    step = max(int(window * (1 - overlap) + 1e-9), 1)  # epsilon: 640 * (1 - 0.9) is 63.999...
    starts = list(range(0, length - window + 1, step))
    if starts[-1] + window < length:
        starts.append(length - window)
    return starts


def generate_tiles(height: int, width: int, window_size: int, overlap: float) -> list[tuple[int, int, int, int]]:
    """Tiles ``(x1, y1, x2, y2)`` that cover the whole frame, row by row.

    Args:
        height: Frame height.
        width: Frame width.
        window_size: Tile side in pixels.
        overlap: Fraction in ``[0, 1)``.

    Returns:
        Tiles of size ``min(window_size, frame side)``; none is clipped, so all lie inside the frame.

    Raises:
        ValueError: If the parameters are invalid.
    """
    validate_tiling(window_size, overlap)
    xs = axis_starts(width, window_size, overlap)
    ys = axis_starts(height, window_size, overlap)
    return [(x, y, min(x + window_size, width), min(y + window_size, height)) for y in ys for x in xs]


def crop_tiles(frame: np.ndarray, tiles: Sequence[tuple[int, int, int, int]]) -> list[np.ndarray]:
    """Cut the tiles out of a frame as contiguous arrays.

    Args:
        frame: Image ``(H, W, C)``.
        tiles: ``(x1, y1, x2, y2)`` rectangles inside the frame.

    Returns:
        One contiguous array per tile.
    """
    return [np.ascontiguousarray(frame[y1:y2, x1:x2]) for x1, y1, x2, y2 in tiles]


def chunked(items: Sequence[T], size: int) -> Iterator[Sequence[T]]:
    """Yield consecutive slices of at most ``size`` items.

    Args:
        items: Sequence to split.
        size: Maximum chunk length (> 0).

    Yields:
        Consecutive slices of ``items``.

    Raises:
        ValueError: If ``size`` is not positive.
    """
    if size <= 0:
        raise ValueError(f"chunk size must be > 0, got {size}")
    for start in range(0, len(items), size):
        yield items[start:start + size]
