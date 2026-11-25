"""Video input/output helpers: opening, frame range, FPS fallback, guaranteed release."""

from __future__ import annotations

import math
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

DEFAULT_FPS = 30.0


class VideoError(RuntimeError):
    """Raised when a video cannot be opened, written or read as requested."""


def resolve_fps(fps: float | None) -> float:
    """Return a usable FPS: the reported value, or 30 when it is missing, zero, negative or NaN.

    Args:
        fps: Value reported by the container.

    Returns:
        A positive FPS.
    """
    if fps is None or not math.isfinite(fps) or fps <= 0:
        return DEFAULT_FPS
    return float(fps)


def validate_frame_range(start_frame: int, max_frames: int | None) -> None:
    """Check the frame-range options.

    Args:
        start_frame: First frame to process (>= 0).
        max_frames: Number of frames to process (> 0) or ``None`` for all frames.

    Raises:
        ValueError: If a value is out of range.
    """
    if start_frame < 0:
        raise ValueError(f"start frame must be >= 0, got {start_frame}")
    if max_frames is not None and max_frames <= 0:
        raise ValueError(f"max frames must be > 0, got {max_frames}")


def check_output_path(source: str, output: str) -> None:
    """Refuse an output path that is the same file as the input.

    Args:
        source: Input video path.
        output: Output video path.

    Raises:
        ValueError: If both resolve to the same file.
    """
    if Path(source).resolve() == Path(output).resolve():
        raise ValueError("the output path must differ from the input video")


def iter_frames(cap: cv2.VideoCapture, start_frame: int = 0, max_frames: int | None = None) -> Iterator[np.ndarray]:
    """Yield the frames ``[start_frame, start_frame + max_frames)`` of an open capture.

    Stops at the end of the video; ``max_frames=None`` means until the end.

    Args:
        cap: Open capture.
        start_frame: Absolute index of the first frame.
        max_frames: Maximum number of frames to yield.

    Raises:
        VideoError: If ``start_frame`` is beyond the end of a video whose length is known.
    """
    validate_frame_range(start_frame, max_frames)
    if start_frame > 0:
        total = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if total and total > 0 and start_frame >= total:
            raise VideoError(f"start frame {start_frame} is beyond the end of the video ({int(total)} frames)")
        if not cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame):  # seeking unsupported: read and drop
            for _ in range(start_frame):
                if not cap.read()[0]:
                    return
    count = 0
    while max_frames is None or count < max_frames:
        ok, frame = cap.read()
        if not ok or frame is None:
            return
        yield frame
        count += 1


@contextmanager
def open_video(source: str, output: str | None = None) -> Iterator[tuple[cv2.VideoCapture, cv2.VideoWriter | None]]:
    """Open the input video and, optionally, an mp4v writer of the same size and FPS.

    Both are released when the block exits, also on errors.

    Args:
        source: Input video path.
        output: Output video path, or ``None`` for no writer. Parent folders are created.

    Yields:
        ``(capture, writer)``; ``writer`` is ``None`` when no output was requested.

    Raises:
        ValueError: If the output is the input file.
        VideoError: If the input cannot be opened, reports no frame size, or the output cannot be created.
    """
    if output is not None:
        check_output_path(source, output)
    cap = cv2.VideoCapture(source)
    writer = None
    try:
        if not cap.isOpened():
            raise VideoError(f"cannot open video: {source}")
        if output is not None:
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if width <= 0 or height <= 0:
                raise VideoError(f"video reports no frame size: {source}")
            Path(output).parent.mkdir(parents=True, exist_ok=True)
            writer = cv2.VideoWriter(output, cv2.VideoWriter_fourcc(*"mp4v"),
                                     resolve_fps(cap.get(cv2.CAP_PROP_FPS)), (width, height))
            if not writer.isOpened():
                raise VideoError(f"cannot open the output video for writing: {output}")
        yield cap, writer
    finally:
        if writer is not None:
            writer.release()
        cap.release()


def print_progress(done: int, total: int | None = None) -> None:
    """Print a one-line frame counter (overwritten in place)."""
    suffix = f"/{total}" if total else ""
    print(f"Processed frame: {done}{suffix}", end="\r", flush=True)
