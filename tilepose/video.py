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


def check_start_frame(cap: cv2.VideoCapture, start_frame: int) -> None:
    """Refuse a start frame at or past the end of a video whose length is known.

    Args:
        cap: Open capture.
        start_frame: Absolute index of the first frame to process.

    Raises:
        VideoError: If ``start_frame`` is beyond the end of the video.
    """
    if start_frame > 0:
        total = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if total and total > 0 and start_frame >= total:
            raise VideoError(f"start frame {start_frame} is beyond the end of the video ({int(total)} frames)")


def iter_frames(cap: cv2.VideoCapture, start_frame: int = 0, max_frames: int | None = None) -> Iterator[np.ndarray]:
    """Yield the frames ``[start_frame, start_frame + max_frames)`` of an open capture.

    Stops at the end of the video; ``max_frames=None`` means until the end.

    Args:
        cap: Open capture.
        start_frame: Absolute index of the first frame.
        max_frames: Maximum number of frames to yield.

    Yields:
        BGR frames.

    Raises:
        VideoError: If ``start_frame`` is beyond the end of a video whose length is known.
    """
    validate_frame_range(start_frame, max_frames)
    check_start_frame(cap, start_frame)
    if start_frame > 0 and not cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame):  # seeking unsupported: read and drop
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


class FrameWriter:
    """mp4v video writer that is created on the first frame, using that frame's real size.

    The size comes from the decoded frame, not from the container properties, so frames of a rotated
    video are not dropped. Nothing is created on disk if no frame is written.

    Args:
        output: Output video path (parent folders are created on the first frame).
        fps: Frames per second of the output.
    """

    def __init__(self, output: str, fps: float):
        self.output = output
        self.fps = fps
        self.writer: cv2.VideoWriter | None = None

    @property
    def frames_opened(self) -> bool:
        """Whether the first frame has been written.

        Returns:
            True once the output file has been opened.
        """
        return self.writer is not None

    def write(self, frame: np.ndarray) -> None:
        """Write one BGR frame; the first call opens the file.

        Args:
            frame: BGR frame.

        Raises:
            VideoError: If the output cannot be opened for writing.
        """
        if self.writer is None:
            height, width = frame.shape[:2]
            Path(self.output).parent.mkdir(parents=True, exist_ok=True)
            writer = cv2.VideoWriter(self.output, cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (width, height))
            if not writer.isOpened():
                raise VideoError(f"cannot open the output video for writing: {self.output}")
            self.writer = writer
        self.writer.write(frame)

    def release(self) -> None:
        """Close the file if it was opened."""
        if self.writer is not None:
            self.writer.release()


@contextmanager
def open_video(source: str, output: str | None = None,
               start_frame: int = 0) -> Iterator[tuple[cv2.VideoCapture, FrameWriter | None]]:
    """Open the input video and, optionally, a lazy mp4v writer with the same FPS.

    Both are released when the block exits, also on errors.

    Args:
        source: Input video path.
        output: Output video path, or ``None`` for no writer.
        start_frame: First frame that will be processed; checked against the video length before any
            output is created.

    Yields:
        ``(capture, writer)``; ``writer`` is ``None`` when no output was requested.

    Raises:
        ValueError: If the output is the input file.
        VideoError: If the input cannot be opened, ``start_frame`` is past its end, or no frame was
            written to a requested output (an empty video is never left behind).
    """
    if output is not None:
        check_output_path(source, output)
    cap = cv2.VideoCapture(source)
    writer = None
    try:
        if not cap.isOpened():
            raise VideoError(f"cannot open video: {source}")
        check_start_frame(cap, start_frame)
        if output is not None:
            writer = FrameWriter(output, resolve_fps(cap.get(cv2.CAP_PROP_FPS)))
        yield cap, writer
        if writer is not None and not writer.frames_opened:
            raise VideoError("no frames were read (is --start-frame past the end of the video?); no output written")
    finally:
        if writer is not None:
            writer.release()
        cap.release()


def print_progress(done: int, total: int | None = None) -> None:
    """Print a one-line frame counter (overwritten in place).

    Args:
        done: Frames processed so far.
        total: Frames expected, or ``None`` if unknown.
    """
    suffix = f"/{total}" if total else ""
    print(f"Processed frame: {done}{suffix}", end="\r", flush=True)
