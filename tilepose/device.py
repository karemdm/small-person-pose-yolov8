"""Compute-device selection (CUDA when available, otherwise CPU)."""

from __future__ import annotations

import torch


def resolve_device(requested: str | None = "auto") -> str:
    """Turn the ``--device`` value into a device string understood by Ultralytics and PyTorch.

    Args:
        requested: ``"auto"`` or ``None`` (CUDA if available, else CPU), ``"cpu"``,
            ``"cuda"``, ``"cuda:N"`` or a bare GPU index such as ``"0"``.

    Returns:
        ``"cpu"`` or ``"cuda:N"``.

    Raises:
        ValueError: If the value is not recognised, or the requested CUDA device is not available.
    """
    value = "auto" if requested is None else str(requested).strip().lower()
    if value == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if value == "cpu":
        return "cpu"
    if value.isdigit():
        value = f"cuda:{value}"
    elif value == "cuda":
        value = "cuda:0"
    if value.startswith("cuda:") and value[5:].isdigit():
        if not torch.cuda.is_available():
            raise ValueError(f"device '{requested}' requested but CUDA is not available; use --device cpu")
        if int(value[5:]) >= torch.cuda.device_count():
            raise ValueError(f"device '{requested}' does not exist: {torch.cuda.device_count()} CUDA device(s) found")
        return value
    raise ValueError(f"unknown device '{requested}' (use auto, cpu, cuda or cuda:N)")
