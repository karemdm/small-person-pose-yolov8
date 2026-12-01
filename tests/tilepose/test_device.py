import pytest
import torch

from tilepose.device import resolve_device


def test_auto_follows_cuda_availability(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 3)
    assert resolve_device("auto") == "cuda:0"
    assert resolve_device(None) == "cuda:0"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_device("auto") == "cpu"
    assert resolve_device(" AUTO ") == "cpu"


def test_cpu_always_works(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_device("cpu") == "cpu"


@pytest.mark.parametrize("value,expected", [("0", "cuda:0"), ("1", "cuda:1"), ("cuda", "cuda:0"), ("cuda:2", "cuda:2")])
def test_gpu_spellings(monkeypatch, value, expected):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 3)
    assert resolve_device(value) == expected


@pytest.mark.parametrize("value", ["1", "cuda:1", "7"])
def test_gpu_index_beyond_the_installed_devices_is_an_error(monkeypatch, value):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    with pytest.raises(ValueError, match="does not exist"):
        resolve_device(value)


def test_gpu_requested_without_cuda_is_an_error(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="CUDA is not available"):
        resolve_device("cuda:0")
    with pytest.raises(ValueError):
        resolve_device("0")


@pytest.mark.parametrize("value", ["tpu", "cuda:x", "", "cuda:"])
def test_unknown_device(value):
    with pytest.raises(ValueError, match="unknown device"):
        resolve_device(value)
