"""Detector device resolution: None/auto must not fall through to the CPU."""

import pytest

torch = pytest.importorskip("torch")

from wakesurf_fall_detection.detector import resolve_device  # noqa: E402


def _set(monkeypatch, mps: bool, cuda: bool):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)


def test_explicit_device_passes_through(monkeypatch):
    _set(monkeypatch, True, True)
    assert resolve_device("cpu") == "cpu"
    assert resolve_device("cuda:1") == "cuda:1"


@pytest.mark.parametrize(
    "mps,cuda,want", [(True, True, "mps"), (False, True, "cuda"), (False, False, "cpu")]
)
@pytest.mark.parametrize("given", [None, "auto", ""])
def test_auto_prefers_mps_then_cuda_then_cpu(monkeypatch, mps, cuda, want, given):
    _set(monkeypatch, mps, cuda)
    assert resolve_device(given) == want
