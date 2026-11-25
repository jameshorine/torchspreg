"""Shared test helpers (device availability)."""

import pytest
import torch


def _mps_ok() -> bool:
    # GitHub macOS runners report MPS as available without a usable device,
    # so probe with a real allocation.
    if not torch.backends.mps.is_available():
        return False
    try:
        torch.ones(1, device="mps").sum().item()
        return True
    except Exception:  # pragma: no cover
        return False


HAS_MPS = _mps_ok()
HAS_CUDA = torch.cuda.is_available()

ACCEL = [
    pytest.param(
        "mps", marks=[pytest.mark.mps, pytest.mark.skipif(not HAS_MPS, reason="no MPS")]
    ),
    pytest.param(
        "cuda",
        marks=[pytest.mark.cuda, pytest.mark.skipif(not HAS_CUDA, reason="no CUDA")],
    ),
]
DEVICES = ["cpu", *ACCEL]


def device_dtype(device):
    """Default dtype per device without the MPS precision warning."""
    return torch.float32 if device == "mps" else torch.float64
