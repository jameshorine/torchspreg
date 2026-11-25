"""Device and dtype policy.

Only work that scales with ``n`` (spatial lags, residuals, trace probes) runs on
the requested device. Everything of size ``k x k`` or scalar (Gram matrices, the
optimizer, log-determinant coefficients, information matrices) runs on the CPU
in float64. Apple MPS has no float64, so on MPS the n-length work is float32.
"""

from __future__ import annotations

import warnings

import numpy as np
import torch

__all__ = [
    "PrecisionWarning",
    "resolve_device_dtype",
    "as_cpu64",
    "to_cpu64",
    "to_device",
]

CPU64 = {"device": "cpu", "dtype": torch.float64}


class PrecisionWarning(UserWarning):
    """Computation runs in reduced (float32) precision."""


def resolve_device_dtype(
    device: str | torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> tuple[torch.device, torch.dtype]:
    """Resolve the device and floating dtype used for n-length work.

    Parameters
    ----------
    device : str, torch.device, or None
        Target device. ``None`` means CPU.
    dtype : torch.dtype or None
        Floating dtype. ``None`` means float64, except on MPS (float32).

    Returns
    -------
    tuple of (torch.device, torch.dtype)

    Raises
    ------
    TypeError
        If float64 is requested on MPS, or ``dtype`` is not a floating type.
    """
    device = torch.device("cpu") if device is None else torch.device(device)
    if dtype is not None and not dtype.is_floating_point:
        raise TypeError(f"dtype must be a floating point type, got {dtype}")
    if device.type == "mps":
        if dtype is None:
            warnings.warn(
                "Apple MPS does not support float64; n-length computations run in "
                "float32. Scalar and k x k algebra still uses float64 on the CPU.",
                PrecisionWarning,
                stacklevel=3,
            )
            dtype = torch.float32
        elif dtype == torch.float64:
            raise TypeError(
                "Apple MPS does not support float64. Use dtype=torch.float32 or "
                "device='cpu'."
            )
    elif dtype is None:
        dtype = torch.float64
    return device, dtype


def to_cpu64(t: torch.Tensor) -> torch.Tensor:
    """Move to the CPU, then cast to float64 (differentiable).

    The order matters: MPS cannot hold float64, so casting must happen after
    the tensor leaves the device.
    """
    return t.to("cpu").to(torch.float64)


def to_device(
    t: torch.Tensor, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """Cast on the CPU, then move to ``device`` (differentiable)."""
    if t.device.type != "cpu" and device.type == "cpu":
        return t.to("cpu").to(dtype)
    return t.to(dtype).to(device)


def as_cpu64(t: torch.Tensor) -> np.ndarray:
    """Detach a tensor and return it as a float64 NumPy array."""
    return to_cpu64(t.detach()).numpy()
