"""Shared parameters and cached inputs for the asv benchmarks.

asv runs ``setup`` once per sample, not before every timed call. Operators,
inputs and log-determinants are built once per process and cached here; the
timed functions do not modify them. The exact-trace benchmarks reset the
operator's trace cache in ``setup`` (:func:`reset_trace_cache`) and time one
call per sample (``number = 1``), so every timed call recomputes.

Nothing here touches a GPU at import time: asv may fork worker processes from
one that has imported the benchmarks, and a process cannot fork safely once
Metal or CUDA is initialized.
"""

from __future__ import annotations

import functools
import itertools

import numpy as np
import torch
from asv_runner.benchmarks.mark import skip_for_params

KINDS = ["sparse", "raster"]
DEVICES = ["cpu", "mps", "cuda"]
SIDES = [100, 316, 1000]  # n = side**2: 10_000, 99_856, 1_000_000
CONTIGUITY = "rook"
RHO = 0.7
# a sparse LU of I - rho W (the "lu" log-determinant, the "direct" resolvent)
# runs on the CPU and is only timed up to n ~ 10^5
LU_MAX_SIDE = 316
SEED = 0
TIMEOUT = 600.0


def require_device(device: str) -> None:
    """Skip (``NotImplementedError``) when ``device`` is not available."""
    if device == "mps" and not torch.backends.mps.is_available():
        raise NotImplementedError("MPS is not available")
    if device == "cuda" and not torch.cuda.is_available():
        raise NotImplementedError("CUDA is not available")


def require_lu(device: str, side: int) -> None:
    """Skip sparse-LU work off the CPU (it always runs there) or above n ~ 10^5."""
    if device != "cpu":
        raise NotImplementedError("the sparse LU runs on the CPU only")
    if side > LU_MAX_SIDE:
        raise NotImplementedError(f"the sparse LU is timed up to side {LU_MAX_SIDE}")


def host_memory_only(cls):
    """Skip the class's ``peakmem_*`` benchmarks off the CPU.

    asv's ``peakmem`` reads the process's peak host resident set size, which
    does not count CUDA memory, so on a GPU it would report host memory as the
    run's memory (#241).
    """
    i = cls.param_names.index("device")
    off_cpu = [p for p in itertools.product(*cls.params) if p[i] != "cpu"]
    for name in dir(cls):
        if name.startswith("peakmem_"):
            setattr(cls, name, skip_for_params(off_cpu)(getattr(cls, name)))
    return cls


def dtype_for(device: str) -> torch.dtype:
    """float32 on MPS (no float64 there), float64 elsewhere."""
    return torch.float32 if device == "mps" else torch.float64


def sync(device: str) -> None:
    """Wait for queued device work, so a timer measures finished work."""
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


@functools.lru_cache(maxsize=2)
def operator(kind: str, device: str, side: int):
    """Row-standardized rook ``W`` on a full ``side x side`` grid."""
    from torchspreg import RasterWeights, SparseWeights

    require_device(device)
    dtype = dtype_for(device)
    raster = RasterWeights(
        np.ones((side, side), dtype=bool), CONTIGUITY, device=device, dtype=dtype
    )
    if kind == "raster":
        op = raster
    elif kind == "sparse":
        op = SparseWeights(raster.to_scipy(), device=device, dtype=dtype)
    else:
        raise ValueError(f"unknown operator kind {kind!r}")
    # the trace cache as built, before any trace is computed
    op._bench_pristine = dict(op._structure)
    return op


def reset_trace_cache(op) -> None:
    """Forget computed traces and diagonals, so the next access recomputes them."""
    op._structure = dict(op._bench_pristine)
    op.__dict__.pop("_dev", None)


@functools.lru_cache(maxsize=2)
def dense(device: str, n: int, cols: int) -> torch.Tensor:
    """A fixed standard-normal ``(n, cols)`` tensor on ``device``."""
    gen = torch.Generator(device="cpu").manual_seed(SEED)
    X = torch.randn(n, cols, generator=gen, dtype=torch.float64)
    return X.to(dtype_for(device)).to(device)


@functools.lru_cache(maxsize=2)
def logdet(kind: str, method: str, device: str, side: int):
    """A log-determinant with its setup (series moments) done."""
    from torchspreg import make_logdet

    return make_logdet(operator(kind, device, side), method)
