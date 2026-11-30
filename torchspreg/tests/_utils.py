"""Shared test helpers (device availability, example data)."""

import os
from pathlib import Path

import libpysal
import pytest
import scipy
import torch
from filelock import FileLock
from libpysal.examples.base import get_data_home
from packaging.version import Version


def _mps_ok() -> bool:
    # GitHub macOS runners report MPS as available without a usable device
    # (a probe can pass and a later kernel hang the GPU, #161): MPS is tested
    # locally only. Elsewhere, probe with a real allocation.
    if os.environ.get("GITHUB_ACTIONS") == "true":
        return False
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


def example_path(example: str, filename: str) -> str:
    """Path of ``filename`` in libpysal's remote ``example``.

    On CI (``CI`` set) the workflow's "fetch example data" step downloads the
    examples before the tests: missing data fails, never skips (a skip would
    hide the parity tests). Locally it is downloaded if needed, else skipped.

    ``libpysal.examples.get_path`` returns None (libpysal 4.15.0) for a remote
    example that is not downloaded yet. A file lock in libpysal's data
    directory serializes the download across pytest-xdist workers (a worker
    that read the files while another unpacked them got broken geometries;
    libpysal's ``downloaded()`` only checks that the directory exists). The
    lock times out after 300 s, since libpysal's request has no timeout.
    libpysal raises SystemExit when the request fails.
    """
    if os.environ.get("CI"):
        path = libpysal.examples.get_path(filename)
        if path is None:
            pytest.fail(
                f"example data missing on CI ({example}): the 'fetch example "
                "data' step must run first"
            )
        return path
    path, error = None, None
    try:
        home = Path(get_data_home())
        home.mkdir(parents=True, exist_ok=True)
        with FileLock(home / f".{example}.lock", timeout=300):
            path = libpysal.examples.get_path(filename)
            if path is None:
                libpysal.examples.load_example(example)
                path = libpysal.examples.get_path(filename)
    except (Exception, SystemExit) as e:  # noqa: BLE001
        error = e
    if path is None:
        pytest.skip(f"{example} example not available ({error!r})")
    return path


def ncovr_path() -> str:
    """libpysal's NCOVR ``NAT.shp`` (see :func:`example_path`)."""
    return example_path("NCOVR", "NAT.shp")


#: scipy.optimize returns the objective value as numpy.float64 from scipy 1.18
#: (a Python float before). spreg's Probit calls ``.item()`` on fmin_bfgs /
#: fmin_ncg's value (AttributeError before 1.18), and NSLX's ``sig2`` is a float.
SCIPY_OPTIM_FLOAT64 = Version(scipy.__version__) >= Version("1.18")
needs_scipy_optim_float64 = pytest.mark.skipif(
    not SCIPY_OPTIM_FLOAT64,
    reason="spreg reference needs scipy >= 1.18 (optimizer value as numpy.float64)",
)

#: spreg Probit's ``optim`` values, the scipy ones gated as above
PROBIT_OPTIMS = [
    "newton",
    pytest.param("bfgs", marks=needs_scipy_optim_float64),
    pytest.param("ncg", marks=needs_scipy_optim_float64),
]
