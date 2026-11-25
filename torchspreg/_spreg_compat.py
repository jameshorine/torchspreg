"""Glue to spreg's input checks and summary output.

The facades reuse spreg's own helpers so that names, attribute types and the
printed summary are identical to ``spreg``. These are partly private spreg
functions; CI runs against spreg ``main`` to catch drift.
"""

from __future__ import annotations

import contextlib
import io

import spreg.diagnostics as DIAG  # noqa: N812
import spreg.user_output as USER  # noqa: N812
from spreg.output import _nonspat_top, _spat_pseudo_r2, _summary_impacts, output
from spreg.utils import RegressionPropsVM, RegressionPropsY, set_warn

__all__ = [
    "DIAG",
    "USER",
    "RegressionPropsVM",
    "RegressionPropsY",
    "set_warn",
    "quiet_output",
    "simple_impacts",
    "check_unsupported",
    "SUPPORTED_METHODS",
    "_nonspat_top",
    "_spat_pseudo_r2",
]

SUPPORTED_METHODS = ("FULL", "LU", "ORD", "CHEB", "MC")

# sentinel so spreg's set_name_w (which tests ``w != None``) never compares a
# Graph or tensor elementwise
_HAS_W = object()


def quiet_output(**kwargs) -> None:
    """Call ``spreg.output.output`` without its stray diagnostic ``print``."""
    with contextlib.redirect_stdout(io.StringIO()):
        output(**kwargs)


class _NShim:
    """The only attribute of ``w`` that spreg's 'simple' impacts read."""

    def __init__(self, n: int):
        self.n = n


def simple_impacts(reg, n: int, spat_impacts, slx_lags: int, slx_vars):
    """Compute spreg's 'simple' impacts without touching the weights."""
    methods = [spat_impacts] if isinstance(spat_impacts, str) else list(spat_impacts)
    methods = [m.lower() for m in methods]
    if any(m != "simple" for m in methods):
        raise NotImplementedError(
            "torchspreg v0.1 supports spat_impacts='simple' or None. "
            "'full', 'power' and 'all' are planned (matrix-free); use "
            "spreg.ML_Lag for them in the meantime."
        )
    return _summary_impacts(reg, _NShim(n), spat_impacts, slx_lags, slx_vars)


def check_unsupported(slx_lags: int, regimes) -> None:
    if slx_lags:
        raise NotImplementedError(
            "slx_lags > 0 (spatial Durbin / SLX-error) is not supported in "
            "torchspreg v0.1; use spreg for these models."
        )
    if regimes is not None:
        raise NotImplementedError(
            "regimes are not supported in torchspreg v0.1; use spreg."
        )


def check_method(method: str) -> str:
    m = method.upper()
    if m not in SUPPORTED_METHODS:
        raise ValueError(
            f"{method!r} is an unsupported method; expected one of "
            f"{[s.lower() for s in SUPPORTED_METHODS]}"
        )
    return m


def name_w(name, _w) -> str:
    return USER.set_name_w(name, _HAS_W)
