"""Glue to spreg's input checks and summary output.

The facades reuse spreg's own helpers so that names, attribute types and the
printed summary are identical to ``spreg``. These are partly private spreg
functions; CI runs against spreg ``main`` to catch drift.
"""

from __future__ import annotations

import contextlib
import io

import numpy as np
import spreg.diagnostics as DIAG  # noqa: N812
import spreg.user_output as USER  # noqa: N812
import torch
from spreg.output import _nonspat_top, _spat_pseudo_r2, _summary_impacts, output
from spreg.utils import RegressionPropsVM, RegressionPropsY, set_warn

from ._config import as_cpu64, to_device
from .models import comfac_test, spatial_lags

__all__ = [
    "DIAG",
    "USER",
    "RegressionPropsVM",
    "RegressionPropsY",
    "set_warn",
    "quiet_output",
    "simple_impacts",
    "check_unsupported",
    "flex_wx",
    "spat_diag_out",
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


def check_unsupported(regimes) -> None:
    if regimes is not None:
        raise NotImplementedError("regimes are not supported in torchspreg; use spreg.")


def flex_wx(op, x_constant, name_x, slx_lags: int, slx_vars):
    """``spreg.user_output.flex_wx`` on the operator's device.

    Returns ``x_constant`` with the spatial lags of its non-constant columns
    appended, both as a tensor on ``op.device`` (for the fit) and as a float64
    array that keeps the original columns exact (spreg's ``x``), the extended
    names, and the number of lagged variables. As in spreg, ``slx_vars`` other
    than a list means "All".
    """
    x_constant = np.asarray(x_constant, dtype=np.float64)
    X = to_device(torch.from_numpy(x_constant), op.device, op.dtype)
    sel = slx_vars if isinstance(slx_vars, list) else "All"
    WX, names = spatial_lags(op, X[:, 1:], slx_lags, vars=sel, names=name_x[1:])
    bigx = np.hstack([x_constant, as_cpu64(WX)])
    return torch.cat([X, WX], dim=1), bigx, name_x + names, len(names) // slx_lags


def spat_diag_out(reg) -> str:
    """spreg's ML spatial-dependence block (``_spat_diag_out(..., 'yend', ml=True)``).

    Sets ``reg.cfh_test`` when ``slx_lags == 1`` and ``slx_vars`` is "All", as
    spreg; the test is k x k algebra on ``reg.vm``, so ``w`` is never touched.
    """
    out = "\nDIAGNOSTICS FOR SPATIAL DEPENDENCE\n"
    out += "TEST                              DF         VALUE           PROB\n"
    if reg.slx_lags == 1 and not isinstance(reg.slx_vars, list):
        vt = reg.output["var_type"]
        ix, iw, ir = (reg.output.index[vt == t].tolist() for t in ("x", "wx", "rho"))
        idx = ix + iw + ir
        reg.cfh_test = comfac_test(
            reg.rho, reg.betas[ix], reg.betas[iw], reg.vm[np.ix_(idx, idx)]
        )
        stat, p = reg.cfh_test
        name = "Common Factor Hypothesis Test"
        out += f"{name:<27s}    {len(iw):2d}   {stat:12.3f}        {p:9.4f}\n"
    return out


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
