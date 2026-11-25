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
from spreg.output import _nonspat_top, _spat_pseudo_r2, output
from spreg.utils import RegressionPropsVM, RegressionPropsY, set_warn

from . import impacts as I  # noqa: N812

__all__ = [
    "DIAG",
    "USER",
    "RegressionPropsVM",
    "RegressionPropsY",
    "set_warn",
    "quiet_output",
    "summary_impacts",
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


def _impact_selection(reg, slx_lags: int, slx_vars) -> np.ndarray:
    """Matrix ``S`` with ``S @ betas = (beta_x, theta.ravel(), rho)``.

    ``theta`` has one row per lag and zeros for the regressors ``slx_vars``
    leaves unlagged, following ``spreg.sputils._sp_effects``.
    """
    vt = reg.output["var_type"].to_numpy()
    xi, wi = np.flatnonzero(vt == "x"), np.flatnonzero(vt == "wx")
    k = xi.size
    lagged = np.flatnonzero(slx_vars) if isinstance(slx_vars, list) else np.arange(k)
    S = np.zeros((k * (slx_lags + 1) + 1, vt.size))
    S[np.arange(k), xi] = 1.0
    for j in range(slx_lags):
        cols = wi[j * lagged.size : (j + 1) * lagged.size]
        S[k * (j + 1) + lagged, cols] = 1.0
    S[-1, np.flatnonzero(vt == "rho")] = 1.0
    return S


def summary_impacts(reg, op, spat_impacts, slx_lags=0, slx_vars="All", **kw):
    """spreg's impacts report (``spreg.output._summary_impacts``), matrix-free.

    Returns ``(sp_multipliers, text, impacts)``: spreg's dictionary of
    ``(adi, aii, ati)`` by method, the summary text, and a dictionary of
    :class:`torchspreg.impacts.Impacts` by method. ``kw`` is passed to
    :func:`torchspreg.impacts.spatial_impacts` (``durbin``, ``draws``,
    ``series``, ``how``, ``logdet``, ...).
    """
    methods = [spat_impacts] if isinstance(spat_impacts, str) else spat_impacts
    methods = [m.lower() for m in methods]
    text = "\nSPATIAL %s MODEL IMPACTS\n" % ("DURBIN" if slx_lags else "LAG")
    if abs(reg.rho) >= 1:
        text += (
            "Omitted since spatial autoregressive parameter is outside the "
            "boundary (-1, 1).\n"
        )
        return None, text, {}
    if "all" in methods:
        methods = ["simple", "full", "power"]
    S = _impact_selection(reg, slx_lags, slx_vars)
    params = S @ np.asarray(reg.betas, dtype=np.float64).ravel()
    k = (S.shape[0] - 1) // (slx_lags + 1)
    names = list(reg.output.loc[reg.output["var_type"] == "x", "var_names"])
    kw.setdefault("_backend_cache", {})  # eigenvalues or moments shared by methods
    if kw.get("draws"):
        kw["cov"] = S @ np.asarray(reg.vm, dtype=np.float64) @ S.T
    sp_multipliers, impacts = {}, {}
    for m in methods:
        if m not in I.METHODS:
            text += "Method '" + m + "' not supported for spatial impacts.\n"
            m = "simple"
        imp = I.spatial_impacts(
            op,
            params[-1],
            params[:k],
            params[k:-1].reshape(slx_lags, k),
            method=m,
            names=names,
            **kw,
        )
        mult = imp.multipliers
        text += mult.warn
        sp_multipliers[m] = (mult.adi, mult.aii, mult.ati)
        impacts[m] = imp
        text += "Impacts computed using the '" + m + "' method.\n"
        text += "            Variable         Direct        Indirect          Total\n"
        for i, name in enumerate(names):
            text += (
                f"{name:>20}   {imp.direct[i]:12.4f}    "
                f"{imp.indirect[i]:12.4f}    {imp.total[i]:12.4f}\n"
            )
    return sp_multipliers, text, impacts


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
