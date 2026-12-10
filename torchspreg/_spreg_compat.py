"""Glue between the facades and spreg's conventions.

The facades follow spreg's names, attribute types and printed summary. Since
#82 no spreg code runs: the input checks and naming rules are in
:mod:`torchspreg._user`, the summary report and the statistics it prints are
in :mod:`torchspreg._output`, and the attribute mixins and warning helpers
are here. Each module lists the spreg helpers it replaces in a
``_REIMPLEMENTED`` dict (spreg function: how torchspreg does it);
:data:`REIMPLEMENTED` merges them on first access. :data:`REUSED` (spreg
helpers called at run time) is empty: spreg runs only when the user asks for
spreg's report (``set_summary_style("spreg")``, :mod:`torchspreg._style`).
"""

from __future__ import annotations

import importlib
import pkgutil
from itertools import compress

import numpy as np
import pandas as pd
import torch

from . import _output as O  # noqa: N812
from . import _style as STYLE  # noqa: N812
from . import _user as USER  # noqa: N812
from . import impacts as I  # noqa: N812
from ._config import as_cpu64, to_device
from .models import comfac_test, spatial_lags

__all__ = [
    "REIMPLEMENTED",
    "REUSED",
    "SUPPORTED_METHODS",
    "USER",
    "akaike",
    "pr2_aspatial",
    "pr2_spatial",
    "schwarz",
    "RegressionPropsVM",
    "RegressionPropsY",
    "check_method",
    "check_unsupported",
    "collect_reimplemented",
    "flex_wx",
    "iter_msg",
    "name_w",
    "quiet_output",
    "regime_impact_selection",
    "regime_spat_diag_out",
    "set_warn",
    "spat_diag_out",
    "summary_impacts",
]

#: spreg helpers called at run time: name -> (module, parameters). Empty
#: since #82; kept so code that reads it still works.
REUSED: dict[str, tuple[str, tuple[str, ...]]] = {}

# spreg's private report helpers under their spreg names
_nonspat_top = O.nonspat_top
_spat_pseudo_r2 = O.spat_pseudo_r2
_summary_dwh = O.summary_dwh
_summary_iteration = O.summary_iteration
_probit_out = O.probit_out
_nslx_out = O.nslx_out
akaike, schwarz = O.akaike, O.schwarz
pr2_aspatial, pr2_spatial = O.pr2_aspatial, O.pr2_spatial

#: spreg helpers this module reimplements: spreg name -> how torchspreg does
#: it. Collected into :data:`torchspreg._spreg_compat.REIMPLEMENTED`.
_REIMPLEMENTED: dict[str, str] = {
    "spreg.user_output.flex_wx": (
        "flex_wx: the spatial lags of x are built on the operator's device"
    ),
    "spreg.output._spat_diag_out": (
        "spat_diag_out: the ML common factor block without touching w"
    ),
    "spreg.output._summary_impacts": (
        "summary_impacts: spreg's impacts block from torchspreg.impacts "
        "(the weights stay an operator)"
    ),
    "spreg.output._summary_impacts (ML regimes)": (
        "regime_impact_selection + summary_impacts: spreg's selection of the "
        "regime coefficients, multipliers from torchspreg.impacts"
    ),
    "spreg.output._spat_diag_out (ML regimes)": (
        "regime_spat_diag_out: the common factor test on vm, without a W"
    ),
}

#: spreg helpers torchspreg replaces, and why: the ``_REIMPLEMENTED`` dicts of
#: all modules, merged on first access (see :func:`collect_reimplemented`).
REIMPLEMENTED: dict[str, str]

SUPPORTED_METHODS = ("FULL", "LU", "ORD", "CHEB", "MC")

# sentinel so spreg's set_name_w (which tests ``w != None``) never compares a
# Graph or tensor elementwise
_HAS_W = object()


def collect_reimplemented() -> dict[str, str]:
    """Merge the ``_REIMPLEMENTED`` dict of every torchspreg module.

    Each module lists the spreg helpers it replaces, so a new estimator edits
    only its own file. Raises ``ValueError`` if two modules claim one key.
    """
    import torchspreg

    merged: dict[str, str] = {}
    owner: dict[str, str] = {}
    for info in pkgutil.iter_modules(torchspreg.__path__):
        if info.name == "tests":
            continue
        name = f"torchspreg.{info.name}"
        entries = getattr(importlib.import_module(name), "_REIMPLEMENTED", {})
        for key, how in entries.items():
            if key in merged:
                raise ValueError(f"{key!r} is in both {owner[key]} and {name}")
            merged[key], owner[key] = how, name
    return merged


def __getattr__(name: str):
    """Build :data:`REIMPLEMENTED` on first use.

    It is built lazily because the modules it collects import this one.
    """
    if name == "REIMPLEMENTED":
        globals()[name] = collect_reimplemented()
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def quiet_output(**kwargs) -> None:
    """Build the summary report in the current style.

    :func:`torchspreg._output.output` by default; ``spreg.output.output``
    under ``set_summary_style("spreg")`` (:mod:`torchspreg._style`).
    """
    if STYLE.get_summary_style() == "spreg":
        STYLE.spreg_output(**kwargs)
    else:
        O.output(**kwargs)


def set_warn(reg, warn) -> None:
    """Append ``"Warning: <warn>"`` to ``reg.warning`` (spreg's ``set_warn``)."""
    if warn:
        try:
            reg.warning += "Warning: " + warn + "\n"
        except AttributeError:
            reg.warning = "Warning: " + warn + "\n"


def iter_msg(iteration, max_iter) -> str:
    """Why an iterative estimator stopped."""
    if iteration == max_iter:
        return "Maximum number of iterations reached."
    return "Convergence threshold (epsilon) reached."


def _cached(name: str, compute):
    """Property cached in ``self._cache`` and settable, as spreg's."""

    def fget(self):
        cache = self.__dict__.setdefault("_cache", {})
        if name not in cache:
            cache[name] = compute(self)
        return cache[name]

    def fset(self, val):
        self.__dict__.setdefault("_cache", {})[name] = val

    return property(fget, fset)


class RegressionPropsY:
    """``mean_y`` and ``std_y`` (``ddof=1``) of ``self.y``, cached."""

    mean_y = _cached("mean_y", lambda self: np.mean(self.y))
    std_y = _cached("std_y", lambda self: np.std(self.y, ddof=1))


class RegressionPropsVM:
    """``utu``, ``sig2n``, ``sig2n_k`` and ``vm = sig2 * xtxi``, cached."""

    utu = _cached("utu", lambda self: np.sum(self.u**2))
    sig2n = _cached("sig2n", lambda self: self.utu / self.n)
    sig2n_k = _cached("sig2n_k", lambda self: self.utu / (self.n - self.k))
    vm = _cached("vm", lambda self: np.dot(self.sig2, self.xtxi))


def _sp_effects(reg, variables, spmult, slx_lags=0, slx_vars="All"):
    """Total, direct and indirect effects from the scalar multipliers.

    spreg's ``sputils._sp_effects``: ``variables`` is the ``output`` rows of
    the ``x`` coefficients; SLX coefficients add to the total (indirect)
    effect.
    """
    idx = variables.index
    btot = spmult["ati"] * reg.betas[idx]
    bdir = spmult["adi"] * reg.betas[idx]
    if slx_lags <= 0:
        return btot, bdir, spmult["aii"] * reg.betas[idx]
    if reg.output.regime.nunique() > 1:
        btot_idx = pd.Series(btot.flatten(), index=idx)
        first = reg.output.regime.iloc[0]
        chunk = len(variables[variables["regime"] == first])
        for i in range(slx_lags):
            bmult = spmult["ati"] * reg.betas[idx + (i + 1) * chunk]
            btot_idx[idx] += bmult.flatten()
            btot = btot_idx.to_numpy().reshape(btot.shape)
    else:
        wx_idx = reg.output.query("var_type == 'wx'").index
        if hasattr(reg, "slx_vars") and isinstance(slx_vars, list):
            lagged = list(compress(idx, slx_vars))
        else:
            lagged = idx
        if "o" in reg.output["var_type"].values:
            xind = [h - 1 for h in lagged]
        else:
            xind = list(lagged)
        chunk = len(wx_idx) // slx_lags
        for i in range(slx_lags):
            cols = wx_idx[i * chunk : (i + 1) * chunk]
            btot[xind] = btot[xind] + spmult["ati"] * reg.betas[cols]
    return btot, bdir, btot - bdir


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


def regime_impact_selection(reg, slx_lags: int):
    """``S`` and names for the impacts of a pooled regimes model.

    spreg's ``_summary_impacts(..., regimes=True)``: the ``x`` coefficients
    other than the regime constants, and for lag ``j`` the coefficient
    ``j * m`` places further on, ``m`` being the number of those variables in
    the first regime (``_sp_effects``).
    """
    out = reg.output
    var = out[out["var_type"] == "x"]
    var = var[~var["var_names"].str.endswith("_CONSTANT")]
    idx = var.index.to_numpy()
    k = idx.size
    S = np.zeros((k * (slx_lags + 1) + 1, len(out)))
    S[np.arange(k), idx] = 1.0
    if slx_lags:
        chunk = int((var["regime"] == out["regime"].iloc[0]).sum())
        for j in range(slx_lags):
            S[k * (j + 1) + np.arange(k), idx + (j + 1) * chunk] = 1.0
    S[-1, np.flatnonzero(out["var_type"].to_numpy() == "rho")] = 1.0
    return S, list(var["var_names"])


def summary_impacts(
    reg,
    op,
    spat_impacts,
    slx_lags=0,
    slx_vars="All",
    *,
    selection=None,
    names=None,
    **kw,
):
    """spreg's impacts report (``spreg.output._summary_impacts``), matrix-free.

    Returns ``(sp_multipliers, text, impacts)``: spreg's dictionary of
    ``(adi, aii, ati)`` by method, the summary text, and a dictionary of
    :class:`torchspreg.impacts.Impacts` by method. ``selection`` and ``names``
    (from :func:`regime_impact_selection`) replace the coefficient selection.
    ``kw`` is passed to :func:`torchspreg.impacts.spatial_impacts`
    (``durbin``, ``draws``, ``series``, ``how``, ``logdet``, ...).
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
    S = _impact_selection(reg, slx_lags, slx_vars) if selection is None else selection
    params = S @ np.asarray(reg.betas, dtype=np.float64).ravel()
    k = (S.shape[0] - 1) // (slx_lags + 1)
    if names is None:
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


def check_unsupported(regimes) -> None:
    """Reject spreg options torchspreg does not implement yet."""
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


def regime_spat_diag_out(reg, slx_vars="All") -> str:
    """spreg's ML spatial-dependence block for a pooled regimes model.

    The common factor test pairs the ``x`` coefficients of every regime (then
    the global ones) with the regime ``wx`` coefficients, as spreg's
    ``_spat_diag_out``. spreg runs it for any ``slx_vars`` (and fails when
    some ``x`` are not lagged); here it is skipped then.
    """
    out = "\nDIAGNOSTICS FOR SPATIAL DEPENDENCE\n"
    out += "TEST                              DF         VALUE           PROB\n"
    if reg.slx_lags == 1 and not isinstance(slx_vars, list):
        o = reg.output
        iw = o.index[(o["var_type"] == "wx") & (o["regime"] != "_Global")].tolist()
        ix = []
        for m in o["regime"].unique():
            ix.extend(o.index[(o["regime"] == m) & (o["var_type"] == "x")].tolist())
        idx = ix + iw + o.index[o["var_type"] == "rho"].tolist()
        reg.cfh_test = comfac_test(
            reg.rho, reg.betas[ix], reg.betas[iw], reg.vm[np.ix_(idx, idx)]
        )
        stat, p = reg.cfh_test
        name = "Common Factor Hypothesis Test"
        out += f"{name:<27s}    {len(iw):2d}   {stat:12.3f}        {p:9.4f}\n"
    return out


def check_method(method: str) -> str:
    """Upper-case and validate an ML log-determinant method."""
    m = method.upper()
    if m not in SUPPORTED_METHODS:
        raise ValueError(
            f"{method!r} is an unsupported method; expected one of "
            f"{[s.lower() for s in SUPPORTED_METHODS]}"
        )
    return m


def name_w(name, w) -> str | None:
    """spreg's ``set_name_w`` without comparing ``w`` to ``None`` elementwise."""
    return USER.set_name_w(name, None if w is None else _HAS_W)
