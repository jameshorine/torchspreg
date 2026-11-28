"""Glue to spreg's input checks and summary output.

The facades reuse spreg's own helpers so that names, attribute types and the
printed summary are identical to ``spreg``. Several are private spreg functions.
They are listed in :data:`REUSED` and resolved lazily, so a helper that spreg
renames or removes breaks only the facades that use it (and the named test
``test_facade.py::test_spreg_helper_drift``), not ``import torchspreg``. CI
runs against the latest spreg release and spreg ``main``.

Helpers whose spreg version would densify or require a libpysal ``W`` are
reimplemented instead and listed in :data:`REIMPLEMENTED` (spreg function:
how torchspreg does it); the impacts report, for example, comes from the
matrix-free :mod:`torchspreg.impacts`. No spreg code runs for these. Each
module lists its own in a ``_REIMPLEMENTED`` dict; :data:`REIMPLEMENTED`
merges them on first access.
"""

from __future__ import annotations

import contextlib
import importlib
import io
import pkgutil

import numpy as np
import spreg.diagnostics as DIAG  # noqa: N812
import spreg.user_output as USER  # noqa: N812
import torch
from spreg.utils import RegressionPropsVM, RegressionPropsY, iter_msg, set_warn

from . import impacts as I  # noqa: N812
from ._config import as_cpu64, to_device
from .models import comfac_test, spatial_lags

__all__ = [
    "DIAG",
    "REIMPLEMENTED",
    "REUSED",
    "SUPPORTED_METHODS",
    "USER",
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

#: spreg helpers the facades call: name -> (module, parameters torchspreg passes).
#: The private (underscore) ones are resolved lazily through ``__getattr__``.
REUSED: dict[str, tuple[str, tuple[str, ...]]] = {
    "output": ("spreg.output", ("reg", "vm", "other_end", "robust", "latex")),
    "_nonspat_top": ("spreg.output", ("reg", "ml")),
    "_spat_pseudo_r2": ("spreg.output", ("reg",)),
    "_summary_dwh": ("spreg.output", ("reg",)),
    "_summary_iteration": ("spreg.output", ("reg",)),
    "_probit_out": ("spreg.output", ("reg", "spat_diag")),
    "_nslx_out": ("spreg.output", ("reg", "section")),
    "_summary_impacts": (
        "spreg.output",
        ("reg", "w", "spat_impacts", "slx_lags", "slx_vars"),
    ),
    "pr2_aspatial": ("spreg.diagnostics_tsls", ("tslsreg",)),
    "pr2_spatial": ("spreg.diagnostics_tsls", ("tslsreg",)),
    "akaike": ("spreg.diagnostics", ("reg",)),
    "schwarz": ("spreg.diagnostics", ("reg",)),
    "set_warn": ("spreg.utils", ("reg", "warn")),
    "iter_msg": ("spreg.utils", ("iteration", "max_iter")),
    "RegressionPropsY": ("spreg.utils", ()),
    "RegressionPropsVM": ("spreg.utils", ()),
    "check_arrays": ("spreg.user_output", ()),
    "check_y": ("spreg.user_output", ("y", "n", "name_y")),
    "check_endog": ("spreg.user_output", ("arrays", "names")),
    "check_constant": ("spreg.user_output", ("x", "name_x", "just_rem")),
    "check_numeric_bool": ("spreg.user_output", ("array",)),
    "check_robust": ("spreg.user_output", ("robust", "wk")),
    "check_spat_diag": ("spreg.user_output", ("spat_diag", "w", "robust", "slx_lags")),
    "set_robust": ("spreg.user_output", ("robust",)),
    "set_name_ds": ("spreg.user_output", ("name_ds",)),
    "set_name_y": ("spreg.user_output", ("name_y",)),
    "set_name_x": ("spreg.user_output", ("name_x", "x", "constant")),
    "set_name_yend": ("spreg.user_output", ("name_yend", "yend")),
    "set_name_q": ("spreg.user_output", ("name_q", "q")),
    "set_name_h": ("spreg.user_output", ("name_x", "name_q")),
    "set_name_yend_sp": ("spreg.user_output", ("name_y",)),
    "set_name_spatial_lags": ("spreg.user_output", ("names", "w_lags", "slx_vars")),
    "set_name_q_sp": (
        "spreg.user_output",
        ("name_x", "w_lags", "name_q", "lag_q", "force_all"),
    ),
    "set_name_w": ("spreg.user_output", ("name_w", "w")),
    "_sp_effects": (
        "spreg.sputils",
        ("reg", "variables", "spmult", "slx_lags", "slx_vars"),
    ),
}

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
    """Resolve :data:`REIMPLEMENTED` or a private spreg helper on first use.

    :data:`REIMPLEMENTED` is built lazily because the modules it collects
    import this one.
    """
    if name == "REIMPLEMENTED":
        globals()[name] = collect_reimplemented()
        return globals()[name]
    if name.startswith("_") and name in REUSED:
        return getattr(importlib.import_module(REUSED[name][0]), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def quiet_output(**kwargs) -> None:
    """Call ``spreg.output.output`` without its stray diagnostic ``print``.

    ``out_part_top`` prints the class name of every non-OLS model (removed by
    the open spreg PR 220); the redirect absorbs it either way.
    """
    from spreg.output import output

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
