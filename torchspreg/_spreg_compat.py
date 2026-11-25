"""Glue to spreg's input checks and summary output.

The facades reuse spreg's own helpers so that names, attribute types and the
printed summary are identical to ``spreg``. Several are private spreg functions.
They are listed in :data:`REUSED` and resolved lazily, so a helper that spreg
renames or removes breaks only the facades that use it (and the named test
``test_facade.py::test_spreg_helper_drift``), not ``import torchspreg``. CI
runs against the latest spreg release and spreg ``main``.

Helpers whose spreg version would densify or require a libpysal ``W`` are
vendored instead (:data:`VENDORED`).
"""

from __future__ import annotations

import contextlib
import importlib
import io

import spreg.diagnostics as DIAG  # noqa: N812
import spreg.user_output as USER  # noqa: N812
from spreg.utils import RegressionPropsVM, RegressionPropsY, set_warn

__all__ = [
    "DIAG",
    "REUSED",
    "SUPPORTED_METHODS",
    "USER",
    "VENDORED",
    "RegressionPropsVM",
    "RegressionPropsY",
    "check_method",
    "check_unsupported",
    "name_w",
    "quiet_output",
    "set_warn",
    "simple_impacts",
]

#: spreg helpers the facades call: name -> (module, parameters torchspreg passes).
#: The private (underscore) ones are resolved lazily through ``__getattr__``.
REUSED: dict[str, tuple[str, tuple[str, ...]]] = {
    "output": ("spreg.output", ("reg", "vm", "other_end", "robust", "latex")),
    "_nonspat_top": ("spreg.output", ("reg", "ml")),
    "_spat_pseudo_r2": ("spreg.output", ("reg",)),
    "_summary_impacts": (
        "spreg.output",
        ("reg", "w", "spat_impacts", "slx_lags", "slx_vars"),
    ),
    "pr2_aspatial": ("spreg.diagnostics_tsls", ("tslsreg",)),
    "pr2_spatial": ("spreg.diagnostics_tsls", ("tslsreg",)),
    "akaike": ("spreg.diagnostics", ("reg",)),
    "schwarz": ("spreg.diagnostics", ("reg",)),
    "set_warn": ("spreg.utils", ("reg", "warn")),
    "RegressionPropsY": ("spreg.utils", ()),
    "RegressionPropsVM": ("spreg.utils", ()),
    "check_arrays": ("spreg.user_output", ()),
    "check_y": ("spreg.user_output", ("y", "n", "name_y")),
    "check_endog": ("spreg.user_output", ("arrays", "names")),
    "check_constant": ("spreg.user_output", ("x", "name_x")),
    "check_numeric_bool": ("spreg.user_output", ("array",)),
    "check_robust": ("spreg.user_output", ("robust", "wk")),
    "check_spat_diag": ("spreg.user_output", ("spat_diag", "w", "robust", "slx_lags")),
    "set_robust": ("spreg.user_output", ("robust",)),
    "set_name_ds": ("spreg.user_output", ("name_ds",)),
    "set_name_y": ("spreg.user_output", ("name_y",)),
    "set_name_x": ("spreg.user_output", ("name_x", "x")),
    "set_name_yend": ("spreg.user_output", ("name_yend", "yend")),
    "set_name_q": ("spreg.user_output", ("name_q", "q")),
    "set_name_h": ("spreg.user_output", ("name_x", "name_q")),
    "set_name_yend_sp": ("spreg.user_output", ("name_y",)),
    "set_name_spatial_lags": ("spreg.user_output", ("names", "w_lags")),
    "set_name_q_sp": ("spreg.user_output", ("name_x", "w_lags", "name_q", "lag_q")),
    "set_name_w": ("spreg.user_output", ("name_w", "w")),
}

#: spreg helpers torchspreg replaces, and why.
VENDORED: dict[str, str] = {
    "spreg.user_output.check_weights": (
        "torchspreg.operators.as_operator: any weights (Graph, W, sparse, "
        "WeightsOperator) without building a libpysal W or densifying"
    ),
    "spreg.utils.RegressionProps_basic": (
        "SpregFacade._set_fit: arrays come back from the torch fit"
    ),
    "spreg.sputils.spmultiplier": (
        "simple_impacts: 'simple' impacts need only n, never the weights"
    ),
    "spreg.output._nonspat_top (ml=False)": (
        "OLS._nonspat_top: the F test from the Gram of [X, y] of the fit "
        "(diagnostics.f_stat), without another pass over the data"
    ),
    "spreg.output._nonspat_mid": (
        "OLS._nonspat_mid: condition number, Jarque-Bera, Breusch-Pagan, "
        "Koenker-Bassett and White from torchspreg.diagnostics on the device "
        "(spreg forms the n x k(k+1)/2 White products on the host)"
    ),
    "spreg.output._summary_vif": (
        "OLS._summary_vif: diagnostics.vif, one inverse instead of k regressions"
    ),
    "spreg.output._spat_diag_out (OLS)": (
        "OLS._spat_diag_out: LM tests and Moran's I from diagnostics_sp, "
        "matrix-free on any WeightsOperator (spreg's spDcache needs a libpysal W)"
    ),
    "spreg.user_output.flex_wx": (
        "OLS._slx: spatial lags of X through the WeightsOperator on the device"
    ),
    "spreg.robust.robust_vm (OLS)": (
        "ols._fit: the same sandwich from shifted columns [X - 1c', 1] summed "
        "over row blocks (float32-safe); HAC through KernelWeights.matmat"
    ),
}

SUPPORTED_METHODS = ("FULL", "LU", "ORD", "CHEB", "MC")

# sentinel so spreg's set_name_w (which tests ``w != None``) never compares a
# Graph or tensor elementwise
_HAS_W = object()


def __getattr__(name: str):
    """Resolve a private spreg helper from :data:`REUSED` on first use."""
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
    summary_impacts = __getattr__("_summary_impacts")
    return summary_impacts(reg, _NShim(n), spat_impacts, slx_lags, slx_vars)


def check_unsupported(slx_lags: int, regimes) -> None:
    """Reject spreg options torchspreg does not implement yet."""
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
