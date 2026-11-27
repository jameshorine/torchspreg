"""Specification search with spreg's interface (``spreg.spsearch``).

Five strategies of Anselin, Serenini and Amaral (2024) choose among OLS, SLX,
the spatial lag (LAG), spatial error (ERROR), SARSAR, spatial Durbin (SDM),
SLX-Error and general nesting (GNS) models:

- :func:`stge_classic`: forward, LM tests on OLS, then the AK test of GM_Lag;
- :func:`stge_kb`: forward, Koley-Bera tests on OLS (OLS, LAG, SLX, SDM);
- :func:`stge_pre`: Koley-Bera pre-test for SLX, then as ``stge_classic``;
- :func:`gets_gns`: backward from the GNS model by z tests;
- :func:`gets_sdm`: hybrid from the SDM by z, common factor, AK and LM tests.

Labels, decisions and final models are spreg's. Every fit and test is the
torchspreg counterpart (:class:`~torchspreg.OLS`, :class:`~torchspreg.GM_Lag`,
:class:`~torchspreg.GMM_Error`, :class:`~torchspreg.diagnostics_sp.AKtest`), so
a search runs matrix-free at raster scale; only the decisions, on p-values,
run on the CPU.

References
----------
Anselin, L., Serenini, R. and Amaral, P. (2024). Spatial econometric model
specification search: another look. Working paper.

Florax, R. J. G. M., Folmer, H. and Rey, S. J. (2003). Specification searches
in spatial econometrics: the relevance of Hendry's methodology. *Regional
Science and Urban Economics* 33(5), 557-579.

Koley, M. and Bera, A. K. (2024). To use, or not to use the spatial Durbin
model? That is the question. *Spatial Economic Analysis* 19(1), 30-56.
"""

from __future__ import annotations

import textwrap

import numpy as np
import torch

from .diagnostics_sp import AKtest
from .error_sp_het import GMM_Error
from .ml_error import ML_Error
from .ml_lag import ML_Lag
from .ols import OLS
from .twosls_sp import GM_Lag

__all__ = ["gets_gns", "gets_sdm", "stge_classic", "stge_kb", "stge_pre"]

#: what spreg's bare ``except`` catches in practice: the hard bounds
#: (ValueError) and failed solves; not other torch errors (out of memory)
_FIT_ERRORS = (ValueError, np.linalg.LinAlgError, torch.linalg.LinAlgError)

_PARAMS = """\
y : array, shape (n, 1)
    Dependent variable.
x : array, shape (n, k)
    Explanatory variables, without the constant.
w : libpysal.graph.Graph, libpysal.weights.W, sparse matrix, or WeightsOperator
    Spatial weights (row-standardized).
w_lags : int
    Spatial lags of ``x`` used as instruments for ``W y``.
robust : {None, "white", "hac"}
    Unused, as in spreg, unless ``forward_robust``.
sig2n_k : bool
    Unused, as in spreg, unless ``forward_robust``.
name_y, name_x, name_w, name_ds : str or list, optional
    Names for the summaries.
latex : bool
    LaTeX summary tables.
p_value : float
    Significance level of every test.
finmod : bool
    Estimate and return the selected model.
mprint : bool
    Print the selected label and its summary.
estimator : {"gm", "ml"}
    ``"gm"`` (spreg): final models by GM/GMM. ``"ml"``: the LAG, SDM, ERROR
    and SLX-Error final models by :class:`~torchspreg.ML_Lag` and
    :class:`~torchspreg.ML_Error`; the search itself, SARSAR and GNS stay
    GM.
ml_kwargs : dict, optional
    Options for the ML classes, e.g. ``{"method": "cheb"}`` at large ``n``.
forward_robust : bool
    Pass ``robust`` and ``sig2n_k`` to OLS and GM_Lag (spreg ignores them).
device, dtype : optional
    Device and dtype of every fit.

Returns
-------
result : str
    Label of the selected model, as spreg prints it.
finreg : regression object or False
    Final model (``False`` without ``finmod``, for labels spreg does not
    estimate, or when its parameters are out of bounds)."""


def _doc(func):
    """Insert the shared parameters at the docstring's ``{params}`` line."""
    doc = func.__doc__
    if not doc:  # python -OO
        return func
    line = next(ln for ln in doc.splitlines() if ln.strip() == "{params}")
    indent = line[: len(line) - len(line.lstrip())]
    func.__doc__ = doc.replace(line, textwrap.indent(_PARAMS, indent))
    return func


class _Search:
    """Fits shared by the strategies, with spreg's arguments."""

    def __init__(
        self,
        y,
        x,
        w,
        w_lags,
        robust,
        sig2n_k,
        name_y,
        name_x,
        name_w,
        name_ds,
        latex,
        estimator,
        ml_kwargs,
        forward_robust,
        device,
        dtype,
    ):
        if estimator not in ("gm", "ml"):
            raise ValueError(f"estimator must be 'gm' or 'ml', got {estimator!r}")
        self.y, self.x, self.w, self.w_lags = y, x, w, w_lags
        self.k = np.shape(x)[1]
        self.names = dict(name_y=name_y, name_x=name_x)
        self.common = dict(
            name_w=name_w, name_ds=name_ds, latex=latex, device=device, dtype=dtype
        )
        self.robust = dict(robust=robust, sig2n_k=sig2n_k) if forward_robust else {}
        self.ml = estimator == "ml"
        self.ml_kwargs = ml_kwargs or {}

    def first(self, fit, *args):
        """First model; without both names, take them from it (as spreg)."""
        if self.names["name_y"] and self.names["name_x"]:
            return fit(*args)
        self.names = dict(name_y=None, name_x=None)
        model = fit(*args)
        self.names = dict(
            name_y=model.name_y, name_x=list(model.name_x[1 : self.k + 1])
        )
        return model

    def _kw(self):
        return self.names | self.common

    def ols(self, slx_lags=0):
        return OLS(
            self.y,
            self.x,
            w=self.w,
            slx_lags=slx_lags,
            spat_diag=True,
            **self.robust,
            **self._kw(),
        )

    def lag(self, slx_lags=0, final=False):
        if final and self.ml:
            return ML_Lag(
                self.y,
                self.x,
                self.w,
                slx_lags=slx_lags,
                **self._kw(),
                **self.ml_kwargs,
            )
        return GM_Lag(
            self.y,
            self.x,
            w=self.w,
            slx_lags=slx_lags,
            w_lags=self.w_lags,
            hard_bound=True,
            **self.robust,
            **self._kw(),
        )

    def error(self, slx_lags=0, final=False):
        if final and self.ml:
            return ML_Error(
                self.y,
                self.x,
                self.w,
                slx_lags=slx_lags,
                **self._kw(),
                **self.ml_kwargs,
            )
        return GMM_Error(
            self.y, self.x, w=self.w, slx_lags=slx_lags, hard_bound=True, **self._kw()
        )

    def combo(self, slx_lags=0):
        return GMM_Error(
            self.y,
            self.x,
            w=self.w,
            add_wy=True,
            slx_lags=slx_lags,
            w_lags=self.w_lags,
            hard_bound=True,
            **self._kw(),
        )

    def ak_p(self, model) -> float:
        """p-value of the general-case AK test (GM_Lag reports it already)."""
        ak = getattr(model, "ak_test", None)
        return ak[1] if ak is not None else AKtest(model, self.w, case="gen").p

    def final(self, model, refit):
        """``model`` reused as the final model, or refit by ML."""
        return refit() if self.ml else model

    def try_final(self, fit, slx_lags):
        """Final LAG, SDM, ERROR or SLX-Error model; None if a GM fit fails.

        ML has no bounds to report, so its errors (bad ``ml_kwargs``) propagate.
        """
        if self.ml:
            return fit(slx_lags, final=True)
        return _try(fit, slx_lags)


def _try(fit, *args):
    try:
        return fit(*args)
    except _FIT_ERRORS:
        return None


def _pvalues(model, k) -> np.ndarray:
    """p-values of the coefficients after the constant and ``x``."""
    return np.array(model.z_stat)[1 + k :, 1]


def _report(mprint, strategy, result, finreg):
    if mprint:
        print(f"Model selected by {strategy}: {result}")
        if finreg is not False:
            print(finreg.summary)


def _lm_branch(p, p_lag, p_error, p_rlag, p_rerror, lag_ak):
    """Shared LM decision tree of stge_classic and stge_pre.

    Returns the spreg label and the model kind (OLS, LAG, ERROR, SARSAR);
    ``lag_ak`` fits the lag model and returns its AK p-value (None if it fails).
    """
    if p_lag >= p and p_error >= p:
        return "OLS", "OLS"
    if p_lag < p and p_error >= p:
        return "LAG", "LAG"
    if p_lag >= p and p_error < p:
        return "ERROR", "ERROR"
    if p_rlag < p and p_rerror >= p:
        return "LAGr", "LAG"
    if p_rlag >= p and p_rerror < p:
        return "ERRORr", "ERROR"
    if p_rlag < p and p_rerror < p:
        ak = lag_ak()
        if ak is not None and ak <= p:
            return "SARSAR", "SARSAR"
        return ("LAG_BR", "LAG") if p_rlag <= p_rerror else ("ERROR_Br", "ERROR")
    return ("LAG_Nr", "LAG") if p_rlag <= p_rerror else ("ERROR_Nr", "ERROR")


def _lm_pvalues(ols):
    return ols.lm_lag[1], ols.lm_error[1], ols.rlm_lag[1], ols.rlm_error[1]


@_doc
def stge_classic(
    y,
    x,
    w,
    w_lags=2,
    robust=None,
    sig2n_k=True,
    name_y=False,
    name_x=False,
    name_w=False,
    name_ds=False,
    latex=False,
    p_value=0.01,
    finmod=True,
    mprint=True,
    *,
    estimator="gm",
    ml_kwargs=None,
    forward_robust=False,
    device=None,
    dtype=None,
):
    """Classic forward search from the LM tests of OLS (``spreg.stge_classic``).

    One significant LM test selects LAG or ERROR; with both, the robust tests
    decide (``LAGr``, ``ERRORr``); with both robust tests significant, a
    significant AK test of GM_Lag selects SARSAR, else the smaller robust
    p-value (``LAG_BR``, ``ERROR_Br``); with neither, the smaller robust
    p-value (``LAG_Nr``, ``ERROR_Nr``).

    Parameters
    ----------
    {params}

    Examples
    --------
    >>> import geopandas as gpd, libpysal
    >>> from libpysal.graph import Graph
    >>> from torchspreg.spsearch import stge_classic
    >>> gdf = gpd.read_file(libpysal.examples.get_path("columbus.shp"))
    >>> w = Graph.build_contiguity(gdf).transform("r")
    >>> y, x = gdf[["CRIME"]].to_numpy(), gdf[["INC", "HOVAL"]].to_numpy()
    >>> result, finreg = stge_classic(y, x, w, mprint=False)
    >>> result, type(finreg).__name__
    ('LAG', 'GM_Lag')
    """
    s = _Search(
        y, x, w, w_lags, robust, sig2n_k, name_y, name_x, name_w, name_ds, latex,
        estimator, ml_kwargs, forward_robust, device, dtype,
    )  # fmt: skip
    ols = s.first(s.ols)
    result, kind = _lm_branch(
        p_value, *_lm_pvalues(ols), lambda: _try(lambda: s.ak_p(s.lag()))
    )
    finreg = False
    if finmod:
        fits = {
            "LAG": (s.lag, 0, True, "GM LAG parameters outside bounds"),
            "ERROR": (s.error, 0, True, "GMM Error parameters outside bounds"),
            "SARSAR": (s.combo, 0, False, "SARSAR parameters outside bounds"),
        }
        finreg, result = _final(s, ols, kind, fits, result)
        _report(mprint, "STGE-Classic", result, finreg)
    return result, finreg


def _final(s, ols, kind, fits, result):
    """Final model of the forward searches, with spreg's exception suffix."""
    if kind not in fits:
        return ols, result
    fit, slx_lags, final, msg = fits[kind]
    model = s.try_final(fit, slx_lags) if final else _try(fit, slx_lags)
    if model is None:
        return False, f"{result} -- Exception: {msg}"
    return model, result


@_doc
def stge_kb(
    y,
    x,
    w,
    w_lags=2,
    robust=None,
    sig2n_k=True,
    name_y=False,
    name_x=False,
    name_w=False,
    name_ds=False,
    latex=False,
    p_value=0.01,
    finmod=True,
    mprint=True,
    *,
    estimator="gm",
    ml_kwargs=None,
    forward_robust=False,
    device=None,
    dtype=None,
):
    """Forward search from the Koley-Bera tests of OLS (``spreg.stge_kb``).

    A non-significant joint SDM test keeps OLS; otherwise the robust tests for
    ``W y`` and ``W X`` select SDM (both), LAG or SLX.

    Parameters
    ----------
    {params}

    Examples
    --------
    >>> import geopandas as gpd, libpysal
    >>> from libpysal.graph import Graph
    >>> from torchspreg.spsearch import stge_kb
    >>> gdf = gpd.read_file(libpysal.examples.get_path("columbus.shp"))
    >>> w = Graph.build_contiguity(gdf).transform("r")
    >>> y, x = gdf[["CRIME"]].to_numpy(), gdf[["INC", "HOVAL"]].to_numpy()
    >>> stge_kb(y, x, w, mprint=False)[0]
    'OLS'
    """
    s = _Search(
        y, x, w, w_lags, robust, sig2n_k, name_y, name_x, name_w, name_ds, latex,
        estimator, ml_kwargs, forward_robust, device, dtype,
    )  # fmt: skip
    p = p_value
    ols = s.first(s.ols)
    p_rlwx, p_rdury, p_spdur = ols.rlm_wx[1], ols.rlm_durlag[1], ols.lm_spdurbin[1]
    if p_spdur > p:
        result = "OLS"
    elif p_rlwx < p and p_rdury < p:
        result = "SDM"
    elif p_rdury < p:
        result = "LAG"
    elif p_rlwx < p:
        result = "SLX"
    else:
        result = "OLS"
    finreg = False
    if finmod:
        fits = {
            "LAG": (s.lag, 0, True, "GM Lag parameters outside bounds"),
            "SDM": (s.lag, 1, True, "SDM parameters outside bounds"),
        }
        if result == "SLX":
            finreg = s.ols(1)
        else:
            finreg, result = _final(s, ols, result, fits, result)
        _report(mprint, "STGE-KB", result, finreg)
    return result, finreg


@_doc
def stge_pre(
    y,
    x,
    w,
    w_lags=2,
    robust=None,
    sig2n_k=True,
    name_y=False,
    name_x=False,
    name_w=False,
    name_ds=False,
    latex=False,
    p_value=0.01,
    finmod=True,
    mprint=True,
    *,
    estimator="gm",
    ml_kwargs=None,
    forward_robust=False,
    device=None,
    dtype=None,
):
    """Koley-Bera pre-test for SLX, then the classic search (``spreg.stge_pre``).

    Significant LM and robust LM tests for ``W X`` move the search to the SLX
    model, whose LM tests then select SLX, SDM, SLX-ERR or GNS as
    :func:`stge_classic` selects OLS, LAG, ERROR or SARSAR (without the
    ``r``/``_BR``/``_Nr`` suffixes).

    Parameters
    ----------
    {params}

    Examples
    --------
    >>> import geopandas as gpd, libpysal
    >>> from libpysal.graph import Graph
    >>> from torchspreg.spsearch import stge_pre
    >>> gdf = gpd.read_file(libpysal.examples.get_path("columbus.shp"))
    >>> w = Graph.build_contiguity(gdf).transform("r")
    >>> y, x = gdf[["CRIME"]].to_numpy(), gdf[["INC", "HOVAL"]].to_numpy()
    >>> stge_pre(y, x, w, mprint=False)[0]
    'LAG'
    """
    s = _Search(
        y, x, w, w_lags, robust, sig2n_k, name_y, name_x, name_w, name_ds, latex,
        estimator, ml_kwargs, forward_robust, device, dtype,
    )  # fmt: skip
    p = p_value
    ols = s.first(s.ols)
    slx = int(ols.lm_wx[1] < p and ols.rlm_wx[1] < p)
    if slx:
        ols = s.ols(1)
    failed = []

    def lag_ak():
        ak = _try(lambda: s.ak_p(s.lag(slx)))
        failed.append(ak is None)
        return ak

    _, kind = _lm_branch(p, *_lm_pvalues(ols), lag_ak)
    labels = {
        0: {"OLS": "OLS", "LAG": "LAG", "ERROR": "ERROR", "SARSAR": "SARSAR"},
        1: {"OLS": "SLX", "LAG": "SDM", "ERROR": "SLX-ERR", "SARSAR": "GNS"},
    }
    result = labels[slx][kind]
    if any(failed) and kind == "LAG":
        result = "LAG"  # spreg labels this case models[1] while fitting the SDM
    finreg = False
    if finmod:
        fits = {
            "LAG": (s.lag, slx, True, "GM LAG parameters outside bounds"),
            "ERROR": (s.error, slx, True, "GMM Error parameters outside bounds"),
            "SARSAR": (s.combo, slx, False, "autoregressive parameters outside bounds"),
        }
        finreg, result = _final(s, ols, kind, fits, result)
        _report(mprint, "STGE-Pre", result, finreg)
    return result, finreg


def _out_of_bounds(what):
    result = f"Exception: {what} parameters out of bounds"
    print(result)
    return result, False


@_doc
def gets_gns(
    y,
    x,
    w,
    w_lags=2,
    robust=None,
    sig2n_k=True,
    name_y=False,
    name_x=False,
    name_w=False,
    name_ds=False,
    latex=False,
    p_value=0.01,
    finmod=True,
    mprint=True,
    *,
    estimator="gm",
    ml_kwargs=None,
    forward_robust=False,
    device=None,
    dtype=None,
):
    """Backward search from the GNS model (``spreg.gets_gns``).

    All spatial coefficients of the GNS model (``W X``, rho, lambda)
    significant keeps GNS, none selects OLS. Otherwise the least significant
    one is dropped (lambda: SDM; rho: SLX-Error; ``W X``: SARSAR) and the
    smaller model is tested the same way; SDM is kept only if the common factor
    hypothesis is rejected (else ERROR). If a fit is out of bounds the search
    stops with an ``"Exception: ..."`` label, which spreg prints.

    Parameters
    ----------
    {params}

    Examples
    --------
    >>> import geopandas as gpd, libpysal
    >>> from libpysal.graph import Graph
    >>> from torchspreg.spsearch import gets_gns
    >>> gdf = gpd.read_file(libpysal.examples.get_path("columbus.shp"))
    >>> w = Graph.build_contiguity(gdf).transform("r")
    >>> y, x = gdf[["CRIME"]].to_numpy(), gdf[["INC", "HOVAL"]].to_numpy()
    >>> gets_gns(y, x, w, mprint=False)[0]
    'OLS'
    """
    s = _Search(
        y, x, w, w_lags, robust, sig2n_k, name_y, name_x, name_w, name_ds, latex,
        estimator, ml_kwargs, forward_robust, device, dtype,
    )  # fmt: skip
    p, k = p_value, s.k
    finreg = False
    gns = _try(s.first, s.combo, 1)
    if gns is None:
        return _out_of_bounds("GNS")
    pstats = _pvalues(gns, k)  # W X, rho, lambda
    pk = len(pstats)
    if pstats.max() < p:
        result = "GNS"
        if finmod:
            finreg = gns
    elif pstats.min() >= p:
        result = "OLS"
    elif pstats.argmax() == pk - 1:  # lambda not significant: SDM
        sdm = _try(s.lag, 1)
        if sdm is None:
            return _out_of_bounds("SDM")
        pstats = _pvalues(sdm, k)
        if pstats.max() < p:
            if sdm.cfh_test[1] < p:
                result = "SDM"
                if finmod:
                    finreg = s.final(sdm, lambda: s.lag(1, final=True))
            else:
                result = "ERROR"
        elif pstats.min() >= p:
            result = "OLS"
        else:
            result = "SLX" if pstats.argmax() == len(pstats) - 1 else "LAG"
    elif pstats.argmax() == pk - 2:  # rho not significant: SLX-Error
        slxerr = _try(s.error, 1)
        if slxerr is None:
            return _out_of_bounds("SLX Error")
        pstats = _pvalues(slxerr, k)
        if pstats.max() < p:
            result = "SLX-ERR"
            if finmod:
                finreg = s.final(slxerr, lambda: s.error(1, final=True))
        elif pstats.min() >= p:
            result = "OLS"
        else:
            result = "SLX" if pstats.argmax() == len(pstats) - 1 else "ERROR"
    else:  # W X not significant: SARSAR
        sarsar = _try(s.combo, 0)
        if sarsar is None:
            return _out_of_bounds("SARSAR")
        pstats = _pvalues(sarsar, k)
        if pstats.max() < p:
            result = "SARSAR"
            if finmod:
                finreg = sarsar
        elif pstats.min() >= p:
            result = "OLS"
        else:
            result = "LAG" if pstats.argmax() == len(pstats) - 1 else "ERROR"
    if finmod:
        if result == "OLS":
            finreg = s.ols(0)
        elif result == "SLX":
            finreg = s.ols(1)
        elif result in ("ERROR", "LAG"):
            fit, msg = {
                "ERROR": (s.error, "GMM Error parameters outside bounds"),
                "LAG": (s.lag, "GM LAG parameters outside bounds"),
            }[result]
            finreg = s.try_final(fit, 0)
            if finreg is None:
                finreg, result = False, f"{result} -- Exception: {msg}"
        _report(mprint, "GETS-GNS", result, finreg)
    return result, finreg


@_doc
def gets_sdm(
    y,
    x,
    w,
    w_lags=2,
    robust=None,
    sig2n_k=True,
    name_y=False,
    name_x=False,
    name_w=False,
    name_ds=False,
    latex=False,
    p_value=0.01,
    finmod=True,
    mprint=True,
    *,
    estimator="gm",
    ml_kwargs=None,
    forward_robust=False,
    device=None,
    dtype=None,
):
    """Hybrid search from the spatial Durbin model (``spreg.gets_sdm``).

    With rho and ``W X`` significant in the SDM, a non-rejected common factor
    hypothesis selects ERROR, else the AK test chooses GNS or SDM. With none
    significant, the LM error test of OLS chooses ERROR or OLS. With only
    ``W X``, the LM error test of SLX chooses SLX-Err or SLX; with only rho,
    the AK test of GM_Lag chooses SARSAR or LAG. If a fit is out of bounds the
    search stops with an ``"Exception: ..."`` label, which spreg prints.

    Parameters
    ----------
    {params}

    Examples
    --------
    >>> import geopandas as gpd, libpysal
    >>> from libpysal.graph import Graph
    >>> from torchspreg.spsearch import gets_sdm
    >>> gdf = gpd.read_file(libpysal.examples.get_path("columbus.shp"))
    >>> w = Graph.build_contiguity(gdf).transform("r")
    >>> y, x = gdf[["CRIME"]].to_numpy(), gdf[["INC", "HOVAL"]].to_numpy()
    >>> gets_sdm(y, x, w, mprint=False)[0]
    'OLS'
    """
    s = _Search(
        y, x, w, w_lags, robust, sig2n_k, name_y, name_x, name_w, name_ds, latex,
        estimator, ml_kwargs, forward_robust, device, dtype,
    )  # fmt: skip
    p = p_value
    finreg = False
    sdm = _try(s.first, s.lag, 1)
    if sdm is None:
        return _out_of_bounds("SDM")
    pstats = _pvalues(sdm, s.k)  # W X, rho
    if pstats.max() < p:
        if sdm.cfh_test[1] >= p:
            result = "ERROR"
        elif s.ak_p(sdm) < p:
            result = "GNS"
        else:
            result = "SDM"
            if finmod:
                finreg = s.final(sdm, lambda: s.lag(1, final=True))
    elif pstats.min() >= p:
        ols = s.ols(0)
        if ols.lm_error[1] < p:
            result = "ERROR"
        else:
            result = "OLS"
            if finmod:
                finreg = ols
    elif pstats.argmax() == len(pstats) - 1:  # rho not significant: SLX
        slx = s.ols(1)
        if slx.lm_error[1] < p:
            result = "SLX-Err"
        else:
            result = "SLX"
            if finmod:
                finreg = slx
    else:  # W X not significant: LAG
        lag = _try(s.lag, 0)
        if lag is None:
            return _out_of_bounds("LAG")
        if s.ak_p(lag) < p:
            result = "SARSAR"
        else:
            result = "LAG"
            if finmod:
                finreg = s.final(lag, lambda: s.lag(0, final=True))
    if finmod:
        if result == "ERROR":
            finreg = s.try_final(s.error, 0)
            if finreg is None:
                finreg = False
                result += " -- Exception: GMM Error parameters outside bounds"
        elif result in ("SARSAR", "SLX-Err"):
            finreg = _try(s.combo, 0) if result == "SARSAR" else s.try_final(s.error, 1)
            what = "SARSAR" if result == "SARSAR" else "SLX Error"
            if finreg is None:  # spreg returns here, without printing
                return f"{result} -- Exception: {what} parameters out of bounds", False
        elif result == "GNS":
            finreg = _try(s.combo, 1)
            if finreg is None:
                finreg = False
                result += " -- Exception: GNS parameters out of bounds"
        _report(mprint, "GETS-SDM", result, finreg)
    return result, finreg
