# The report keeps spreg's %-format strings verbatim, for identical summaries.
# ruff: noqa: UP031
r"""OLS with spatial regimes (``spreg.OLS_Regimes``).

:class:`OLS_Regimes` fits on the implicit regime design of
:mod:`torchspreg.regimes`: per-regime Grams on the device and batched
``(p, p)`` or one ``(K, K)`` solve in float64, never the dense ``n x K``
design (``K = k R + k_f``).

========================  ==================================================
spreg                     torchspreg
========================  ==================================================
pooled, group-wise FGLS   :func:`~torchspreg.regimes.regime_ols` (Grams)
separate regressions      batched solves (``cores`` is not needed)
per-regime diagnostics    :mod:`torchspreg.diagnostics` on each regime
pooled diagnostics        Gram of the ``n p``-entry sparse design (CPU)
LM tests, Moran's I       ``W [u, y, X b]`` on the operator; ``X'WX`` sparse
========================  ==================================================
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from libpysal import weights as lps_weights
from scipy import stats
from scipy.linalg import block_diag

from . import _spreg_compat as C  # noqa: N812
from . import diagnostics as D  # noqa: N812
from . import regimes as R  # noqa: N812
from ._attrdoc import attributes
from ._config import as_cpu64, resolve_device_dtype, to_device
from ._facade import SpregFacade
from .ols import OLS, _spat_diag_text
from .operators import WeightsOperator, spreg_matmat
from .robust import check_robust

__all__ = ["OLS_Regimes"]

#: spreg helpers this module reimplements: spreg name -> how torchspreg does
#: it. Collected into :data:`torchspreg._spreg_compat.REIMPLEMENTED`.
_REIMPLEMENTED: dict[str, str] = {
    "spreg.ols_regimes.OLS_Regimes._ols_regimes_multi": (
        "OLS_Regimes._fit_multi: batched per-regime solves from segment Grams "
        "(no processes); per-regime diagnostics on the device"
    ),
    "spreg.robust.robust_vm (OLS_Regimes)": (
        "torchspreg.regimes.regime_ols: White from per-regime Grams of Z o u; "
        "HAC from the n p-entry sparse X o u"
    ),
    "spreg.output._nonspat_mid (OLS_Regimes)": (
        "ols_regimes._het_tests: Breusch-Pagan, Koenker-Bassett and White from "
        "the sparse regime design; White only over products that can be non-zero, "
        "with the rank of the regressors"
    ),
    "spreg.output._nonspat_top (OLS_Regimes)": (
        "ols_regimes._f_stat: spreg's F test from predy (the constant may be "
        "per regime)"
    ),
    "spreg.output._spat_diag_out (OLS_Regimes)": (
        "OLS_Regimes._spat_diag: LM tests from W [u, y, predy] on any operator, "
        "Moran's moments from W X of the sparse design; no Koley-Bera tests"
    ),
}

# eigenvalues of the equilibrated White Gram below this share of the largest
# count as exact collinearity
_RANK_TOL = 1e-10


class _RegimeOLS(SpregFacade):
    """One regime of separate regressions (spreg's per-regime ``BaseOLS``).

    The class name contains ``OLS`` so that spreg's summary reports t
    statistics and R-squared.
    """


@attributes(
    (
        "cols2regi constant_regi device dtype mean_y n name_ds name_gwk name_regimes "
        "name_w name_x name_x_r name_y regime_err_sep regimes regimes_set sig2n "
        "slx_lags std_y utu y"
    ),
    options=(
        "aic ar2 breusch_pagan f_stat hac_var jarque_bera k koenker_bassett logll "
        "mulColli other_mid other_top r2 robust schwarz sig2 sig2ML sig2n_k std_err "
        "t_stat title xtx xtxi"
    ),
    warning="warning",
    white="white",
    chow="output_chow",
)
class OLS_Regimes(SpregFacade):  # noqa: N801 (spreg's name)
    """OLS with spatial regimes (``spreg.OLS_Regimes``).

    Coefficients vary by regime (Anselin 1990). With ``regime_err_sep``, a
    constant per regime and every variable by regime, one regression per
    regime; with some coefficients fixed, group-wise heteroskedastic FGLS;
    otherwise one pooled regression. Chow tests of coefficient stability
    follow, then spreg's diagnostics: per regime for separate regressions, on
    the regime design otherwise; the spatial ones on the stacked residuals
    with the full ``W``.

    Parameters
    ----------
    y : array or pandas object, shape (n, 1)
        Dependent variable.
    x : array or pandas object, shape (n, k)
        Independent variables, without the constant.
    regimes : list, array or pandas.Series, shape (n,)
        Regime of each observation.
    w : Graph, W, sparse matrix or WeightsOperator, optional
        Spatial weights; required for ``spat_diag``, ``moran`` and
        ``slx_lags``.
    robust : {None, "white", "hac", "ogmm"}
        Robust standard errors. ``"hac"`` turns ``regime_err_sep`` off (with
        spreg's warning); ``gwk`` makes any robust option HAC in a pooled fit.
    gwk : kernel weights, optional
        Kernel weights for HAC, with a unit diagonal.
    slx_lags : int
        Spatial lags of ``x`` added as regressors, from the full ``W``.
    slx_vars : "all" or list of bool
        Columns of ``x`` that are lagged.
    sig2n_k : bool
        ``sig2`` divides by ``n - k`` (else ``n``).
    nonspat_diag, spat_diag, moran, white_test : bool
        As :class:`~torchspreg.OLS`, without the Koley-Bera tests (see Notes).
    vm : bool
        Include the variance-covariance matrix in the summary.
    constant_regi : {"many", "one"}
        A constant per regime or one global constant.
    cols2regi : "all" or list of bool
        Whether each column of ``x`` (then its lags) varies by regime.
    regime_err_sep : bool
        Separate regressions, or group-wise FGLS, as described above.
    cores : bool
        Ignored: the separate regressions are batched solves.
    name_y, name_x, name_regimes, name_w, name_gwk, name_ds : str or list, optional
        Names for the summary.
    latex : bool
        LaTeX coefficient table.
    spreg_compat : bool
        Reproduce two spreg defects (see Notes).
    device : str or torch.device, optional
        Device of the ``n``-length work. Defaults to that of a
        :class:`~torchspreg.WeightsOperator` ``w``, else the CPU.
    dtype : torch.dtype, optional
        Floating dtype (float64 by default; float32 on MPS).
    **kwargs
        Ignored (spreg's).

    Attributes
    ----------
    betas, vm : ndarray
        Coefficients in spreg's order (regime blocks, then global ones) and
        their covariance.
    u, predy : ndarray, shape (n, 1)
        Residuals and predicted values.
    chow : regimes.Chow
        Chow tests: ``joint`` and, per regime variable, ``regi``.
    kr, kf, kryd, nr : int
        Regime and global variables, regime endogenous variables, regimes.
    multi : dict
        Separate regressions: ``{tag: result}`` with spreg's ``BaseOLS``
        attributes and that regime's diagnostics. Only when the regimes are
        fitted separately.
    x : scipy.sparse.csr_array
        The ``n x K`` regime design (spreg's ``regimeX_setup``); for separate
        regressions only with ``spat_diag``. Only for some combinations of
        options, as in spreg.
    lm_error, lm_lag, rlm_error, rlm_lag, lm_sarma, moran_res : tuple
        Spatial diagnostics (``moran_res`` also needs ``moran``). Only with
        ``spat_diag=True``, and only for some combinations of options, as in
        spreg.
    output, summary
        spreg's coefficient table and report.
    torch_fit : regimes.RegimeOLSFit
        The underlying fit.

    Notes
    -----
    Differences from spreg:

    * The Koley-Bera tests are not reported: spreg's ``lm_wx`` cannot handle
      the sparse regime design, so spreg omits them (SciPy 1.x) or fails
      (SciPy 2).
    * Moran's I of separate regressions takes its moments with ``nr * kr``
      regressors; spreg uses ``kr`` (``k`` of one regime).
    * Group-wise FGLS: ``utu``, ``sig2n`` and the spatial diagnostics use the
      FGLS residuals; spreg mixes in ``u'u`` of the first-stage OLS (a stale
      cache).
    * Separate regressions keep ``vm`` with ``spat_diag`` (spreg loses it and
      fails with ``vm=True``); ``name_y`` lists the regimes' names (spreg's
      holds their characters).
    * White's test on a pooled design counts the rank of its regressors: with
      ``constant_regi="many"`` spreg adds a constant to the regime constants
      and inverts a singular matrix.

    ``spreg_compat=True`` reproduces the second and third.

    Examples
    --------
    >>> import geopandas as gpd, libpysal, torchspreg
    >>> gdf = gpd.read_file(libpysal.examples.get_path("columbus.shp"))
    >>> reg = torchspreg.OLS_Regimes(
    ...     gdf[["CRIME"]], gdf[["INC", "HOVAL"]], gdf["NSA"].tolist(),
    ...     name_regimes="NSA",
    ... )
    >>> reg.name_x[:3]
    ['0_CONSTANT', '0_INC', '0_HOVAL']
    >>> round(float(reg.betas[1, 0]), 4)
    -1.9864
    """

    def __init__(
        self,
        y,
        x,
        regimes,
        w=None,
        robust=None,
        gwk=None,
        slx_lags=0,
        slx_vars="all",
        sig2n_k=True,
        nonspat_diag=True,
        spat_diag=False,
        moran=False,
        white_test=False,
        vm=False,
        constant_regi="many",
        cols2regi="all",
        regime_err_sep=True,
        cores=False,  # noqa: ARG002 (spreg's; the solves are batched)
        name_y=None,
        name_x=None,
        name_regimes=None,
        name_w=None,
        name_gwk=None,
        name_ds=None,
        latex=False,
        spreg_compat=False,
        device=None,
        dtype=None,
        **kwargs,  # noqa: ARG002
    ):
        n = C.USER.check_arrays(y, x)
        y, name_y = C.USER.check_y(y, n, name_y)
        if isinstance(w, WeightsOperator) and device is None and dtype is None:
            dev, dt = w.device, w.dtype
        else:
            dev, dt = resolve_device_dtype(device, dtype)
        kernel = check_robust(robust, gwk, n, dev, dt)
        if robust == "hac" and regime_err_sep:
            C.set_warn(
                self,
                "Error by regimes is not available for HAC estimation. The error by "
                "regimes has been disabled for this model.",
            )
            regime_err_sep = False
        spat_diag, warn = C.USER.check_spat_diag(
            spat_diag=spat_diag, w=w, robust=robust, slx_lags=slx_lags
        )
        C.set_warn(self, warn)
        if robust in ["hac", "white"] and white_test:
            C.set_warn(
                self,
                "White test not available when standard errors are estimated by "
                "HAC or White correction.",
            )
            white_test = False
        x_constant, name_x, warn = C.USER.check_constant(x, name_x, just_rem=True)
        C.set_warn(self, warn)
        x_constant = np.asarray(x_constant, dtype=np.float64)
        name_x = C.USER.set_name_x(name_x, x_constant, constant=True)
        if slx_lags == 1 and isinstance(w, lps_weights.Kernel):
            w = lps_weights.fill_diagonal(w, val=0.0)  # spreg's allow_wk
        self.n = n
        with warnings.catch_warnings():  # OLS needs no row-standardized W
            warnings.filterwarnings("ignore", "The weights are not row-standardized")
            op = self._set_weights(
                w,
                name_w,
                device=dev,
                dtype=dt,
                required=bool(spat_diag or moran or slx_lags > 0),
            )
        if slx_lags > 0:
            x_constant, name_x = _slx(x_constant, name_x, op, slx_lags, slx_vars)
            C.set_warn(
                self,
                "WX is computed using the complete W, i.e. not trimmed by regimes.",
            )
        self.slx_lags = slx_lags
        self.name_x_r = C.USER.set_name_x(name_x, x_constant)
        self.constant_regi = constant_regi
        self.cols2regi = cols2regi
        self.name_gwk = C.name_w(name_gwk, gwk)
        self.name_ds = C.USER.set_name_ds(name_ds)
        self.name_y = C.USER.set_name_y(name_y)
        regimes, name_regimes = R.check_reg_list(regimes, name_regimes, n)
        self.name_regimes = C.USER.set_name_ds(name_regimes)
        c2r = R.check_cols2regi(constant_regi, cols2regi, x_constant, add_cons=False)
        self.regimes_set, index = R.regime_index(regimes)
        self.regimes = regimes
        R.check_regimes(self.regimes_set, n, x_constant.shape[1])
        self.regime_err_sep = regime_err_sep
        opts = dict(
            op=op,
            w=w,
            robust=robust,
            sig2n_k=sig2n_k,
            nonspat_diag=nonspat_diag,
            spat_diag=spat_diag,
            moran=moran,
            white_test=white_test,
            spreg_compat=spreg_compat,
            device=dev,
            dtype=dt,
        )
        separate = bool(
            regime_err_sep == True  # noqa: E712 (spreg's test)
            and set(c2r) == {True}
            and constant_regi == "many"
        )
        if separate:
            other_end = self._fit_multi(y, x_constant, name_x, index, **opts)
        else:
            gwk_op = kernel if kernel is not None else gwk
            other_end = self._fit_pooled(y, x_constant, c2r, gwk_op, **opts)
        self._summarize(vm=vm, robust=robust, other_end=other_end, latex=latex)

    # -- one regression ----------------------------------------------------------
    def _fit_pooled(
        self,
        y,
        x_constant,
        c2r,
        gwk,
        *,
        op,
        w,  # noqa: ARG002
        robust,
        sig2n_k,
        nonspat_diag,
        spat_diag,
        moran,
        white_test,
        spreg_compat,
        device,
        dtype,
    ) -> str:
        """Pooled OLS or group-wise FGLS; returns the spatial block of the report."""
        design = R.RegimeDesign(
            self.regimes,
            x_constant.shape[1],
            self.constant_regi,
            c2r,
            self.name_x_r[1:],
            regimes_set=self.regimes_set,
        )
        self.kr, self.kf, self.kryd, self.nr = (
            design.kr,
            design.kf,
            design.kryd,
            design.nr,
        )
        self.name_x = design.name_x
        self.output = pd.DataFrame(self.name_x, columns=["var_names"])
        self.output["var_type"] = design.x_types
        self.output["regime"] = design.x_rlist
        self.output["equation"] = 0
        fit, Z, _ = R._regime_ols(
            y,
            x_constant,
            design,
            self.regime_err_sep,
            robust,
            gwk,
            sig2n_k,
            device,
            dtype,
        )
        Zh = _host_columns(design, x_constant)
        self.x = design.expand(Zh)
        self._set_fit(
            fit,
            y=y,
            xtx=fit.xtx,
            xtxi=fit.xtxi,
            betas=fit.betas,
            predy=fit.predy,
            u=fit.u,
            k=design.K,
            sig2=np.float64(fit.sig2),
            vm=fit.vm,
        )
        self.device, self.dtype = Z.device, Z.dtype
        slx = " WITH SLX" if self.slx_lags > 0 else ""
        if fit.method == "groupwise":
            self.title = (
                f"ORDINARY LEAST SQUARES{slx} - REGIMES (Group-wise heteroskedasticity)"
            )
            if spreg_compat:  # spreg's cached u'u of the first-stage OLS
                self.utu = np.float64(fit.utu_ols)
            nonspat_diag = None
            C.set_warn(
                self,
                "Residuals treated as homoskedastic for the purpose of diagnostics.",
            )
        else:
            self.title = f"ORDINARY LEAST SQUARES{slx} - REGIMES"
        self.robust = C.USER.set_robust(robust)
        self.chow = R.Chow(self)
        self.other_mid, other_end = "", ""
        if nonspat_diag:
            self.other_mid += OLS._nonspat_mid(
                self,
                self.u,
                None,
                white_test,
                het=lambda wt: _het_tests(self.u, self.x, Zh, self.xtx, design, wt),
            )
            self.other_top = OLS._nonspat_top(self, f_stat=_f_stat(self))
        if spat_diag:
            other_end += self._spat_diag(op, y, self.k, moran)
        return other_end

    # -- one regression per regime ----------------------------------------------
    def _fit_multi(
        self,
        y,
        x_constant,
        name_x,
        index,
        *,
        op,
        w,
        robust,
        sig2n_k,
        nonspat_diag,
        spat_diag,
        moran,
        white_test,
        spreg_compat,
        device,
        dtype,
    ) -> str:
        """Separate regressions (spreg's ``_ols_regimes_multi``)."""
        x_full, names, warn = R.check_const_regi(
            x_constant, name_x, index, self.regimes_set
        )
        C.set_warn(self, warn)
        self.name_x_r = names
        design = R.RegimeDesign(
            self.regimes,
            len(names) - 1,
            "many",
            name_x=names[1:],
            regimes_set=self.regimes_set,
        )
        fit, Z, u_t = R._regime_ols(
            y, x_full[:, 1:], design, True, robust, None, sig2n_k, device, dtype
        )
        seg, nr = fit.seg, design.nr
        ids = R._regime_ids(design.index, nr)
        if op is not None:
            transform = R._spreg_transform(w, op, True)
        slx = " WITH SLX" if self.slx_lags > 0 else ""
        rob = C.USER.set_robust(robust)
        name_y = self.name_y
        self.kryd, self.kr, self.kf, self.nr = 0, design.p, 0, nr
        self.vm, self.betas, self.u, self.predy = fit.vm, fit.betas, fit.u, fit.predy
        self.y = y
        self.name_y, self.name_x = [], []
        self.output = pd.DataFrame(
            columns=["var_names", "var_type", "regime", "equation"]
        )
        results = {}
        for k, r in enumerate(self.regimes_set):
            f = fit.multi[r]
            res = _RegimeOLS()
            res.x = x_full[ids[k]]
            res.xtx = seg.xtx[k]
            res.xtxi = np.linalg.inv(seg.xtx[k])
            res.betas, res.u, res.predy, res.y = f.betas, f.u, f.predy, y[ids[k]]
            res.n, res.k, res.sig2, res.vm = f.n, f.k, f.sig2, f.vm
            res.title = f"ORDINARY LEAST SQUARES ESTIMATION{slx} - REGIME {r}"
            res.robust = rob
            res.name_ds = self.name_ds
            res.name_y = f"{r}_{name_y}"
            res.name_x = f.name_x
            res.name_w = self.name_w
            res.name_regimes = self.name_regimes
            if op is not None:
                res.w, warn_r = R._w_regime(op, ids[k], r, transform, None)
                C.set_warn(res, warn_r)
            res.other_top, res.other_mid = "", ""
            if nonspat_diag:
                idx = torch.from_numpy(ids[k]).to(Z.device)
                gram = np.zeros((res.k + 1, res.k + 1))
                gram[:-1, :-1] = seg.xtx[k]
                gram[:-1, -1] = gram[-1, :-1] = seg.xty[k]
                gram[-1, -1] = seg.yty[k]
                res.other_mid += OLS._nonspat_mid(res, u_t[idx], Z[idx], white_test)
                res.other_top += OLS._nonspat_top(res, f_stat=D.f_stat(gram, res.n))
            res.device, res.dtype = Z.device, Z.dtype
            self.name_y.append(res.name_y)  # spreg's += adds the characters
            self.name_x += res.name_x
            frame = pd.DataFrame(
                {
                    "var_names": res.name_x,
                    "var_type": ["o"] + ["x"] * (len(res.name_x) - 1),
                    "regime": r,
                    "equation": r,
                }
            )
            self.output = pd.concat([self.output, frame], ignore_index=True)
            results[r] = res
        self.multi = results
        self.hac_var = x_full[:, 1:]
        self.chow = R.Chow(self)
        self.torch_fit = fit
        self.device, self.dtype = Z.device, Z.dtype
        if not spat_diag:
            return ""
        self.k = self.kr  # spreg's
        self.x = design.expand(x_full)
        self.xtx = block_diag(*seg.xtx)
        self.xtxi = block_diag(*np.linalg.inv(seg.xtx))
        k = self.kr if spreg_compat else design.K
        return self._spat_diag(op, y, k, moran)

    # -- spatial diagnostics ---------------------------------------------------------
    def _spat_diag(self, op, y, k: int, moran: bool) -> str:
        """spreg's LM tests and Moran's I on the stacked residuals and full ``W``.

        ``W [u, y, predy]`` is one product with the operator; ``X'W X`` and
        ``(UX)'(UX)`` (Moran's moments) come from the sparse regime design.
        """
        u, predy = self.u[:, 0], self.predy[:, 0]
        n, utu = self.n, float(self.utu)
        V = np.column_stack([u, np.asarray(y, dtype=np.float64)[:, 0], predy])
        with torch.no_grad():
            Vt = to_device(torch.from_numpy(V), op.device, op.dtype)
            wu, wy, wxb = as_cpu64(spreg_matmat(op, Vt)).T
        s2 = utu / n
        T = float(op.s1)
        xwxb = self.x.T @ wxb
        nj = (wxb @ wxb - xwxb @ self.xtxi @ xwxb + T * s2) / s2  # n * J
        uwu, uwy = (u @ wu) / s2, (u @ wy) / s2
        lme = uwu**2 / T
        rlml = ((u @ wxb) / s2) ** 2 / (nj - T)  # u'Wy - u'Wu = u'W predy
        tests = {
            "lm_error": (lme, 1),
            "lm_lag": (uwy**2 / nj, 1),
            "rlm_error": ((uwu - T * uwy / nj) ** 2 / (T * (1.0 - T / nj)), 1),
            "rlm_lag": (rlml, 1),
            "lm_sarma": (rlml + lme, 2),
        }
        for name, (stat, df) in tests.items():
            setattr(self, name, (np.float64(stat), np.float64(stats.chi2.sf(stat, df))))
        if moran:
            self.moran_res = _moran(op, u, wu, utu, self.x, self.xtxi, k)
        return _spat_diag_text(self, moran, koley_bera=False)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _slx(x_constant, name_x, op, slx_lags: int, slx_vars):
    """spreg's ``flex_wx(constant=False)``: lags of ``x`` from the full ``W``."""
    cols = np.arange(x_constant.shape[1])
    names = list(name_x)
    if isinstance(slx_vars, list):
        if len(slx_vars) != len(names):
            raise ValueError("Mismatch number of columns and length slx_vars")
        keep = np.asarray(slx_vars, dtype=bool)
        cols, names = cols[keep], [s for s, b in zip(names, keep, strict=True) if b]
    with torch.no_grad():
        lag = to_device(torch.from_numpy(x_constant[:, cols]), op.device, op.dtype)
        lags = []
        for _ in range(slx_lags):
            lag = spreg_matmat(op, lag)
            lags.append(as_cpu64(lag))
    lag_names = C.USER.set_name_spatial_lags(names, slx_lags)
    return np.hstack([x_constant, *lags]), list(name_x) + lag_names


def _host_columns(design: R.RegimeDesign, x_constant) -> np.ndarray:
    """``Z = [1, x]`` (or ``x`` without a constant) as float64 NumPy."""
    if not design._const:
        return x_constant
    return np.hstack([np.ones((x_constant.shape[0], 1)), x_constant])


def _f_stat(reg) -> tuple[float, float]:
    """spreg's F test from ``predy`` (the constant may be per regime or last)."""
    n, k, utu = reg.n, reg.k, float(reg.utu)
    U = float(((reg.predy - reg.mean_y) ** 2).sum())
    F = (U / (k - 1)) / (utu / (n - k))
    return F, stats.f.sf(F, k - 1, n - k)


def _keep_columns(A: sp.csc_array, drop_const: bool) -> np.ndarray:
    """Columns that equal no earlier column (and, with ``drop_const``, are not
    constant), as spreg's ``white`` and ``breusch_pagan`` select them.

    Equal columns are found from a random projection, then checked exactly.
    """
    A = sp.csc_array(A, copy=True)
    A.sum_duplicates()
    A.eliminate_zeros()
    A.sort_indices()
    n, m = A.shape
    nnz = np.diff(A.indptr)
    keep = np.ones(m, dtype=bool)
    if drop_const:
        for c in range(m):
            vals = A.data[A.indptr[c] : A.indptr[c + 1]]
            keep[c] = not (nnz[c] == 0 or (nnz[c] == n and np.all(vals == vals[0])))
    g = np.random.default_rng(0).standard_normal(n)
    sig = A.T @ g
    order = np.lexsort((np.arange(m), sig, nnz))
    for s in range(1, m):
        a, b = order[s - 1], order[s]
        if nnz[a] != nnz[b] or sig[a] != sig[b]:
            continue
        # b equals an earlier column of its group?
        t = s - 1
        while t >= 0 and nnz[order[t]] == nnz[b] and sig[order[t]] == sig[b]:
            c = order[t]
            ia, ib = (
                slice(A.indptr[c], A.indptr[c + 1]),
                slice(A.indptr[b], A.indptr[b + 1]),
            )
            if np.array_equal(A.indices[ia], A.indices[ib]) and np.array_equal(
                A.data[ia], A.data[ib]
            ):
                keep[b] = False
                break
            t -= 1
    return keep


def _het_tests(u, X: sp.csr_array, Zh, xtx, design, white_test: bool):
    """Breusch-Pagan, Koenker-Bassett and White on the sparse regime design."""
    u = np.asarray(u, dtype=np.float64)[:, 0]
    n = u.size
    e = u * u
    ubar = e.sum() / n
    Zsq = sp.csc_array(X.multiply(X))
    Zsq = Zsq[:, np.flatnonzero(_keep_columns(Zsq, drop_const=False))]
    G = (Zsq.T @ Zsq).toarray()
    q_bp = D._quad(G, Zsq.T @ (e / ubar - 1.0))
    g = e - ubar
    q_kb = D._quad(G, Zsq.T @ g)
    df = Zsq.shape[1] - 1
    bp = 0.5 * q_bp
    kb = q_kb / (g @ g / n)
    out_bp = {"df": df, "bp": bp, "pvalue": D.chisqprob(bp, df)}
    out_kb = {"kb": kb, "df": df, "pvalue": D.chisqprob(kb, df)}
    wh = _white(e, X, Zh, xtx, design) if white_test else None
    return out_bp, out_kb, wh


def _white(e, X: sp.csr_array, Zh, xtx, design: R.RegimeDesign):
    """White's test: ``n R^2`` of ``u^2`` on ``X`` and the products of its
    columns that can be non-zero (same regime, or one global column)."""
    if D.condition_index(xtx) > D._WHITE_CI_MAX:
        return "Not computed due to multicollinearity."
    j, r = design.cols[:, 0], design.cols[:, 1]
    pairs, spec = {}, []
    for a in range(design.K):
        for b in range(a, design.K):
            if r[a] >= 0 and r[b] >= 0 and r[a] != r[b]:
                continue  # zero column
            key = (min(j[a], j[b]), max(j[a], j[b]))
            f = pairs.setdefault(key, len(pairs))
            spec.append((f, r[a] if r[a] >= 0 else r[b]))
    F = np.column_stack([Zh[:, a] * Zh[:, b] for a, b in pairs])
    A = sp.hstack([X, R._expand(F, design.index, np.array(spec).reshape(-1, 2))])
    A = sp.csc_array(A)
    A = A[:, np.flatnonzero(_keep_columns(A, drop_const=True))]
    n, m = A.shape
    s = np.asarray(A.sum(axis=0)).ravel()
    Caa = (A.T @ A).toarray() - np.outer(s, s) / n
    Cae = A.T @ e - s * e.sum() / n
    Cee = e @ e - e.sum() ** 2 / n
    # the projection on the span of the centred columns, by their rank: regime
    # constants (and products with a global variable) add up to other columns
    Cs, d = D._scaled(Caa)
    ev, V = np.linalg.eigh(Cs)
    pos = ev > _RANK_TOL * ev[-1]
    c = V[:, pos].T @ (Cae / d)
    wh = n * float((c**2 / ev[pos]).sum()) / Cee
    df = int(pos.sum())
    return {"df": df, "wh": wh, "pvalue": D.chisqprob(wh, df)}


def _moran(op, u, wu, utu: float, X: sp.csr_array, xtxi, k: int) -> tuple:
    """spreg's ``MoranRes(z=True)``: ``I``, its z-value and p-value."""
    n, s0, s1 = u.size, float(op.s0), float(op.s1)
    mi = n * (u @ wu) / (s0 * utu)
    W = sp.csr_array(op.to_scipy())
    WX, WtX = W @ X, W.T @ X
    xtwx = (X.T @ WX).toarray()
    trA = np.trace(xtxi @ xtwx)
    UX = (WX + WtX) * 0.5
    A = xtxi @ (X.T @ UX).toarray()
    B = xtxi @ (UX.T @ UX).toarray()
    ei = -(n * trA) / (s0 * (n - k))
    vi = (n**2 / (s0**2 * (n - k) * (n - k + 2.0))) * (
        s1 + 2.0 * np.trace(A @ A) - 4.0 * np.trace(B) - 2.0 * trA**2 / (n - k)
    )
    z = (mi - ei) / np.sqrt(vi)
    return np.float64(mi), np.float64(z), np.float64(2.0 * stats.norm.sf(abs(z)))
