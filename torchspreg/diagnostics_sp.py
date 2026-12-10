r"""Matrix-free spatial diagnostics for OLS and IV residuals.

Counterparts of :mod:`spreg.diagnostics_sp`: the ten Lagrange multiplier (score)
tests of ``spreg.LMtests``, Moran's I of the residuals (``spreg.MoranRes``) and
the Anselin-Kelejian test for 2SLS and spatial 2SLS residuals (``spreg.AKtest``).
spreg forms sparse products such as ``(W' + W) W`` and ``(W + W') / 2``; here the
only products with the weights are one product of ``W`` with ``[u, y, X]``
(``k + 2`` columns) and one product of ``W'`` with ``X`` for the variance of
Moran's I. The other ``n``-length work is Gram matrices and the projection of
``V = [W \hat y, W X]`` off the columns of ``X``. Everything else is ``k x k``
or scalar algebra in float64 on the CPU, with the exact traces ``s0`` and ``s1``
of the :class:`~torchspreg.WeightsOperator`. No ``n x n`` object is formed, so
the tests run on a :class:`~torchspreg.RasterWeights` with millions of cells,
on any device (``benchmarks/scale``).

The annihilator :math:`M = I - X (X'X)^{-1} X'` enters only through
:math:`MV = V - X (X'X)^{-1} X'V`, an ``n x (1 + k_x)`` residual computed on the
device (the Gram form :math:`V'V - (X'V)'(X'X)^{-1}(X'V)` cancels when ``WX`` is
close to the span of ``X``), and the predicted values only through
:math:`W \hat y = (W X) b`.
"""

from __future__ import annotations

import numpy as np
import torch
from scipy import stats

from ._config import to_cpu64
from ._probes import probe_batches
from .models import _as_column_tensor, _gram
from .operators import RasterWeights, SparseWeights, WeightsOperator, _to_csr

__all__ = [
    "AK_CASES",
    "AKtest",
    "LM_TESTS",
    "LMtests",
    "MoranRes",
    "SpatialDiagCache",
    "akTest",
    "ak_test",
    "lm_tests",
    "moran_i",
    "moran_res",
]

#: spreg helpers this module reimplements: spreg name -> how torchspreg does
#: it. Collected into :data:`torchspreg._spreg_compat.REIMPLEMENTED`.
_REIMPLEMENTED: dict[str, str] = {
    "spreg.diagnostics_sp.akTest": (
        "torchspreg.diagnostics_sp.akTest / AKtest: from one product W [u, Z] "
        "and the exact traces S0, S1"
    ),
}

#: Names of the LM tests, as the attributes of ``spreg.LMtests``.
LM_TESTS = (
    "lme",
    "lml",
    "rlme",
    "rlml",
    "sarma",
    "lmwx",
    "lmspdurbin",
    "rlmwx",
    "rlmdurlag",
    "lmslxerr",
)
#: Cases of the Anselin-Kelejian test: no spatial lag, or the general case.
AK_CASES = ("nosp", "gen")
_KOLEY_BERA = {"lmwx", "lmspdurbin", "rlmwx", "rlmdurlag", "lmslxerr"}


def _chi2(stat: float, df: int) -> tuple[float, float]:
    return float(stat), float(stats.chi2.sf(stat, df))


def _trace_w(w: WeightsOperator) -> float:
    """``tr(W)``: exact for sparse and raster weights, else a Hutchinson estimate."""
    if isinstance(w, RasterWeights):
        return 0.0
    if isinstance(w, SparseWeights):
        return float(w.to_scipy().diagonal().sum())
    with torch.no_grad():
        vals = [
            to_cpu64((Z * w._matmat(Z)).sum(0))
            for Z, _ in probe_batches(w.n, 64, 16, 0, w.device, w.dtype)
        ]
    return float(torch.cat(vals).mean())


class SpatialDiagCache:
    r"""Shared products for the spatial diagnostics of one regression.

    The counterpart of ``spreg.diagnostics_sp.spDcache``. On construction it
    computes ``W [u, y, X]`` with a single product and the float64 Gram matrix
    of ``[u, y, X, Wu, Wy, WX]``. Moran's variance adds ``W'X`` on first use.

    Parameters
    ----------
    u : array-like or torch.Tensor, shape (n,) or (n, 1)
        OLS residuals.
    X : array-like or torch.Tensor, shape (n, k)
        Regressors, including the constant.
    w : WeightsOperator, Graph, W, or sparse matrix
        Spatial weights. Anything other than a :class:`~torchspreg.WeightsOperator`
        becomes a CPU :class:`~torchspreg.SparseWeights`.
    y : array-like or torch.Tensor, shape (n,) or (n, 1), optional
        Dependent variable. Needed only for the LM tests.

    Attributes
    ----------
    w : WeightsOperator
    n, k : int
    xtx, xtxi : numpy.ndarray
        ``X'X`` and its inverse (float64).
    betas : numpy.ndarray or None
        ``(X'X)^-1 X'y`` when ``y`` is given.
    utu, sig2n : float
        ``u'u`` and ``u'u / n``.
    wu, wy, wx : torch.Tensor
        Spatial lags on the device of ``w`` (``wy`` is ``None`` without ``y``).
    """

    def __init__(self, u, X, w, y=None):
        if not isinstance(w, WeightsOperator):
            w = SparseWeights(_to_csr(w))
        self.w = w
        dev, dt = w.device, w.dtype
        u = _as_column_tensor(u, dev, dt, "u")
        X = _as_column_tensor(X, dev, dt, "X")
        cols = [u] if y is None else [u, _as_column_tensor(y, dev, dt, "y")]
        if u.shape[1] != 1 or cols[-1].shape[1] != 1:
            raise ValueError("u and y must be single columns")
        Z = torch.cat([*cols, X], dim=1)
        if Z.shape[0] != w.n:
            raise ValueError(f"weights have {w.n} rows but the data have {Z.shape[0]}")
        self.n, self.k = X.shape
        self._u, self._X, self._has_y = u, X, y is not None
        p = Z.shape[1]
        with torch.no_grad():
            WZ = w.matmat(Z)
            self._G = _gram(torch.cat([Z, WZ], dim=1))
        self.wu, self.wx = WZ[:, :1], WZ[:, p - self.k :]
        self.wy = WZ[:, 1:2] if self._has_y else None
        # index blocks of the Gram matrix
        j = len(cols)
        self._iu, self._ix = 0, slice(j, p)
        self._iwu, self._iwy, self._iwx = p, p + 1, slice(p + j, 2 * p)
        G = self._G
        self.xtx = G[self._ix, self._ix]
        self.xtxi = np.linalg.inv(self.xtx)
        self.utu = float(G[0, 0])
        self.sig2n = self.utu / self.n
        self.betas = self.xtxi @ G[self._ix, 1] if self._has_y else None
        self._uxtux = None

    # -- Gram blocks -------------------------------------------------------------
    @property
    def utwu(self) -> float:
        """``u'Wu``."""
        return float(self._G[self._iu, self._iwu])

    @property
    def xtwx(self) -> np.ndarray:
        """``X'WX`` (k x k)."""
        return self._G[self._ix, self._iwx]

    @property
    def utwx(self) -> np.ndarray:
        """``u'WX`` (k,)."""
        return self._G[self._iu, self._iwx]

    @property
    def uxtux(self) -> np.ndarray:
        """``(UX)'(UX)`` with ``U = (W + W') / 2`` (one product with ``W'``)."""
        if self._uxtux is None:
            with torch.no_grad():
                UX = 0.5 * (self.wx + self.w.rmatmat(self._X))
                self._uxtux = _gram(UX)
        return self._uxtux

    # -- tests ---------------------------------------------------------------------
    def lm_tests(self, tests="all", x_lag=None) -> dict[str, tuple[float, float]]:
        """The LM tests of ``spreg.LMtests``; see :func:`lm_tests`."""
        if not self._has_y:
            raise ValueError("the LM tests need y; build the cache with y")
        tests = _select_tests(tests)
        G, s, T = self._G, self.sig2n, self.w.s1
        lag = _lag_columns(x_lag, self._X)
        kx = lag.size
        # V = [W yhat, W X_lag] = WX L
        L = np.zeros((self.k, 1 + kx))
        L[:, 0] = self.betas
        L[lag, np.arange(1, 1 + kx)] = 1.0
        utV, VtMV = self._project(L)  # [u'W yhat, u'W X_lag], V'MV
        uWu = self.utwu / s
        uWy = float(G[self._iu, self._iwy]) / s
        # u'Wy - u'Wu = u'W yhat, taken directly to avoid cancellation in float32
        rlml = (utV[0] / s) ** 2 / (VtMV[0, 0] / s)
        nj = VtMV[0, 0] / s + T  # n * J in spreg
        out = {
            "lme": _chi2(uWu**2 / T, 1),
            "lml": _chi2(uWy**2 / nj, 1),
            "rlme": _chi2((uWu - T * uWy / nj) ** 2 / (T * (1.0 - T / nj)), 1),
            "rlml": _chi2(rlml, 1),
        }
        out["sarma"] = _chi2(rlml + out["lme"][0], 2)
        if tests & _KOLEY_BERA:
            if kx == 0:
                raise ValueError("the Koley-Bera tests need at least one lagged column")
            g = utV[1:]
            lmwx = g @ np.linalg.solve(VtMV[1:, 1:], g) / s
            H = VtMV.copy()
            H[0, 0] += T * s
            d = np.concatenate([[G[self._iu, self._iwy]], g])
            spd = d @ np.linalg.solve(H, d) / s
            out["lmwx"] = _chi2(lmwx, kx)
            out["lmspdurbin"] = _chi2(spd, kx + 1)
            out["rlmwx"] = _chi2(spd - out["lml"][0], kx)
            out["rlmdurlag"] = _chi2(spd - lmwx, 1)
            out["lmslxerr"] = _chi2(out["lme"][0] + lmwx, kx + 1)
        return {t: out[t] for t in LM_TESTS if t in tests}

    def _project(self, L: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``u'V`` and ``V'MV`` for ``V = (W X) L``, from ``MV`` on the device.

        The Gram forms ``V'V - (X'V)'(X'X)^-1 (X'V)`` and ``u'V`` cancel
        catastrophically when ``WX`` is close to the span of ``X`` (smooth
        covariates on a raster), so ``MV`` is formed by projection with one
        refinement step, and ``u'V = u'MV`` since ``u`` is orthogonal to ``X``.
        """
        with torch.no_grad():
            X = self._X
            R = self.wx @ torch.from_numpy(L).to(X.device, X.dtype)
            for _ in range(2):
                XtR = to_cpu64(X.T @ R).numpy()
                R = R - X @ torch.from_numpy(self.xtxi @ XtR).to(X.device, X.dtype)
            G = _gram(torch.cat([self._u, R], dim=1))
        return G[0, 1:], G[1:, 1:]

    def moran_i(self) -> float:
        """Moran's I of the residuals, ``n u'Wu / (S0 u'u)``."""
        return self.n * self.utwu / (self.w.s0 * self.utu)

    def ak(self, varb=None, case: str = "gen") -> dict[str, float]:
        """Anselin-Kelejian test, ``X`` being the regressors ``Z``; see :func:`ak_test`.

        Parameters
        ----------
        varb : array-like, shape (k, k), optional
            :math:`[Z'H (H'H)^{-1} H'Z]^{-1}`; required with ``case="gen"``.
        case : {"gen", "nosp"}
            General case or no spatial lag among the regressors.

        Returns
        -------
        dict
            ``mi``, ``ak`` and ``p``.
        """
        _check_ak_case(case)
        uwu = self.utwu / self.sig2n
        denom = self.w.s1
        if case == "gen":
            if varb is None:
                raise ValueError("the general AK test needs varb")
            g = self.utwx
            denom = (
                denom + 4.0 * float(g @ np.asarray(varb, np.float64) @ g) / self.sig2n
            )
        stat = uwu**2 / denom
        return {
            "mi": self.moran_i(),
            "ak": float(stat),
            "p": float(stats.chi2.sf(stat, 1)),
        }

    def moran(self, z: bool = True, keep_diag: bool = False) -> dict[str, float]:
        """Moran's I with its normal-theory moments; see :func:`moran_res`."""
        out = {"I": self.moran_i()}
        if not z:
            return out
        n, k, s0, G = self.n, self.k, self.w.s0, self.xtxi
        A = G @ (0.5 * (self.xtwx + self.xtwx.T))
        trA = float(np.trace(A))
        trmw = (_trace_w(self.w) if keep_diag else 0.0) - trA
        eI = n * trmw / (s0 * (n - k))
        quad = self.w.s1 + 2.0 * np.trace(A @ A) - 4.0 * np.trace(G @ self.uxtux)
        vI = (n / s0) ** 2 * (quad + trmw**2) / ((n - k) * (n - k + 2.0)) - eI**2
        zI = (out["I"] - eI) / np.sqrt(vI)
        p = float(2.0 * stats.norm.sf(abs(zI)))
        out.update(eI=float(eI), vI=float(vI), zI=float(zI), p_norm=p)
        return out


def _select_tests(tests) -> set[str]:
    if isinstance(tests, str):
        tests = [tests]
    tests = set(LM_TESTS) if "all" in tests else set(tests)
    bad = tests - set(LM_TESTS)
    if bad:
        raise ValueError(f"unknown tests {sorted(bad)}; choose from {LM_TESTS}")
    return tests


def _lag_columns(x_lag, X: torch.Tensor) -> np.ndarray:
    """Indices of the columns of ``X`` lagged by the Koley-Bera tests."""
    k = X.shape[1]
    if x_lag is None:  # every non-constant column
        return np.flatnonzero(to_cpu64((X[:1] != X).any(0)).numpy())
    x_lag = np.asarray(x_lag)
    if x_lag.dtype != bool:
        x_lag = x_lag.astype(np.int64)
    return np.atleast_1d(np.arange(k)[x_lag])


def lm_tests(u, y, X, w, tests="all", *, x_lag=None) -> dict[str, tuple[float, float]]:
    r"""Lagrange multiplier tests for spatial dependence in OLS residuals.

    Matrix-free counterparts of ``spreg.LMtests``: the classic tests of Anselin
    (1988) and Anselin et al. (1996), and the SLX / spatial Durbin tests of
    Koley and Bera (2024).

    Parameters
    ----------
    u : array-like or torch.Tensor, shape (n,) or (n, 1)
        OLS residuals of ``y`` on ``X``.
    y : array-like or torch.Tensor, shape (n,) or (n, 1)
        Dependent variable.
    X : array-like or torch.Tensor, shape (n, k)
        Regressors, including the constant.
    w : WeightsOperator, Graph, W, or sparse matrix
        Spatial weights; any :class:`~torchspreg.WeightsOperator` works,
        row-standardized or not.
    tests : str or sequence of str
        ``"all"`` or a subset of :data:`LM_TESTS`: ``"lme"`` (LM error),
        ``"lml"`` (LM lag), ``"rlme"``, ``"rlml"`` (robust), ``"sarma"``,
        ``"lmwx"`` (LM test on WX), ``"lmspdurbin"`` (joint lag and WX),
        ``"rlmwx"``, ``"rlmdurlag"`` (robust) and ``"lmslxerr"`` (joint error
        and WX).
    x_lag : array-like of int or bool, optional
        Columns of ``X`` lagged by the Koley-Bera tests (spreg's
        ``var_type == "x"``). Defaults to every non-constant column.

    Returns
    -------
    dict
        ``{name: (statistic, p_value)}`` for each requested test, in the order
        of :data:`LM_TESTS`.

    Notes
    -----
    With :math:`\tilde\sigma^2 = u'u/n`, :math:`T = \operatorname{tr}(W'W + WW)`
    (the exact :attr:`~torchspreg.WeightsOperator.s1`) and
    :math:`nJ = (W\hat y)' M (W\hat y) / \tilde\sigma^2 + T`,

    .. math::

        LM_\lambda = \frac{(u'Wu/\tilde\sigma^2)^2}{T}, \qquad
        LM_\rho = \frac{(u'Wy/\tilde\sigma^2)^2}{nJ}.

    The Koley-Bera tests with :math:`k_x` lagged columns have :math:`k_x`
    (``lmwx``, ``rlmwx``), :math:`k_x + 1` (``lmspdurbin``, ``lmslxerr``) and
    one (``rlmdurlag``) degrees of freedom; spreg uses ``k - 1`` and ``k``,
    which agree when every non-constant column is lagged.

    References
    ----------
    Anselin, L. (1988). Lagrange multiplier test diagnostics for spatial
    dependence and spatial heterogeneity. *Geographical Analysis* 20(1), 1-17.

    Anselin, L., Bera, A. K., Florax, R. and Yoon, M. J. (1996). Simple
    diagnostic tests for spatial dependence. *Regional Science and Urban
    Economics* 26(1), 77-104.

    Koley, M. and Bera, A. K. (2024). To use, or not to use the spatial Durbin
    model? *Spatial Economic Analysis* 19(1), 30-56.

    Examples
    --------
    >>> import numpy as np
    >>> from torchspreg import RasterWeights
    >>> w = RasterWeights(np.ones((20, 20), dtype=bool), contiguity="rook")
    >>> rng = np.random.default_rng(0)
    >>> X = np.column_stack([np.ones(w.n), rng.standard_normal(w.n)])
    >>> y = X @ [1.0, 2.0] + rng.standard_normal(w.n)
    >>> u = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    >>> res = lm_tests(u, y, X, w, tests=["lme", "lml"])
    >>> sorted(res)
    ['lme', 'lml']
    """
    return SpatialDiagCache(u, X, w, y).lm_tests(tests, x_lag)


def moran_res(u, X, w, *, z: bool = True, keep_diag: bool = False) -> dict[str, float]:
    r"""Moran's I of OLS residuals with its exact normal-theory moments.

    The counterpart of ``spreg.MoranRes`` (Cliff and Ord 1981, pp. 201-203).

    Parameters
    ----------
    u : array-like or torch.Tensor, shape (n,) or (n, 1)
        OLS residuals.
    X : array-like or torch.Tensor, shape (n, k)
        Regressors, including the constant.
    w : WeightsOperator, Graph, W, or sparse matrix
        Spatial weights.
    z : bool
        Also compute the mean, variance, z-value and p-value.
    keep_diag : bool
        Keep :math:`\operatorname{tr}(W)` in :math:`\operatorname{tr}(MW) =
        \operatorname{tr}(W) - \operatorname{tr}(A)`. spreg sets it to zero,
        which is wrong for weights with self-weights (kernel weights). The
        default ``False`` reproduces spreg.

    Returns
    -------
    dict
        ``I``, and with ``z=True`` also ``eI``, ``vI``, ``zI`` and ``p_norm``
        (two-sided).

    Notes
    -----
    With :math:`U = (W + W')/2`, :math:`A = (X'X)^{-1} X'UX` and
    :math:`B = (X'X)^{-1} (UX)'(UX)`, both ``k x k``,

    .. math::

        E[I] = \frac{n \operatorname{tr}(MW)}{S_0 (n - k)}, \qquad
        V[I] = \frac{(n/S_0)^2 \left[S_1 + 2\operatorname{tr}(A^2)
        - 4\operatorname{tr}(B) + \operatorname{tr}(MW)^2\right]}
        {(n - k)(n - k + 2)} - E[I]^2,

    which equals :math:`(n/S_0)^2 [\operatorname{tr}(MWMW') +
    \operatorname{tr}(MWMW) + \operatorname{tr}(MW)^2] / ((n-k)(n-k+2)) -
    E[I]^2`.

    References
    ----------
    Cliff, A. D. and Ord, J. K. (1981). *Spatial Processes: Models and
    Applications*. Pion, London.

    Examples
    --------
    >>> import numpy as np
    >>> from torchspreg import RasterWeights
    >>> w = RasterWeights(np.ones((20, 20), dtype=bool), contiguity="rook")
    >>> rng = np.random.default_rng(0)
    >>> X = np.column_stack([np.ones(w.n), rng.standard_normal(w.n)])
    >>> u = rng.standard_normal(w.n)
    >>> u = u - X @ np.linalg.lstsq(X, u, rcond=None)[0]
    >>> res = moran_res(u, X, w)
    >>> sorted(res)
    ['I', 'eI', 'p_norm', 'vI', 'zI']
    """
    return SpatialDiagCache(u, X, w).moran(z, keep_diag)


def moran_i(u, w) -> float:
    """Moran's I of a residual vector, ``n u'Wu / (S0 u'u)`` (spreg ``get_mI``).

    Parameters
    ----------
    u : array-like or torch.Tensor, shape (n,) or (n, 1)
        Residuals (OLS or IV).
    w : WeightsOperator, Graph, W, or sparse matrix
        Spatial weights.

    Returns
    -------
    float
    """
    return SpatialDiagCache(u, np.ones((np.shape(u)[0], 1)), w).moran_i()


# ---------------------------------------------------------------------------
# spreg-compatible classes
# ---------------------------------------------------------------------------
def _reg_cache(reg, w, with_y: bool) -> SpatialDiagCache:
    return SpatialDiagCache(reg.u, reg.x, w, reg.y if with_y else None)


def _reg_x_lag(reg):
    """spreg's ``var_type == "x"`` columns, if the regression records them."""
    output = getattr(reg, "output", None)
    if output is not None and "var_type" in output:
        return np.asarray(output["var_type"] == "x")
    var_type = getattr(reg, "_var_type", None)
    return None if var_type is None else np.asarray(var_type) == "x"


class LMtests:
    """Lagrange multiplier tests for spatial dependence (``spreg.LMtests``).

    Parameters
    ----------
    ols : regression object
        An OLS fit with ``u``, ``y`` and ``x`` (n x k, with the constant), such
        as ``spreg.OLS`` or the torchspreg OLS. The lagged columns of the
        Koley-Bera tests are those with ``var_type == "x"`` when the fit
        records it, else every non-constant column.
    w : WeightsOperator, Graph, W, or sparse matrix
        Spatial weights.
    tests : list of str
        ``["all"]`` or a subset of :data:`LM_TESTS`.

    Attributes
    ----------
    lme, lml, rlme, rlml, sarma, lmwx, lmspdurbin, rlmwx, rlmdurlag, lmslxerr : tuple
        ``(statistic, p_value)`` of each test; see :func:`lm_tests`. Only the
        tests requested in ``tests`` and possible for the fit are set.
    """

    def __init__(
        self, ols, w, tests=("all",), *, cache: SpatialDiagCache | None = None
    ):
        cache = cache or _reg_cache(ols, w, True)
        for name, value in cache.lm_tests(tests, _reg_x_lag(ols)).items():
            setattr(self, name, value)


class MoranRes:
    """Moran's I test for regression residuals (``spreg.MoranRes``).

    Parameters
    ----------
    ols : regression object
        An OLS fit with ``u`` and ``x``.
    w : WeightsOperator, Graph, W, or sparse matrix
        Spatial weights.
    z : bool
        Also compute ``eI``, ``vI``, ``zI`` and ``p_norm``.
    keep_diag : bool
        Keep ``tr(W)`` in ``tr(MW)``; see :func:`moran_res`.

    Attributes
    ----------
    I : float
        Moran's I.
    eI, vI, zI, p_norm : float
        Mean, variance, z-value and two-sided p-value (with ``z=True``).
    """

    def __init__(
        self,
        ols,
        w,
        z: bool = False,
        *,
        keep_diag: bool = False,
        cache: SpatialDiagCache | None = None,
    ):
        cache = cache or _reg_cache(ols, w, False)
        for name, value in cache.moran(z, keep_diag).items():
            setattr(self, name, value)


# ---------------------------------------------------------------------------
# Anselin-Kelejian test for IV residuals
# ---------------------------------------------------------------------------
def _check_ak_case(case) -> None:
    if case not in AK_CASES:
        raise ValueError(
            f"case must be 'nosp' (no spatial endogenous regressor) or 'gen' "
            f"(general case: spatial lag and endogenous regressors), got {case!r}"
        )


def ak_test(u, z, varb, w, case: str = "gen") -> dict[str, float]:
    r"""Anselin-Kelejian test for spatial error dependence in IV residuals.

    The Moran-type test of Anselin and Kelejian (1997) after 2SLS or spatial
    2SLS: ``spreg.diagnostics_sp.AKtest``. The only product with the weights
    is ``W [u, Z]``; :math:`S_0` and :math:`S_1` are the exact traces of the
    :class:`~torchspreg.WeightsOperator`.

    Parameters
    ----------
    u : array-like or torch.Tensor, shape (n,) or (n, 1)
        IV residuals ``y - Z betas``.
    z : array-like or torch.Tensor, shape (n, k)
        Regressors (exogenous, endogenous and, for spatial 2SLS, ``Wy``).
    varb : array-like, shape (k, k)
        :math:`[Z'H (H'H)^{-1} H'Z]^{-1}`. Unused with ``case="nosp"``.
    w : WeightsOperator, Graph, W, or sparse matrix
        Spatial weights.
    case : {"gen", "nosp"}
        ``"gen"``: the general case (endogenous regressors, possibly a spatial
        lag). ``"nosp"``: no spatially lagged dependent variable among the
        regressors, where the statistic reduces to the LM error test.

    Returns
    -------
    dict
        ``mi`` (Moran's I of ``u``), ``ak`` (the statistic, chi-squared with
        one degree of freedom) and ``p``.

    Raises
    ------
    ValueError
        For an unknown ``case``.

    Notes
    -----
    With :math:`\tilde\sigma^2 = u'u / n` and :math:`T = S_1 =
    \operatorname{tr}(W'W + WW)`,

    .. math::

        AK = \frac{(u'Wu / \tilde\sigma^2)^2}
        {T + (4 / \tilde\sigma^2)\,(u'WZ)\,\mathrm{varb}\,(Z'W'u)}

    in the general case, and :math:`(u'Wu/\tilde\sigma^2)^2 / T` with
    ``case="nosp"``. spreg's summaries (``TSLS.ak_test``, ``GM_Lag.ak_test``)
    use the general case, while ``AKtest`` defaults to ``"nosp"``; the two
    differ for 2SLS (on columbus, CRIME on INC and HOVAL with HOVAL
    instrumented by DISCBD and queen weights: 1.096 against 3.751).

    References
    ----------
    Anselin, L. and Kelejian, H. H. (1997). Testing for spatial error
    autocorrelation in the presence of endogenous regressors. *International
    Regional Science Review* 20(1-2), 153-182.

    Examples
    --------
    >>> import numpy as np
    >>> from torchspreg import RasterWeights
    >>> w = RasterWeights(np.ones((20, 20), dtype=bool), contiguity="rook")
    >>> rng = np.random.default_rng(0)
    >>> z = np.column_stack([np.ones(w.n), rng.standard_normal(w.n)])
    >>> u = rng.standard_normal(w.n)
    >>> res = ak_test(u, z, np.linalg.inv(z.T @ z), w)
    >>> sorted(res)
    ['ak', 'mi', 'p']
    """
    _check_ak_case(case)
    return SpatialDiagCache(u, z, w).ak(varb, case)


def _iv_cache(iv, w) -> SpatialDiagCache:
    return SpatialDiagCache(iv.u, iv.z, w)


def akTest(iv, w, cache: SpatialDiagCache | None = None):  # noqa: N802
    """General-case Anselin-Kelejian test (``spreg.diagnostics_sp.akTest``).

    Parameters
    ----------
    iv : regression object
        A 2SLS or spatial 2SLS fit with ``u``, ``z`` and ``varb``, such as
        :class:`torchspreg.TSLS`, ``spreg.TSLS`` or ``spreg.GM_Lag``.
    w : WeightsOperator, Graph, W, or sparse matrix
        Spatial weights.
    cache : SpatialDiagCache, optional
        A cache built on ``(iv.u, iv.z, w)``.

    Returns
    -------
    tuple of numpy.float64
        ``(mi, ak, p)``.
    """
    res = (cache or _iv_cache(iv, w)).ak(iv.varb, "gen")
    return tuple(np.float64(res[key]) for key in ("mi", "ak", "p"))


class AKtest:
    """Anselin-Kelejian test for IV residuals (``spreg.AKtest``).

    Parameters
    ----------
    iv : regression object
        A 2SLS or spatial 2SLS fit with ``u``, ``z`` and ``varb``.
    w : WeightsOperator, Graph, W, or sparse matrix
        Spatial weights.
    case : {"nosp", "gen"}
        ``"nosp"`` (spreg's default): no spatial lag among the regressors, the
        LM error test of the IV residuals. ``"gen"``: the general case, which
        spreg's summaries report (see :func:`ak_test`).
    cache : SpatialDiagCache, optional
        A cache built on ``(iv.u, iv.z, w)``.

    Attributes
    ----------
    mi : numpy.float64
        Moran's I of the residuals.
    ak : numpy.float64
        Statistic (chi-squared, one degree of freedom).
    p : numpy.float64
        p-value.

    Raises
    ------
    ValueError
        For an unknown ``case`` (spreg prints a message and leaves the
        attributes unset).
    """

    def __init__(
        self, iv, w, case: str = "nosp", *, cache: SpatialDiagCache | None = None
    ):
        _check_ak_case(case)
        res = (cache or _iv_cache(iv, w)).ak(getattr(iv, "varb", None), case)
        self.mi, self.ak, self.p = (np.float64(res[k]) for k in ("mi", "ak", "p"))
