# The report keeps spreg's %-format strings verbatim, for identical summaries.
# ruff: noqa: UP031
r"""Spatial error SUR by GM and ML (``spreg.sur_error``).

:class:`SURerrorGM` and :class:`SURerrorML` are drop-in counterparts of
``spreg.SURerrorGM`` and ``spreg.SURerrorML`` (Anselin 1988, ch. 10; Anselin
2016): ``G`` equations :math:`y_r = X_r \beta_r + u_r`,
:math:`u_r = \lambda_r W u_r + \varepsilon_r`, with
:math:`E[\varepsilon_r \varepsilon_s'] = \sigma_{rs} I`.

* GM: Kelejian-Prucha moments of each equation's OLS residuals give
  :math:`\lambda_r`; one FGLS step on the filtered data
  :math:`y_r - \lambda_r W y_r`, :math:`X_r - \lambda_r W X_r` gives
  :math:`\beta`.
* ML: per-equation ML error estimates start an alternation of FGLS for
  :math:`\beta` and L-BFGS-B over the :math:`\lambda` vector of the
  concentrated log likelihood
  :math:`-\tfrac n2 \log|\Sigma(\lambda)| + \sum_r \log|I - \lambda_r W|`,
  until it changes by at most ``epsilon``.

The data pass is one product of the weights with ``[X_r, y_r]`` and one
streamed Gram matrix of ``[X_r, y_r, W X_r, W y_r]`` for all equations. Every
filtered cross product, FGLS step and :math:`\Sigma(\lambda)` of the
iterations is then ``p x p`` algebra on the CPU. One log-determinant object
serves every :math:`\lambda_r` (exact sparse LU by default, as spreg, or the
matrix-free Chebyshev and Monte Carlo moments of :mod:`torchspreg.logdet`).
The covariance of the ML :math:`\lambda` and :math:`\Sigma`
(:func:`surerrvm`) needs :math:`\mathrm{tr}(D_i)`, :math:`\mathrm{tr}(D_i^2)`
and :math:`\mathrm{tr}(D_i'D_j)`, :math:`D_i = W (I - \lambda_i W)^{-1}`:
dense for small ``n``, otherwise from the log-determinant derivatives and
Hutchinson estimates with probes shared by all equations. spreg inverts a
dense ``n x n`` matrix ``G (G + 1) / 2`` times.

Examples
--------
>>> import geopandas as gpd, libpysal
>>> from libpysal.graph import Graph
>>> from torchspreg import SURerrorML
>>> df = gpd.read_file(libpysal.examples.get_path("NAT.shp"))  # doctest: +SKIP
>>> w = Graph.build_contiguity(df, rook=False).transform("r")  # doctest: +SKIP
>>> reg = SURerrorML(
...     ["HR80", "HR90"], [["PS80", "UE80"], ["PS90", "UE90"]], w, df=df, vm=True
... )  # doctest: +SKIP
>>> reg.lamsur.ravel().round(4)  # doctest: +SKIP
array([0.5436, 0.5045])
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import numpy.linalg as la
import scipy.sparse as sp
import torch
from scipy import stats
from scipy.optimize import minimize, minimize_scalar

from . import _spreg_compat as C  # noqa: N812
from . import regimes as R  # noqa: N812
from . import sur as S  # noqa: N812
from ._attrdoc import attributes
from ._config import CPU64, as_cpu64
from ._probes import probe_batches
from .diagnostics_sur import _operator, lam_setp, sur_chow, sur_setp
from .error_sp import optim_moments
from .logdet import make_logdet
from .operators import WeightsOperator, spreg_matmat
from .solve import _DENSE_TRACE_MAX_N, resolvent
from .sur_utils import _as_2d, _sur_est, _to_tensor, check_k, sur_corr

__all__ = ["BaseSURerrorGM", "BaseSURerrorML", "SURerrorGM", "SURerrorML", "surerrvm"]

#: spreg helpers this module reimplements: spreg name -> how torchspreg does
#: it. Collected into :data:`torchspreg._spreg_compat.REIMPLEMENTED`.
_REIMPLEMENTED: dict[str, str] = {
    "spreg.sur_error.BaseSURerrorGM, _momentsGM_sur_Error (SURerrorGM)": (
        "sur_error: one Gram of [X_r, y_r, W X_r, W y_r]; KP98 moments of the "
        "n x G OLS residuals from two products with W; filtered cross "
        "products and the FGLS step are p x p algebra"
    ),
    "spreg.sur_error.BaseSURerrorML, clik, jacob (SURerrorML)": (
        "sur_error: Sigma(lambda) from the same Gram, one LogDet for every "
        "lambda (LU as spreg, or matrix-free); spreg's L-BFGS-B steps"
    ),
    "spreg.ml_error.err_c_loglik_sp (SURerrorML)": (
        "sur_error._err_start: Gram algebra and the LogDet; with regimes "
        "spreg's returns inf on its sparse design (spreg_compat=True keeps "
        "spreg's start values and errllik = -inf)"
    ),
    "spreg.sur_error.surerrvm (SURerrorML)": (
        "sur_error.surerrvm: dense D_i once per equation for small n, else "
        "log-determinant derivatives and shared-probe Hutchinson traces; "
        "spreg inverts a dense n x n matrix G (G + 1) / 2 times"
    ),
    "spreg.summary_output.SUR (SURerrorGM, SURerrorML)": (
        "sur_error._summary: the legacy report with lambda, same text"
    ),
    "spreg.regimes.buildR, wald_test (SURerrorML)": (
        "torchspreg.regimes.buildR, wald_test"
    ),
}

_LN2PI = math.log(2.0 * math.pi)
#: lambda bounds of the gradient-based search (log|I - lambda W| is -inf at 1)
_ML_BOUND = 1.0 - 1e-6
_MAX_ROUNDS = 500


# ---------------------------------------------------------------------------
# the system: [X_r, y_r, W X_r, W y_r] on one stack


class _ErrorSystem:
    """Data, lags and designs of a spatial error SUR on one :class:`_Stack`.

    ``TX[r]``, ``Ty[r]``, ``TWX[r]`` and ``TWy[r]`` select ``X_r``, ``y_r``
    and their lags; with regimes ``TX[r]`` is spreg's regime design and
    ``TWX[r]`` the lag of it (``W (X_r 1_j)``, not regime-structured).
    """

    def __init__(self, bigy, bigX, w, device, dtype, reg=None, nr=1):  # noqa: N803
        n_eq = S._check_keys(bigy, bigX)
        device, dtype = S._device_of(bigy, device, dtype)
        y = [_to_tensor(_as_2d(bigy[r], "bigy"), device, dtype) for r in range(n_eq)]
        if any(t.shape[1] != 1 for t in y):
            raise ValueError("each bigy[r] must be a single column")
        X = [_to_tensor(_as_2d(bigX[r], "bigX"), device, dtype) for r in range(n_eq)]
        n = y[0].shape[0]
        op = _operator(w, n, device=device, dtype=dtype)
        with torch.no_grad():
            if reg is not None:  # columns of the regime design, regime-major
                masks = torch.as_tensor(reg).to(device)
                masks = [(masks == j).to(dtype).unsqueeze(1) for j in range(nr)]
                XR = [torch.cat([x * m for m in masks], dim=1) for x in X]
            else:
                XR = X
            lags = spreg_matmat(op, torch.cat([*XR, *y], dim=1))
        k = [x.shape[1] for x in XR]
        cuts = np.cumsum([0, *k, *([1] * n_eq)])
        WX = [lags[:, cuts[r] : cuts[r + 1]] for r in range(n_eq)]
        Wy = [lags[:, cuts[n_eq + r] : cuts[n_eq + r + 1]] for r in range(n_eq)]

        st = S._Stack(device, dtype, regimes=reg, nr=nr)
        ix = [st.add(X[r], f"bigX[{r}]") for r in range(n_eq)]
        iy = [st.add(y[r], f"bigy[{r}]") for r in range(n_eq)]
        iwx = [st.add(WX[r]) for r in range(n_eq)]
        iwy = [st.add(Wy[r]) for r in range(n_eq)]
        st.finish()
        regi = reg is not None
        self.TX = [st.design([i], regimized=regi) for i in ix]
        self.Ty = [st.design([i]) for i in iy]
        self.TWX = [st.design([i]) for i in iwx]
        self.TWy = [st.design([i]) for i in iwy]
        self.st, self.op, self.n, self.n_eq = st, op, n, n_eq
        self.bigK = np.array([[T.shape[2]] for T in self.TX], dtype=np.int_)
        self.device, self.dtype = device, dtype
        self.lags = (WX, Wy)

    def filtered(self, lam):
        """Designs of ``X_r - lam_r W X_r`` and ``y_r - lam_r W y_r``."""
        lam = np.asarray(lam, dtype=np.float64).ravel()
        TX = [self.TX[r] - lam[r] * self.TWX[r] for r in range(self.n_eq)]
        Ty = [self.Ty[r] - lam[r] * self.TWy[r] for r in range(self.n_eq)]
        return TX, Ty

    def cross(self, TX, Ty):
        """``{(r, s): Z_r'Z_s}`` and ``{(r, s): Z_r'y_s}``."""
        m, st = self.n_eq, self.st
        XX = {(r, s): st.cross(TX[r], TX[s]) for r in range(m) for s in range(m)}
        Xy = {(r, s): st.cross(TX[r], Ty[s]) for r in range(m) for s in range(m)}
        return XX, Xy

    def resid(self, b):
        """Coefficients of ``E = [y_r - X_r b_r]`` and of ``W E``."""
        m = self.n_eq
        E = np.concatenate([self.Ty[r] - self.TX[r] @ b[r] for r in range(m)], axis=2)
        WE = np.concatenate(
            [self.TWy[r] - self.TWX[r] @ b[r] for r in range(m)], axis=2
        )
        return E, WE

    def sigma(self, b, lam) -> np.ndarray:
        """:math:`\\Sigma` of the filtered residuals ``E - W E diag(lam)``."""
        E, WE = self.resid(b)
        F = E - WE * np.asarray(lam, dtype=np.float64).reshape(1, 1, -1)
        return self.st.rcross(F, F) / self.n

    def fgls(self, lam, b):
        """spreg's FGLS step on the filtered data, Sigma from residuals ``b``."""
        XX, Xy = self.cross(*self.filtered(lam))
        sig = self.sigma(b, lam)
        b1, varb = _sur_est(XX, Xy, sig, self.bigK)
        return b1, varb, sig

    def apply(self, coef) -> np.ndarray:
        """``n x q`` values of coefficient combinations, as NumPy float64."""
        return as_cpu64(self.st.apply(coef))

    def lag_attrs(self, regimes: bool):
        """spreg's ``bigylag`` and ``bigXlag`` (sparse with regimes)."""
        WX, Wy = self.lags
        ylag = {r: as_cpu64(Wy[r]) for r in range(self.n_eq)}
        if regimes:
            Xlag = {r: sp.csr_array(as_cpu64(WX[r])) for r in range(self.n_eq)}
        else:
            Xlag = {r: as_cpu64(WX[r]) for r in range(self.n_eq)}
        return ylag, Xlag


def _data_attrs(reg, bigy, bigX, index, nr):  # noqa: N803
    """spreg's ``bigy`` and ``bigX`` attributes (regime design as CSR)."""
    m = len(bigy)
    reg.bigy = {r: S._attr(bigy[r], "bigy") for r in range(m)}
    reg.bigX = {r: S._attr(bigX[r], "bigX", index, nr) for r in range(m)}


# ---------------------------------------------------------------------------
# GM


def _moments_gm(op: WeightsOperator, u: torch.Tensor) -> dict:
    """KP98 moments ``[G, g]`` of each column of ``u`` (spreg
    ``_momentsGM_sur_Error``): two products of ``W`` with the ``n x G`` batch.
    """
    n = op.n
    with torch.no_grad():
        wu = spreg_matmat(op, u)
        wwu = spreg_matmat(op, wu)

        def colsum(a, b):
            return as_cpu64(a * b).sum(0)

        u2, wu2, uwu = colsum(u, u), colsum(wu, wu), colsum(u, wu)
        uwwu, wwu2, wwuwu = colsum(u, wwu), colsum(wwu, wwu), colsum(wwu, wu)
    tr = op.trace_wtw
    out = {}
    for r in range(u.shape[1]):
        g = np.array([[u2[r], wu2[r], uwu[r]]]).T / n
        G = (
            np.array(
                [
                    [2 * uwu[r], -wu2[r], n],
                    [2 * wwuwu[r], -wwu2[r], tr],
                    [uwwu[r] + wu2[r], -wwuwu[r], 0.0],
                ]
            )
            / n
        )
        out[r] = [G, g]
    return out


class BaseSURerrorGM:
    r"""Spatial error SUR by GM, without names or diagnostics.

    The counterpart of ``spreg.sur_error.BaseSURerrorGM``.

    Parameters
    ----------
    bigy : dict
        Dependent variable by equation (keys ``0 .. n_eq - 1``), each of
        shape (n, 1): arrays or tensors.
    bigX : dict
        Explanatory variables by equation, including the constant.
    w : weights
        libpysal ``W`` or ``Graph``, SciPy sparse or a
        :class:`~torchspreg.WeightsOperator`; never densified.
    device, dtype
        Device and floating dtype of the ``n``-length work (CPU float64 by
        default; that of tensor ``bigy[0]``).

    Attributes
    ----------
    bigy, bigX : dict
        The data by equation.
    bigylag, bigXlag : dict
        Their spatial lags.
    bigXX, bigXy : dict
        :math:`X_r'X_s` and :math:`X_r'y_s`, keyed by ``(r, s)``.
    n, n_eq : int
        Observations and equations.
    bigK : ndarray, shape (n_eq, 1)
        Number of variables by equation.
    bOLS, bSUR : dict
        OLS and spatial SUR coefficients by equation.
    olsE, bigE : ndarray, shape (n, n_eq)
        OLS and spatial SUR residuals (not filtered).
    lamsur : ndarray, shape (n_eq, 1)
        GM estimates of lambda.
    varb : ndarray
        Variance matrix of the SUR coefficients.
    sig, corr : ndarray, shape (n_eq, n_eq)
        Covariance and correlation of the filtered OLS residuals.
    device, dtype
        Device and dtype the fit ran on.

    Examples
    --------
    >>> import numpy as np, torchspreg
    >>> w = torchspreg.RasterWeights(np.ones((20, 20), bool))
    >>> rng = np.random.default_rng(0)
    >>> X = {r: np.column_stack([np.ones(400), rng.normal(size=400)]) for r in range(2)}
    >>> e = {r: rng.normal(size=(400, 1)) for r in range(2)}
    >>> y = {r: X[r] @ [[1.0], [2.0]] + e[r] for r in range(2)}
    >>> reg = BaseSURerrorGM(y, X, w)
    >>> reg.lamsur.shape, reg.varb.shape
    ((2, 1), (4, 4))
    """

    def __init__(self, bigy, bigX, w, *, device=None, dtype=None):  # noqa: N803
        self._fit_gm(bigy, bigX, w, device, dtype)
        del self._system

    def _fit_gm(self, bigy, bigX, w, device, dtype, reg=None, nr=1):  # noqa: N803
        sy = _ErrorSystem(bigy, bigX, w, device, dtype, reg, nr)
        m = sy.n_eq
        _data_attrs(self, bigy, bigX, reg, nr)
        self.n, self.n_eq, self.bigK = sy.n, m, sy.bigK
        self.bigXX, self.bigXy = sy.cross(sy.TX, sy.Ty)
        self.bOLS = {
            r: la.inv(self.bigXX[(r, r)]) @ self.bigXy[(r, r)] for r in range(m)
        }
        E_ols, WE_ols = sy.resid(self.bOLS)
        olsE = sy.st.apply(E_ols)
        moments = _moments_gm(sy.op, olsE)
        lam = np.array([[optim_moments(moments[r])] for r in range(m)])
        self.bigylag, self.bigXlag = sy.lag_attrs(reg is not None)
        b1, varb, sig = sy.fgls(lam, self.bOLS)
        E1, _ = sy.resid(b1)
        self.olsE = as_cpu64(olsE)
        self.bigE = sy.apply(E1)
        self.lamsur, self.bSUR, self.varb, self.sig = lam, b1, varb, sig
        self.corr = sur_corr(sig)
        self.device, self.dtype = sy.device, sy.dtype
        self._system = sy


# ---------------------------------------------------------------------------
# ML


def _iterated_sur(sy: _ErrorSystem, maxiter=5, epsilon=0.00001):
    """spreg's ``BaseSUR(iter=True)``: ``(bSUR, llik)``."""
    m, n = sy.n_eq, sy.n
    XX, Xy = sy.cross(sy.TX, sy.Ty)
    b = {r: la.inv(XX[(r, r)]) @ Xy[(r, r)] for r in range(m)}
    zero = np.zeros(m)
    sig = sy.sigma(b, zero)
    b, _ = _sur_est(XX, Xy, sig, sy.bigK)
    det0 = np.log(np.diag(sig)).sum()
    det1 = la.slogdet(sig)[1]
    n_iter = 0
    while np.abs(det1 - det0) > epsilon and n_iter <= maxiter:
        n_iter += 1
        det0 = det1
        sig = sy.sigma(b, zero)
        b, _ = _sur_est(XX, Xy, sig, sy.bigK)
        det1 = la.slogdet(sig)[1]
    return b, -(n / 2.0) * (m * (1.0 + _LN2PI) + det1)


def _err_start(sy: _ErrorSystem, r: int, logdet, epsilon: float):
    """Per-equation ML error estimate (spreg ``err_c_loglik_sp``, bounded search)."""
    n, st = sy.n, sy.st
    TX, Ty, TWX, TWy = sy.TX[r], sy.Ty[r], sy.TWX[r], sy.TWy[r]

    def clik(lam):
        Xs, ys = TX - lam * TWX, Ty - lam * TWy
        try:
            b = la.solve(st.cross(Xs, Xs), st.cross(Xs, ys))
        except la.LinAlgError:
            return np.inf
        c = ys - Xs @ b
        ssr = st.rcross(c, c)[0, 0]
        return (n / 2.0) * np.log(ssr / n) - logdet.value(lam)

    res = minimize_scalar(
        clik, 0.0, bounds=(-1.0, 1.0), method="bounded", options={"xatol": epsilon}
    )
    return res.x, res.fun


def _surerr_clik(sy: _ErrorSystem, b, logdet, cache: dict):
    """Negative concentrated log likelihood in lambda for residuals ``b``.

    Returns ``(f, f_and_grad)``: ``f`` as spreg's ``clik`` (any log
    determinant, values kept in ``cache``) and, for a differentiable one,
    value and gradient by autograd.
    """
    n, st = sy.n, sy.st
    E, WE = sy.resid(b)
    GEE, GEW, GWW = st.rcross(E, E), st.rcross(E, WE), st.rcross(WE, WE)
    m = GEE.shape[0]

    def _value(v):
        # a numerical gradient moves one lambda at a time: reuse the others
        v = float(v)
        if v not in cache:
            cache[v] = logdet.value(v)
        return cache[v]

    def f(lam):
        lam = np.asarray(lam, dtype=np.float64).ravel()
        L = np.diag(lam)
        sig = (GEE - GEW @ L - L @ GEW.T + L @ GWW @ L) / n
        jac = sum(_value(v) for v in lam)
        return -(-(n / 2.0) * la.slogdet(sig)[1] + jac)

    tE, tW, tWW = (torch.from_numpy(a) for a in (GEE, GEW, GWW))

    def f_and_grad(lam):
        x = torch.tensor(np.ravel(lam), requires_grad=True, **CPU64)
        L = torch.diag(x)
        sig = (tE - tW @ L - L @ tW.T + L @ tWW @ L) / n
        val = (n / 2.0) * torch.linalg.slogdet(sig).logabsdet
        val = val - sum(logdet(x[r]) for r in range(m))
        (g,) = torch.autograd.grad(val, x)
        return float(val.detach()), g.numpy().copy()

    return f, f_and_grad


def _ml_traces(op, lam, logdet=None, how="auto", probes=32, probe_batch=16, seed=1):
    """``tr(D_i)``, ``tr(D_i^2)`` and ``tr(D_i'D_j)``, ``D_i = W (I - lam_i W)^-1``.

    ``"dense"`` forms each ``D_i`` (``n x n``, CPU); ``"stochastic"`` takes
    the first two from the derivatives of a differentiable ``logdet`` (else
    Hutchinson) and the cross terms from Hutchinson estimates with the same
    probes for every equation: one resolvent per equation per probe batch.
    """
    lam = np.asarray(lam, dtype=np.float64).ravel()
    m, n = lam.size, op.n
    if how == "auto":
        how = "dense" if n <= _DENSE_TRACE_MAX_N else "stochastic"
    t1, t2, t3 = np.zeros(m), np.zeros(m), np.zeros((m, m))
    if how == "dense":
        W = op.to_scipy().toarray()
        D = []
        for i in range(m):
            D.append(la.solve(np.eye(n) - lam[i] * W.T, W.T).T)  # W A_i^-1
            t1[i] = np.trace(D[i])
            t2[i] = np.sum(D[i] * D[i].T)
            for j in range(i + 1):
                t3[i, j] = t3[j, i] = np.sum(D[i] * D[j])
        return t1, t2, t3, how
    if how != "stochastic":
        raise ValueError(f"how must be 'auto', 'dense' or 'stochastic', got {how!r}")
    use_ld = logdet is not None and logdet.differentiable
    if use_ld:
        for i in range(m):
            t1[i], t2[i] = logdet.traces(lam[i])
    s1, s2, count, exact = np.zeros(m), np.zeros(m), 0, False
    batches = probe_batches(n, probes, probe_batch, seed, op.device, op.dtype)
    with torch.no_grad():
        for Z, is_exact in batches:
            exact = is_exact
            P = [op.matmat(resolvent(op, lam[i], Z)) for i in range(m)]
            for i in range(m):
                for j in range(i + 1):
                    t3[i, j] += float(as_cpu64((P[i] * P[j]).sum()))
                if not use_ld:
                    s1[i] += float(as_cpu64((Z * P[i]).sum()))
                    PP = op.matmat(resolvent(op, lam[i], P[i]))
                    s2[i] += float(as_cpu64((Z * PP).sum()))
            count += Z.shape[1]
    scale = 1.0 if exact else 1.0 / count
    t3 = np.tril(t3) + np.tril(t3, -1).T
    t3 *= scale
    if not use_ld:
        t1, t2 = s1 * scale, s2 * scale
    return t1, t2, t3, how


def _psi_vm(n, n_eq, sig, trDi, trDDi, trDTiDj):
    """spreg's information matrix of (lambda, vech Sigma) and its inverse."""
    sigi = la.inv(sig)
    sisi = sigi * sig
    Vll = np.diagflat(trDDi) + sisi * trDTiDj
    P = int(n_eq * (n_eq + 1) / 2)
    tlist = [(i, j) for i in range(n_eq) for j in range(i, n_eq)]
    zog = sigi * np.asarray(trDi).reshape(-1, 1)
    Vlsig = np.zeros((n_eq, P))
    for i in range(n_eq):
        for j in range(n_eq):
            Vlsig[i, tlist.index((min(i, j), max(i, j)))] = zog[i, j]
    Vsig = np.zeros((P, P))
    for ij in range(P):
        i, j = tlist[ij]
        for hk in range(P):
            h, k = tlist[hk]
            if i == j:
                if h == k:
                    Vsig[ij, hk] = 0.5 * (sigi[i, h] ** 2)
                else:
                    Vsig[ij, hk] = sigi[i, h] * sigi[i, k]
            elif h == k:
                Vsig[ij, hk] = sigi[i, h] * sigi[j, h]
            else:
                Vsig[ij, hk] = sigi[i, h] * sigi[j, k] + sigi[i, k] * sigi[j, h]
    Vsig = n * Vsig
    vbig = np.vstack((np.hstack((Vll, Vlsig)), np.hstack((Vlsig.T, Vsig))))
    return la.inv(vbig)


def surerrvm(  # noqa: PLR0913
    n,
    n_eq,
    w,
    lam,
    sig,
    *,
    how="auto",
    logdet=None,
    probes=32,
    probe_batch=16,
    seed=1,
    device=None,
    dtype=None,
):
    r"""Asymptotic covariance of the ML lambdas and Sigma (spreg ``surerrvm``).

    The inverse of the information matrix of
    :math:`(\lambda_1, \dots, \lambda_G, \mathrm{vech}\,\Sigma)` (Anselin
    1988, ch. 10), from :math:`\mathrm{tr}(D_i)`, :math:`\mathrm{tr}(D_i^2)`
    and :math:`\mathrm{tr}(D_i'D_j)`, :math:`D_i = W(I - \lambda_i W)^{-1}`.

    Parameters
    ----------
    n, n_eq : int
        Observations and equations.
    w : weights
        libpysal ``W`` or ``Graph``, SciPy sparse or a
        :class:`~torchspreg.WeightsOperator`.
    lam : array-like, shape (n_eq, 1)
        Spatial error coefficients.
    sig : ndarray, shape (n_eq, n_eq)
        Cross-equation covariance.
    how : {"auto", "dense", "stochastic"}
        ``"dense"`` forms each :math:`D_i` (exact, ``O(n^3)``, CPU);
        ``"stochastic"`` uses the log-determinant derivatives (if ``logdet``
        is differentiable) and Hutchinson estimates with probes shared by the
        equations. ``"auto"`` is dense for ``n <= 5000``.
    logdet : LogDet, optional
        Log-determinant whose derivatives give :math:`\mathrm{tr}(D_i)` and
        :math:`\mathrm{tr}(D_i^2)` in the stochastic mode.
    probes, probe_batch, seed
        Hutchinson settings (``probes="exact"`` uses identity columns).
    device, dtype
        Device and dtype of the products with ``W``.

    Returns
    -------
    ndarray, shape (n_eq + n_eq (n_eq + 1) / 2, n_eq + n_eq (n_eq + 1) / 2)
        Lambdas first, then :math:`\sigma_{11}, \sigma_{12}, \dots`.

    Examples
    --------
    >>> import numpy as np, torchspreg
    >>> from torchspreg.sur_error import surerrvm
    >>> w = torchspreg.RasterWeights(np.ones((10, 10), bool))
    >>> vm = surerrvm(100, 2, w, [[0.3], [0.5]], np.array([[1.0, 0.4], [0.4, 1.0]]))
    >>> vm.shape
    (5, 5)
    """
    op = _operator(w, n, device=device, dtype=dtype)
    trDi, trDDi, trDTiDj, _ = _ml_traces(
        op, lam, logdet, how, probes, probe_batch, seed
    )
    return _psi_vm(n, n_eq, np.asarray(sig, dtype=np.float64), trDi, trDDi, trDTiDj)


class BaseSURerrorML:
    r"""Spatial error SUR by ML, without names or diagnostics.

    The counterpart of ``spreg.sur_error.BaseSURerrorML``.

    Parameters
    ----------
    bigy, bigX : dict
        Data by equation (see :class:`BaseSURerrorGM`).
    w : weights
        Spatial weights (row-standardized); never densified.
    epsilon : float
        Tolerance of the per-equation bounded search and of the change in the
        concentrated log likelihood that stops the iterations.
    method : {"lu", "full", "ord", "cheb", "mc"}
        Log-determinant method (:func:`~torchspreg.logdet.make_logdet`).
        ``"lu"`` (spreg's) runs spreg's search: L-BFGS-B with a numerical
        gradient on :math:`[-1, 1]`. The differentiable methods give it the
        exact gradient (autograd) on :math:`[-1 + 10^{-6}, 1 - 10^{-6}]`.
    device, dtype
        Device and floating dtype of the ``n``-length work.
    **logdet_kw
        ``order``, ``probes``, ``probe_batch``, ``seed`` for ``"cheb"`` and
        ``"mc"``.

    Attributes
    ----------
    bigy, bigX, bigylag, bigXlag, n, n_eq, bigK
        See :class:`BaseSURerrorGM`.
    n2 : float
        ``n / 2``.
    lamols : ndarray, shape (n_eq, 1)
        Per-equation ML error estimates (the starting values).
    clikerr : float
        Their summed concentrated log likelihood (no constant).
    bSUR0 : dict
        Coefficients of the iterated (non-spatial) SUR.
    llik : float
        Its log likelihood.
    lamsur : ndarray, shape (n_eq, 1)
        ML estimates of lambda.
    bSUR, varb, sig, corr
        Coefficients, their variance and the residual covariance and
        correlation of the last FGLS step.
    bigE : ndarray, shape (n, n_eq)
        Residuals (not filtered).
    cliksurerr : float
        Concentrated log likelihood at the estimates (no constant).
    device, dtype
        Device and dtype the fit ran on.

    Examples
    --------
    >>> import numpy as np, torchspreg
    >>> w = torchspreg.RasterWeights(np.ones((20, 20), bool))
    >>> rng = np.random.default_rng(0)
    >>> X = {r: np.column_stack([np.ones(400), rng.normal(size=400)]) for r in range(2)}
    >>> e = {r: rng.normal(size=(400, 1)) for r in range(2)}
    >>> y = {r: X[r] @ [[1.0], [2.0]] + e[r] for r in range(2)}
    >>> reg = BaseSURerrorML(y, X, w)
    >>> reg.lamsur.shape, bool(reg.cliksurerr >= reg.clikerr)
    ((2, 1), True)
    """

    def __init__(  # noqa: PLR0913
        self,
        bigy,
        bigX,  # noqa: N803
        w,
        epsilon=0.0000001,
        *,
        method="lu",
        device=None,
        dtype=None,
        **logdet_kw,
    ):
        self._fit_ml(bigy, bigX, w, epsilon, method, device, dtype, logdet_kw)
        del self._system

    def _fit_ml(  # noqa: PLR0913
        self,
        bigy,
        bigX,  # noqa: N803
        w,
        epsilon,
        method,
        device,
        dtype,
        logdet_kw,
        reg=None,
        nr=1,
        inf_start=False,
    ):
        sy = _ErrorSystem(bigy, bigX, w, device, dtype, reg, nr)
        m, n = sy.n_eq, sy.n
        logdet = make_logdet(sy.op, method, **logdet_kw)
        self.n, self.n2, self.n_eq, self.bigK = n, n / 2.0, m, sy.bigK
        _data_attrs(self, bigy, bigX, reg, nr)
        self.bigylag, self.bigXlag = sy.lag_attrs(reg is not None)

        # per-equation ML error starts
        lam = np.zeros((m, 1))
        fun1 = 0.0
        for r in range(m):
            if inf_start:  # spreg with regimes: its objective is inf everywhere
                res = minimize_scalar(
                    lambda _: np.inf,
                    0.0,
                    bounds=(-1.0, 1.0),
                    method="bounded",
                    options={"xatol": epsilon},
                )
                lam[r], fun = res.x, res.fun
            else:
                lam[r], fun = _err_start(sy, r, logdet, epsilon)
            fun1 += fun
        self.lamols = lam.copy()
        self.clikerr = np.float64(-fun1)

        # SUR starting values
        b, self.llik = _iterated_sur(sy)
        self.bSUR0 = b

        # alternate FGLS for beta and L-BFGS-B over lambda
        exact_grad = logdet.differentiable and method != "lu"
        bound = _ML_BOUND if exact_grad else 1.0
        bounds = [(-bound, bound) for _ in range(m)]
        fun0, cache, rounds = 0.0, {}, 0
        while abs(fun0 - fun1) > epsilon:
            if rounds == _MAX_ROUNDS:  # spreg has no limit
                warnings.warn(
                    f"SURerrorML: no convergence in {_MAX_ROUNDS} iterations",
                    RuntimeWarning,
                    stacklevel=3,
                )
                break
            rounds += 1
            fun0 = fun1
            b, varb, sig = sy.fgls(lam, b)
            f, f_and_grad = _surerr_clik(sy, b, logdet, cache)
            if exact_grad:
                res = minimize(
                    f_and_grad,
                    np.clip(lam.ravel(), -bound, bound),
                    jac=True,
                    method="L-BFGS-B",
                    bounds=bounds,
                )
            else:
                res = minimize(
                    f, np.array(lam).flatten(), method="L-BFGS-B", bounds=bounds
                )
            lam = np.asarray(res.x, dtype=np.float64).reshape(m, 1)
            fun1 = res.fun
        E, _ = sy.resid(b)
        self.lamsur, self.bSUR, self.varb, self.sig = lam, b, varb, sig
        self.corr = sur_corr(sig)
        self.bigE = sy.apply(E)
        self.cliksurerr = np.float64(-fun1)
        self.device, self.dtype = sy.device, sy.dtype
        self._system, self._logdet = sy, logdet


# ---------------------------------------------------------------------------
# spreg's legacy report (spreg.summary_output.SUR with lambd=True)


def _lambda_row(reg, pos, eq) -> str:
    lam = reg.lamsur[pos].item()
    setp = getattr(reg, "lamsetp", None)
    if setp is None:  # spreg prints lambda alone without its covariance
        return "%20s    %12.7f    \n" % ("lambda_" + str(eq + 1), lam)
    return S._COEF % (
        "lambda_" + str(eq + 1),
        lam,
        setp[0][pos][0],
        setp[1][pos][0],
        setp[2][pos][0],
    )


def _summary(reg, *, ml, nonspat_diag, spat_diag, regimes, compat):
    """spreg's SUR error report (``summary_output.SUR``, ``lambd=True``)."""
    nreg = len(reg.regimes_set) if regimes else 1
    title = f"SUMMARY OF OUTPUT: {reg.title}\n"
    out = "REGRESSION\n----------\n" + title + "-" * (len(title) - 1) + "\n"
    out += "%-20s:%12s\n" % ("Data set", reg.name_ds)
    out += "%-20s:%12s\n" % ("Weights matrix", reg.name_w)
    out += "%-20s:%12d                %-22s:%12d\n" % (
        "Number of Equations",
        reg.n_eq,
        "Number of Observations",
        reg.n,
    )
    if ml:  # no iteration count: spreg's object has none
        out += "%-20s:%12.3f\n" % ("Log likelihood (SUR)", reg.llik)
        out += "%-20s:%12.3f                %-22s:%12.3f\n" % (
            "Log likel. (error)",
            reg.errllik,
            "Log likel. (SUR error)",
            reg.surerrllik,
        )
    out += "----------\n\n"
    mid = "Regimes variable: %s\n" % reg.name_regimes if regimes else ""
    for pos, eq in enumerate(reg.name_bigy):
        out += S._equation_head(reg, pos, eq) + S._COEF_HEAD
        out += S._coef_rows(reg, reg.bSUR, reg.sur_inf, eq, nreg)
        out += _lambda_row(reg, pos, eq) + S._RULE + mid
        if regimes:
            out += S._chow_within(reg, eq, compat)
        out += "\n"
    if ml and (nonspat_diag or spat_diag):
        out += "\nREGRESSION DIAGNOSTICS\n" + S._TEST_HEAD
        rows = []
        if nonspat_diag:
            rows.append(("LR test on Sigma", reg.lrtest))
        if spat_diag:
            rows.append(("LR test on lambda", reg.likrlambda))
            if reg.vm is not None:
                rows.append(("Joint significance (lambda)", reg.joinlam))
        out += "".join(S._TEST % (label, t[1], t[0], t[2]) for label, t in rows)
    chow_lam = getattr(reg, "lamtest", None) is not None
    if (nonspat_diag or (spat_diag and chow_lam)) and reg.surchow is not None:
        out += "\nOTHER DIAGNOSTICS - CHOW TEST BETWEEN EQUATIONS\n"
        out += " " * 32 + "VARIABLES         DF       VALUE           PROB\n"
        if nonspat_diag:
            out += S._surchow_rows(reg, False, nreg)
        if spat_diag and chow_lam:
            t = reg.lamtest
            out += S._TEST % ("lambda", t[1], t[0], t[2])
    out += "\nERROR CORRELATION MATRIX\n"
    out += "".join("%12s" % f"EQUATION {i + 1}" for i in range(reg.n_eq)) + "\n"
    out += "".join("".join("%12.6f" % v for v in row) + "\n" for row in reg.corr)
    return out + S._END


# ---------------------------------------------------------------------------
# spreg-compatible user classes


def _setup(reg, bigy, bigX, df, w, regimes, names, space_id, time_id):  # noqa: N803
    """List input, names and regimes as spreg's SUR error classes."""
    name_bigy, name_bigX, name_ds, name_w, name_regimes = names
    if S._check_lists([bigy, bigX], "bigy and bigX"):
        bigy, bigX, name_bigy, name_bigX = S._lists_to_dicts(
            df, [bigy, bigX], space_id, time_id
        )
    reg.name_ds = C.USER.set_name_ds(name_ds)
    reg.name_w = C.name_w(name_w, w)
    reg.n_eq = n_eq = len(bigy)
    if name_bigy:
        reg.name_bigy = name_bigy
    else:
        reg.name_bigy = {r: f"dep_var_{r}" for r in range(n_eq)}
    if name_bigX is None:
        name_bigX = {
            r: [f"Constant_{r + 1}"]
            + [f"var_{i + 1}_{r + 1}" for i in range(bigX[r].shape[1] - 1)]
            for r in range(n_eq)
        }
    kx = [bigX[r].shape[1] for r in range(n_eq)]
    index, nr = None, 1
    if regimes is not None:
        index = S._set_regimes(reg, regimes, name_regimes, bigy[0].shape[0], kx)
        nr = reg.nr
        reg.name_x_r = name_bigX
        reg.name_bigX = {
            r: S._regime_names(name_bigX[r], reg.regimes_set) for r in range(n_eq)
        }
        reg.kr, reg.kf, reg.kryd = kx[-1], 0, 0  # spreg: from its last call
    else:
        reg.name_bigX = name_bigX
    return bigy, bigX, index, nr, kx


def _finish(reg, regimes, kx, compat, **summary_kw):
    """Chow tests (between equations and across regimes) and the summary."""
    reg.surchow = (
        sur_chow(reg.n_eq, reg.bigK, reg.bSUR, reg.varb) if check_k(reg.bigK) else None
    )
    if regimes is not None:
        reg.chow_regimes = S._chow_regimes(reg, reg.bSUR, kx, [0] * reg.n_eq, compat)
    reg.summary = _summary(
        reg, regimes=regimes is not None, compat=compat, **summary_kw
    )


@attributes(
    (
        "bigK bigX bigXX bigXlag bigXy bigy bigylag device dtype n n_eq name_bigX "
        "name_bigy name_ds name_w"
    ),
    regimes=(
        "cols2regi constant_regi kf kr kryd name_regimes name_x_r nr regime_err_sep "
        "regimes regimes_set"
    ),
)
class SURerrorGM(BaseSURerrorGM):
    r"""Spatial error SUR by GM, with spreg's interface and report.

    The counterpart of ``spreg.SURerrorGM``: KP98 moments of each equation's
    OLS residuals give :math:`\lambda_r`, then one FGLS step on the filtered
    data.

    Parameters
    ----------
    bigy : list of str or dict
        Dependent variable of each equation: names in ``df``, or a dictionary
        of (n, 1) arrays or tensors.
    bigX : list of list of str or dict
        Explanatory variables of each equation: names in ``df`` (a constant is
        added), or arrays that include the constant.
    w : weights
        libpysal ``W`` or ``Graph``, SciPy sparse or a
        :class:`~torchspreg.WeightsOperator`; never densified.
    df : pandas.DataFrame, optional
        Data, required with list input.
    regimes : list or array, optional
        Regime of each observation; every coefficient varies by regime,
        lambda does not.
    nonspat_diag : bool
        Chow tests of the coefficients across equations.
    spat_diag, vm : bool
        Unused, as in spreg.
    name_bigy, name_bigX : dict, optional
        Variable names by equation.
    name_ds, name_w, name_regimes : str, optional
        Names of the data set, weights and regimes variable.
    space_id, time_id : str or list of str, optional
        Unit and period variables of the splm format.
    spreg_compat : bool
        Print spreg's degrees of freedom of the global Chow test with regimes.
    device, dtype
        Device and floating dtype of the ``n``-length work.

    Attributes
    ----------
    lamsur, bSUR, varb, sig, corr, bigE, olsE, bOLS
        See :class:`BaseSURerrorGM` (also ``bigXX``, ``bigXy``, ``bigylag``,
        ``bigXlag``, ``bigK``, ``n``, ``n_eq``).
    sur_inf : dict
        Standard error, z value and p-value by equation.
    surchow : list of tuple or None
        Chow test of each coefficient across equations (equal ``k`` only).
    chow_regimes : dict
        Chow tests across regimes by equation. Only with ``regimes``.
    title, summary : str
        spreg's title and report.

    Examples
    --------
    >>> import geopandas as gpd, libpysal
    >>> from libpysal.graph import Graph
    >>> df = gpd.read_file(libpysal.examples.get_path("NAT.shp"))  # doctest: +SKIP
    >>> w = Graph.build_contiguity(df, rook=False).transform("r")  # doctest: +SKIP
    >>> reg = SURerrorGM(
    ...     ["HR80", "HR90"], [["PS80", "UE80"], ["PS90", "UE90"]], w, df=df
    ... )  # doctest: +SKIP
    >>> reg.lamsur.ravel().round(4)  # doctest: +SKIP
    array([0.551 , 0.5236])
    """

    def __init__(  # noqa: PLR0913
        self,
        bigy,
        bigX,  # noqa: N803
        w,
        df=None,
        regimes=None,
        nonspat_diag=True,
        spat_diag=False,
        vm=False,  # noqa: ARG002 (unused, as in spreg)
        name_bigy=None,
        name_bigX=None,  # noqa: N803
        name_ds=None,
        name_w=None,
        name_regimes=None,
        *,
        space_id=None,
        time_id=None,
        spreg_compat=False,
        device=None,
        dtype=None,
    ):
        names = (name_bigy, name_bigX, name_ds, name_w, name_regimes)
        bigy, bigX, index, nr, kx = _setup(
            self, bigy, bigX, df, w, regimes, names, space_id, time_id
        )
        self._fit_gm(bigy, bigX, w, device, dtype, reg=index, nr=nr)
        del self._system
        self.sur_inf = sur_setp(self.bSUR, self.varb)
        self.title = "SEEMINGLY UNRELATED REGRESSIONS (SUR) - GM SPATIAL ERROR MODEL"
        if regimes is not None:
            self.title = "SUR - GM SPATIAL ERROR MODEL WITH REGIMES"
        _finish(
            self,
            regimes,
            kx,
            spreg_compat,
            ml=False,
            nonspat_diag=nonspat_diag,
            spat_diag=spat_diag,
        )


@attributes(
    (
        "bigK bigX bigXlag bigy bigylag clikerr cliksurerr device dtype n n2 n_eq "
        "name_bigX name_bigy name_ds name_w"
    ),
    regimes=(
        "cols2regi constant_regi kf kr kryd name_regimes name_x_r nr regime_err_sep "
        "regimes regimes_set"
    ),
)
class SURerrorML(BaseSURerrorML):
    r"""Spatial error SUR by ML, with spreg's interface, tests and report.

    The counterpart of ``spreg.SURerrorML``.

    Parameters
    ----------
    bigy, bigX, w, df, regimes
        See :class:`SURerrorGM`.
    nonspat_diag : bool
        LR test on the off-diagonal elements of Sigma (``lrtest``) and Chow
        tests across equations.
    spat_diag : bool
        LR test on the lambdas (``likrlambda``); with ``vm`` also their Wald
        tests (``joinlam``, and ``lamtest`` in the report).
    vm : bool
        Covariance of lambda and Sigma (:func:`surerrvm`), their standard
        errors (``lamsetp``) and the Wald test of equal lambdas (``lamtest``).
    epsilon : float
        Convergence tolerance (see :class:`BaseSURerrorML`).
    name_bigy, name_bigX, name_ds, name_w, name_regimes
        Names (see :class:`SURerrorGM`).
    space_id, time_id : str or list of str, optional
        Unit and period variables of the splm format.
    method : {"lu", "full", "ord", "cheb", "mc"}
        Log-determinant method (see :class:`BaseSURerrorML`).
    vm_traces : {"auto", "dense", "stochastic"}
        Traces of :func:`surerrvm`.
    trace_probes : int or "exact"
        Hutchinson probes of the stochastic traces.
    spreg_compat : bool
        With regimes, reproduce spreg's starting values and ``errllik`` (see
        Notes) and its degrees of freedom of the global Chow test.
    device, dtype, **logdet_kw
        See :class:`BaseSURerrorML`.

    Attributes
    ----------
    lamsur, bSUR, varb, sig, corr, bigE, lamols, bSUR0, llik
        See :class:`BaseSURerrorML` (also ``clikerr``, ``cliksurerr``,
        ``bigylag``, ``bigXlag``, ``bigK``, ``n``, ``n2``, ``n_eq``).
    errllik, surerrllik : float
        Log likelihoods of the separate ML error models and of the SUR error
        model.
    sur_inf : dict
        Standard error, z value and p-value by equation.
    lrtest, likrlambda : tuple or None
        ``(statistic, df, p-value)`` of the LR tests on Sigma's off-diagonal
        elements and on the lambdas.
    vm : ndarray or None
        Covariance of (lambdas, vech Sigma).
    lamsetp : tuple or None
        ``(se, z, p)`` of the lambdas.
    lamtest, joinlam : tuple or None
        Wald tests of equal lambdas and of all lambdas zero.
    surchow : list of tuple or None
        Chow test of each coefficient across equations (equal ``k`` only).
    chow_regimes : dict
        Chow tests across regimes by equation. Only with ``regimes``.
    title, summary : str
        spreg's title and report.

    Notes
    -----
    With regimes spreg's per-equation search fails on its sparse design
    (``err_c_loglik_sp`` returns ``inf`` everywhere): its starting values are
    0.99999995, ``errllik`` is ``-inf`` and the LR test on Sigma ``inf``.
    torchspreg fits each equation; ``spreg_compat=True`` reproduces spreg.

    spreg stops when an iteration changes the concentrated log likelihood by
    at most ``epsilon``; on NCOVR its lambdas are then about 2e-7 from the
    joint optimum. ``method="lu"`` follows spreg's steps; the differentiable
    methods solve each lambda step with the exact gradient.

    Examples
    --------
    >>> import geopandas as gpd, libpysal
    >>> from libpysal.graph import Graph
    >>> df = gpd.read_file(libpysal.examples.get_path("NAT.shp"))  # doctest: +SKIP
    >>> w = Graph.build_contiguity(df, rook=False).transform("r")  # doctest: +SKIP
    >>> reg = SURerrorML(
    ...     ["HR80", "HR90"], [["PS80", "UE80"], ["PS90", "UE90"]], w, df=df,
    ...     vm=True, spat_diag=True,
    ... )  # doctest: +SKIP
    >>> round(reg.likrlambda[0], 3), round(reg.lamtest[0], 3)  # doctest: +SKIP
    (1014.032, 1.869)
    """

    def __init__(  # noqa: PLR0913
        self,
        bigy,
        bigX,  # noqa: N803
        w,
        df=None,
        regimes=None,
        nonspat_diag=True,
        spat_diag=False,
        vm=False,
        epsilon=0.0000001,
        name_bigy=None,
        name_bigX=None,  # noqa: N803
        name_ds=None,
        name_w=None,
        name_regimes=None,
        *,
        space_id=None,
        time_id=None,
        method="lu",
        vm_traces="auto",
        trace_probes=32,
        spreg_compat=False,
        device=None,
        dtype=None,
        **logdet_kw,
    ):
        names = (name_bigy, name_bigX, name_ds, name_w, name_regimes)
        bigy, bigX, index, nr, kx = _setup(
            self, bigy, bigX, df, w, regimes, names, space_id, time_id
        )
        self._fit_ml(
            bigy,
            bigX,
            w,
            epsilon,
            method,
            device,
            dtype,
            logdet_kw,
            reg=index,
            nr=nr,
            inf_start=spreg_compat and regimes is not None,
        )
        sy, logdet = self._system, self._logdet
        del self._system, self._logdet
        m = self.n_eq
        self.sur_inf = sur_setp(self.bSUR, self.varb)
        const = -self.n2 * (m * (1.0 + np.log(2.0 * np.pi)))
        self.errllik = const + self.clikerr
        self.surerrllik = const + self.cliksurerr
        if nonspat_diag:
            M = m * (m - 1) / 2.0
            lr = 2.0 * (self.surerrllik - self.errllik)
            self.lrtest = (lr, int(M), stats.chi2.sf(lr, M))
        else:
            self.lrtest = None
        if spat_diag:
            lr = 2.0 * (self.surerrllik - self.llik)
            self.likrlambda = (lr, m, stats.chi2.sf(lr, m))
        else:
            self.likrlambda = None
        if vm:
            trDi, trDDi, trDTiDj, _ = _ml_traces(
                sy.op, self.lamsur, logdet, vm_traces, trace_probes
            )
            self.vm = _psi_vm(self.n, m, self.sig, trDi, trDDi, trDTiDj)
            vlam = self.vm[:m, :m]
            self.lamsetp = lam_setp(self.lamsur, vlam)
            Rm = R.buildR(kr=1, kf=0, nr=m)
            stat, p = R.wald_test(self.lamsur, Rm, np.zeros((Rm.shape[0], 1)), vlam)
            self.lamtest = (stat, Rm.shape[0], p)
            if spat_diag:
                Rj = np.identity(m)
                stat, p = R.wald_test(self.lamsur, Rj, np.zeros((m, 1)), vlam)
                self.joinlam = (stat, m, p)
            else:
                self.joinlam = None
        else:
            self.vm = self.lamsetp = self.lamtest = self.joinlam = None
        self.title = "SEEMINGLY UNRELATED REGRESSIONS (SUR) - ML SPATIAL ERROR MODEL"
        if regimes is not None:
            self.title = "SUR - ML SPATIAL ERROR MODEL - REGIMES"
        _finish(
            self,
            regimes,
            kx,
            spreg_compat,
            ml=True,
            nonspat_diag=nonspat_diag,
            spat_diag=spat_diag,
        )
