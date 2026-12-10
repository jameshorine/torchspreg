r"""Homoskedastic GM/GS2SLS spatial models and ``GMM_Error``.

Drukker, Egger and Prucha (2013) for the spatial error, endogenous-error and
SARAR (combo) models, mirroring ``spreg.error_sp_hom`` (Anselin 2011).
:math:`\lambda` solves :math:`E[\varepsilon' A_1 \varepsilon] =
E[\varepsilon' A_2 \varepsilon] = 0`, weighted in the second step by the
moment covariance :math:`\Psi` under homoskedasticity (see :func:`psi_hom`).
The variance matrix of the betas and :math:`\lambda` is joint: the third
moment of the residuals links them.

Nothing ``n x n`` is formed (spreg forms ``A1``, ``A2`` and their products):

* ``A1``, ``A2``: :class:`~torchspreg.operators.A1Operator` and
  :class:`~torchspreg.operators.A2Operator`;
* :math:`\operatorname{tr}(A_2^2) = (\operatorname{tr}(W^2) +
  \operatorname{tr}(W'W))/2`, :math:`\operatorname{tr}(A_1 A_2) = c
  \operatorname{tr}(W'WW)`; :math:`\operatorname{tr}(A_1^2)` from
  :math:`\lVert W'W\rVert_F^2`;
* :math:`\operatorname{diag}(A_1) = c(\operatorname{diag}(W'W) - t)`.

spreg's ``get_vc_hom`` references ``scipy.sparse.csr``, removed in SciPy 2.0,
so spreg's ``GM_Error_Hom`` fails there; this module does not.

References
----------
Drukker, D. M., Egger, P. and Prucha, I. R. (2013). On two-step estimation of a
spatial autoregressive model with autoregressive disturbances and endogenous
regressors. *Econometric Reviews* 32(5-6), 686-733.

Drukker, D. M., Prucha, I. R. and Raciborski, R. (2013). Maximum likelihood
and generalized spatial two-stage least-squares estimators for a
spatial-autoregressive model with spatial-autoregressive disturbances. *Stata
Journal* 13(2), 221-241.

Anselin, L. (2011). GMM estimation of spatial error autocorrelation with and
without heteroskedasticity. GeoDa Center technical note.
"""

from __future__ import annotations

import numpy as np
import torch
from numpy import linalg as la

from . import _spreg_compat as C  # noqa: N812
from ._attrdoc import attributes
from ._config import as_cpu64, to_device
from .error_sp import (
    GM_Combo,
    GM_Endog_Error,
    GM_Error,
    GMFit,
    _cross,
    _dev,
    _finish,
    _GMFacade,
    _ols,
    _times,
    _tsls,
    optim_moments,
    spatial_filter,
)
from .error_sp_het import (
    GM_Combo_Het,
    GM_Endog_Error_Het,
    GM_Error_Het,
    _check_iter,
    _get_P_hat,
    _j,
)
from .operators import A1Operator, A2Operator, spreg_matmat

__all__ = [
    "GMM_Error",
    "GM_Combo_Hom",
    "GM_Endog_Error_Hom",
    "GM_Error_Hom",
    "moments_hom",
    "psi_hom",
]

#: spreg helpers this module reimplements: spreg name -> how torchspreg does
#: it. Collected into :data:`torchspreg._spreg_compat.REIMPLEMENTED`.
_REIMPLEMENTED: dict[str, str] = {
    "spreg.error_sp_hom.moments_hom": (
        "error_sp_hom.moments_hom: A1 and A2 applied to [u, W u]"
    ),
    "spreg.error_sp_hom.get_vc_hom": (
        "error_sp_hom.psi_hom: traces from the trace kernels, no A1 A1 product; "
        "no scipy.sparse.csr reference (removed in SciPy 2.0)"
    ),
    "spreg.error_sp_hom.get_omega_hom, get_omega_hom_ols": (
        "error_sp_hom._vm_hom, _vm_hom_ols: k x k Grams on the device"
    ),
}

_A1_KINDS = ("hom_sc", "hom", "het")


# ---------------------------------------------------------------------------
# moments and Psi
# ---------------------------------------------------------------------------
def moments_hom(a1: A1Operator, a2: A2Operator, u) -> list[np.ndarray]:
    r"""Two-equation GM moments ``[G, g]`` (spreg ``error_sp_hom.moments_hom``).

    With :math:`\bar u = W u`,

    .. math::

        g = \frac1n \begin{bmatrix} u'A_1u \\ u'A_2u \end{bmatrix}, \quad
        G = \frac1n \begin{bmatrix}
            2\bar u'A_1u & -\bar u'A_1\bar u \\
            2\bar u'A_2u & -\bar u'A_2\bar u
        \end{bmatrix},

    from one product with ``W`` and one application each of ``A1`` and ``A2``
    to ``[u, W u]``.

    Parameters
    ----------
    a1 : A1Operator
        The moment matrix ``A1`` (``"hom_sc"``, ``"hom"`` or ``"het"``).
    a2 : A2Operator
        :math:`A_2 = (W + W')/2` on the same weights.
    u : array-like or torch.Tensor, shape (n,) or (n, 1)
        Residuals.

    Returns
    -------
    list of numpy.ndarray
        ``[G (2, 2), g (2, 1)]``, float64.
    """
    op = a1.op
    n = float(op.n)
    with torch.no_grad():
        u = _dev(u, op)
        V = torch.cat([u, spreg_matmat(op, u)], 1)
        S1 = _cross(V, a1.matmat(V))
        S2 = _cross(V, a2.matmat(V))
    g = np.array([[S1[0, 0]], [S2[0, 0]]]) / n
    G = np.array([[2.0 * S1[1, 0], -S1[1, 1]], [2.0 * S2[1, 0], -S2[1, 1]]]) / n
    return [G, g]


def _diag_a1(a1: A1Operator) -> np.ndarray:
    """``diag(A1)`` as float64 NumPy (zero for ``"het"``)."""
    return a1.c * (a1.op._diag_wtw64() - a1._d64)


def _residual_moments(e: torch.Tensor) -> tuple[float, float, float]:
    """``sigma^2``, ``mu_3`` and ``mu_4`` of the filtered residuals ``e``."""
    n = e.shape[0]
    e2 = e * e
    return (
        float(_cross(e, e)[0, 0]) / n,
        float(_cross(e2, e)[0, 0]) / n,
        float(_cross(e2, e2)[0, 0]) / n,
    )


class _Hom:
    """``A1``, ``A2``, their traces and ``diag(A1)`` for a hom fit."""

    def __init__(self, op, kind: str):
        if kind not in _A1_KINDS:
            raise ValueError(f"A1 must be one of {_A1_KINDS}, got {kind!r}")
        self.op, self.kind = op, kind
        self.a1, self.a2 = A1Operator(op, kind), A2Operator(op)
        self.tr11 = self.a1.trace_sq
        self.tr12 = 2.0 * self.a1.trace_a2
        self.tr22 = 2.0 * self.a2.trace_sq
        d = _diag_a1(self.a1)
        self.dd = float(d @ d)
        self.d = to_device(torch.from_numpy(d).reshape(-1, 1), op.device, op.dtype)

    def moments(self, u) -> list[np.ndarray]:
        return moments_hom(self.a1, self.a2, u)

    def psi(self, e: torch.Tensor, a: torch.Tensor | None = None) -> np.ndarray:
        """:math:`\\Psi` (spreg ``get_vc_hom``) from the filtered residuals."""
        sig2, mu3, mu4 = _residual_moments(e)
        s4 = sig2 * sig2
        p11 = 2.0 * s4 * self.tr11 + (mu4 - 3.0 * s4) * self.dd
        p12 = s4 * self.tr12
        p22 = s4 * self.tr22
        if a is not None:
            aa, ad = _cross(a, a), _cross(a, self.d)
            p11 += sig2 * aa[0, 0] + 2.0 * mu3 * ad[0, 0]
            # spreg's third term mu3 (a1'd2 + a2'd1) with d2 = diag(A2) = 0
            p12 += sig2 * aa[0, 1] + mu3 * ad[1, 0]
            p22 += sig2 * aa[1, 1]
        return np.array([[p11, p12], [p12, p22]]) / self.op.n

    def a1a2(self, e, zs, h, hthi) -> tuple[torch.Tensor, np.ndarray]:
        """``[a1, a2]`` of the 2SLS model and ``P`` (spreg ``get_vc_hom``)."""
        A = torch.cat([self.a1.matmat(e), self.a2.matmat(e)], 1)
        alpha = (-2.0 / self.op.n) * _cross(zs, A)
        P = _get_P_hat(h, hthi, zs)
        return _times(h, P @ alpha), P


def psi_hom(a1: A1Operator, e, a=None) -> np.ndarray:
    r"""Homoskedastic covariance :math:`\Psi` of the two GM moments.

    Equal to ``spreg.error_sp_hom.get_vc_hom(W, A1, A2, reg, lam, z_s)[0]``
    for filtered residuals :math:`e = u - \lambda W u`:

    .. math::

        n\Psi_{11} &= 2\sigma^4\operatorname{tr}(A_1^2)
            + (\mu_4 - 3\sigma^4)\, d_1'd_1 + \sigma^2 a_1'a_1
            + 2\mu_3\, a_1'd_1, \\
        n\Psi_{12} &= 2\sigma^4\operatorname{tr}(A_1 A_2)
            + \sigma^2 a_1'a_2 + \mu_3\, a_2'd_1, \\
        n\Psi_{22} &= 2\sigma^4\operatorname{tr}(A_2^2) + \sigma^2 a_2'a_2,

    with :math:`\sigma^2, \mu_3, \mu_4` the sample moments of :math:`e`,
    :math:`d_1 = \operatorname{diag}(A_1)` and :math:`A_2 = (W + W')/2`.

    Parameters
    ----------
    a1 : A1Operator
        ``A1`` of kind ``"hom_sc"``, ``"hom"`` or ``"het"``.
    e : array-like or torch.Tensor, shape (n,) or (n, 1)
        Filtered residuals.
    a : array-like or torch.Tensor, shape (n, 2), optional
        The 2SLS vectors ``[a1, a2]``; None (the OLS model) drops their terms.

    Returns
    -------
    numpy.ndarray, shape (2, 2)
        float64.
    """
    hom = _Hom(a1.op, a1.kind)
    with torch.no_grad():
        e = _dev(e, a1.op)
        a = None if a is None else _dev(a, a1.op)
        return hom.psi(e, a)


# ---------------------------------------------------------------------------
# variance matrices
# ---------------------------------------------------------------------------
def _vm_hom_ols(hom: _Hom, x, u, lam, G) -> tuple[np.ndarray, float]:
    """Joint VC of the betas and lambda (spreg ``get_omega_hom_ols``)."""
    op, n = hom.op, hom.op.n
    xs = spatial_filter(op, lam, x)
    e = spatial_filter(op, lam, u)
    sig2, mu3, _ = _residual_moments(e)
    psi = hom.psi(e)
    xsxs = _cross(xs, xs)
    p = la.inv(xsxs / n)
    j = _j(G, lam)
    psii = la.inv(psi)
    oDD = sig2 * la.inv(xsxs)
    oLL = la.inv(j.T @ psii @ j) / n
    psi_dl = mu3 * np.hstack((_cross(x, hom.d), np.zeros((x.shape[1], 1)))) / n
    oDL = p.T @ psi_dl @ psii @ j @ oLL
    return np.block([[oDD, oDL], [oDL.T, oLL]]), sig2


def _vm_hom(hom: _Hom, h, hthi, z, u, lam, G) -> tuple[np.ndarray, float]:
    """Joint VC of the betas and lambda (spreg ``get_omega_hom``)."""
    op, n = hom.op, hom.op.n
    zs = spatial_filter(op, lam, z)
    e = spatial_filter(op, lam, u)
    sig2, mu3, _ = _residual_moments(e)
    a, P = hom.a1a2(e, zs, h, hthi)
    psi = hom.psi(e, a)
    j = _j(G, lam)
    psii = la.inv(psi)
    hd = np.hstack((_cross(h, hom.d), np.zeros((h.shape[1], 1))))
    psi_dl = (mu3 * hd + sig2 * _cross(h, a)) / n
    htzs = _cross(h, zs)
    oDD = sig2 * la.inv(htzs.T @ hthi @ htzs)
    oLL = la.inv(j.T @ psii @ j) / n
    oDL = P.T @ psi_dl @ psii @ j @ oLL
    return np.block([[oDD, oDL], [oDL.T, oLL]]), sig2


# ---------------------------------------------------------------------------
# fits
# ---------------------------------------------------------------------------
def _fit_gm_error_hom(op, y, x, max_iter, epsilon, A1, hard_bound) -> GMFit:
    """Drukker et al. (2013) GM error model (spreg ``BaseGM_Error_Hom``)."""
    _check_iter(max_iter, epsilon)
    hom = _Hom(op, A1)
    with torch.no_grad():
        ols = _ols(y, x)
        lam = optim_moments(hom.moments(ols.u), hard_bound=hard_bound)
        iteration, eps = 0, np.inf  # at least one pass of steps 2a/2b
        while iteration < max_iter and eps > epsilon:
            ols_s = _ols(spatial_filter(op, lam, y), spatial_filter(op, lam, x))
            u = y - _times(x, ols_s.betas)
            moments = hom.moments(u)
            psi = hom.psi(spatial_filter(op, lam, u))
            lam2 = optim_moments(moments, psi, hard_bound=hard_bound)
            eps = abs(lam2 - lam)
            lam = lam2
            iteration += 1
        vm, sig2 = _vm_hom_ols(hom, x, u, lam, moments[0])
        fit = _finish(op, y, x, ols_s.betas, lam, vm, xtx=ols.xtx, sig2=sig2)
    fit.iteration = iteration
    fit.extra.update(psi=psi)
    return fit


def _fit_gm_endog_error_hom(
    op, y, x, yend, h, max_iter, epsilon, A1, hard_bound
) -> GMFit:
    """Drukker et al. (2013) GS2SLS (spreg ``BaseGM_Endog_Error_Hom``)."""
    _check_iter(max_iter, epsilon)
    hom = _Hom(op, A1)
    with torch.no_grad():
        tsls = _tsls(y, x, yend, h)
        z = tsls.z
        lam = optim_moments(hom.moments(tsls.u), hard_bound=hard_bound)
        iteration, eps = 0, np.inf  # at least one pass of steps 2a/2b
        while iteration < max_iter and eps > epsilon:
            f = lambda B, lam=lam: spatial_filter(op, lam, B)  # noqa: E731
            xs, yend_s = f(x), f(yend)
            tsls_s = _tsls(f(y), xs, yend_s, h)
            u = y - _times(z, tsls_s.betas)
            moments = hom.moments(u)
            e = f(u)
            a, _ = hom.a1a2(e, torch.cat([xs, yend_s], 1), h, tsls.hthi)
            psi = hom.psi(e, a)
            lam2 = optim_moments(moments, psi, hard_bound=hard_bound)
            eps = abs(lam2 - lam)
            lam = lam2
            iteration += 1
        vm, sig2 = _vm_hom(hom, h, tsls.hthi, z, u, lam, moments[0])
        fit = _finish(op, y, z, tsls_s.betas, lam, vm, hth=tsls.hth, sig2=sig2)
    fit.iteration = iteration
    fit.extra.update(psi=psi)
    return fit


# ---------------------------------------------------------------------------
# facades
# ---------------------------------------------------------------------------
class _HomFacade(_GMFacade):
    def _hom_finish(self, fit, max_iter, A1) -> None:
        self.A1 = A1
        self.sig2 = fit.extra["sig2"]
        self.iteration = fit.iteration
        self.iter_stop = C.iter_msg(self.iteration, max_iter)


_HOM_PARAMS = """
    max_iter : int
        Maximum number of iterations of steps 2a and 2b.
    epsilon : float
        Convergence tolerance on lambda between iterations.
    A1 : {"hom_sc", "hom", "het"}
        The first moment matrix: ``"hom_sc"`` (Drukker et al. 2013, scaled),
        ``"hom"`` (unscaled) or ``"het"`` (Arraiz et al. 2010)."""

_HOM_ATTRS = """
    sig2 : float
        Variance of the filtered residuals, :math:`e'e/n`.
    iteration : int
        Number of iterations performed.
    iter_stop : str
        Why the iteration stopped.
    A1 : str
        The ``A1`` option."""


@attributes(
    (
        "device dtype k mean_y n name_ds name_w name_x name_y other_top output pr2 "
        "sig2n sig2n_k std_err std_y summary title utu x y z_stat"
    ),
)
class GM_Error_Hom(_HomFacade):
    __doc__ = (
        r"""GM spatial error model with homoskedasticity, spreg's interface.

    A drop-in counterpart of :class:`spreg.GM_Error_Hom` (Drukker et al. 2013):
    OLS, GM :math:`\lambda`, then iterated filtered OLS and efficiently
    weighted GM. The variance matrix is joint in the betas and
    :math:`\lambda` (the third moment of the residuals links them).

    Parameters
    ----------
    y : array, shape (n, 1)
        Dependent variable.
    x : array, shape (n, k)
        Independent variables, excluding the constant.
    w : libpysal.graph.Graph, libpysal.weights.W, sparse matrix, or WeightsOperator
        Spatial weights (row-standardized).
    slx_lags : int
        Number of spatial lags of ``x`` to include (SLX-Error).
    slx_vars : "All" or list of bool
        Which columns of ``x`` get SLX lags."""
        + _HOM_PARAMS
        + r"""
    vm : bool
        Include the variance-covariance matrix in the summary.
    name_y, name_x, name_w, name_ds : str or list, optional
        Names for the summary.
    latex : bool
        LaTeX summary tables.
    hard_bound : bool
        Raise if a GM step puts :math:`\lambda` at :math:`\pm 0.99`.
    device : str or torch.device, optional
        Device for the n-length work.
    dtype : torch.dtype, optional
        Floating dtype (float64 by default; float32 on MPS).

    Attributes
    ----------
    betas : array, shape (k + 1, 1)
        Coefficients; lambda is last.
    u, predy, e_filtered : array, shape (n, 1)
        Residuals, predicted values and filtered residuals.
    vm : array, shape (k + 1, k + 1)
        Joint variance-covariance matrix of the betas and lambda.
    xtx : array, shape (k, k)
        ``X'X`` of the first-step OLS."""
        + _HOM_ATTRS
        + r"""
    torch_fit : GMFit
        The underlying result (``extra["psi"]``).

    Examples
    --------
    >>> import geopandas as gpd, libpysal, torchspreg
    >>> from libpysal.graph import Graph
    >>> gdf = gpd.read_file(libpysal.examples.get_path("columbus.shp"))
    >>> w = Graph.build_contiguity(gdf, rook=False).transform("r")
    >>> y, x = gdf[["HOVAL"]].to_numpy(), gdf[["INC", "CRIME"]].to_numpy()
    >>> m = torchspreg.GM_Error_Hom(y, x, w, A1="hom_sc")
    >>> round(float(m.betas[-1, 0]), 2)
    0.36
    """
    )

    def __init__(
        self,
        y,
        x,
        w,
        slx_lags=0,
        slx_vars="All",
        max_iter=1,
        epsilon=0.00001,
        A1="hom_sc",
        vm=False,
        name_y=None,
        name_x=None,
        name_w=None,
        name_ds=None,
        latex=False,
        hard_bound=False,
        device=None,
        dtype=None,
    ):
        self.title = "GM SPATIALLY WEIGHTED LEAST SQUARES (HOM)"
        names = dict(name_y=name_y, name_x=name_x, name_ds=name_ds)
        op, y, x, _, _, xt = self._inputs(
            y, x, None, None, w, name_w, device, dtype, names, slx_lags, slx_vars
        )
        fit = _fit_gm_error_hom(op, _dev(y, op), xt, max_iter, epsilon, A1, hard_bound)
        self._set_fit(
            fit,
            op,
            y=y,
            x=x,
            xtx=fit.extra["xtx"],
            betas=fit.betas,
            u=fit.u,
            predy=fit.predy,
            e_filtered=fit.e_filtered,
            vm=fit.vm,
        )
        self._hom_finish(fit, max_iter, A1)
        self.name_x.append("lambda")
        # spreg types the constant "x" here (not "o")
        self._set_output(self.name_x, ["x"] * (len(self.name_x) - 1) + ["lambda"])
        self.other_top = C._summary_iteration(self)
        self._summarize(vm=vm, latex=latex)


@attributes(
    (
        "device dtype e_filtered k mean_y n name_ds name_h name_q name_w name_x name_y "
        "name_yend name_z other_top output pr2 predy sig2n sig2n_k std_err std_y "
        "summary title u utu x y yend z_stat"
    ),
)
class GM_Endog_Error_Hom(_HomFacade):
    __doc__ = (
        r"""GS2SLS spatial error model with homoskedasticity, spreg's interface.

    A drop-in counterpart of :class:`spreg.GM_Endog_Error_Hom` (Drukker et al.
    2013) with the joint variance matrix of the betas and :math:`\lambda`.

    Parameters
    ----------
    y : array, shape (n, 1)
        Dependent variable.
    x : array, shape (n, k)
        Exogenous variables, excluding the constant.
    yend : array, shape (n, p)
        Endogenous variables.
    q : array, shape (n, m)
        External instruments.
    w : libpysal.graph.Graph, libpysal.weights.W, sparse matrix, or WeightsOperator
        Spatial weights (row-standardized).
    slx_lags, slx_vars
        See :class:`GM_Error_Hom`."""
        + _HOM_PARAMS
        + r"""
    vm, latex, hard_bound, device, dtype
        See :class:`GM_Error_Hom`.
    name_y, name_x, name_yend, name_q, name_w, name_ds : str or list, optional
        Names for the summary.

    Attributes
    ----------
    betas : array, shape (k + p + 1, 1)
        Coefficients of ``z = [x, yend]``; lambda is last.
    vm : array, shape (k + p + 1, k + p + 1)
        Joint variance-covariance matrix of the betas and lambda.
    z, h, q, hth : array
        Regressors, instruments ``[x, q]``, external instruments and ``H'H``."""
        + _HOM_ATTRS
        + r"""
    torch_fit : GMFit
        The underlying result.
    """
    )

    def __init__(
        self,
        y,
        x,
        yend,
        q,
        w,
        slx_lags=0,
        slx_vars="All",
        max_iter=1,
        epsilon=0.00001,
        A1="hom_sc",
        vm=False,
        name_y=None,
        name_x=None,
        name_yend=None,
        name_q=None,
        name_w=None,
        name_ds=None,
        latex=False,
        hard_bound=False,
        device=None,
        dtype=None,
    ):
        self.title = "GM SPATIALLY WEIGHTED TWO STAGE LEAST SQUARES (HOM)"
        names = dict(
            name_y=name_y,
            name_x=name_x,
            name_yend=name_yend,
            name_q=name_q,
            name_ds=name_ds,
        )
        op, y, x, yend, q, xt = self._inputs(
            y, x, yend, q, w, name_w, device, dtype, names, slx_lags, slx_vars
        )
        h = torch.cat([xt, _dev(q, op)], 1)
        fit = _fit_gm_endog_error_hom(
            op, _dev(y, op), xt, _dev(yend, op), h, max_iter, epsilon, A1, hard_bound
        )
        self._set_fit(
            fit,
            op,
            y=y,
            x=x,
            yend=yend,
            q=q,
            z=np.hstack((x, yend)),
            h=np.hstack((x, q)),
            hth=fit.extra["hth"],
            k=x.shape[1] + yend.shape[1],
            betas=fit.betas,
            u=fit.u,
            predy=fit.predy,
            e_filtered=fit.e_filtered,
            vm=fit.vm,
        )
        self._hom_finish(fit, max_iter, A1)
        self.name_z = self.name_x + self.name_yend
        self.name_z.append("lambda")
        # spreg types the constant "x" here (not "o")
        self._set_output(
            self.name_z,
            ["x"] * len(self.name_x) + ["yend"] * len(self.name_yend) + ["lambda"],
        )
        self.other_top = C._summary_iteration(self)
        self._summarize(vm=vm, latex=latex)


@attributes(
    (
        "device dtype e_filtered h hth k mean_y n name_ds name_h name_q name_w name_x "
        "name_y name_yend name_z other_top output predy q sig2n sig2n_k std_err std_y "
        "summary title u utu x y yend z z_stat"
    ),
    slx="name_x0",
    warning="warning",
)
class GM_Combo_Hom(_HomFacade):
    __doc__ = (
        r"""GS2SLS SARAR (combo) model with homoskedasticity, spreg's interface.

    A drop-in counterpart of :class:`spreg.GM_Combo_Hom` (Drukker et al.
    2013): :math:`W y` instrumented by spatial lags of ``x`` (and ``q``), then
    :class:`GM_Endog_Error_Hom`. Unlike the heteroskedastic combo model, rho
    is not clipped (as spreg). With ``slx_lags`` it is the general nesting
    model.

    Parameters
    ----------
    y : array, shape (n, 1)
        Dependent variable.
    x : array, shape (n, k)
        Exogenous variables, excluding the constant.
    yend, q : array, optional
        Additional endogenous variables and their external instruments.
    w : libpysal.graph.Graph, libpysal.weights.W, sparse matrix, or WeightsOperator
        Spatial weights (row-standardized).
    w_lags : int
        Orders of spatial lags of ``x`` used as instruments.
    lag_q : bool
        Also lag the external instruments.
    slx_lags, slx_vars
        See :class:`GM_Error_Hom`."""
        + _HOM_PARAMS
        + r"""
    vm, latex, hard_bound, device, dtype
        See :class:`GM_Error_Hom`.
    name_y, name_x, name_yend, name_q, name_w, name_ds : str or list, optional
        Names for the summary.
    spreg_compat : bool
        With ``yend`` and ``slx_lags = s > 0``, spreg's instruments start at
        :math:`W^{s+2} X` while their names say :math:`W^{s+1} X`. The default
        uses :math:`W^{s+1} X`; True reproduces spreg.

    Attributes
    ----------
    betas : array
        Coefficients of ``[x, yend, W y]``, then lambda.
    rho : array, shape (1,)
        Spatial lag coefficient (``betas[-2]``).
    predy_e, e_pred : array, shape (n, 1)
        Reduced-form predictions and their errors.
    pr2 : float
        Pseudo R-squared.
    pr2_e : float
        Spatial pseudo R-squared. Not set when :math:`|\rho| \ge 1`.
    vm : array
        Joint variance-covariance matrix of the betas and lambda."""
        + _HOM_ATTRS
        + r"""
    torch_fit : GMFit
        The underlying result.
    """
    )

    def __init__(
        self,
        y,
        x,
        yend=None,
        q=None,
        w=None,
        w_lags=1,
        slx_lags=0,
        slx_vars="All",
        lag_q=True,
        max_iter=1,
        epsilon=0.00001,
        A1="hom_sc",
        vm=False,
        name_y=None,
        name_x=None,
        name_yend=None,
        name_q=None,
        name_w=None,
        name_ds=None,
        latex=False,
        hard_bound=False,
        device=None,
        dtype=None,
        spreg_compat=False,
    ):
        names = dict(
            name_y=name_y,
            name_x=name_x,
            name_yend=name_yend,
            name_q=name_q,
            name_ds=name_ds,
        )
        op, y, x, xt, yt, yend2, q2, mask = self._combo_inputs(
            y,
            x,
            yend,
            q,
            w,
            name_w,
            device,
            dtype,
            names,
            w_lags,
            lag_q,
            slx_lags,
            slx_vars,
            spreg_compat,
        )
        self._op = op
        h = torch.cat([xt, q2], 1)
        fit = _fit_gm_endog_error_hom(
            op, yt, xt, yend2, h, max_iter, epsilon, A1, hard_bound
        )
        yend_np, q_np = as_cpu64(yend2), as_cpu64(q2)
        self._set_fit(
            fit,
            op,
            y=y,
            x=x,
            yend=yend_np,
            q=q_np,
            z=np.hstack((x, yend_np)),
            h=np.hstack((x, q_np)),
            hth=fit.extra["hth"],
            k=x.shape[1] + yend_np.shape[1],
            betas=fit.betas,
            u=fit.u,
            predy=fit.predy,
            e_filtered=fit.e_filtered,
            vm=fit.vm,
        )
        self._hom_finish(fit, max_iter, A1)
        self._set_rho(y, yend2)
        self.title = "SPATIALLY WEIGHTED 2SLS- GM-COMBO MODEL (HOM)"
        var_types = self._combo_names(slx_lags, mask, w_lags, lag_q, yend_np.shape[1])
        self._set_output(self.name_z, var_types)
        self.other_top = self._spatial_pr2() + C._summary_iteration(self)
        self._summarize(vm=vm, latex=latex)


# ---------------------------------------------------------------------------
# GMM_Error dispatch
# ---------------------------------------------------------------------------
@attributes(
    (
        "betas device dtype e_filtered k mean_y n name_ds name_w name_x name_y output "
        "pr2 predy sig2n sig2n_k std_err std_y summary title torch_fit u utu vm x y "
        "z_stat"
    ),
    dispatch=(
        "A1 h hth iter_stop iteration name_h name_q name_x0 name_yend name_z other_top "
        "q sig2 step1c xtx yend z"
    ),
    add_wy="e_pred pr2_e predy_e rho",
    warning="warning",
)
class GMM_Error(
    GM_Error,
    GM_Endog_Error,
    GM_Combo,
    GM_Error_Het,
    GM_Endog_Error_Het,
    GM_Combo_Het,
    GM_Error_Hom,
    GM_Endog_Error_Hom,
    GM_Combo_Hom,
):
    """GMM spatial error models through one entry point (spreg ``GMM_Error``).

    Dispatches to the heteroskedastic (``estimator="het"``), homoskedastic
    (``estimator="hom"``) or KP98/99 (``estimator="kp98"``) estimators of the
    spatial error model, the model with endogenous variables (``yend``) or the
    combo model (``add_wy``). An unrecognized estimator falls back to
    :class:`~torchspreg.GM_Error_Het` with a warning in the summary, as spreg.

    Parameters
    ----------
    y, x, w
        Dependent variable, exogenous variables (without the constant) and
        spatial weights.
    yend, q : array, optional
        Endogenous variables and external instruments.
    regimes : list, array or Series, optional
        Regime of each observation: the model becomes
        :class:`~torchspreg.GMM_Error_Regimes` (as spreg). ``hard_bound``
        (het, hom) and ``slx_vars`` (error model) are passed on when set; spreg
        drops them.
    estimator : {"het", "hom", "kp98"}
        Heteroskedastic (Arraiz et al. 2010), homoskedastic (Drukker et al.
        2013) or Kelejian-Prucha (1998, 1999) GM.
    add_wy : bool
        Add the spatial lag of ``y`` (combo model).
    slx_lags, slx_vars, vm, name_y, name_x, name_w, name_yend, name_q, name_ds
        As in the dispatched class.
    latex, hard_bound
        As in the dispatched class.
    spat_diag : bool
        Unused (kept for spreg compatibility).
    **kwargs
        Passed to the dispatched class (``max_iter``, ``step1c``, ``A1``,
        ``w_lags``, ``device``, ``dtype``, ...).

    Examples
    --------
    >>> import geopandas as gpd, libpysal, torchspreg
    >>> from libpysal.graph import Graph
    >>> gdf = gpd.read_file(libpysal.examples.get_path("columbus.shp"))
    >>> w = Graph.build_contiguity(gdf, rook=False).transform("r")
    >>> y, x = gdf[["HOVAL"]].to_numpy(), gdf[["INC", "CRIME"]].to_numpy()
    >>> m = torchspreg.GMM_Error(y, x, w, estimator="hom")
    >>> m.title
    'GM SPATIALLY WEIGHTED LEAST SQUARES (HOM)'
    """

    def __init__(
        self,
        y,
        x,
        w,
        yend=None,
        q=None,
        regimes=None,
        estimator="het",
        add_wy=False,
        slx_lags=0,
        slx_vars="All",
        vm=False,
        name_y=None,
        name_x=None,
        name_w=None,
        name_yend=None,
        name_q=None,
        name_ds=None,
        latex=False,
        hard_bound=False,
        spat_diag=False,  # noqa: ARG002
        **kwargs,
    ):
        if regimes is not None:  # spreg switches the class
            from .error_sp_regimes import GMM_Error_Regimes

            self.__class__ = GMM_Error_Regimes
            # spreg drops hard_bound and slx_vars here; pass them on where the
            # dispatched class takes them (het/hom; the error model)
            if hard_bound and estimator in ("het", "hom"):
                kwargs["hard_bound"] = hard_bound
            error_model = yend is None and not add_wy
            if slx_vars not in ("All", "all") and error_model:
                kwargs["slx_vars"] = slx_vars
            self.__init__(
                y=y, x=x, regimes=regimes, w=w, yend=yend, q=q, estimator=estimator,
                add_wy=add_wy, slx_lags=slx_lags, vm=vm, name_y=name_y, name_x=name_x,
                name_w=name_w, name_yend=name_yend, name_q=name_q, name_ds=name_ds,
                latex=latex, **kwargs,
            )  # fmt: skip
            return
        common = dict(
            y=y,
            x=x,
            w=w,
            slx_lags=slx_lags,
            vm=vm,
            name_y=name_y,
            name_x=name_x,
            name_w=name_w,
            name_ds=name_ds,
            latex=latex,
            hard_bound=hard_bound,
        )
        endog = dict(yend=yend, q=q, name_yend=name_yend, name_q=name_q)
        classes = {
            "het": (GM_Error_Het, GM_Endog_Error_Het, GM_Combo_Het),
            "hom": (GM_Error_Hom, GM_Endog_Error_Hom, GM_Combo_Hom),
            "kp98": (GM_Error, GM_Endog_Error, GM_Combo),
        }
        if estimator not in classes:
            C.set_warn(
                self,
                "Combination of arguments passed to GMM_Error not allowed. "
                "Using default arguments instead.",
            )
            GM_Error_Het.__init__(self, **common)
            return
        error, endog_error, combo = classes[estimator]
        if add_wy:
            combo.__init__(self, slx_vars=slx_vars, **common, **endog, **kwargs)
        elif yend is not None:
            endog_error.__init__(self, slx_vars=slx_vars, **common, **endog, **kwargs)
        else:
            error.__init__(self, slx_vars=slx_vars, **common, **kwargs)
