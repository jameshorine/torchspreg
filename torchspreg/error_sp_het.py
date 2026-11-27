r"""Heteroskedasticity-robust GM/GS2SLS spatial models and ``GMM_Error``.

The estimators of Arraiz, Drukker, Kelejian and Prucha (2010) for the spatial
error, endogenous-error and SARAR (combo) models, mirroring
``spreg.error_sp_het``. :math:`\lambda` solves the two moment equations
:math:`E[\varepsilon' A_1 \varepsilon] = E[\varepsilon' W \varepsilon] = 0`
with :math:`A_1 = W'W - \operatorname{diag}(W'W)`, weighted by the inverse of
their heteroskedasticity-robust covariance :math:`\Psi`.

spreg forms ``A1`` and products such as ``(2 A1 E)(2 A1 E)`` only to read
their diagonals, and the residual variances as an ``n x n`` diagonal matrix.
Here nothing ``n x n`` is formed:

* ``A1 v = W'(W v) - diag(W'W) v`` (:class:`~torchspreg.operators.A1Operator`);
* the entries of :math:`\Psi` are Hadamard quadratic forms
  :math:`e'(P \circ Q)e` of the squared filtered residuals, computed exactly in
  O(nnz) (:meth:`~torchspreg.operators.WeightsOperator.hadamard_form`) or, with
  ``psi="hutchinson"``, by Rademacher probes that use only products with ``W``;
* :math:`\Sigma` is a length-n vector, and :math:`Z_s'\Sigma Z_s`,
  :math:`H'\Sigma H` and :math:`H'\Sigma [a_1, a_2]` are ``n x k`` Grams on
  the device;
* ``step1c`` needs :math:`a'(I - \lambda W)^{-1}`, which is the transposed
  resolvent :math:`(I - \lambda W')^{-1} a`
  (:func:`~torchspreg.solve.resolvent`); ``inv_method="true_inv"`` is a sparse
  LU, never a dense inverse.

spreg's ``BaseGM_Endog_Error_Het`` clips the last 2SLS coefficient to
``[-0.9, 0.9]`` in both 2SLS steps. That guards rho in the combo model, but in
:class:`GM_Endog_Error_Het` it clips an ordinary endogenous coefficient. Here
only rho is clipped (in :class:`GM_Combo_Het`); ``spreg_compat=True``
reproduces spreg's clipping in :class:`GM_Endog_Error_Het`.

References
----------
Arraiz, I., Drukker, D. M., Kelejian, H. H. and Prucha, I. R. (2010). A
spatial Cliff-Ord-type model with heteroskedastic innovations: small and large
sample results. *Journal of Regional Science* 50(2), 592-614.

Kelejian, H. H. and Prucha, I. R. (2010). Specification and estimation of
spatial autoregressive models with autoregressive and heteroskedastic
disturbances. *Journal of Econometrics* 157(1), 53-67.

Anselin, L. (2011). GMM estimation of spatial error autocorrelation with and
without heteroskedasticity. GeoDa Center technical note.
"""

from __future__ import annotations

import numpy as np
import torch
from numpy import linalg as la

from . import _spreg_compat as C  # noqa: N812
from ._config import as_cpu64, to_cpu64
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
    moments_2eqs,
    optim_moments,
    spatial_filter,
)
from .operators import A1Operator
from .solve import resolvent

__all__ = [
    "GMM_Error",
    "GM_Combo_Het",
    "GM_Endog_Error_Het",
    "GM_Error_Het",
    "psi_het",
]

_PSI_METHODS = ("exact", "hutchinson")
_LAM_WARN = "Spatial error parameter was outside the bounds of -0.99 and 0.99"
_RHO_WARN = "Spatial lag parameter was outside the bounds of -0.99 and 0.99"


# ---------------------------------------------------------------------------
# Psi and the variance matrices
# ---------------------------------------------------------------------------
def psi_het(a1: A1Operator, e, method="exact", probes=64, seed=0):
    r"""Heteroskedastic covariance :math:`\Psi` of the two GM moments.

    Equal to ``spreg.error_sp_het.get_vc_het(W, A1, diags(e))``:

    .. math::

        \Psi = \frac{1}{2n}\begin{bmatrix}
            4\,e'(A_1 \circ A_1)e & 2\,e'(A_1 \circ (W + W'))e \\
            \cdot & e'((W + W') \circ (W + W'))e
        \end{bmatrix}.

    Parameters
    ----------
    a1 : A1Operator
        ``A1`` of kind ``"het"`` (or ``"hom"``/``"hom_sc"``).
    e : array-like or torch.Tensor, shape (n,) or (n, 1)
        Squared filtered residuals (the diagonal of :math:`\Sigma`).
    method : {"exact", "hutchinson"}
        ``"exact"`` uses the stored weights (O(nnz) for sparse weights, a
        stencil for rasters); ``"hutchinson"`` estimates each Hadamard form
        from ``probes`` Rademacher probes with products by ``W`` and ``W'``.
    probes : int
        Number of probes for ``"hutchinson"``.
    seed : int
        Seed of the probes.

    Returns
    -------
    psi : numpy.ndarray, shape (2, 2)
        float64.
    se : numpy.ndarray, shape (2, 2) or None
        Standard errors of the entries for ``"hutchinson"`` (the sum of the
        standard errors of the forms each entry adds), None for ``"exact"``.
    """
    if method not in _PSI_METHODS:
        raise ValueError(f"psi must be one of {_PSI_METHODS}, got {method!r}")
    if method == "exact":
        return a1.psi_het(e), None
    op = a1.op
    e = torch.as_tensor(e).detach().reshape(-1)
    e64 = to_cpu64(e).numpy()

    def form(kind):
        return op.estimate(kind, e=e, probes=probes, seed=seed)

    d, dw = a1._d64, op._diag_wtw64()
    f11, s11 = form("wtw*wtw")
    f12, s12 = form("wtw*w")
    fa, sa = form("w*w")
    fb, sb = form("w*wt")
    c = a1.c
    p11 = 4.0 * c**2 * (f11 - float((d * (2 * dw - d)) @ e64**2))
    p12 = 4.0 * c * f12
    p22 = 2.0 * (fa + fb)
    scale = 2.0 * op.n
    psi = np.array([[p11, p12], [p12, p22]]) / scale
    se = np.array([[4 * c**2 * s11, 4 * c * s12], [4 * c * s12, 2 * (sa + sb)]])
    return psi, se / scale


class _Het:
    """Psi settings and the squared filtered residuals of a het fit."""

    def __init__(self, op, psi, psi_probes, seed):
        if psi not in _PSI_METHODS:
            raise ValueError(f"psi must be one of {_PSI_METHODS}, got {psi!r}")
        self.op, self.a1 = op, A1Operator(op, "het")
        self.method, self.probes, self.seed = psi, psi_probes, seed
        self.psi_se = None

    def sigma(self, u: torch.Tensor, lam: float) -> torch.Tensor:
        """Squared filtered residuals (spreg ``get_psi_sigma``), shape (n, 1)."""
        return spatial_filter(self.op, lam, u) ** 2

    def vc(self, e: torch.Tensor) -> np.ndarray:
        """:math:`\\Psi` (spreg ``get_vc_het``)."""
        psi, self.psi_se = psi_het(self.a1, e, self.method, self.probes, self.seed)
        return psi

    def a1a2(self, u, lam, P, zs, h, inv_method, filt) -> torch.Tensor:
        """``[a1, a2]`` of the 2SLS moment covariance (spreg ``get_a1a2``)."""
        op, n = self.op, self.op.n
        us = spatial_filter(op, lam, u)
        A = torch.cat([self.a1.matmat(us), op.matmat(us) + op.rmatmat(us)], 1)
        alpha = _cross(zs, A) * np.array([[-2.0 / n, -1.0 / n]])
        a = _times(h, P @ alpha)
        if not filt:
            a = resolvent(op, lam, a, method=inv_method, transpose=True)
        return a

    def vc_tsls(self, u, lam, P, zs, h, inv_method, filt=True):
        """:math:`\\Psi` of the 2SLS model and ``[a1, a2]`` (``get_vc_het_tsls``)."""
        e = self.sigma(u, lam)
        a = self.a1a2(u, lam, P, zs, h, inv_method, filt)
        return self.vc(e) + _cross(a * e, a) / self.op.n, a


def _j(G: np.ndarray, lam: float) -> np.ndarray:
    return G @ np.array([[1.0], [2.0 * lam]])


def _vm_het(het: _Het, G, lam, x, u, psi) -> np.ndarray:
    """Block-diagonal VC of the betas and lambda (spreg ``get_vm_het``)."""
    n = het.op.n
    J = _j(G, lam)
    Zs = spatial_filter(het.op, lam, x)
    e = het.sigma(u, lam)
    ZsZsi = la.inv(_cross(Zs, Zs))
    omega11 = n * (ZsZsi @ _cross(Zs * e, Zs) @ ZsZsi)
    omega22 = la.inv(J.T @ la.inv(psi) @ J)
    k = omega11.shape[0]
    zero = np.zeros((k, 1))
    return np.vstack((np.hstack((omega11, zero)), np.hstack((zero.T, omega22)))) / n


def _get_P_hat(h, hthi, zf) -> np.ndarray:
    """spreg ``get_P_hat``: ``n (H'H)^-1 H'Z_f [Z_f'H (H'H)^-1 H'Z_f]^-1``."""
    htzf = _cross(h, zf)
    P1 = hthi @ htzf
    return h.shape[0] * (P1 @ la.inv(htzf.T @ P1))


def _omega_gs2sls(het: _Het, lam, h, u, G, psi, a, P) -> np.ndarray:
    """Joint VC of the betas and lambda (spreg ``get_Omega_GS2SLS``)."""
    n = het.op.n
    e = het.sigma(u, lam)
    he = h * e
    psi_dd = _cross(he, h) / n
    psi_dl = _cross(he, a) / n
    psi_o = np.block([[psi_dd, psi_dl], [psi_dl.T, psi]])
    psii = la.inv(psi)
    j = _j(G, lam)
    jtpsii = j.T @ psii
    jtpsiiji = la.inv(jtpsii @ j)
    omega_1 = jtpsiiji @ jtpsii
    omega_2 = psii @ j @ jtpsiiji
    left = np.block(
        [
            [P.T, np.zeros((P.shape[1], omega_1.shape[1]))],
            [np.zeros((omega_1.shape[0], P.shape[0])), omega_1],
        ]
    )
    right = np.block(
        [
            [P, np.zeros((P.shape[0], omega_2.shape[1]))],
            [np.zeros((omega_2.shape[0], P.shape[1])), omega_2],
        ]
    )
    return left @ psi_o @ right / n


def _check_iter(max_iter, epsilon):
    if not isinstance(max_iter, int | np.integer) or max_iter < 1:
        raise ValueError(f"max_iter must be a positive int, got {max_iter!r}")
    if not np.isfinite(epsilon) or epsilon < 0:
        raise ValueError(f"epsilon must be finite and non-negative, got {epsilon!r}")


def _bound_check(value, hard_bound, msg, warns):
    if abs(value) >= 0.99:
        if hard_bound:
            raise ValueError(msg)
        warns.append(msg)


# ---------------------------------------------------------------------------
# fits
# ---------------------------------------------------------------------------
def _fit_gm_error_het(
    op, y, x, max_iter, epsilon, step1c, hard_bound, psi, psi_probes, seed
) -> GMFit:
    """Arraiz et al. (2010) GM error model (spreg ``BaseGM_Error_Het``)."""
    _check_iter(max_iter, epsilon)
    het = _Het(op, psi, psi_probes, seed)
    with torch.no_grad():
        ols = _ols(y, x)
        moments = moments_2eqs(het.a1, op, ols.u)
        lam = optim_moments(moments)
        if step1c:
            lam = optim_moments(moments, het.vc(het.sigma(ols.u, lam)))
        iteration, eps = 0, np.inf  # at least one pass of steps 2a/2b
        while iteration < max_iter and eps > epsilon:
            ols_s = _ols(spatial_filter(op, lam, y), spatial_filter(op, lam, x))
            u = y - _times(x, ols_s.betas)
            vc_i = het.vc(het.sigma(u, lam))
            moments_i = moments_2eqs(het.a1, op, u)
            lam3 = optim_moments(moments_i, vc_i)
            eps = abs(lam3 - lam)
            lam = lam3
            iteration += 1
        warns = []
        _bound_check(lam, hard_bound, _LAM_WARN, warns)
        vc3 = het.vc(het.sigma(u, lam))
        vm = _vm_het(het, moments_i[0], lam, x, u, vc3)
        fit = _finish(op, y, x, ols_s.betas, lam, vm, xtx=ols.xtx, warns=warns)
    fit.iteration = iteration
    fit.extra.update(psi=vc3, psi_se=het.psi_se)
    return fit


def _clip(ls, clip: bool, y=None) -> None:
    """spreg's clipping of the last 2SLS coefficient to [-0.9, 0.9].

    The residuals are recomputed when ``y`` is given (only the first step uses
    them).
    """
    if clip and abs(ls.betas[-1, 0]) > 0.9:
        ls.betas[-1, 0] = -0.9 if ls.betas[-1, 0] < -0.9 else 0.9
        if y is not None:
            ls.u = y - _times(ls.z, ls.betas)


def _fit_gm_endog_error_het(
    op,
    y,
    x,
    yend,
    h,
    max_iter,
    epsilon,
    step1c,
    inv_method,
    hard_bound,
    clip,
    psi,
    psi_probes,
    seed,
) -> GMFit:
    """Arraiz et al. (2010) GS2SLS (spreg ``BaseGM_Endog_Error_Het``)."""
    _check_iter(max_iter, epsilon)
    het = _Het(op, psi, psi_probes, seed)
    with torch.no_grad():
        tsls = _tsls(y, x, yend, h)
        _clip(tsls, clip, y)
        z = tsls.z
        moments = moments_2eqs(het.a1, op, tsls.u)
        lam = optim_moments(moments)
        if step1c:
            zs = spatial_filter(op, lam, z)
            vc1, _ = het.vc_tsls(
                tsls.u, lam, tsls.pfora1a2, zs, h, inv_method, filt=False
            )
            lam = optim_moments(moments, vc1)
        iteration, eps = 0, np.inf  # at least one pass of steps 2a/2b
        while iteration < max_iter and eps > epsilon:
            f = lambda B, lam=lam: spatial_filter(op, lam, B)  # noqa: E731
            xs, yend_s = f(x), f(yend)
            tsls_s = _tsls(f(y), xs, yend_s, h)
            _clip(tsls_s, clip)
            u = y - _times(z, tsls_s.betas)
            vc2, _ = het.vc_tsls(
                u, lam, tsls_s.pfora1a2, torch.cat([xs, yend_s], 1), h, inv_method
            )
            moments_i = moments_2eqs(het.a1, op, u)
            lam3 = optim_moments(moments_i, vc2)
            eps = abs(lam3 - lam)
            lam = lam3
            iteration += 1
        warns = []
        _bound_check(lam, hard_bound, _LAM_WARN, warns)
        if clip:
            _bound_check(float(tsls_s.betas[-1, 0]), hard_bound, _RHO_WARN, warns)
        zs = spatial_filter(op, lam, z)
        P = _get_P_hat(h, tsls.hthi, zs)
        vc3, a = het.vc_tsls(u, lam, P, zs, h, inv_method)
        vm = _omega_gs2sls(het, lam, h, u, moments_i[0], vc3, a, P)
        fit = _finish(op, y, z, tsls_s.betas, lam, vm, hth=tsls.hth, warns=warns)
    fit.iteration = iteration
    fit.extra.update(psi=vc3, psi_se=het.psi_se)
    return fit


# ---------------------------------------------------------------------------
# facades
# ---------------------------------------------------------------------------
class _HetFacade(_GMFacade):
    def _het_finish(self, fit, max_iter, step1c) -> None:
        self.step1c = step1c
        self.iteration = fit.iteration
        self.iter_stop = C.iter_msg(self.iteration, max_iter)
        for msg in fit.extra["warns"]:
            C.set_warn(self, msg)


_HET_PARAMS = """
    max_iter : int
        Maximum number of iterations of steps 2a and 2b.
    epsilon : float
        Convergence tolerance on lambda between iterations.
    step1c : bool
        Re-estimate the first-step lambda with the efficient weighting
        (Arraiz et al. 2010, step 1c).
    psi : {"exact", "hutchinson"}
        How the moment covariance :math:`\\Psi` is computed (see
        :func:`psi_het`). ``"exact"`` reproduces spreg.
    psi_probes : int
        Probes for ``psi="hutchinson"``.
    seed : int
        Seed of the Hutchinson probes."""


class GM_Error_Het(_HetFacade):
    __doc__ = (
        r"""GM spatial error model with heteroskedasticity, spreg's interface.

    A drop-in counterpart of :class:`spreg.GM_Error_Het` (Arraiz et al. 2010):
    OLS, GM :math:`\lambda`, then iterated filtered OLS and efficiently
    weighted GM. The variance matrix is block diagonal in the betas and
    :math:`\lambda`, as spreg.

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
        + _HET_PARAMS
        + r"""
    vm : bool
        Include the variance-covariance matrix in the summary.
    name_y, name_x, name_w, name_ds : str or list, optional
        Names for the summary.
    latex : bool
        LaTeX summary tables.
    hard_bound : bool
        Raise if :math:`\lambda` reaches :math:`\pm 0.99` (otherwise warn).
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
        Variance-covariance matrix of the betas and lambda.
    iteration : int
        Number of iterations performed.
    iter_stop : str
        Why the iteration stopped.
    xtx : array, shape (k, k)
        ``X'X`` of the first-step OLS.
    torch_fit : GMFit
        The underlying result (``extra["psi"]``, ``extra["psi_se"]``).

    Examples
    --------
    >>> import geopandas as gpd, libpysal, torchspreg
    >>> from libpysal.graph import Graph
    >>> gdf = gpd.read_file(libpysal.examples.get_path("columbus.shp"))
    >>> w = Graph.build_contiguity(gdf, rook=False).transform("r")
    >>> y, x = gdf[["HOVAL"]].to_numpy(), gdf[["INC", "CRIME"]].to_numpy()
    >>> m = torchspreg.GM_Error_Het(y, x, w)
    >>> m.iteration
    1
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
        step1c=False,
        vm=False,
        name_y=None,
        name_x=None,
        name_w=None,
        name_ds=None,
        latex=False,
        hard_bound=False,
        device=None,
        dtype=None,
        psi="exact",
        psi_probes=64,
        seed=0,
    ):
        self.title = "GM SPATIALLY WEIGHTED LEAST SQUARES (HET)"
        names = dict(name_y=name_y, name_x=name_x, name_ds=name_ds)
        op, y, x, _, _, xt = self._inputs(
            y, x, None, None, w, name_w, device, dtype, names, slx_lags, slx_vars
        )
        fit = _fit_gm_error_het(
            op,
            _dev(y, op),
            xt,
            max_iter,
            epsilon,
            step1c,
            hard_bound,
            psi,
            psi_probes,
            seed,
        )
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
        self._het_finish(fit, max_iter, step1c)
        self.name_x.append("lambda")
        self._set_output(
            self.name_x, ["o"] + ["x"] * (len(self.name_x) - 2) + ["lambda"]
        )
        self.other_top = C._summary_iteration(self)
        self._summarize(vm=vm, latex=latex)


class GM_Endog_Error_Het(_HetFacade):
    __doc__ = (
        r"""GS2SLS spatial error model with heteroskedasticity, spreg's interface.

    A drop-in counterpart of :class:`spreg.GM_Endog_Error_Het` (Arraiz et al.
    2010) with the joint variance matrix of the betas and :math:`\lambda`.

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
        See :class:`GM_Error_Het`."""
        + _HET_PARAMS
        + r"""
    inv_method : {"power_exp", "true_inv", "cheb", "neumann", "direct", "auto"}
        How :math:`(I - \lambda W')^{-1} a` is applied in step 1c
        (:func:`~torchspreg.solve.resolvent`): ``"power_exp"`` is the power
        series, ``"true_inv"`` a sparse LU (no dense inverse is formed).
    vm, latex, hard_bound, device, dtype
        See :class:`GM_Error_Het`.
    name_y, name_x, name_yend, name_q, name_w, name_ds : str or list, optional
        Names for the summary.
    spreg_compat : bool
        Reproduce spreg's clipping of the last 2SLS coefficient to
        ``[-0.9, 0.9]``. spreg means it for rho in the combo model; here it
        would clip an ordinary endogenous coefficient, so it is off by default.

    Attributes
    ----------
    betas : array, shape (k + p + 1, 1)
        Coefficients of ``z = [x, yend]``; lambda is last.
    vm : array, shape (k + p + 1, k + p + 1)
        Joint variance-covariance matrix of the betas and lambda.
    z, h, q, hth : array
        Regressors, instruments ``[x, q]``, external instruments and ``H'H``.
    iteration, iter_stop, step1c
        Iteration count, stop reason and the step-1c flag.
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
        step1c=False,
        inv_method="power_exp",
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
        psi="exact",
        psi_probes=64,
        seed=0,
        spreg_compat=False,
    ):
        self.title = "GM SPATIALLY WEIGHTED TWO STAGE LEAST SQUARES (HET)"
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
        fit = _fit_gm_endog_error_het(
            op,
            _dev(y, op),
            xt,
            _dev(yend, op),
            h,
            max_iter,
            epsilon,
            step1c,
            inv_method,
            hard_bound,
            spreg_compat,
            psi,
            psi_probes,
            seed,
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
        self._het_finish(fit, max_iter, step1c)
        self.name_z = self.name_x + self.name_yend
        self.name_z.append("lambda")
        self._set_output(
            self.name_z,
            ["o"]
            + ["x"] * (len(self.name_x) - 1)
            + ["yend"] * len(self.name_yend)
            + ["lambda"],
        )
        self.other_top = C._summary_iteration(self)
        self._summarize(vm=vm, latex=latex)


class GM_Combo_Het(_HetFacade):
    __doc__ = (
        r"""GS2SLS SARAR (combo) model with heteroskedasticity, spreg's interface.

    A drop-in counterpart of :class:`spreg.GM_Combo_Het` (Arraiz et al. 2010):
    :math:`W y` instrumented by spatial lags of ``x`` (and ``q``), then
    :class:`GM_Endog_Error_Het`. As spreg, rho is clipped to
    ``[-0.9, 0.9]`` in the 2SLS steps. With ``slx_lags`` it is the general
    nesting model.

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
        See :class:`GM_Error_Het`."""
        + _HET_PARAMS
        + r"""
    inv_method : str
        See :class:`GM_Endog_Error_Het`.
    vm, latex, hard_bound, device, dtype
        See :class:`GM_Error_Het`.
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
    pr2, pr2_e : float
        Pseudo R-squared and spatial pseudo R-squared.
    vm : array
        Joint variance-covariance matrix of the betas and lambda.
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
        step1c=False,
        inv_method="power_exp",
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
        psi="exact",
        psi_probes=64,
        seed=0,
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
        fit = _fit_gm_endog_error_het(
            op,
            yt,
            xt,
            yend2,
            h,
            max_iter,
            epsilon,
            step1c,
            inv_method,
            hard_bound,
            True,
            psi,
            psi_probes,
            seed,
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
        self._het_finish(fit, max_iter, step1c)
        self._set_rho(y, yend2)
        self.title = "SPATIALLY WEIGHTED 2SLS- GM-COMBO MODEL (HET)"
        var_types = self._combo_names(slx_lags, mask, w_lags, lag_q, yend_np.shape[1])
        self._set_output(self.name_z, var_types)
        self.other_top = self._spatial_pr2() + C._summary_iteration(self)
        self._summarize(vm=vm, latex=latex)


# ---------------------------------------------------------------------------
# GMM_Error dispatch
# ---------------------------------------------------------------------------
class GMM_Error(
    GM_Error, GM_Endog_Error, GM_Combo, GM_Error_Het, GM_Endog_Error_Het, GM_Combo_Het
):
    """GMM spatial error models through one entry point (spreg ``GMM_Error``).

    Dispatches to the heteroskedastic (``estimator="het"``) or KP98/99
    (``estimator="kp98"``) estimators of the spatial error model, the model
    with endogenous variables (``yend``) or the combo model (``add_wy``). An
    unrecognized estimator falls back to :class:`GM_Error_Het` with a warning
    in the summary, as spreg.

    Parameters
    ----------
    y, x, w
        Dependent variable, exogenous variables (without the constant) and
        spatial weights.
    yend, q : array, optional
        Endogenous variables and external instruments.
    regimes : None
        Must be None (``GMM_Error_Regimes`` is not implemented).
    estimator : {"het", "kp98"}
        ``"hom"`` (Drukker et al. 2013) is not implemented yet.
    add_wy : bool
        Add the spatial lag of ``y`` (combo model).
    slx_lags, slx_vars, vm, name_y, name_x, name_w, name_yend, name_q, name_ds
        As in the dispatched class.
    latex, hard_bound
        As in the dispatched class.
    spat_diag : bool
        Unused (kept for spreg compatibility).
    **kwargs
        Passed to the dispatched class (``max_iter``, ``step1c``, ``w_lags``,
        ``device``, ``dtype``, ...).

    Examples
    --------
    >>> import geopandas as gpd, libpysal, torchspreg
    >>> from libpysal.graph import Graph
    >>> gdf = gpd.read_file(libpysal.examples.get_path("columbus.shp"))
    >>> w = Graph.build_contiguity(gdf, rook=False).transform("r")
    >>> y, x = gdf[["HOVAL"]].to_numpy(), gdf[["INC", "CRIME"]].to_numpy()
    >>> m = torchspreg.GMM_Error(y, x, w, estimator="kp98")
    >>> m.title
    'GM SPATIALLY WEIGHTED LEAST SQUARES'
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
        if regimes is not None:
            raise NotImplementedError(
                "regimes (GMM_Error_Regimes) are not supported by torchspreg; "
                "use spreg."
            )
        if estimator == "hom":
            raise NotImplementedError(
                "estimator='hom' (GM_*_Hom) is not implemented yet; use spreg."
            )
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
