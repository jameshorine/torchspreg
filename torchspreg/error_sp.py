r"""GM moment engine and the Kelejian-Prucha GM spatial error models.

The generalized moments (GM) estimators of the spatial error model

.. math::

    y = X\beta + u, \qquad u = \lambda W u + \varepsilon,

estimate :math:`\lambda` from quadratic moments of the residuals and then
:math:`\beta` by least squares (or 2SLS) on spatially filtered data
:math:`y - \lambda W y`, :math:`X - \lambda W X` (Kelejian and Prucha 1998,
1999). This module holds the shared machinery and the homoskedastic KP98/99
estimators, mirroring ``spreg.error_sp``:

* :func:`moments_kp98` (spreg ``_momentsGM_Error``) and :func:`moments_2eqs`
  (spreg ``utils._moments2eqs``): the moment matrices ``[G, g]``. They need
  ``W u``, ``W W u`` and, for the two-equation form, ``A1`` applied to two
  vectors (:class:`~torchspreg.operators.A1Operator`); ``tr(W'W)`` is the exact
  :attr:`~torchspreg.operators.WeightsOperator.trace_wtw`, so ``W'W`` is never
  formed.
* :func:`optim_moments` (spreg ``utils.optim_moments``): the bounded L-BFGS-B
  moment solver on the CPU, with spreg's start, rescaling by the smallest
  moment, bounds ``(-0.99, 0.99)`` and optional Cholesky weighting.
* :func:`spatial_filter` (spreg ``utils.get_spFilter``): ``B - lambda W B`` on
  the device, block by block for stacked panels.
* :class:`GM_Error`, :class:`GM_Endog_Error` and :class:`GM_Combo`: the
  spreg-compatible facades.

All n-length work (lags, filters, moments, Gram matrices) runs on the device
of the weights; the regressions are ``k x k`` solves on the CPU in float64.

References
----------
Kelejian, H. H. and Prucha, I. R. (1998). A generalized spatial two-stage
least squares procedure for estimating a spatial autoregressive model with
autoregressive disturbances. *Journal of Real Estate Finance and Economics*
17(1), 99-121.

Kelejian, H. H. and Prucha, I. R. (1999). A generalized moments estimator for
the autoregressive parameter in a spatial model. *International Economic
Review* 40(2), 509-533.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from itertools import compress

import numpy as np
import torch
from numpy import linalg as la
from scipy import optimize

from . import _spreg_compat as C  # noqa: N812
from ._attrdoc import attributes
from ._config import as_cpu64, to_device
from ._facade import SpregFacade
from .operators import A1Operator, WeightsOperator, spreg_matmat
from .solve import resolvent

__all__ = [
    "GMFit",
    "GM_Combo",
    "GM_Endog_Error",
    "GM_Error",
    "moments_2eqs",
    "moments_kp98",
    "optim_moments",
    "spatial_filter",
]

#: spreg helpers this module reimplements: spreg name -> how torchspreg does
#: it. Collected into :data:`torchspreg._spreg_compat.REIMPLEMENTED`.
_REIMPLEMENTED: dict[str, str] = {
    "spreg.error_sp._momentsGM_Error": (
        "error_sp.moments_kp98: two products with W and the exact tr(W'W), "
        "without forming W'W"
    ),
    "spreg.utils._moments2eqs": (
        "error_sp.moments_2eqs: A1 applied matrix-free (A1Operator)"
    ),
    "spreg.utils.optim_moments": (
        "error_sp.optim_moments: same L-BFGS-B start, scaling and bounds, "
        "on the k x k moments"
    ),
    "spreg.utils.get_spFilter": (
        "error_sp.spatial_filter: on the device, panels without kron(I_T, W)"
    ),
    "spreg.utils.set_endog": (
        "error_sp._set_endog: lags with WeightsOperator products (needs a W)"
    ),
    "spreg.user_output.flex_wx (GM)": (
        "error_sp._flex_wx: lags with WeightsOperator products (needs a W)"
    ),
    "spreg.utils.sp_att": (
        "error_sp._sp_att: (I - rho W)^-1 by the matrix-free resolvent"
    ),
}

_BOUND = 0.99


# ---------------------------------------------------------------------------
# small device helpers
# ---------------------------------------------------------------------------
def _dev(a, op: WeightsOperator) -> torch.Tensor:
    """NumPy (or tensor) ``(n,)``/``(n, p)`` to an ``(n, p)`` tensor on ``op``."""
    t = a.detach() if isinstance(a, torch.Tensor) else torch.from_numpy(np.array(a))
    t = t.reshape(t.shape[0], -1)
    return to_device(t, op.device, op.dtype).contiguous()


def _host64(*ts: torch.Tensor) -> bool:
    return all(t.device.type == "cpu" and t.dtype == torch.float64 for t in ts)


def _cross(A: torch.Tensor, B: torch.Tensor) -> np.ndarray:
    """``A' B`` computed on the device, returned as CPU float64 NumPy.

    CPU float64 data go through ``np.dot``, the BLAS call spreg makes, so the
    rounding matches spreg's: the moment solver (L-BFGS-B with numerical
    gradients) can turn a 1e-14 change in the moments into 1e-6 in lambda.
    """
    if _host64(A, B):
        return np.dot(A.numpy().T, B.numpy())
    return as_cpu64(A.T @ B)


def _times(X: torch.Tensor, b: np.ndarray) -> torch.Tensor:
    """``X @ b`` on the device for a small NumPy ``b`` (``np.dot`` on CPU64)."""
    if _host64(X):
        return torch.from_numpy(np.dot(X.numpy(), b))
    return X @ to_device(torch.from_numpy(np.ascontiguousarray(b)), X.device, X.dtype)


def _lags(op: WeightsOperator, X: torch.Tensor, lags: int) -> list[torch.Tensor]:
    """``[W X, W^2 X, ..., W^lags X]`` (spreg ``get_lags``, one block each)."""
    out, cur = [], X
    for _ in range(lags):
        cur = spreg_matmat(op, cur)
        out.append(cur)
    return out


# ---------------------------------------------------------------------------
# GM moment engine
# ---------------------------------------------------------------------------
def spatial_filter(op: WeightsOperator, lam: float, B: torch.Tensor) -> torch.Tensor:
    r"""Spatially filter ``B``: :math:`B - \lambda W B` (spreg ``get_spFilter``).

    Parameters
    ----------
    op : WeightsOperator
        Spatial weights for ``n`` observations.
    lam : float
        Spatial error parameter.
    B : torch.Tensor, shape (n,), (n, p), (T n,) or (T n, p)
        Data on ``op.device``. With ``T > 1`` stacked periods (period-major, as
        spreg's panel models) each block is filtered by ``W``, i.e. by
        :math:`I_T \otimes W` without forming the Kronecker product.

    Returns
    -------
    torch.Tensor
        Same shape as ``B``.
    """
    n = op.n
    T = B.shape[0] // n
    if T * n != B.shape[0]:
        raise ValueError(f"B has {B.shape[0]} rows, not a multiple of n = {n}")
    if T == 1:
        return B - lam * spreg_matmat(op, B)
    Bm = B.reshape(T, n, -1)
    p = Bm.shape[2]
    blocks = Bm.permute(1, 0, 2).reshape(n, T * p).contiguous()
    WB = op.matmat(blocks).reshape(n, T, p).permute(1, 0, 2).reshape(B.shape)
    return B - lam * WB


def moments_kp98(op: WeightsOperator, u) -> list[np.ndarray]:
    r"""KP98 three-equation moments ``[G, g]`` (spreg ``error_sp._momentsGM_Error``).

    With :math:`a = W u` and :math:`b = W W u`,

    .. math::

        g = \frac1n \begin{bmatrix} u'u \\ a'a \\ u'a \end{bmatrix}, \quad
        G = \frac1n \begin{bmatrix}
            2u'a & -a'a & n \\
            2a'b & -b'b & \operatorname{tr}(W'W) \\
            u'b + a'a & -a'b & 0
        \end{bmatrix}.

    Two products with ``W`` and six inner products; ``tr(W'W)`` is the exact
    :attr:`~torchspreg.operators.WeightsOperator.trace_wtw`.

    Parameters
    ----------
    op : WeightsOperator
        Spatial weights.
    u : array-like or torch.Tensor, shape (n,) or (n, 1)
        Residuals.

    Returns
    -------
    list of numpy.ndarray
        ``[G (3, 3), g (3, 1)]``, float64.
    """
    n = op.n
    with torch.no_grad():
        u = _dev(u, op)
        wu = spreg_matmat(op, u)
        wwu = spreg_matmat(op, wu)
        # one product each, in spreg's orientation (see _cross)
        u2, uwu, wu2 = _cross(u, u)[0, 0], _cross(u, wu)[0, 0], _cross(wu, wu)[0, 0]
        uwwu, wwu2 = _cross(u, wwu)[0, 0], _cross(wwu, wwu)[0, 0]
        wuwwu = _cross(wu, wwu)[0, 0]
    g = np.array([[u2, wu2, uwu]]).T / n
    G = (
        np.array(
            [
                [2 * uwu, -wu2, n],
                [2 * wuwwu, -wwu2, op.trace_wtw],
                [uwwu + wu2, -wuwwu, 0.0],
            ]
        )
        / n
    )
    return [G, g]


def moments_2eqs(a1: A1Operator, op: WeightsOperator, u) -> list[np.ndarray]:
    r"""Two-equation GM moments ``[G, g]`` (spreg ``utils._moments2eqs``).

    The moments :math:`E[\varepsilon' A_1 \varepsilon] = 0` and
    :math:`E[\varepsilon' A_2 \varepsilon] = 0` with :math:`A_2 = W` (Arraiz et
    al. 2010; Drukker et al. 2013), where :math:`\varepsilon = u - \lambda W u`:

    .. math::

        g = \frac1n \begin{bmatrix} u'A_1u \\ u'\bar u \end{bmatrix}, \quad
        G = \frac1n \begin{bmatrix}
            u'(A_1 + A_1')\bar u & -\bar u'A_1\bar u \\
            u'(W + W')\bar u & -\bar u'W\bar u
        \end{bmatrix}.

    Parameters
    ----------
    a1 : A1Operator
        The moment matrix ``A1`` (symmetric; ``"het"``, ``"hom"`` or
        ``"hom_sc"``).
    op : WeightsOperator
        Spatial weights.
    u : array-like or torch.Tensor, shape (n,) or (n, 1)
        Residuals.

    Returns
    -------
    list of numpy.ndarray
        ``[G (2, 2), g (2, 1)]``, float64.
    """
    n = float(op.n)
    with torch.no_grad():
        u = _dev(u, op)
        wu = spreg_matmat(op, u)
        wwu = spreg_matmat(op, wu)
        A = a1.matmat(torch.cat([u, wu], 1))
        V = torch.cat([u, wu, wwu], 1)
        S = _cross(V, V)
        SA = _cross(torch.cat([u, wu], 1), A)
    g = np.array([[SA[0, 0]], [S[0, 1]]]) / n
    G = (
        np.array(
            [
                [2.0 * SA[0, 1], -SA[1, 1]],
                [S[0, 2] + S[1, 1], -S[1, 2]],
            ]
        )
        / n
    )
    return [G, g]


def _moment_residual(G: np.ndarray, g: np.ndarray, par: np.ndarray) -> float:
    r = g - G @ par
    return float((r**2).sum())


def optim_moments(
    moments, vcX=None, all_par=False, start=None, hard_bound=False
) -> float | np.ndarray:
    r"""Solve GM moment equations by bounded least squares (spreg ``optim_moments``).

    Minimizes :math:`\lVert g - G\,v(\theta)\rVert^2` with L-BFGS-B
    (numerical gradient) on the CPU, after rescaling ``G`` and ``g`` by their
    smallest entry, as spreg. The parameter vector :math:`v(\theta)` depends on
    the shape of ``G``:

    * 2 rows: :math:`(\lambda, \lambda^2)`, start ``[0]`` (two-equation GM);
    * 3 rows: :math:`(\lambda, \lambda^2, \sigma^2)`, start ``[0, 1]`` (KP98);
    * 4 columns: :math:`(\lambda, \lambda^2, \sigma_v^2, \sigma_1^2)`, start
      ``[0, 1, 1]`` unless ``start`` is given (KKP panels);

    with :math:`\lambda \in [-0.99, 0.99]` and variances non-negative.

    Parameters
    ----------
    moments : list of numpy.ndarray
        ``[G, g]`` from :func:`moments_kp98` or :func:`moments_2eqs`.
    vcX : numpy.ndarray, optional
        Moment covariance :math:`\Psi`. When given (and not all zero), the
        equations are weighted by the transposed Cholesky factor of
        :math:`\Psi^{-1}` (efficient GMM).
    all_par : bool
        Return every parameter instead of :math:`\lambda` only.
    start : list of float, optional
        Starting values for the 4-column form.
    hard_bound : bool
        Raise if :math:`|\lambda| \ge 0.99` (the solver stopped at a bound).

    Returns
    -------
    float or numpy.ndarray
        :math:`\lambda`, or all parameters with ``all_par=True``.

    Raises
    ------
    ValueError
        With ``hard_bound=True`` when :math:`\lambda` is at a bound.
    """
    moments = copy.deepcopy([np.asarray(m, dtype=np.float64) for m in moments])
    if vcX is not None and np.any(vcX):
        Ec = np.transpose(la.cholesky(la.inv(vcX)))
        moments[0] = Ec @ moments[0]
        moments[1] = Ec @ moments[1]
    scale = np.min([[np.min(moments[0]), np.min(moments[1])]])
    G, g = moments[0] / scale, moments[1] / scale
    bounds = [(-_BOUND, _BOUND)]
    if G.shape[0] == 2:

        def expand(par):
            return np.array([[float(par[0]), float(par[0]) ** 2.0]]).T

        start = [0.0]
    if G.shape[0] == 3:

        def expand(par):
            return np.array([[float(par[0]), float(par[0]) ** 2.0, float(par[1])]]).T

        start = [0.0, 1.0]
        bounds = [(-_BOUND, _BOUND), (0.0, None)]
    if G.shape[1] == 4:

        def expand(par):
            p0 = float(par[0])
            return np.array([[p0, p0**2.0, float(par[1]), float(par[2])]]).T

        if not start:
            start = [0.0, 1.0, 1.0]
        bounds = [(-_BOUND, _BOUND), (0.0, None), (0.0, None)]
    if G.shape[0] not in (2, 3) and G.shape[1] != 4:
        raise ValueError(f"unsupported moment matrix shape {G.shape}")
    par, _, _ = optimize.fmin_l_bfgs_b(
        lambda p: _moment_residual(G, g, expand(p)),
        start,
        approx_grad=True,
        bounds=bounds,
    )
    if hard_bound and abs(par[0]) >= _BOUND:
        raise ValueError("Spatial parameter was outside the bounds of -0.99 and 0.99")
    if all_par:
        return par
    return float(par[0])


# ---------------------------------------------------------------------------
# minimal private OLS and 2SLS (k x k on the CPU)
# ---------------------------------------------------------------------------
@dataclass
class _LS:
    """An OLS or 2SLS fit: small arrays on the CPU, residuals on the device."""

    betas: np.ndarray
    u: torch.Tensor
    xtx: np.ndarray | None = None
    xtxi: np.ndarray | None = None
    varb: np.ndarray | None = None
    zthhthi: np.ndarray | None = None
    hth: np.ndarray | None = None
    hthi: np.ndarray | None = None
    z: torch.Tensor | None = None

    @property
    def pfora1a2(self) -> np.ndarray:
        """``n (Z'H(H'H)^-1)' varb``, spreg's ``BaseTSLS.pfora1a2``."""
        return self.u.shape[0] * (self.zthhthi.T @ self.varb)


def _ols(y: torch.Tensor, X: torch.Tensor) -> _LS:
    xtx = _cross(X, X)
    xtxi = la.inv(xtx)
    betas = xtxi @ _cross(X, y)
    return _LS(betas=betas, u=y - _times(X, betas), xtx=xtx, xtxi=xtxi)


def _tsls(y: torch.Tensor, x: torch.Tensor, yend: torch.Tensor, h: torch.Tensor):
    z = torch.cat([x, yend], 1)
    hth = _cross(h, h)
    try:
        hthi = la.inv(hth)
    except la.LinAlgError as exc:
        raise ValueError("H'H singular - no inverse") from exc
    zth = _cross(z, h)
    factor_1 = zth @ hthi
    try:
        varb = la.inv(factor_1 @ zth.T)
    except la.LinAlgError as exc:
        raise ValueError(
            "Singular matrix Z'H(H'H)^-1H'Z - endogenous variable(s) may be part of X"
        ) from exc
    betas = (varb @ factor_1) @ _cross(h, y)
    return _LS(
        betas=betas,
        u=y - _times(z, betas),
        varb=varb,
        zthhthi=factor_1,
        hth=hth,
        hthi=hthi,
        z=z,
    )


# ---------------------------------------------------------------------------
# KP98/99 fits
# ---------------------------------------------------------------------------
@dataclass
class GMFit:
    """Result of a GM spatial error fit.

    Attributes
    ----------
    betas : numpy.ndarray, shape (k + 1, 1)
        Coefficients with lambda last.
    lam : float
        Spatial error parameter.
    u, predy, e_filtered : numpy.ndarray, shape (n, 1)
        Residuals ``y - Z b``, predictions ``Z b`` and filtered residuals
        ``u - lambda W u``.
    vm : numpy.ndarray
        Variance-covariance matrix (of the betas only for the KP98 models, as
        spreg; of the betas and lambda for the heteroskedastic models).
    iteration : int
        Number of iterations of the heteroskedastic procedure (0 for KP98).
    extra : dict
        Model-specific arrays (``sig2``, ``xtx``, ``hth``, warnings, ...).
    """

    betas: np.ndarray
    lam: float
    u: np.ndarray
    predy: np.ndarray
    e_filtered: np.ndarray
    vm: np.ndarray
    iteration: int = 0
    extra: dict = field(default_factory=dict)


def _finish(op, y, Z, b, lam, vm, **extra) -> GMFit:
    """Predictions, residuals and filtered residuals back to NumPy once."""
    predy = _times(Z, b)
    u = y - predy
    e_f = u - lam * spreg_matmat(op, u)
    return GMFit(
        betas=np.vstack((b, np.array([[lam]]))),
        lam=float(lam),
        u=as_cpu64(u),
        predy=as_cpu64(predy),
        e_filtered=as_cpu64(e_f),
        vm=vm,
        extra=extra,
    )


def _fit_gm_error(op, y, x, hard_bound=False) -> GMFit:
    """KP98: OLS, GM lambda, OLS on the filtered data (spreg ``BaseGM_Error``)."""
    with torch.no_grad():
        ols = _ols(y, x)
        lam = optim_moments(moments_kp98(op, ols.u), hard_bound=hard_bound)
        ols2 = _ols(spatial_filter(op, lam, y), spatial_filter(op, lam, x))
        sig2 = np.sum(as_cpu64(ols2.u) ** 2) / op.n
        return _finish(op, y, x, ols2.betas, lam, sig2 * ols2.xtxi, sig2=sig2)


def _fit_gm_endog_error(op, y, x, yend, h, hard_bound=False) -> GMFit:
    """KP99 with endogenous variables: filtered 2SLS with the unfiltered H."""
    with torch.no_grad():
        tsls = _tsls(y, x, yend, h)
        lam = optim_moments(moments_kp98(op, tsls.u), hard_bound=hard_bound)
        f = lambda B: spatial_filter(op, lam, B)  # noqa: E731
        tsls2 = _tsls(f(y), f(x), f(yend), h)
        sig2 = float(np.dot(as_cpu64(tsls2.u).T, as_cpu64(tsls2.u)).squeeze()) / op.n
        return _finish(op, y, tsls.z, tsls2.betas, lam, sig2 * tsls2.varb, sig2=sig2)


def _sp_att(op, y, predy, w_y, rho):
    """Reduced-form predictions (spreg ``utils.sp_att``), matrix-free."""
    if np.abs(rho) < 1:
        with torch.no_grad():
            xb = _dev(predy - rho * w_y, op)
            predy_e = as_cpu64(resolvent(op, float(rho[0]), xb))
        return predy_e, y - predy_e, None
    warn = (
        "*** WARNING: Estimate for spatial lag coefficient is outside the "
        "boundary (-1, 1). ***"
    )
    return np.zeros(y.shape, float), np.zeros(y.shape, float), warn


# ---------------------------------------------------------------------------
# SLX and spatial instruments (spreg flex_wx and set_endog, matrix-free)
# ---------------------------------------------------------------------------
def _check_slx(slx_lags, slx_vars, kx: int):
    """Validate SLX options; return a boolean column mask or None for all."""
    if not isinstance(slx_lags, int | np.integer) or slx_lags < 0:
        raise ValueError(f"slx_lags must be a non-negative int, got {slx_lags!r}")
    if isinstance(slx_vars, str):
        if slx_vars.lower() != "all":
            raise ValueError(f"Invalid string input: '{slx_vars}'. Did you mean 'all'?")
        return None
    mask = list(slx_vars)
    if len(mask) != kx:
        raise ValueError("slx_vars incompatible with x column dimensions")
    return mask


def _flex_wx(op, x, xt, name_x, slx_lags, slx_vars):
    """Append ``W X, ..., W^slx_lags X`` (no constant) to ``x`` (spreg ``flex_wx``).

    Returns the NumPy ``x``, its device tensor and the names.
    """
    mask = _check_slx(slx_lags, slx_vars, x.shape[1] - 1)
    cols = np.arange(1, x.shape[1])
    names = name_x[1:]
    if mask is not None:
        cols, names = cols[np.asarray(mask, bool)], list(compress(names, mask))
    with torch.no_grad():
        lag = torch.cat(_lags(op, xt[:, cols], slx_lags), 1)
    x = np.hstack((x, as_cpu64(lag)))
    return (
        x,
        torch.cat([xt, lag], 1),
        name_x + C.USER.set_name_spatial_lags(names, slx_lags),
    )


def _set_endog(
    op, yt, xt, yendt, qt, w_lags, lag_q, slx_lags, mask, spreg_compat=False
):
    """Spatial lag of y and spatial instruments (spreg ``utils.set_endog``).

    ``xt`` excludes the constant. Returns device tensors ``yend``, ``q`` and
    the SLX lags ``wx`` (None without SLX). With ``yend`` and SLX, the
    instruments start at ``W^(slx+1) X``, as their names say; spreg starts at
    ``W^(slx+2) X`` (``spreg_compat=True`` reproduces it; see
    :func:`torchspreg.twosls_sp.set_endog`). The SLX variable selection is
    applied to the lags of every order, as spreg.
    """
    yl = spreg_matmat(op, yt)
    lag_x = None
    if yendt is not None:
        if slx_lags > 0:
            lags = _lags(op, xt, slx_lags + (1 if spreg_compat else 0))
            lag_x, lag_xq = torch.cat(lags[:slx_lags], 1), lags[-1]
        else:
            lag_xq = xt
        lag_vars = torch.cat([lag_xq, qt], 1) if lag_q else lag_xq
        q = torch.cat([qt, *_lags(op, lag_vars, w_lags)], 1)
        yend = torch.cat([yendt, yl], 1)
    else:
        if slx_lags > 0:
            lags = _lags(op, xt, slx_lags + w_lags)
            lag_x = torch.cat(lags[:slx_lags], 1)
            q = torch.cat(lags[slx_lags:], 1)
        else:
            q = torch.cat(_lags(op, xt, w_lags), 1)
        yend = yl
    if lag_x is not None and mask is not None:
        lag_x = lag_x[:, torch.as_tensor(np.tile(np.asarray(mask, bool), slx_lags))]
    return yend, q, lag_x


# ---------------------------------------------------------------------------
# facades
# ---------------------------------------------------------------------------
class _GMFacade(SpregFacade):
    """Shared input handling of the GM facades (spreg class names are kept)."""

    #: spreg's GM classes store ``vm`` as a plain attribute (they do not derive
    #: from ``RegressionPropsVM``); this shadows the cached property.
    vm = None

    def _inputs(
        self, y, x, yend, q, w, name_w, device, dtype, names, slx_lags, slx_vars
    ):
        """Checks, weights, device copies and (non-combo) SLX lags."""
        y, x, yend, q = self._check_data(y, x, yend, q, **names)
        op = self._set_weights(w, name_w, device=device, dtype=dtype)
        xt = _dev(x, op)
        if slx_lags:
            x, xt, self.name_x = _flex_wx(op, x, xt, self.name_x, slx_lags, slx_vars)
            self.title += " WITH SLX (SLX-Error)"
            if q is not None:
                self.name_h = C.USER.set_name_h(self.name_x, self.name_q)
        return op, y, x, yend, q, xt

    def _combo_inputs(
        self,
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
        spreg_compat=False,
    ):
        """Inputs of the combo models: W y as endogenous, spatial instruments."""
        name_yend, name_q = names.pop("name_yend"), names.pop("name_q")
        y, x, yend, q = self._check_data(
            y, x, yend, q, name_yend=name_yend, name_q=name_q, **names
        )
        op = self._set_weights(w, name_w, device=device, dtype=dtype)
        mask = _check_slx(slx_lags, slx_vars, x.shape[1] - 1) if slx_lags else None
        with torch.no_grad():
            yt, xt = _dev(y, op), _dev(x, op)
            yendt = None if yend is None else _dev(yend, op)
            qt = None if q is None else _dev(q, op)
            yend2, q2, wx = _set_endog(
                op, yt, xt[:, 1:], yendt, qt, w_lags, lag_q, slx_lags, mask,
                spreg_compat,
            )  # fmt: skip
        if wx is not None:
            x = np.hstack((x, as_cpu64(wx)))
            xt = torch.cat([xt, wx], 1)
        self.name_yend = C.USER.set_name_yend(name_yend, yend)
        self.name_yend.append(C.USER.set_name_yend_sp(self.name_y))
        self.name_q = C.USER.set_name_q(name_q, q)
        return op, y, x, xt, yt, yend2, q2, mask

    def _combo_names(self, slx_lags, mask, w_lags, lag_q, n_yend) -> list[str]:
        """Names, instrument names and variable types of the combo models."""
        name_x = self.name_x
        if slx_lags > 0:
            names = name_x[1:]
            kx = len(names)
            vv = names if mask is None else list(compress(names, mask))
            wkx = len(vv)
            name_x += C.USER.set_name_spatial_lags(vv, slx_lags)
            self.title += " WITH SLX (GNSM)"
        self.name_z = self.name_x + self.name_yend
        self.name_z.append("lambda")
        if slx_lags > 0:
            self.name_x0 = [self.name_x[0]]
            if mask is not None:
                self.name_x0.extend(
                    list(compress(self.name_x[1 : kx + 1], [not i for i in mask]))
                )
                self.name_x0.extend(self.name_x[-wkx:])
            else:
                okx = int((self.k - n_yend - 1) / (slx_lags + 1))
                self.name_x0.extend(self.name_x[-okx:])
            base = self.name_x0
            var_types = ["o"] + ["x"] * kx + ["wx"] * wkx * slx_lags
        else:
            base = self.name_x
            var_types = ["o"] + ["x"] * (len(self.name_x) - 1)
        self.name_q.extend(C.USER.set_name_q_sp(base, w_lags, self.name_q, lag_q))
        self.name_h = C.USER.set_name_h(self.name_x, self.name_q)
        return var_types + ["yend"] * (len(self.name_yend) - 1) + ["rho", "lambda"]

    def _set_rho(self, y, yend2) -> None:
        """``rho``, ``predy_e`` and ``e_pred`` of a combo model (spreg ``sp_att``)."""
        self.rho = self.betas[-2]
        w_y = as_cpu64(yend2[:, -1:])
        self.predy_e, self.e_pred, warn = _sp_att(
            self._op, y, self.predy, w_y, self.rho
        )
        C.set_warn(self, warn)


@attributes(
    (
        "device dtype k mean_y n name_ds name_w name_x name_y sig2n sig2n_k std_y "
        "title utu x y"
    ),
)
class GM_Error(_GMFacade):
    r"""GM spatial error model (Kelejian and Prucha 1998, 1999), spreg's interface.

    A drop-in counterpart of :class:`spreg.GM_Error`: OLS, a GM estimate of
    :math:`\lambda` from three moment equations, and OLS on the spatially
    filtered data. As spreg, the variance matrix covers the betas only and
    :math:`\lambda` has no standard error. Every n-length step runs
    matrix-free on the device of the weights.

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
        Which columns of ``x`` get SLX lags.
    vm : bool
        Include the variance-covariance matrix in the summary.
    name_y, name_x, name_w, name_ds : str or list, optional
        Names for the summary.
    latex : bool
        LaTeX summary tables.
    hard_bound : bool
        Raise if :math:`\lambda` reaches the bounds :math:`\pm 0.99`.
    device : str or torch.device, optional
        Device for the n-length work.
    dtype : torch.dtype, optional
        Floating dtype (float64 by default; float32 on MPS).

    Attributes
    ----------
    betas : array, shape (k + 1, 1)
        Coefficients; lambda is last.
    u, predy, e_filtered : array, shape (n, 1)
        Residuals, predicted values and filtered residuals
        :math:`u - \lambda W u`.
    sig2 : float
        Residual variance of the filtered regression, :math:`e'e/n`.
    vm : array, shape (k, k)
        Variance-covariance matrix of the betas (lambda excluded).
    pr2 : float
        Pseudo R-squared.
    std_err, z_stat, summary, output
        As spreg.
    torch_fit : GMFit
        The underlying result.

    Examples
    --------
    >>> import geopandas as gpd, libpysal, torchspreg
    >>> from libpysal.graph import Graph
    >>> gdf = gpd.read_file(libpysal.examples.get_path("columbus.shp"))
    >>> w = Graph.build_contiguity(gdf, rook=False).transform("r")
    >>> y, x = gdf[["HOVAL"]].to_numpy(), gdf[["INC", "CRIME"]].to_numpy()
    >>> m = torchspreg.GM_Error(y, x, w)
    >>> round(float(m.betas[-1, 0]), 4)
    0.3257
    """

    def __init__(
        self,
        y,
        x,
        w,
        slx_lags=0,
        slx_vars="All",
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
        self.title = "GM SPATIALLY WEIGHTED LEAST SQUARES"
        names = dict(name_y=name_y, name_x=name_x, name_ds=name_ds)
        op, y, x, _, _, xt = self._inputs(
            y, x, None, None, w, name_w, device, dtype, names, slx_lags, slx_vars
        )
        fit = _fit_gm_error(op, _dev(y, op), xt, hard_bound=hard_bound)
        self._set_fit(
            fit,
            op,
            y=y,
            x=x,
            betas=fit.betas,
            u=fit.u,
            predy=fit.predy,
            e_filtered=fit.e_filtered,
            sig2=np.float64(fit.extra["sig2"]),
            vm=fit.vm,
        )
        self.name_x.append("lambda")
        self._set_output(
            self.name_x, ["o"] + ["x"] * (len(self.name_x) - 2) + ["lambda"]
        )
        self._summarize(vm=vm, latex=latex)


@attributes(
    (
        "device dtype k mean_y n name_ds name_h name_q name_w name_x name_y name_yend "
        "name_z output pr2 sig2n sig2n_k std_err std_y summary title utu x y yend "
        "z_stat"
    ),
)
class GM_Endog_Error(_GMFacade):
    r"""GM spatial error model with endogenous variables (KP98), spreg's interface.

    A drop-in counterpart of :class:`spreg.GM_Endog_Error`: 2SLS, a GM estimate
    of :math:`\lambda`, and 2SLS on the filtered data with the unfiltered
    instruments ``H = [X, q]``. The variance matrix covers the betas only.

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
    slx_lags, slx_vars, vm, latex, hard_bound, device, dtype
        See :class:`GM_Error`.
    name_y, name_x, name_yend, name_q, name_w, name_ds : str or list, optional
        Names for the summary.

    Attributes
    ----------
    betas : array, shape (k + p + 1, 1)
        Coefficients of ``z = [x, yend]``; lambda is last.
    u, predy, e_filtered : array, shape (n, 1)
        Residuals, predicted values and filtered residuals.
    z : array, shape (n, k + p)
        Exogenous and endogenous variables.
    sig2 : float
        Residual variance of the filtered 2SLS.
    vm : array, shape (k + p, k + p)
        Variance-covariance matrix of the betas (lambda excluded).
    torch_fit : GMFit
        The underlying result.
    """

    def __init__(
        self,
        y,
        x,
        yend,
        q,
        w,
        slx_lags=0,
        slx_vars="All",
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
        self.title = "GM SPATIALLY WEIGHTED TWO STAGE LEAST SQUARES"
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
        yendt = _dev(yend, op)
        h = torch.cat([xt, _dev(q, op)], 1)
        fit = _fit_gm_endog_error(op, _dev(y, op), xt, yendt, h, hard_bound)
        self._set_fit(
            fit,
            op,
            y=y,
            x=x,
            yend=yend,
            z=np.hstack((x, yend)),
            k=x.shape[1] + yend.shape[1],
            betas=fit.betas,
            u=fit.u,
            predy=fit.predy,
            e_filtered=fit.e_filtered,
            sig2=fit.extra["sig2"],
            vm=fit.vm,
        )
        self.name_z = self.name_x + self.name_yend
        self.name_z.append("lambda")
        self._set_output(
            self.name_z,
            ["o"]
            + ["x"] * (len(self.name_x) - 1)
            + ["yend"] * len(self.name_yend)
            + ["lambda"],
        )
        self._summarize(vm=vm, latex=latex)


@attributes(
    (
        "device dtype e_filtered k mean_y n name_ds name_h name_q name_w name_x name_y "
        "name_yend name_z other_top output predy sig2 sig2n sig2n_k std_err std_y "
        "summary title u utu x y yend z z_stat"
    ),
    slx="name_x0",
    warning="warning",
)
class GM_Combo(_GMFacade):
    r"""GM SARAR (combo) model, KP98 GS2SLS, with spreg's interface.

    A drop-in counterpart of :class:`spreg.GM_Combo`:

    .. math::

        y = \rho W y + X\beta + u, \qquad u = \lambda W u + \varepsilon,

    with :math:`W y` instrumented by spatial lags of ``x`` (and of ``q`` when
    ``lag_q``), then :class:`GM_Endog_Error`. With ``slx_lags`` it is the
    general nesting model. ``predy_e`` are the reduced-form predictions
    :math:`(I - \rho W)^{-1}(\hat y - \rho W y)`, computed matrix-free.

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
    slx_lags, slx_vars, vm, latex, hard_bound, device, dtype
        See :class:`GM_Error`.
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
        Reduced-form predictions and their errors (zeros when
        :math:`|\rho| \ge 1`, with a warning, as spreg).
    pr2 : float
        Pseudo R-squared.
    pr2_e : float
        Spatial pseudo R-squared. Not set when :math:`|\rho| \ge 1`.
    vm : array
        Variance-covariance matrix of the betas (lambda excluded).
    torch_fit : GMFit
        The underlying result.
    """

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
        fit = _fit_gm_endog_error(op, yt, xt, yend2, h, hard_bound)
        yend_np = as_cpu64(yend2)
        self._set_fit(
            fit,
            op,
            y=y,
            x=x,
            yend=yend_np,
            z=np.hstack((x, yend_np)),
            k=x.shape[1] + yend_np.shape[1],
            betas=fit.betas,
            u=fit.u,
            predy=fit.predy,
            e_filtered=fit.e_filtered,
            sig2=fit.extra["sig2"],
            vm=fit.vm,
        )
        self._set_rho(y, yend2)
        self.title = "SPATIALLY WEIGHTED 2SLS - GM-COMBO MODEL"
        var_types = self._combo_names(slx_lags, mask, w_lags, lag_q, yend_np.shape[1])
        self._set_output(self.name_z, var_types)
        self.other_top = self._spatial_pr2()
        self._summarize(vm=vm, latex=latex)
