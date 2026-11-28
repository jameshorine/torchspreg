r"""Diagnostics for SUR and 3SLS (``spreg.diagnostics_sur``).

The non-spatial tests are ``n_eq x n_eq`` or ``k x k`` algebra:
:func:`sur_setp` (standard errors, z values and p-values),
:func:`sur_lrtest` and :func:`sur_lmtest` (Breusch and Pagan 1980) on the
off-diagonal elements of :math:`\Sigma`, :func:`sur_chow` (equality of each
coefficient across equations), :func:`sur_joinrho` and :func:`lam_setp`.

The Lagrange multiplier tests on spatial error (:func:`surLMe`) and spatial lag
(:func:`surLMlag`) dependence in SUR (Anselin 1988, Econ. Lett. 28, and his
1988 book, ch. 10) need the products :math:`W E`, :math:`W Y` and
:math:`W \hat Y` and the traces
:math:`\operatorname{tr}(WW)` and :math:`\operatorname{tr}(W'W)`; here these
are one product of a :class:`~torchspreg.WeightsOperator` with an
``n x 3 n_eq`` matrix (SciPy's kernel for CPU float64 sparse weights, as
spreg) and its exact traces. spreg forms ``W W`` and ``W' W`` as
sparse matrices for their diagonals.

spreg 1.8.3 and later take the column sums of the matrix product
:math:`\Sigma^{-1} E'WY` as the score of :func:`surLMlag`. The score of
:math:`\rho_r` is :math:`\sum_t \sigma^{tr} e_t'Wy_r`, the column sums of the
elementwise product (spreg 1.8.2 and earlier); torchspreg uses it and
``spreg_compat=True`` reproduces spreg.
"""

from __future__ import annotations

import numpy as np
import numpy.linalg as la
import torch
from scipy import stats

from ._config import as_cpu64, resolve_device_dtype
from .operators import SparseWeights, WeightsOperator, _to_csr, spreg_matmat
from .sur_utils import _as_2d, _to_tensor, sur_corr, sur_dict2mat, sur_mat2dict

__all__ = [
    "lam_setp",
    "sur_chow",
    "sur_joinrho",
    "sur_lmtest",
    "sur_lrtest",
    "sur_setp",
    "surLMe",
    "surLMlag",
]


def sur_setp(bigB, varb):  # noqa: N803
    """Standard errors, z values and p-values by equation.

    Parameters
    ----------
    bigB : dict
        Coefficients by equation, each of shape (k_r, 1).
    varb : ndarray
        Variance matrix of all the coefficients.

    Returns
    -------
    dict
        ``{r: ndarray (k_r, 3)}`` with columns standard error, z, p-value.
    """
    n_eq = len(bigB)
    bigK = np.array([[bigB[r].shape[0]] for r in range(n_eq)], dtype=np.int_)
    b = sur_dict2mat(bigB)
    se = np.sqrt(varb.diagonal()).reshape(-1, 1)
    t = np.divide(b, se)
    tp = stats.norm.sf(abs(t)) * 2
    return sur_mat2dict(np.hstack((se, t, tp)), bigK)


def lam_setp(lam, vm):
    """Standard errors, z values and p-values of the SUR error lambdas.

    Parameters
    ----------
    lam : ndarray, shape (n_eq, 1)
        Spatial autoregressive coefficients.
    vm : ndarray, shape (n_eq, n_eq)
        Their variance matrix.

    Returns
    -------
    tuple of ndarray
        ``(se, z, p)``, each of shape (n_eq, 1).
    """
    se = np.sqrt(vm.diagonal()).reshape(-1, 1)
    t = np.divide(lam, se)
    return (se, t, stats.norm.sf(abs(t)) * 2)


def sur_lrtest(n, n_eq, ldetS0, ldetS1):  # noqa: N803
    """Likelihood ratio test on the off-diagonal elements of Sigma.

    Parameters
    ----------
    n : int
        Observations per equation.
    n_eq : int
        Number of equations.
    ldetS0, ldetS1 : float
        Log-determinants of Sigma under the null (diagonal) and the SUR model.

    Returns
    -------
    tuple
        ``(statistic, df, p-value)``, ``df = n_eq (n_eq - 1) / 2``.
    """
    M = n_eq * (n_eq - 1) / 2.0
    lrtest = n * (ldetS0 - ldetS1)
    return (lrtest, int(M), stats.chi2.sf(lrtest, M))


def sur_lmtest(n, n_eq, sig):
    """Breusch-Pagan Lagrange multiplier test on the off-diagonals of Sigma.

    Parameters
    ----------
    n : int
        Observations per equation.
    n_eq : int
        Number of equations.
    sig : ndarray, shape (n_eq, n_eq)
        Cross-equation covariance of the null (OLS) residuals.

    Returns
    -------
    tuple
        ``(statistic, df, p-value)``.
    """
    R = sur_corr(sig)
    tr = np.trace(R.T @ R)
    M = n_eq * (n_eq - 1) / 2.0
    lmtest = (n / 2.0) * (tr - n_eq)
    return (lmtest, int(M), stats.chi2.sf(lmtest, M))


def _wald(betas, R, varb):
    """spreg's ``regimes.wald_test`` with ``q = 0``: ``(statistic, p-value)``."""
    rb = R @ betas
    w = (rb.T @ la.inv(R @ varb @ R.T) @ rb)[0][0]
    return w, stats.chi2.sf(w, R.shape[0])


def sur_chow(n_eq, bigK, bSUR, varb):  # noqa: N803
    """Chow tests of the equality of each coefficient across equations.

    Every equation must have the same number of variables, listed in the same
    order (not checked, as in spreg).

    Parameters
    ----------
    n_eq : int
        Number of equations.
    bigK : ndarray, shape (n_eq, 1)
        Number of variables by equation.
    bSUR : dict
        Coefficients by equation.
    varb : ndarray
        Their variance matrix.

    Returns
    -------
    list of tuple
        ``(statistic, df, p-value)`` per coefficient, ``df = n_eq - 1``.
    """
    kr = int(bigK[0][0])
    bb = sur_dict2mat(bSUR)
    df = n_eq - 1
    test = []
    for i in range(kr):
        R = np.zeros((df, kr * n_eq))
        R[:, i] = 1.0
        R[np.arange(df), kr + i + np.arange(df) * kr] = -1.0
        tt, p = _wald(bb, R, varb)
        test.append((tt, df, p))
    return test


def sur_joinrho(n_eq, bigK, bSUR, varb):  # noqa: N803
    """Wald test on the joint significance of the spatial lag coefficients.

    The spatial autoregressive coefficient is the last of each equation.

    Returns
    -------
    tuple
        ``(statistic, n_eq, p-value)``.
    """
    bb = sur_dict2mat(bSUR)
    R = np.zeros((n_eq, varb.shape[0]))
    R[np.arange(n_eq), np.cumsum(np.asarray(bigK).ravel()) - 1] = 1.0
    w, p = _wald(bb, R, varb)
    return (w, n_eq, p)


# ---------------------------------------------------------------------------
# spatial Lagrange multiplier tests


def _lme(EWE, sig, tr_ww, tr_wtw, n_eq):  # noqa: N803
    """LM error statistic from :math:`E'WE`, Sigma and the traces."""
    sigi = la.inv(sig)
    score = (sigi * EWE).sum(axis=0).reshape(1, n_eq)
    denom = tr_ww * np.identity(n_eq) + tr_wtw * (sigi * sig)
    LMe = (score @ la.inv(denom) @ score.T)[0][0]
    return (LMe, n_eq, stats.chi2.sf(LMe, n_eq))


def _lmlag(  # noqa: PLR0913
    EWY,  # noqa: N803
    inner,
    XtWYP,  # noqa: N803
    bigK,  # noqa: N803
    sig,
    varb,
    tr_ww,
    tr_wtw,
    n_eq,
    spreg_compat=False,
):
    """LM lag statistic from :math:`E'WY`, :math:`(W\\hat Y)'W\\hat Y` and
    :math:`X_r'W\\hat Y` (stacked, ``K x n_eq``).

    The score of :math:`\\rho_r` is :math:`\\sum_t \\sigma^{tr} e_t'Wy_r`;
    ``spreg_compat=True`` takes spreg's column sums of
    :math:`\\Sigma^{-1} E'WY` instead.
    """
    sigi = la.inv(sig)
    S = sigi @ EWY if spreg_compat else sigi * EWY
    score = S.sum(axis=0).reshape(1, n_eq)
    Ipp = tr_ww * np.identity(n_eq) + tr_wtw * (sigi * sig) + sigi * inner
    rows = np.repeat(np.arange(n_eq), np.asarray(bigK).ravel())
    bp = sigi[rows] * XtWYP
    Ippi = la.inv(Ipp - bp.T @ varb @ bp)
    LMlag = (score @ Ippi @ score.T)[0][0]
    return (LMlag, n_eq, stats.chi2.sf(LMlag, n_eq))


def _operator(WS, n, device=None, dtype=None) -> WeightsOperator:  # noqa: N803
    """The weights as an operator (an operator keeps its device unless given).

    Unlike :func:`~torchspreg.as_operator` there is no warning for weights
    that are not row-standardized: the LM tests do not assume it.
    """
    if isinstance(WS, WeightsOperator):
        op = WS if device is None and dtype is None else WS.to(device, dtype)
    else:
        device, dtype = resolve_device_dtype(device, dtype)
        op = SparseWeights(_to_csr(WS), device=device, dtype=dtype)
    if op.n != n:
        raise ValueError(
            f"weights describe {op.n} observations but the data have {n} rows"
        )
    return op


def _dev(a, op) -> torch.Tensor:
    """A 2-D array or tensor on the operator's device and dtype."""
    return _to_tensor(_as_2d(a, "array"), op.device, op.dtype)


def surLMe(n_eq, WS, bigE, sig, *, device=None, dtype=None):  # noqa: N802, N803
    """Lagrange multiplier test on spatial error dependence in SUR.

    Parameters
    ----------
    n_eq : int
        Number of equations.
    WS : weights
        Spatial weights: anything :func:`~torchspreg.as_operator` accepts
        (libpysal ``W`` or ``Graph``, SciPy sparse, a
        :class:`~torchspreg.WeightsOperator`).
    bigE : array or torch.Tensor, shape (n, n_eq)
        Residuals by equation.
    sig : ndarray, shape (n_eq, n_eq)
        Cross-equation error covariance.
    device, dtype
        Device and dtype of the product with ``W`` (that of an operator
        ``WS`` is kept).

    Returns
    -------
    tuple
        ``(statistic, n_eq, p-value)``.
    """
    E = _as_2d(bigE, "bigE")
    op = _operator(WS, E.shape[0], device, dtype)
    with torch.no_grad():
        Ed = _dev(E, op)
        EWE = as_cpu64(Ed.T @ spreg_matmat(op, Ed))
    return _lme(EWE, sig, op.trace_w2, op.trace_wtw, n_eq)


def surLMlag(  # noqa: N802, PLR0913
    n_eq,
    WS,  # noqa: N803
    bigy,
    bigX,  # noqa: N803
    bigE,  # noqa: N803
    bigYP,  # noqa: N803
    sig,
    varb,
    *,
    spreg_compat=False,
    device=None,
    dtype=None,
):
    """Lagrange multiplier test on spatial lag dependence in SUR.

    Parameters
    ----------
    n_eq : int
        Number of equations.
    WS : weights
        Spatial weights (see :func:`surLMe`).
    bigy, bigX : dict
        Dependent and explanatory variables by equation (``bigX[r]`` dense or
        SciPy sparse).
    bigE, bigYP : array or torch.Tensor, shape (n, n_eq)
        Residuals and predicted values by equation.
    sig : ndarray, shape (n_eq, n_eq)
        Cross-equation error covariance.
    varb : ndarray
        Variance matrix of the coefficients.
    spreg_compat : bool
        Reproduce spreg's score (see Notes).
    device, dtype
        Device and dtype of the product with ``W``.

    Returns
    -------
    tuple
        ``(statistic, n_eq, p-value)``.

    Notes
    -----
    The score of :math:`\\rho_r` is :math:`\\sum_t \\sigma^{tr} e_t'Wy_r`
    (Anselin 1988, Econ. Lett. 28). spreg 1.8.3 and later sum the columns of
    the matrix product :math:`\\Sigma^{-1} E'WY` instead; ``spreg_compat=True``
    reproduces it.
    """
    E = _as_2d(bigE, "bigE")
    op = _operator(WS, E.shape[0], device, dtype)
    with torch.no_grad():
        Y = torch.cat([_dev(bigy[r], op) for r in range(n_eq)], dim=1)
        Ed, YP = _dev(E, op), _dev(bigYP, op)
        WY, WYP = spreg_matmat(op, torch.cat([Y, YP], dim=1)).split(n_eq, dim=1)
        EWY = as_cpu64(Ed.T @ WY)
        inner = as_cpu64(WYP.T @ WYP)
        wyp = as_cpu64(WYP)
    XtWYP = np.vstack([np.asarray(bigX[r].T @ wyp) for r in range(n_eq)])
    bigK = [bigX[r].shape[1] for r in range(n_eq)]
    return _lmlag(
        EWY,
        inner,
        XtWYP,
        bigK,
        sig,
        varb,
        op.trace_w2,
        op.trace_wtw,
        n_eq,
        spreg_compat,
    )
