r"""Matrix-free LM tests for spatial dependence in a pooled panel.

Counterparts of ``spreg.diagnostics_panel``: :func:`panel_LMlag`,
:func:`panel_LMerror`, :func:`panel_rLMlag` and :func:`panel_rLMerror` (Anselin,
Le Gallo and Jayet 2008; Elhorst 2014), on the residuals of pooled OLS of ``y``
on a constant and ``x``.

spreg forms the annihilator :math:`I - X(X'X)^{-1}X'` as a dense ``NT x NT``
array and densifies ``W`` (``w.full()``). Here the panel weights
:math:`I_T \otimes W` act through :class:`~torchspreg.PanelOperator` (one
product of ``W`` with ``[u, y, \hat y]`` per period), :math:`(W\hat y)'M(W\hat
y)` comes from the projection of :math:`W\hat y` off ``X`` (``n x 1`` on the
device, ``k x k`` solves on the CPU) and the trace :math:`T \operatorname{tr}(W'W
+ WW)` from the exact trace kernels. Nothing ``N x N`` or ``NT x NT`` is formed.

==========================================  ================================
spreg                                       torchspreg
==========================================  ================================
``diagnostics_panel.panel_LMlag``           :func:`panel_LMlag`
``diagnostics_panel.panel_LMerror``         :func:`panel_LMerror`
``diagnostics_panel.panel_rLMlag``          :func:`panel_rLMlag`
``diagnostics_panel.panel_rLMerror``        :func:`panel_rLMerror`
(all four)                                  :func:`panel_lm_tests`
==========================================  ================================
"""

from __future__ import annotations

import torch
from scipy import stats

from ._config import to_cpu64
from .models import _gram
from .panel import _ols, prepare_panel

__all__ = [
    "panel_LMerror",
    "panel_LMlag",
    "panel_lm_tests",
    "panel_rLMerror",
    "panel_rLMlag",
]


def _chi2(stat: float) -> tuple[float, float]:
    return float(stat), float(stats.chi2.sf(stat, 1))


def panel_lm_tests(
    y, x, w, *, device=None, dtype=None
) -> dict[str, tuple[float, float]]:
    r"""The four pooled-panel LM tests from one fit.

    Parameters
    ----------
    y : array or pandas object, shape (N, T) or (N T, 1)
        Dependent variable, wide or long (time-major).
    x : array or pandas object, shape (N, k T) or (N T, k)
        Regressors without a constant (see :func:`~torchspreg.panel.check_panel`).
    w : Graph, W, sparse matrix, WeightsOperator or PanelOperator
        Cross-sectional ``N x N`` weights; never densified.
    device : str or torch.device, optional
        Device for the ``N T``-length work.
    dtype : torch.dtype, optional
        Floating dtype (float64 by default; float32 on MPS).

    Returns
    -------
    dict
        ``{"lme", "lml", "rlme", "rlml"} -> (statistic, p_value)``: LM error,
        LM lag and their robust forms, each chi-squared with one degree of
        freedom.

    Notes
    -----
    With pooled OLS residuals ``u``, :math:`\sigma^2 = u'u/(NT - k)` (spreg's
    ``sig2``; Anselin et al. 2008 use :math:`u'u/NT`, asymptotically
    equivalent),
    :math:`\mathcal{W} = I_T \otimes W`, :math:`t_W = T \operatorname{tr}(W'W
    + WW)` and :math:`J = (\mathcal{W}\hat y)'M(\mathcal{W}\hat y)/\sigma^2 +
    t_W`,

    .. math::

        LM_\rho = \frac{(u'\mathcal{W}y/\sigma^2)^2}{J}, \quad
        LM_\lambda = \frac{(u'\mathcal{W}u/\sigma^2)^2}{t_W}, \quad
        LM^*_\rho = \frac{(u'\mathcal{W}\hat y/\sigma^2)^2}{J - t_W}, \quad
        LM^*_\lambda = \frac{(u'\mathcal{W}u/\sigma^2 - t_W u'\mathcal{W}y
        / (\sigma^2 J))^2}{t_W (1 - t_W / J)}.

    :math:`u'\mathcal{W}\hat y` equals spreg's
    :math:`u'\mathcal{W}y - u'\mathcal{W}u`; it is taken directly to avoid the
    cancellation in float32. The information term is :math:`T` times the
    trace (spreg 1.9.2 and later; earlier releases squared it).

    References
    ----------
    Anselin, L., Le Gallo, J. and Jayet, H. (2008). Spatial panel
    econometrics. In Matyas, L. and Sevestre, P. (eds), *The Econometrics of
    Panel Data*, 3rd ed., 625-660. Springer.

    Elhorst, J. P. (2014). *Spatial Econometrics: From Cross-Sectional Data to
    Spatial Panels*. Springer.

    Examples
    --------
    >>> import numpy as np
    >>> from torchspreg import RasterWeights
    >>> w = RasterWeights(np.ones((10, 10), dtype=bool), contiguity="rook")
    >>> rng = np.random.default_rng(0)
    >>> x = rng.standard_normal((w.n * 3, 1))
    >>> y = 1.0 + 2.0 * x + rng.standard_normal((w.n * 3, 1))
    >>> res = panel_lm_tests(y, x, w)
    >>> sorted(res)
    ['lme', 'lml', 'rlme', 'rlml']
    """
    data = prepare_panel(y, x, w, device=device, dtype=dtype)
    op, X, Y = data.op, data.X, data.Y
    n, k = X.shape
    with torch.no_grad():
        fit = _ols(Y, X)
        U = fit.U
        b = torch.from_numpy(fit.betas).to(X.device, X.dtype)
        WZ = op.matmat(torch.cat([U, Y, X @ b], dim=1))  # W [u, y, yhat]
        # M W yhat by projection (one refinement step), not V'V - V'X(X'X)^-1 X'V
        R = WZ[:, 2:]
        for _ in range(2):
            XtR = X.T @ R
            coef = fit.xtxi @ to_cpu64(XtR).numpy()
            R = R - X @ torch.from_numpy(coef).to(X.device, X.dtype)
        G = _gram(torch.cat([U, WZ[:, :2], R], dim=1))
    sig2 = fit.utu / (n - k)
    tw = op.s1  # T tr(W'W + WW), exact for sparse and raster weights
    uwu, uwy, uwyhat = G[0, 1] / sig2, G[0, 2] / sig2, G[0, 3] / sig2
    vmv = G[3, 3] / sig2
    J = vmv + tw
    return {
        "lme": _chi2(uwu**2 / tw),
        "lml": _chi2(uwy**2 / J),
        "rlme": _chi2((uwu - tw / J * uwy) ** 2 / (tw * (1.0 - tw / J))),
        "rlml": _chi2(uwyhat**2 / vmv),
    }


def _doc(summary: str, name: str) -> str:
    return f"""{summary}

    Parameters
    ----------
    y : array or pandas object, shape (N, T) or (N T, 1)
        Dependent variable, wide or long (time-major).
    x : array or pandas object, shape (N, k T) or (N T, k)
        Regressors without a constant.
    w : Graph, W, sparse matrix, WeightsOperator or PanelOperator
        Cross-sectional weights; never densified.
    device, dtype : optional
        Device and dtype of the ``N T``-length work.

    Returns
    -------
    tuple of float
        ``(statistic, p_value)``, chi-squared with one degree of freedom;
        ``panel_lm_tests(y, x, w)["{name}"]``.

    See Also
    --------
    panel_lm_tests : all four tests from one fit, with the formulas.
    """


def panel_LMlag(y, x, w, *, device=None, dtype=None) -> tuple[float, float]:  # noqa: N802
    return panel_lm_tests(y, x, w, device=device, dtype=dtype)["lml"]


def panel_LMerror(y, x, w, *, device=None, dtype=None) -> tuple[float, float]:  # noqa: N802
    return panel_lm_tests(y, x, w, device=device, dtype=dtype)["lme"]


def panel_rLMlag(y, x, w, *, device=None, dtype=None) -> tuple[float, float]:  # noqa: N802
    return panel_lm_tests(y, x, w, device=device, dtype=dtype)["rlml"]


def panel_rLMerror(y, x, w, *, device=None, dtype=None) -> tuple[float, float]:  # noqa: N802
    return panel_lm_tests(y, x, w, device=device, dtype=dtype)["rlme"]


panel_LMlag.__doc__ = _doc(
    "LM test for a spatial lag in a pooled panel (``spreg.panel_LMlag``).", "lml"
)
panel_LMerror.__doc__ = _doc(
    "LM test for spatial error dependence in a pooled panel (``spreg.panel_LMerror``).",
    "lme",
)
panel_rLMlag.__doc__ = _doc(
    "Robust LM lag test in a pooled panel (``spreg.panel_rLMlag``).", "rlml"
)
panel_rLMerror.__doc__ = _doc(
    "Robust LM error test in a pooled panel (``spreg.panel_rLMerror``).", "rlme"
)
