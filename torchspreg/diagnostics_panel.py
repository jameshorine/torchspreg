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
``diagnostics_panel.panel_Hausman``         :func:`panel_Hausman`
``diagnostics_panel.BSK_tests``             :func:`BSK_tests`
==========================================  ================================

:func:`BSK_tests` gives the Baltagi, Song and Koh (2003) tests for random
effects and spatial error correlation. spreg's ``LMC_RE`` densifies ``W`` and
inverts :math:`B'B`; here its traces come from :func:`~torchspreg.info_traces`
and the exact trace kernels, and its quadratic form from products with ``W``
and ``W'``.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import torch
from scipy import stats

from ._config import to_cpu64, to_device
from .models import _gram
from .operators import spreg_matmat
from .panel import PanelOperator, _cross_section, _ols, prepare_panel
from .solve import Traces, info_traces

__all__ = [
    "BSK_tests",
    "lmc_re_terms",
    "panel_Hausman",
    "panel_LMerror",
    "panel_LMlag",
    "panel_lm_tests",
    "panel_rLMerror",
    "panel_rLMlag",
]

#: spreg helpers this module reimplements: spreg name -> how torchspreg does
#: it. Collected into :data:`torchspreg._spreg_compat.REIMPLEMENTED`.
_REIMPLEMENTED: dict[str, str] = {
    "spreg.diagnostics_panel.panel_LMlag, panel_LMerror, panel_rLMlag, "
    "panel_rLMerror": (
        "torchspreg.diagnostics_panel: I_T kron W by PanelOperator, (W yhat)'M "
        "(W yhat) by projection and exact traces; spreg forms the dense NT x NT "
        "annihilator and calls w.full()"
    ),
    "spreg.diagnostics_panel.BSK_tests (BSK_tests)": (
        "torchspreg.diagnostics_panel.BSK_tests: products of W and W' per "
        "period, exact trace kernels and the ML traces for LMC_RE (spreg: "
        "w.full() and inv(B'B)); spreg PR 220 fixes, spreg_compat=True keeps "
        "spreg's LMJ p-value"
    ),
    "spreg.diagnostics_panel.panel_Hausman (panel_Hausman)": (
        "torchspreg.diagnostics_panel.panel_Hausman: the same k x k algebra on "
        "the fits' betas and varb"
    ),
}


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
    ML_LagPooled, ML_ErrorPooled : the pooled spatial lag and error models.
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


# ---------------------------------------------------------------------------
# Baltagi, Song and Koh (2003)
# ---------------------------------------------------------------------------
#: spreg's order of the BSK tests, with their row labels and degrees of freedom
BSK_TESTS = {
    "LM1": ("LM Marginal RE (LM1)", 1),
    "LM2": ("LM Marginal Spatial (LM2)", 1),
    "LMJ": ("LM Joint (LMJ)", 2),
    "LMC_spatial": ("LM Conditional Spatial", 1),
    "LMC_RE": ("LM Conditional RE", 1),
}
_SEM_MODELS = (
    "BaseGM_ErrorPooled",
    "GM_ErrorPooled",
    "BaseML_ErrorPooled",
    "ML_ErrorPooled",
)


def _vec64(t: torch.Tensor) -> np.ndarray:
    return to_cpu64(t.detach()).numpy().reshape(-1)


def _norm_sf(stat: float, spreg_compat: bool) -> float:
    # spreg's 1 - cdf is 0 beyond z = 8.3; sf keeps the tail
    return float(1 - stats.norm.cdf(stat) if spreg_compat else stats.norm.sf(stat))


def _bsk_marginal(U: torch.Tensor, op: PanelOperator) -> tuple[float, float]:
    """LM1 and LM2 (BSK eqs. 2.12 and 2.16) from pooled OLS residuals."""
    T, N = op.T, op.N
    u, wu = _vec64(U), _vec64(op.matmat(U))
    utu = float(u @ u)
    usum = u.reshape(T, N).sum(0)
    lm1 = math.sqrt(N * T / (2 * (T - 1))) * (float(usum @ usum) / utu - 1)
    lm2 = math.sqrt(N**2 * T / op.op.s1) * float(u @ wu) / utu
    return lm1, lm2


def _bsk_joint(lm1: float, lm2: float, spreg_compat: bool) -> tuple[float, float]:
    """LMJ (eq. 2.19) with the p-value of the mixture in eq. 2.20."""
    lmj = float((lm1 > 0) * lm1**2 + (lm2 > 0) * lm2**2)
    if lmj <= 0:
        return 0.0, 1.0
    if spreg_compat and (lm1 > 0) != (lm2 > 0):  # spreg main drops chi2(2)
        return lmj, float(0.5 * (1 - stats.chi2.cdf(lmj, 1)))
    if spreg_compat:
        p1, p2 = 1 - stats.chi2.cdf(lmj, 1), 1 - stats.chi2.cdf(lmj, 2)
    else:
        p1, p2 = stats.chi2.sf(lmj, 1), stats.chi2.sf(lmj, 2)
    return lmj, float(0.5 * p1 + 0.25 * p2)


def _bsk_cond_spatial(U: torch.Tensor, op: PanelOperator) -> float:
    """LM conditional spatial (eqs. 2.24-2.25) from random-effects residuals."""
    T, N = op.T, op.N
    u, wu = _vec64(U), _vec64(op.matmat(U))
    umat = u.reshape(T, N)
    ubar, wubar = umat.mean(0), wu.reshape(T, N).mean(0)
    sig1 = T * float(ubar @ ubar) / N
    sigv = float(np.square(umat - ubar).sum()) / (N * (T - 1))
    quad_mean = 2 * float(ubar @ wubar)
    quad_full = 2 * float(u @ wu)
    d = 0.5 * (sigv / sig1**2 * T * quad_mean + (quad_full - T * quad_mean) / sigv)
    return d / math.sqrt(((T - 1) + sigv**2 / sig1**2) * op.op.s1)


def lmc_re_terms(op, lam: float, traces: Traces | None = None) -> dict[str, float]:
    r"""Trace terms of the BSK conditional RE test, without :math:`(B'B)^{-1}`.

    Parameters
    ----------
    op : WeightsOperator
        Cross-sectional ``N x N`` weights (zero diagonal).
    lam : float
        Spatial error parameter; :math:`B = I - \lambda W`.
    traces : Traces, optional
        :func:`~torchspreg.info_traces` of ``op`` at ``lam`` (computed when
        omitted).

    Returns
    -------
    dict
        spreg's ``h, d, e, g, c``, with :math:`t_1, t_2, t_3` the traces of
        :math:`M = W B^{-1}`:

        .. math::

            h &= \operatorname{tr}(B'B) = N + \lambda^2 \operatorname{tr}(W'W)\\
            d &= \operatorname{tr}(W'B + B'W) = -2\lambda \operatorname{tr}(W'W)\\
            e &= \operatorname{tr}((B'B)^2) = N + \lambda^2 (2 \operatorname{tr}
            (WW) + 4 \operatorname{tr}(W'W)) - 4\lambda^3 \operatorname{tr}(W'WW)
            + \lambda^4 \lVert W'W \rVert_F^2\\
            g &= \operatorname{tr}((W'B + B'W)(B'B)^{-1}) = 2 t_1\\
            c &= \operatorname{tr}([(W'B + B'W)(B'B)^{-1}]^2) = 2 (t_2 + t_3)

    Examples
    --------
    >>> import numpy as np, scipy.sparse as sp
    >>> from torchspreg import as_operator
    >>> W = sp.csr_array(np.array([[0, 1.0], [1.0, 0]]))
    >>> t = lmc_re_terms(as_operator(W), 0.5)
    >>> float(t["h"]), float(t["d"])
    (2.5, -2.0)
    """
    lam = float(lam)
    if traces is None:
        traces = info_traces(op, lam)
    n, tww = op.n, op.trace_wtw
    e = n + lam**2 * (2 * op.trace_w2 + 4 * tww) - 4 * lam**3 * op.trace_wtww
    return {
        "h": n + lam**2 * tww,
        "d": -2 * lam * tww,
        "e": e + lam**4 * op.frob_wtw,
        "g": 2 * traces.t1,
        "c": 2 * (traces.t2 + traces.t3),
    }


def _bsk_cond_re(U: torch.Tensor, lam: float, op: PanelOperator, traces) -> float:
    """LM conditional RE (eqs. 2.26-2.31) from pooled SEM residuals."""
    T, N, w = op.T, op.N, op.op
    u, wu = _vec64(U), _vec64(op.matmat(U))
    v = u - lam * wu
    sig2 = float(v @ v) / (N * T)
    terms = lmc_re_terms(w, lam, traces)
    h, d, e, g, c = (terms[k] for k in "hdegc")
    # (B'B) ubar = ubar - lam (W ubar + W' ubar) + lam^2 W'W ubar
    ubar = op.to_blocks(U).mean(0)
    wbar = spreg_matmat(w, ubar)
    bbu = ubar - lam * (wbar + w.rmatmat(ubar)) + lam**2 * w.rmatmat(wbar)
    quad = float(np.square(_vec64(bbu)).sum())
    dmu = -(T / (2 * sig2)) * h + T**2 * quad / (2 * sig2**2)
    num = dmu * sig2**2 * math.sqrt(max((2 / T) * (N * c - g**2), 0.0))
    den2 = T * N * e * c - N * d**2 - T * g**2 * e + 2 * g * h * d - h**2 * c
    den = sig2 * math.sqrt(max(den2, 0.0))
    return 0.0 if den == 0 else num / den


def _tensor(a, op: PanelOperator) -> torch.Tensor:
    a = np.array(a, dtype=np.float64)  # a copy: pandas arrays can be read-only
    return to_device(torch.from_numpy(a.reshape(a.shape[0], -1)), op.device, op.dtype)


def _no_constant(x) -> np.ndarray:
    """Drop the constant column (first in spreg's ``x``) before a refit."""
    x = np.asarray(x, dtype=np.float64)
    return x[:, 1:] if x.shape[1] and np.all(x[:, 0] == 1.0) else x


def _n_level(tr: Traces, T: int) -> Traces:
    return Traces(tr.t1 / T, tr.t2 / T, tr.t3 / T, tr.t3_se / T, tr.how)


def _sem_fit(reg, op: PanelOperator, gm: bool):
    """lambda, residuals and N-level traces of the pooled spatial error model."""
    if type(reg).__name__ in _SEM_MODELS:
        lam = float(np.asarray(reg.betas)[-1, 0])
        tr = getattr(getattr(reg, "torch_fit", None), "traces", None)
        # torchspreg's ML_ErrorPooled: the traces of its variance, at lambda
        traces = _n_level(tr, op.T) if tr is not None else info_traces(op.op, lam)
        return lam, _tensor(reg.u, op), traces
    Y, X = _tensor(reg.y, op), _tensor(reg.x, op)
    if gm:  # spreg's BaseGM_ErrorPooled with its defaults
        from .panel_gm import _fit_pooled

        fit = _fit_pooled(op, Y, X)
        return fit.lam, _tensor(fit.u, op), info_traces(op.op, fit.lam)
    from .panel_ml import PanelSpatialError

    # LU as spreg's BaseML_ErrorPooled and ML_ErrorPooled's default; matrix-free
    # log-det above N = 5000, where the ML variance's traces turn stochastic (#121)
    method = "lu" if op.N <= 5000 else "auto"
    fit = PanelSpatialError(op, method=method).fit(Y, X)
    U = Y - X @ to_device(torch.from_numpy(fit.betas[:-1]), op.device, op.dtype)
    return float(fit.spatial), U, _n_level(fit.traces, op.T)


def _bsk(reg, op: PanelOperator, which, gm=False, spreg_compat=False) -> pd.DataFrame:
    """The BSK table for ``reg`` on the panel operator ``op``."""
    from .panel import PanelRE

    if isinstance(which, str):
        which = list(BSK_TESTS) if which == "all" else [which]
    unknown = [t for t in which if t not in BSK_TESTS]
    if unknown:
        raise ValueError(f"unknown BSK tests {unknown}; expected {list(BSK_TESTS)}")
    if op.T < 2:
        raise ValueError("the BSK tests need at least two periods")
    name = type(reg).__name__
    stat, pval = {}, {}
    if {"LM1", "LM2", "LMJ"} & set(which):
        if name == "PooledOLS":
            U = _tensor(reg.u, op)
        else:  # spreg main refits without w and fails (spreg PR 220)
            U = _ols(_tensor(reg.y, op), _tensor(reg.x, op)).U
        lm1, lm2 = _bsk_marginal(U, op)
        stat["LM1"], stat["LM2"] = lm1, lm2
        pval["LM1"], pval["LM2"] = (_norm_sf(s, spreg_compat) for s in (lm1, lm2))
        stat["LMJ"], pval["LMJ"] = _bsk_joint(lm1, lm2, spreg_compat)
    if "LMC_spatial" in which:
        if name == "PanelRE":
            U = _tensor(reg.u, op)
        else:
            re = PanelRE(
                reg.y,
                _no_constant(reg.x),
                op,
                spat_diag=False,
                device=op.device,
                dtype=op.dtype,
            )
            U = re.torch_fit.U
        stat["LMC_spatial"] = _bsk_cond_spatial(U, op)
        pval["LMC_spatial"] = _norm_sf(stat["LMC_spatial"], spreg_compat)
    if "LMC_RE" in which:
        lam, U, traces = _sem_fit(reg, op, gm)
        stat["LMC_RE"] = _bsk_cond_re(U, lam, op, traces)
        pval["LMC_RE"] = _norm_sf(stat["LMC_RE"], spreg_compat)
    rows = [t for t in BSK_TESTS if t in which]
    return pd.DataFrame(
        {
            "Test": [BSK_TESTS[t][0] for t in rows],
            "Statistic": [float(stat[t]) for t in rows],
            "df": [BSK_TESTS[t][1] for t in rows],
            "p-value": [float(pval[t]) for t in rows],
        }
    )


def _bsk_text(bsk: pd.DataFrame) -> str:
    """spreg's summary rows for a BSK table."""
    cols = (bsk["Test"], bsk["df"], bsk["Statistic"], bsk["p-value"])
    return "".join(
        f"{t:30s} {df:3d}   {s:12.4f}       {p:8.5f}\n"
        for t, df, s, p in zip(*cols, strict=True)
    )


def BSK_tests(  # noqa: N802 (spreg's name)
    reg,
    w,
    which="all",
    GM_BSK=False,  # noqa: N803
    *,
    spreg_compat=False,
    device=None,
    dtype=None,
) -> pd.DataFrame:
    r"""Baltagi, Song and Koh (2003) LM tests for random effects and spatial
    error correlation in a balanced panel (``spreg.diagnostics_panel.BSK_tests``).

    Parameters
    ----------
    reg : fitted panel model
        :class:`~torchspreg.PooledOLS`, :class:`~torchspreg.PanelRE`,
        :class:`~torchspreg.ML_ErrorPooled` or
        :class:`~torchspreg.GM_ErrorPooled`, torchspreg's or spreg's; any
        object with time-major ``y``, ``x``, ``u`` and ``betas``. A test
        refits the model it needs on ``reg.y`` and ``reg.x`` unless ``reg``
        is that model.
    w : Graph, W, sparse matrix, WeightsOperator or PanelOperator
        Cross-sectional ``N x N`` weights; never densified.
    which : "all", str or list of str
        Among ``"LM1"``, ``"LM2"``, ``"LMJ"``, ``"LMC_spatial"`` and
        ``"LMC_RE"``; rows come in this order.
    GM_BSK : bool
        Refit the pooled spatial error model for ``LMC_RE`` by GM
        (:class:`~torchspreg.GM_ErrorPooled`) instead of ML. Ignored when
        ``reg`` is already a pooled spatial error model.
    spreg_compat : bool
        Reproduce spreg main: the ``LMJ`` p-value without its
        :math:`\chi^2(2)` term when one of LM1, LM2 is not positive, and
        p-values as ``1 - cdf``.
    device, dtype : optional
        Device and dtype of the ``N T``-length work (float64 by default).

    Returns
    -------
    pandas.DataFrame
        Columns ``Test``, ``Statistic``, ``df`` and ``p-value``.

    Notes
    -----
    Residuals: pooled OLS for LM1, LM2 and LMJ, random effects for
    ``LMC_spatial``, the pooled spatial error model (ML, or GM with
    ``GM_BSK``) for ``LMC_RE``.

    - LM1 and LM2 are one-sided standard normal (eqs. 2.12, 2.16), with
      :math:`b = \operatorname{tr}(W'W + WW)` from the exact trace kernels.
    - LMJ sums the squares of the positive ones. Under the null it is
      :math:`\tfrac14\chi^2(0) + \tfrac12\chi^2(1) + \tfrac14\chi^2(2)`
      whatever the signs (eq. 2.20).
    - ``LMC_RE`` takes its traces from :func:`lmc_re_terms` (exact for
      ``N <= 5000``, Hutchinson estimates above, as the ML variance) and
      :math:`\bar u'(B'B)^2\bar u` from products with ``W`` and ``W'``. Its
      refit of the pooled spatial error model by ML uses LU, as spreg, for
      ``N <= 5000`` and ``method="auto"`` above.

    Fixed spreg main defects (spreg PR 220): LM1, LM2 and LMJ work for a
    model other than ``PooledOLS`` (spreg refits without ``w``:
    ``TypeError``); ``which="LM2"`` alone works (``UnboundLocalError``);
    the LMJ p-value.

    References
    ----------
    Baltagi, B. H., Song, S. H. and Koh, W. (2003). Testing panel data
    regression models with spatial error correlation. *Journal of
    Econometrics*, 117(1), 123-150.

    Examples
    --------
    >>> import numpy as np
    >>> from torchspreg import PooledOLS, RasterWeights
    >>> w = RasterWeights(np.ones((10, 10), dtype=bool), contiguity="rook")
    >>> rng = np.random.default_rng(0)
    >>> x = rng.standard_normal((w.n * 3, 1))
    >>> y = 1.0 + 2.0 * x + rng.standard_normal((w.n * 3, 1))
    >>> res = BSK_tests(PooledOLS(y, x, w, spat_diag=False), w, ["LM1", "LM2"])
    >>> list(res["Test"])
    ['LM Marginal RE (LM1)', 'LM Marginal Spatial (LM2)']
    """
    cross = _cross_section(w, device, dtype)
    n = np.shape(reg.y)[0]
    if n % cross.n:
        raise ValueError(f"{n} observations are not a multiple of N = {cross.n}")
    return _bsk(reg, PanelOperator(cross, n // cross.n), which, GM_BSK, spreg_compat)


def panel_Hausman(panel_fe, panel_re, sp_lag=True):  # noqa: N802, ARG001 (spreg's)
    r"""Hausman test of random against fixed effects in a spatial panel.

    ``spreg.diagnostics_panel.panel_Hausman`` as fixed in spreg 1.9.2 (PR
    209) (Elhorst 2014): :math:`H = d'(V_{FE} - V_{RE})^{-1} d`,
    chi-squared with ``len(d)`` degrees of freedom. The model is detected
    from ``rho`` (lag: ``d`` covers the regressors and rho) or ``lam``
    (error: the regressors only); ``V`` is each fit's ``varb``.

    Parameters
    ----------
    panel_fe : fitted model
        :class:`~torchspreg.ML_LagFE` or :class:`~torchspreg.ML_ErrorFE`
        (or the deprecated ``Panel_FE_*``), torchspreg's or spreg's.
    panel_re : fitted model
        :class:`~torchspreg.ML_LagRE` or :class:`~torchspreg.ML_ErrorRE`
        (or ``Panel_RE_*``), with the same spatial term.
    sp_lag : bool
        Unused, as in spreg (the model comes from the attributes).

    Returns
    -------
    tuple of float
        Statistic and p-value.

    Raises
    ------
    ValueError
        If the fits do not share ``rho`` or ``lam``.

    Examples
    --------
    >>> import numpy as np, scipy.sparse as sp
    >>> from torchspreg import ML_LagFE, ML_LagRE
    >>> N, T = 100, 3
    >>> W = sp.diags_array([np.ones(N - 1), np.ones(N - 1)], offsets=[-1, 1])
    >>> W = sp.csr_array(W / W.sum(1)[:, None])
    >>> rng = np.random.default_rng(0)
    >>> x = rng.normal(size=(N * T, 1))
    >>> y = x + np.tile(rng.normal(size=(N, 1)), (T, 1)) + rng.normal(size=(N * T, 1))
    >>> fe = ML_LagFE(y, x, W, spat_impacts=None)
    >>> re = ML_LagRE(y, x, W, spat_impacts=None)
    >>> stat, p = panel_Hausman(fe, re)
    >>> bool(p > 0.01)
    True
    """
    b_fe = np.asarray(panel_fe.betas, dtype=np.float64)
    b_re = np.asarray(panel_re.betas, dtype=np.float64)
    if hasattr(panel_fe, "rho") and hasattr(panel_re, "rho"):
        d = b_fe - b_re[1:-1]
    elif hasattr(panel_fe, "lam") and hasattr(panel_re, "lam"):
        d = b_fe[:-1] - b_re[1:-2]
    else:
        raise ValueError("Only same spatial interaction allowed")
    vard = np.asarray(panel_fe.varb) - np.asarray(panel_re.varb)[1:, 1:]
    h = (d.T @ np.linalg.inv(vard) @ d)[0, 0]
    return np.float64(h), np.float64(stats.chi2.sf(h, d.shape[0]))
