r"""Spatial panel models by maximum likelihood (Elhorst 2003, 2014).

Fixed-effects spatial lag and error models (:class:`ML_LagFE`,
:class:`ML_ErrorFE`) and the pooled spatial error model
(:class:`ML_ErrorPooled`), as ``spreg.panel``, and the pooled spatial lag
model (:class:`ML_LagPooled`), which spreg lacks; the deprecated
``spreg.panel_fe`` classes are :class:`Panel_FE_Lag` and
:class:`Panel_FE_Error`.

The fixed effects are swept out by the within transformation; the models are
then :class:`~torchspreg.SpatialLag` and :class:`~torchspreg.SpatialError` on
the panel weights :math:`I_T \otimes W` (:class:`~torchspreg.PanelOperator`)
with

.. math::

    \log|I_{NT} - \rho (I_T \otimes W)| = T \log|I_N - \rho W|

(:class:`PanelLogDet`) and information-matrix traces ``T`` times those of
:math:`W (I_N - \rho W)^{-1}`. Every log-determinant method applies, the
matrix-free ``"cheb"`` and ``"mc"`` included. Nothing ``NT x NT`` is formed;
nothing ``N x N`` either with a matrix-free method and ``N > 5000`` (dense
traces below that).

spreg helpers
-------------
==========================================  ================================
spreg                                       torchspreg
==========================================  ================================
``panel.BaseML_LagFE``                      :class:`PanelSpatialLag`
``panel.BaseML_ErrorFE``,                   :class:`PanelSpatialError`
``panel.BaseML_ErrorPooled``
``lag_c_loglik_sp``, ``err_c_loglik_sp``    :class:`PanelLogDet` (``T``
                                            times any N-level method)
``w.full()``, ``spinv(I - rho W)``          :func:`~torchspreg.info_traces`
                                            at the N level, times ``T``
``inverse_prod(kron(I_T, W), ...)``         :func:`~torchspreg.resolvent` on
                                            :class:`~torchspreg.PanelOperator`
``summary_output.Panel_FE_*``               ``_legacy_summary``
``output._summary_impacts``                 ``summary_impacts`` (matrix-free)
==========================================  ================================

spreg's conventions are kept: ``y``, ``x``, ``u`` and ``predy`` are the
demeaned data, ``n = N T`` and the degrees of freedom ``N T - k`` ignore the
``N`` fixed effects. ``ML_ErrorFE`` adds :math:`(NT/2)\log(NT)` to make its
log-likelihood the usual one; the deprecated classes omit that constant, so
their ``logll`` (and ``aic``, ``schwarz``) are lower by
:math:`(NT/2)\log(NT)`. As in spreg, :math:`\sigma^2` has no Lee and Yu
(2010) bias correction.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from scipy import stats
from scipy.optimize import minimize_scalar

from . import _spreg_compat as C  # noqa: N812
from ._attrdoc import attributes
from ._config import as_cpu64, to_device
from .logdet import LogDet, make_logdet
from .models import MLFit, SpatialError, SpatialLag
from .operators import as_operator, spreg_matmat
from .panel import (
    _TEST_HEAD,
    PanelData,
    PanelOperator,
    _PanelFacade,
    demean_panel,
    panel_means,
    time_inv_check,
)
from .solve import Traces, info_traces

__all__ = [
    "ML_ErrorFE",
    "ML_ErrorPooled",
    "ML_LagFE",
    "ML_LagPooled",
    "PanelLogDet",
    "PanelSpatialError",
    "PanelSpatialLag",
    "Panel_FE_Error",
    "Panel_FE_Lag",
]

#: spreg helpers this module reimplements: spreg name -> how torchspreg does
#: it. Collected into :data:`torchspreg._spreg_compat.REIMPLEMENTED`.
_REIMPLEMENTED: dict[str, str] = {
    "spreg.panel.BaseML_LagFE, BaseML_ErrorFE (ML_LagFE, ML_ErrorFE)": (
        "torchspreg.panel_ml.PanelSpatialLag / PanelSpatialError: T times any "
        "N-level log-determinant and traces (spreg: LU, w.full(), dense inverse, "
        "kron(I_T, .) in the information matrix)"
    ),
    "spreg.panel.BaseML_ErrorPooled (ML_ErrorPooled)": (
        "torchspreg.panel_ml.PanelSpatialError on PanelOperator, any method "
        "(spreg forces LU on kron(I_T, W))"
    ),
    "spreg.panel_fe.lag_c_loglik_sp, err_c_loglik_sp (ML_LagFE)": (
        "torchspreg.panel_ml.PanelLogDet: T log|I - rho W| from any LogDet"
    ),
    "spreg.utils.inverse_prod (ML_LagFE)": (
        "torchspreg.resolvent on PanelOperator: (N, T) blocks, no kron(I_T, W)"
    ),
    "spreg.summary_output.Panel_FE_Lag, Panel_FE_Error (Panel_FE_Lag)": (
        "panel_ml._PanelMLFacade._legacy_summary: the deprecated layout"
    ),
}

_RULE = "-" * 84 + "\n"
_DEPRECATED = "This function is deprecated and was superseded by spreg.{} in panel.py"


# ---------------------------------------------------------------------------
# torch core
# ---------------------------------------------------------------------------
class PanelLogDet(LogDet):
    r""":math:`T \log|I_N - \rho W|`, the log-determinant of
    :math:`I_{NT} - \rho (I_T \otimes W)`.

    Parameters
    ----------
    logdet : LogDet
        Any cross-sectional log-determinant (:func:`~torchspreg.make_logdet`).
    T : int
        Number of periods.

    Examples
    --------
    >>> import numpy as np, scipy.sparse as sp
    >>> from torchspreg import as_operator, make_logdet
    >>> W = sp.csr_array(np.array([[0, 1.0], [1.0, 0]]))
    >>> ld = PanelLogDet(make_logdet(as_operator(W), "full"), T=3)
    >>> bool(np.isclose(ld.value(0.5), 3 * np.log(0.75)))
    True
    """

    def __init__(self, logdet: LogDet, T: int):
        self.inner, self.T = logdet, int(T)
        self.op, self.n = logdet.op, self.T * logdet.n
        self.method = logdet.method
        self.exact = logdet.exact
        self.differentiable = logdet.differentiable

    def __call__(self, rho) -> torch.Tensor:
        """Return ``T log|I - rho W|`` as a CPU float64 tensor."""
        return self.T * self.inner(rho)

    def error_bound(self, rho: float) -> float:
        """``T`` times the cross-sectional truncation bound."""
        return self.T * self.inner.error_bound(rho)

    def __repr__(self) -> str:
        return f"PanelLogDet(T={self.T}, {self.inner!r})"


class _PanelML:
    """Setup shared by the panel ML estimators (N-level log-det and traces)."""

    def __init__(
        self,
        w,
        T: int | None = None,
        method: str = "auto",
        device=None,
        dtype=None,
        epsilon: float = 1e-7,
        vm_traces: str = "auto",
        tr3: str = "exact",
        trace_probes: int = 32,
        bounds=(-1.0, 1.0),
        **logdet_kw,
    ):
        if isinstance(w, PanelOperator):
            if T is not None and int(T) != w.T:
                raise ValueError(f"T = {T} but the PanelOperator has T = {w.T}")
            T, w = w.T, w.op
        if T is None:
            raise ValueError("T is required with cross-sectional weights")
        self.cross = as_operator(w, device=device, dtype=dtype)
        self.op = PanelOperator(self.cross, T)
        self.T = self.op.T
        self.device, self.dtype = self.cross.device, self.cross.dtype
        self.cross_logdet = make_logdet(self.cross, method, **logdet_kw)
        self.logdet = PanelLogDet(self.cross_logdet, self.T)
        self.method = self.logdet.method
        self.epsilon = float(epsilon)
        self.vm_traces = vm_traces
        self.tr3 = tr3
        self.trace_probes = int(trace_probes)
        self.bounds = (float(bounds[0]), float(bounds[1]))

    def _minimize(self, f):
        return minimize_scalar(
            f, bounds=self.bounds, method="bounded", options={"xatol": self.epsilon}
        )

    def _traces(self, rho) -> Traces:
        tr = info_traces(
            self.cross,
            rho,
            logdet=self.cross_logdet,
            how=self.vm_traces,
            probes=self.trace_probes,
            tr3=self.tr3,
        )
        T = self.T
        return Traces(T * tr.t1, T * tr.t2, T * tr.t3, T * tr.t3_se, tr.how)


class PanelSpatialLag(_PanelML, SpatialLag):
    r"""ML spatial lag model on a balanced panel, :math:`I_T \otimes W`.

    :math:`y = \rho (I_T \otimes W) y + X\beta + \varepsilon`, for
    time-major data (``N T`` rows). Pass within-demeaned data for fixed
    effects (:class:`ML_LagFE`). The log-determinant and the traces are
    computed for ``W`` and multiplied by ``T``; products and the reduced form
    run period by period on (N, T) blocks.

    Parameters
    ----------
    w : PanelOperator, Graph, W, sparse matrix or WeightsOperator
        Panel operator, or the cross-sectional ``N x N`` weights with ``T``.
    T : int, optional
        Number of periods (taken from a :class:`~torchspreg.PanelOperator`).
    method : {"auto", "full", "ord", "lu", "cheb", "mc"}
        Cross-sectional log-determinant method.
    device, dtype, epsilon, vm_traces, tr3, trace_probes, **logdet_kw
        As :class:`~torchspreg.SpatialLag`.
    bounds : tuple of float
        Search interval for rho (spreg's ``ML_LagFE`` uses (-0.99, 0.99)).

    Examples
    --------
    >>> import numpy as np, scipy.sparse as sp
    >>> N, T = 100, 4
    >>> W = sp.diags_array([np.ones(N - 1), np.ones(N - 1)], offsets=[-1, 1])
    >>> W = sp.csr_array(W / W.sum(1)[:, None])
    >>> rng = np.random.default_rng(0)
    >>> X = rng.normal(size=(N * T, 1))
    >>> m = PanelSpatialLag(W, T, method="lu")
    >>> e = X + rng.normal(scale=0.5, size=(N * T, 1))
    >>> y = np.vstack([np.linalg.solve(np.eye(N) - 0.4 * W, e[t * N:(t + 1) * N])
    ...                for t in range(T)])
    >>> round(m.fit(y, X).spatial, 1)
    0.4
    """


class PanelSpatialError(_PanelML, SpatialError):
    r"""ML spatial error model on a balanced panel, :math:`I_T \otimes W`.

    :math:`y = X\beta + u,\; u = \lambda (I_T \otimes W) u + \varepsilon`.
    Parameters as :class:`PanelSpatialLag`.
    """


def _varb(vm1: np.ndarray) -> np.ndarray:
    """Inverse of the information block without sigma^2, from ``vm1``.

    spreg's ``varb = inv(info[:-1, :-1])``; for a principal block,
    :math:`(A_{11})^{-1} = B_{11} - B_{12} B_{22}^{-1} B_{21}` with
    :math:`B = A^{-1}`.
    """
    k = vm1.shape[0] - 1
    return vm1[:k, :k] - np.outer(vm1[:k, k], vm1[k, :k]) / vm1[k, k]


def _pr2(y, pred) -> float:
    """Squared Pearson correlation (spreg's ``pr2_aspatial``)."""
    return float(stats.pearsonr(y.flatten(), pred.flatten())[0] ** 2)


# ---------------------------------------------------------------------------
# facades
# ---------------------------------------------------------------------------
class _PanelMLFacade(_PanelFacade):
    """Shared steps of the panel ML facades."""

    def _fit_fe(self, kind, data: PanelData, method, epsilon, bounds, fit_kw):
        """Within-demean, check time invariance and fit on the panel operator."""
        N, T = data.N, data.T
        Yd, Xd = demean_panel(data.Y, N, T), demean_panel(data.X, N, T)
        time_inv_check(Xd, self.name_x, data.X)
        cls = PanelSpatialLag if kind == "lag" else PanelSpatialError
        model = cls(
            data.op, method=method.lower(), epsilon=epsilon, bounds=bounds, **fit_kw
        )
        fit = model.fit(Yd, Xd)
        self.epsilon = epsilon
        return model, fit, as_cpu64(Yd), as_cpu64(Xd)

    def _set_lag(self, fit: MLFit, data: PanelData, y, x) -> None:
        self._set_fit(
            fit,
            data.op,
            y=y,
            x=x,
            rho=np.float64(fit.spatial),
            logll=np.float64(fit.logll),
            betas=fit.betas,
            u=fit.u,
            predy=fit.predy,
            predy_e=fit.extra["predy_e"],
            e_pred=fit.extra["e_pred"],
            sig2=np.array([[fit.sig2]]),
            vm1=fit.vm1,
            vm=fit.vm,
            varb=_varb(fit.vm1),
        )
        self.k += 1  # rho

    def _set_error(self, fit: MLFit, data: PanelData, y, x) -> None:
        k = x.shape[1]
        self._set_fit(
            fit,
            data.op,
            y=y,
            x=x,
            lam=np.float64(fit.spatial),
            logll=np.float64(fit.logll),
            betas=fit.betas,
            u=fit.u,
            predy=fit.predy,
            e_filtered=fit.extra["e_filtered"],
            sig2=np.array([[fit.sig2]]),
            vm1=fit.vm1,
            vm=fit.vm,
            varb=fit.vm[:k, :k].copy(),
        )

    def _unit_effects(self, data: PanelData, rho: float = 0.0) -> np.ndarray:
        r""":math:`\bar y_i - \bar x_i'\beta - \rho (W \bar y)_i`, shape (N, 1)."""
        Y, X = data.Y, data.X
        b = torch.from_numpy(np.ascontiguousarray(self.betas[:-1]))
        ym = panel_means(Y, data.T)
        mu = ym - panel_means(X, data.T) @ to_device(b, X.device, X.dtype)
        if rho:
            mu = mu - rho * spreg_matmat(data.op.op, ym)
        return as_cpu64(mu)

    def _fe_top(self) -> None:
        self.other_top = self._ml_top()
        self.other_top += f"{'Individual FE mean':<20s}:{self.mean_mu_i:12.4f}\n"

    def _legacy_summary(self, vm: bool, lag: bool) -> None:
        """spreg's ``summary_output.Panel_FE_Lag`` / ``Panel_FE_Error``."""
        self.std_err = np.sqrt(self.vm.diagonal())
        z = self.betas[: len(self.vm)].reshape(len(self.vm)) / self.std_err
        self.z_stat = [(t, stats.norm.sf(abs(t)) * 2) for t in z]
        self.pr2 = _pr2(self.y, self.predy)
        if lag:
            r2 = f"{'Pseudo R-squared':<20s}:      {self.pr2:5.4f}\n"
            if abs(self.rho) < 1:
                self.pr2_e = _pr2(self.y, self.predy_e)
                r2 += f"{'Spatial Pseudo R-squared':<20s}:  {self.pr2_e:5.4f}\n"
            else:
                r2 += (
                    "Spatial Pseudo R-squared: omitted due to rho outside the "
                    "boundary (-1, 1)."
                )
        else:
            r2 = f"{'Pseudo R-squared':<20s}:{self.pr2:12.4f}\n"
        gap = " " * 16
        r2 += (
            f"{'Sigma-square ML':<20s}:{self.sig2.item():12.3f}{gap}"
            f"{'Log likelihood':<22s}:{self.logll.item():12.3f}\n"
            f"{'S.E of regression':<20s}:{np.sqrt(self.sig2).item():12.3f}{gap}"
            f"{'Akaike info criterion':<22s}:{self.aic.item():12.3f}\n"
            f"{' ' * 49}{'Schwarz criterion':<22s}:{self.schwarz.item():12.3f}\n"
        )
        title = "SUMMARY OF OUTPUT: " + self.title + "\n"
        s = "REGRESSION\n----------\n" + title + "-" * (len(title) - 1) + "\n"
        s += f"{'Data set':<20s}:{self.name_ds:>12s}\n"
        s += f"{'Weights matrix':<20s}:{self.name_w:>12s}\n"
        s += (
            f"{'Dependent Variable':<20s}:{self.name_y:>12s}{gap}"
            f"{'Number of Observations':<22s}:{self.n:12d}\n"
            f"{'Mean dependent var':<20s}:{self.mean_y:12.4f}{gap}"
            f"{'Number of Variables':<22s}:{self.k:12d}\n"
            f"{'S.D. dependent var':<20s}:{self.std_y:12.4f}{gap}"
            f"{'Degrees of Freedom':<22s}:{self.n - self.k:12d}\n"
        )
        s += r2 + "\n" + _RULE
        s += "            Variable     Coefficient       Std.Error     z-Statistic"
        s += "     Probability\n" + _RULE
        for i, name in enumerate(self.name_x):
            s += (
                f"{name:>20s}    {self.betas[i][0]:12.7f}    {self.std_err[i]:12.7f}"
                f"    {self.z_stat[i][0]:12.7f}    {self.z_stat[i][1]:12.7f}\n"
            )
        s += _RULE + getattr(self, "warning", "")
        if vm:
            s += "\nCOEFFICIENTS VARIANCE MATRIX\n----------------------------\n"
            s += "".join(f"{name:>12s}" for name in self.name_x) + "\n"
            for row in self.vm:
                s += "".join(f"{v:12.6f}" for v in row) + "\n"
        s += "================================ END OF REPORT "
        s += "====================================="
        self.summary = s


_FE_PARAMS = """
    Parameters
    ----------
    y : array or pandas object, shape (N, T) or (N T, 1)
        Dependent variable, wide or long (time-major).
    x : array or pandas object, shape (N, k T) or (N T, k)
        Regressors without a constant (see :func:`~torchspreg.panel.check_panel`).
    w : Graph, W, sparse matrix, WeightsOperator or PanelOperator
        Cross-sectional ``N x N`` weights (row-standardized).
    slx_lags : int
        Number of spatial lags of ``x``.
    slx_vars : "all" or list of bool
        Variables to lag.
    time_effects : bool
        Add time dummies (first period omitted): two-way fixed effects.
    epsilon : float
        Tolerance of the bounded search on the spatial parameter.
"""
_TORCH_PARAMS = """
    method : {"lu", "full", "ord", "cheb", "mc"}
        Cross-sectional log-determinant method, multiplied by ``T``. spreg
        always uses LU; ``"cheb"`` and ``"mc"`` are matrix-free.
    device : str or torch.device, optional
        Device for the ``N T``-length work.
    dtype : torch.dtype, optional
        Floating dtype (float64 by default; float32 on MPS).
    vm_traces : {"auto", "dense", "stochastic"}
        How the N-level traces are computed (dense up to N = 5000).
    **logdet_kw
        Options for ``"cheb"``/``"mc"`` (``order``, ``probes``, ...).
"""


@attributes(
    (
        "device dtype epsilon k mean_mu_i mean_y method n name_ds name_w name_x name_y "
        "other_mid other_top output sig2n sig2n_k slx_lags slx_vars std_y t title utu "
        "warning"
    ),
)
class ML_LagFE(_PanelMLFacade):
    __doc__ = (
        """Fixed-effects spatial lag panel model by ML, with spreg's interface.

    The counterpart of :class:`spreg.ML_LagFE` (Elhorst 2003): the unit
    effects are removed by the within transformation and
    :class:`PanelSpatialLag` is fitted to the demeaned data. The unit effects
    are recovered as :math:`\\mu_i = \\bar y_i - \\bar x_i'\\beta - \\rho
    (W\\bar y)_i`.
"""
        + _FE_PARAMS
        + """    spat_impacts : str, list of str, or None
        Spatial impacts (``"simple"``, ``"full"``, ``"power"``, ``"all"``),
        on the N-level ``W`` as spreg; ``"full"`` and ``"power"`` are
        matrix-free (:mod:`torchspreg.impacts`).
    vm : bool
        Include the variance-covariance matrix in the summary.
    name_y, name_x, name_w, name_ds : optional
        Names for the summary.
    latex : bool
        LaTeX summary tables."""
        + _TORCH_PARAMS
        + """    impacts_kw : dict, optional
        Options for :func:`torchspreg.impacts.spatial_impacts`.

    Attributes
    ----------
    betas : ndarray, shape (k + 1, 1)
        Coefficients, rho last.
    rho : float
    y, x, u, predy, predy_e, e_pred : ndarray
        Demeaned data, residuals and predictions (as spreg).
    sig2 : ndarray, shape (1, 1)
        ``u'u / (N T)``.
    vm, vm1, varb : ndarray
        Covariance of ``betas``, with sigma^2, and the inverse information
        block of ``(beta, rho)``.
    mu_i, fixed_effects : ndarray, shape (N, 1)
        Unit effects (the same array); ``mean_mu_i`` is their mean.
    logll, aic, schwarz, pr2, std_err, z_stat
        Fit statistics, as spreg.
    sp_multipliers, impacts : dict
        Spatial multipliers and :class:`~torchspreg.impacts.Impacts` by
        method. Only when ``spat_impacts`` is not None.
    summary : str
    torch_fit : MLFit

    Examples
    --------
    >>> import numpy as np, scipy.sparse as sp
    >>> N, T = 200, 4
    >>> W = sp.diags_array([np.ones(N - 1), np.ones(N - 1)], offsets=[-1, 1])
    >>> W = sp.csr_array(W / W.sum(1)[:, None])
    >>> rng = np.random.default_rng(0)
    >>> mu = np.tile(rng.normal(size=(N, 1)), (T, 1))
    >>> x = rng.normal(size=(N * T, 1)) + mu
    >>> e = 2.0 * x + mu + rng.normal(scale=0.5, size=(N * T, 1))
    >>> A = np.eye(N) - 0.5 * W
    >>> y = np.vstack([np.linalg.solve(A, e[t * N:(t + 1) * N]) for t in range(T)])
    >>> m = ML_LagFE(y, x, W, spat_impacts=None)
    >>> np.round(m.betas.ravel(), 1)
    array([2. , 0.5])
    """
    )

    def __init__(
        self,
        y,
        x,
        w,
        slx_lags=0,
        slx_vars="all",
        time_effects=False,
        epsilon=0.0000001,
        spat_impacts="simple",
        vm=False,
        name_y=None,
        name_x=None,
        name_w=None,
        name_ds=None,
        latex=False,
        method="lu",
        device=None,
        dtype=None,
        vm_traces="auto",
        impacts_kw=None,
        **logdet_kw,
    ):
        self.method = C.check_method(method)
        data = self._prepare(
            y,
            x,
            w,
            title="ML SPATIAL LAG PANEL - FIXED EFFECTS",
            add_constant=False,
            name_y=name_y,
            name_x=name_x,
            slx_lags=slx_lags,
            slx_vars=slx_vars,
            time_effects=time_effects,
            device=device,
            dtype=dtype,
        )
        if time_effects:
            self.title += " WITH TIME EFFECTS"
        fit_kw = dict(vm_traces=vm_traces, **logdet_kw)
        # spreg's ML_LagFE searches rho on (-0.99, 0.99)
        model, fit, yd, xd = self._fit_fe(
            "lag", data, self.method, epsilon, (-0.99, 0.99), fit_kw
        )
        self._set_lag(fit, data, yd, xd)
        self._names(name_ds, name_w, w)
        self.name_x.append(C.USER.set_name_yend_sp(self.name_y))
        self._ml_criteria()
        self._set_output(self.name_x, self._var_types(data, constant=False) + ["rho"])
        self.mu_i = self.fixed_effects = self._unit_effects(data, float(self.rho))
        self.mean_mu_i = float(self.mu_i.mean())
        self.other_mid = ""
        self._fe_top()
        kw = {"logdet": model.cross_logdet, **(impacts_kw or {})}
        other_end = self._impacts(
            spat_impacts, data.op.op, self.slx_lags, self.slx_vars, **kw
        )
        self._summarize(vm=vm, other_end=other_end or "", latex=latex)


@attributes(
    (
        "device dtype epsilon k mean_mu_i mean_y method n name_ds name_w name_x name_y "
        "other_top output sig2n sig2n_k slx_lags slx_vars std_y t title utu varb "
        "warning"
    ),
)
class ML_ErrorFE(_PanelMLFacade):
    __doc__ = (
        """Fixed-effects spatial error panel model by ML, with spreg's interface.

    The counterpart of :class:`spreg.ML_ErrorFE` (Elhorst 2003): the within
    transformation, then :class:`PanelSpatialError` on the demeaned data. The
    unit effects are :math:`\\mu_i = \\bar y_i - \\bar x_i'\\beta`.
"""
        + _FE_PARAMS
        + """    vm : bool
        Include the variance-covariance matrix in the summary.
    name_y, name_x, name_w, name_ds : optional
        Names for the summary.
    latex : bool
        LaTeX summary tables."""
        + _TORCH_PARAMS
        + """
    Attributes
    ----------
    betas : ndarray, shape (k + 1, 1)
        Coefficients, lambda last.
    lam : float
    y, x, u, predy, e_filtered : ndarray
        Demeaned data, residuals, predictions and filtered residuals.
    sig2 : ndarray, shape (1, 1)
        ``e'e / (N T)`` of the filtered residuals.
    vm : ndarray, shape (k + 1, k + 1)
        Block diagonal: ``varb`` and the variance of lambda.
    vm1 : ndarray, shape (2, 2)
        Covariance of (lambda, sigma^2).
    mu_i, fixed_effects : ndarray, shape (N, 1)
        Unit effects; ``mean_mu_i`` is their mean.
    logll, aic, schwarz, pr2, std_err, z_stat
        Fit statistics, as spreg.
    summary : str
    torch_fit : MLFit

    Examples
    --------
    >>> import numpy as np, scipy.sparse as sp
    >>> N, T = 200, 4
    >>> W = sp.diags_array([np.ones(N - 1), np.ones(N - 1)], offsets=[-1, 1])
    >>> W = sp.csr_array(W / W.sum(1)[:, None])
    >>> rng = np.random.default_rng(0)
    >>> mu = np.tile(rng.normal(size=(N, 1)), (T, 1))
    >>> x = rng.normal(size=(N * T, 1)) + mu
    >>> m = ML_ErrorFE(2.0 * x + mu + rng.normal(scale=0.3, size=(N * T, 1)), x, W)
    >>> round(float(m.betas[0, 0]), 1)
    2.0
    """
    )

    def __init__(
        self,
        y,
        x,
        w,
        slx_lags=0,
        slx_vars="all",
        time_effects=False,
        epsilon=0.0000001,
        vm=False,
        name_y=None,
        name_x=None,
        name_w=None,
        name_ds=None,
        latex=False,
        method="lu",
        device=None,
        dtype=None,
        vm_traces="auto",
        **logdet_kw,
    ):
        self.method = C.check_method(method)
        data = self._prepare(
            y,
            x,
            w,
            title="ML SPATIAL ERROR PANEL MODEL - FIXED EFFECTS",
            add_constant=False,
            name_y=name_y,
            name_x=name_x,
            slx_lags=slx_lags,
            slx_vars=slx_vars,
            time_effects=time_effects,
            device=device,
            dtype=dtype,
        )
        if time_effects:
            self.title += " WITH TIME EFFECTS"
        fit_kw = dict(vm_traces=vm_traces, **logdet_kw)
        _, fit, yd, xd = self._fit_fe(
            "error", data, self.method, epsilon, (-1.0, 1.0), fit_kw
        )
        self._set_error(fit, data, yd, xd)
        self._names(name_ds, name_w, w)
        self.name_x.append("lambda")
        self._set_output(
            self.name_x, self._var_types(data, constant=False) + ["lambda"]
        )
        self._ml_criteria()
        self.mu_i = self.fixed_effects = self._unit_effects(data)
        self.mean_mu_i = self.mu_i.mean()
        self._fe_top()
        self._summarize(vm=vm, other_end=False, latex=latex)


@attributes(
    (
        "device dtype epsilon k mean_y method n name_ds name_w name_x name_y "
        "other_top output sig2n sig2n_k slx_lags slx_vars std_y t title utu warning "
        "x y"
    ),
)
class ML_LagPooled(_PanelMLFacade):
    r"""Pooled spatial lag panel model by ML, with spreg's interface.

    :math:`y_t = \rho W y_t + X_t\beta + \varepsilon_t` with one constant for
    all units and periods: the ``T`` periods are stacked and
    :class:`PanelSpatialLag` is fitted on :math:`I_T \otimes W` (Anselin, Le
    Gallo and Jayet 2008). It is :class:`~torchspreg.ML_Lag` with the weights
    :math:`I_T \otimes W`. spreg has no pooled lag class: arguments,
    attributes and summary follow :class:`ML_LagFE`.

    Parameters
    ----------
    y, x, w, slx_lags, slx_vars, time_effects, epsilon
        As :class:`ML_LagFE` (a constant is added).
    spat_impacts, vm, name_y, name_x, name_w, name_ds, latex
        As :class:`ML_LagFE`.
    method : {"lu", "full", "ord", "cheb", "mc"}
        Cross-sectional log-determinant method, multiplied by ``T``.
    device, dtype, vm_traces, impacts_kw, **logdet_kw
        As :class:`ML_LagFE`.

    Attributes
    ----------
    betas : ndarray, shape (k + 1, 1)
        Coefficients (constant first), rho last.
    rho : float
    u, predy, predy_e, e_pred : ndarray, shape (N T, 1)
        Residuals, predicted values, reduced-form predictions and their errors.
    sig2 : ndarray, shape (1, 1)
        ``u'u / (N T)``.
    vm, vm1, varb : ndarray
        Covariance of ``betas``, with sigma^2, and the inverse information
        block of ``(beta, rho)``.
    logll, aic, schwarz, pr2, pr2_e, std_err, z_stat
        Fit statistics, as :class:`~torchspreg.ML_Lag`.
    sp_multipliers, impacts : dict
        Spatial multipliers and :class:`~torchspreg.impacts.Impacts` by
        method. Only when ``spat_impacts`` is not None.
    summary : str
    torch_fit : MLFit

    Notes
    -----
    The model has no unit effects. Differences between units that last over
    time and are missing from ``x`` end up in the error: they can bias
    :math:`\beta` and :math:`\rho`, and the standard errors, which assume
    independent errors, are then wrong. :class:`ML_LagFE` allows for them.

    Examples
    --------
    >>> import numpy as np, scipy.sparse as sp
    >>> N, T = 200, 4
    >>> W = sp.diags_array([np.ones(N - 1), np.ones(N - 1)], offsets=[-1, 1])
    >>> W = sp.csr_array(W / W.sum(1)[:, None])
    >>> rng = np.random.default_rng(0)
    >>> x = rng.normal(size=(N * T, 1))
    >>> e = 1.0 + 2.0 * x + rng.normal(scale=0.5, size=(N * T, 1))
    >>> A = np.eye(N) - 0.5 * W
    >>> y = np.vstack([np.linalg.solve(A, e[t * N:(t + 1) * N]) for t in range(T)])
    >>> m = ML_LagPooled(y, x, W, spat_impacts=None)
    >>> np.round(m.betas.ravel(), 1)
    array([1. , 2. , 0.5])
    """

    def __init__(
        self,
        y,
        x,
        w,
        slx_lags=0,
        slx_vars="all",
        time_effects=False,
        epsilon=0.0000001,
        spat_impacts="simple",
        vm=False,
        name_y=None,
        name_x=None,
        name_w=None,
        name_ds=None,
        latex=False,
        method="lu",
        device=None,
        dtype=None,
        vm_traces="auto",
        impacts_kw=None,
        **logdet_kw,
    ):
        self.method = C.check_method(method)
        data = self._prepare(
            y,
            x,
            w,
            title="ML POOLED SPATIAL LAG MODEL (SAR)",
            add_constant=True,
            name_y=name_y,
            name_x=name_x,
            slx_lags=slx_lags,
            slx_vars=slx_vars,
            time_effects=time_effects,
            device=device,
            dtype=dtype,
        )
        if time_effects:
            self.title += " WITH TIME EFFECTS"
        model = PanelSpatialLag(
            data.op,
            method=self.method.lower(),
            epsilon=epsilon,
            vm_traces=vm_traces,
            **logdet_kw,
        )
        self.epsilon = epsilon
        self._set_lag(model.fit(data.Y, data.X), data, data.y, data.x)
        self._names(name_ds, name_w, w)
        self.name_x.append(C.USER.set_name_yend_sp(self.name_y))
        self._ml_criteria()
        self._set_output(self.name_x, self._var_types(data, constant=True) + ["rho"])
        self.other_top = self._spatial_pr2() + self._ml_top()
        kw = {"logdet": model.cross_logdet, **(impacts_kw or {})}
        other_end = self._impacts(
            spat_impacts, data.op.op, self.slx_lags, self.slx_vars, **kw
        )
        self._summarize(vm=vm, other_end=other_end or "", latex=latex)


@attributes(
    (
        "device dtype epsilon k mean_y n name_ds name_w name_x name_y other_top output "
        "sig2n sig2n_k slx_lags slx_vars std_y t title utu warning x y"
    ),
)
class ML_ErrorPooled(_PanelMLFacade):
    """Pooled spatial error panel model by ML, with spreg's interface.

    The counterpart of :class:`spreg.ML_ErrorPooled`: the ``T`` periods are
    stacked with a common constant and :class:`PanelSpatialError` is fitted
    on :math:`I_T \\otimes W`. spreg forces ``method='LU'`` on the ``NT x NT``
    weights; here every method runs on ``W`` and is multiplied by ``T``.

    Parameters
    ----------
    y, x, w, slx_lags, slx_vars, time_effects, epsilon
        As :class:`ML_ErrorFE` (a constant is added).
    method : {"lu", "full", "ord", "cheb", "mc"}
        Cross-sectional log-determinant method, multiplied by ``T``.
    nonspat_diag : bool
        Run the Baltagi-Song-Koh ``LMC_RE`` test
        (:func:`~torchspreg.BSK_tests`) with the fit's lambda and traces;
        stored as ``bsk``.
    vm, name_y, name_x, name_w, name_ds, latex
        As :class:`ML_ErrorFE`.
    device, dtype, vm_traces, **logdet_kw
        As :class:`ML_ErrorFE`.

    Attributes
    ----------
    betas : ndarray, shape (k + 1, 1)
        Coefficients (constant first), lambda last.
    lam : float
    u, predy, e_filtered : ndarray, shape (N T, 1)
    sig2 : ndarray, shape (1, 1)
    vm, vm1 : ndarray
        As :class:`~torchspreg.ML_Error`.
    method : str
        Log-determinant method (upper case).
    w : object
        The weights as passed.
    logll, aic, schwarz, pr2, std_err, z_stat
        Fit statistics, as spreg.
    bsk : pandas.DataFrame
        The ``LMC_RE`` test. Only for some combinations of options, as in
        spreg.
    summary : str
    torch_fit : MLFit

    Examples
    --------
    >>> import numpy as np, scipy.sparse as sp
    >>> N, T = 200, 3
    >>> W = sp.diags_array([np.ones(N - 1), np.ones(N - 1)], offsets=[-1, 1])
    >>> W = sp.csr_array(W / W.sum(1)[:, None])
    >>> rng = np.random.default_rng(0)
    >>> x = rng.normal(size=(N * T, 1))
    >>> m = ML_ErrorPooled(1.0 + 2.0 * x + rng.normal(scale=0.3, size=(N * T, 1)), x, W)
    >>> np.round(m.betas[:2].ravel(), 1)
    array([1., 2.])
    """

    def __init__(
        self,
        y,
        x,
        w,
        method="LU",
        epsilon=0.0000001,
        slx_lags=0,
        slx_vars="all",
        time_effects=False,
        nonspat_diag=True,
        vm=False,
        name_y=None,
        name_x=None,
        name_w=None,
        name_ds=None,
        latex=False,
        device=None,
        dtype=None,
        vm_traces="auto",
        **logdet_kw,
    ):
        method = C.check_method(method)
        data = self._prepare(
            y,
            x,
            w,
            title="ML POOLED SPATIAL ERROR MODEL (SEM)",
            add_constant=True,
            name_y=name_y,
            name_x=name_x,
            slx_lags=slx_lags,
            slx_vars=slx_vars,
            time_effects=time_effects,
            device=device,
            dtype=dtype,
        )
        if time_effects:
            self.title += " WITH TIME EFFECTS"
        model = PanelSpatialError(
            data.op,
            method=method.lower(),
            epsilon=epsilon,
            vm_traces=vm_traces,
            **logdet_kw,
        )
        fit = model.fit(data.Y, data.X)
        self._set_fit(
            fit,
            data.op,
            y=data.y,
            x=data.x,
            method=method,
            epsilon=epsilon,
            lam=np.float64(fit.spatial),
            logll=np.float64(fit.logll),
            betas=fit.betas,
            u=fit.u,
            predy=fit.predy,
            e_filtered=fit.extra["e_filtered"],
            sig2=np.array([[fit.sig2]]),
            vm1=fit.vm1,
            vm=fit.vm,
        )
        self.w = w
        self._names(name_ds, name_w, w)
        self.name_x.append("lambda")
        self._set_output(self.name_x, self._var_types(data, constant=True) + ["lambda"])
        self._ml_criteria()
        self.other_top = self._ml_top()
        other_end = ""
        if nonspat_diag:
            from .diagnostics_panel import _bsk, _bsk_text

            self.bsk = _bsk(self, data.op, ["LMC_RE"])
            other_end = "\nDIAGNOSTIC TESTS\n" + _RULE + _TEST_HEAD
            other_end += _bsk_text(self.bsk)
        self._summarize(vm=vm, other_end=other_end, latex=latex)


class _LegacyFE(_PanelMLFacade):
    """spreg.panel_fe's deprecated classes (no SLX, no time effects)."""

    _kind = "lag"

    def __init__(
        self,
        y,
        x,
        w,
        epsilon=0.0000001,
        vm=False,
        name_y=None,
        name_x=None,
        name_w=None,
        name_ds=None,
        method="lu",
        device=None,
        dtype=None,
        vm_traces="auto",
        **logdet_kw,
    ):
        lag = self._kind == "lag"
        C.set_warn(self, _DEPRECATED.format("ML_LagFE" if lag else "ML_ErrorFE"))
        self.method = C.check_method(method)
        kind = "LAG" if lag else "ERROR"
        data = self._prepare(
            y,
            x,
            w,
            title=f"MAXIMUM LIKELIHOOD SPATIAL {kind} PANEL - FIXED EFFECTS",
            add_constant=False,
            name_y=name_y,
            name_x=name_x,
            device=device,
            dtype=dtype,
        )
        fit_kw = dict(vm_traces=vm_traces, **logdet_kw)
        _, fit, yd, xd = self._fit_fe(
            self._kind, data, self.method, epsilon, (-1.0, 1.0), fit_kw
        )
        if lag:
            self._set_lag(fit, data, yd, xd)
            self.name_x.append(C.USER.set_name_yend_sp(self.name_y))
        else:
            self._set_error(fit, data, yd, xd)
            self.name_x.append("lambda")
        # spreg.panel_fe does not divide e'e by N T in the concentrated logll
        self.logll = np.float64(self.logll - self.n / 2.0 * math.log(self.n))
        self._names(name_ds, name_w, w)
        self._ml_criteria()
        self._legacy_summary(vm, lag)


@attributes(
    (
        "aic betas device dtype e_pred epsilon k logll mean_y method n name_ds name_w "
        "name_x name_y pr2 pr2_e predy predy_e rho schwarz sig2 sig2n sig2n_k slx_lags "
        "slx_vars std_err std_y summary t title torch_fit u utu varb vm vm1 warning x "
        "y z_stat"
    ),
)
class Panel_FE_Lag(_LegacyFE):
    """Deprecated alias of :class:`ML_LagFE` (``spreg.panel_fe.Panel_FE_Lag``).

    Same fit as :class:`ML_LagFE` without SLX, time effects or impacts, with
    spreg's deprecated conventions: rho searched on (-1, 1), ``logll`` (and
    ``aic``, ``schwarz``) lower by :math:`(NT/2)\\log(NT)`, ``pr2_e`` and the
    legacy summary.

    Parameters
    ----------
    y, x, w, epsilon, vm, name_y, name_x, name_w, name_ds
        As :class:`ML_LagFE`.
    method, device, dtype, vm_traces, **logdet_kw
        As :class:`ML_LagFE`.

    Examples
    --------
    >>> import numpy as np, scipy.sparse as sp
    >>> N, T = 50, 3
    >>> W = sp.diags_array([np.ones(N - 1), np.ones(N - 1)], offsets=[-1, 1])
    >>> W = sp.csr_array(W / W.sum(1)[:, None])
    >>> rng = np.random.default_rng(0)
    >>> x = rng.normal(size=(N * T, 1))
    >>> y = x + rng.normal(size=(N * T, 1))
    >>> old, new = Panel_FE_Lag(y, x, W), ML_LagFE(y, x, W, spat_impacts=None)
    >>> bool(np.isclose(old.logll, new.logll - N * T / 2 * np.log(N * T)))
    True
    """

    _kind = "lag"


@attributes(
    (
        "aic betas device dtype e_filtered epsilon k lam logll mean_y method n name_ds "
        "name_w name_x name_y pr2 predy schwarz sig2 sig2n sig2n_k slx_lags slx_vars "
        "std_err std_y summary t title torch_fit u utu varb vm vm1 warning x y z_stat"
    ),
)
class Panel_FE_Error(_LegacyFE):
    """Deprecated alias of :class:`ML_ErrorFE` (``spreg.panel_fe``).

    Same fit as :class:`ML_ErrorFE` without SLX or time effects, with spreg's
    deprecated conventions: ``logll`` (and ``aic``, ``schwarz``) lower by
    :math:`(NT/2)\\log(NT)` and the legacy summary.

    Parameters
    ----------
    y, x, w, epsilon, vm, name_y, name_x, name_w, name_ds
        As :class:`ML_ErrorFE`.
    method, device, dtype, vm_traces, **logdet_kw
        As :class:`ML_ErrorFE`.
    """

    _kind = "error"
