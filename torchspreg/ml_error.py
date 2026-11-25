"""spreg-compatible ML spatial error model backed by the torch core."""

from __future__ import annotations

import numpy as np

from . import _spreg_compat as C  # noqa: N812
from ._facade import SpregFacade
from .models import SpatialError

__all__ = ["ML_Error"]


class ML_Error(SpregFacade):
    """ML estimation of the spatial error model, with spreg's interface.

    A drop-in counterpart of :class:`spreg.ML_Error`: same arguments, attribute
    names, shapes and summary. Fitting runs on the torchspreg core, so it also
    accepts matrix-free log-determinant methods and any torch device.

    Parameters
    ----------
    y : array, shape (n, 1)
        Dependent variable.
    x : array, shape (n, k)
        Independent variables, excluding the constant.
    w : libpysal.graph.Graph, libpysal.weights.W, sparse matrix, or WeightsOperator
        Spatial weights (row-standardized).
    slx_lags : int
        Must be 0 (SLX-error is not supported in v0.1).
    slx_vars : str or list
        Unused (kept for spreg compatibility).
    regimes : None
        Must be None.
    method : {"full", "lu", "ord", "cheb", "mc"}
        Log-determinant method (see :class:`torchspreg.ML_Lag`).
    epsilon : float
        Tolerance on lambda for the bounded scalar search.
    vm : bool
        Include the variance-covariance matrix in the summary.
    name_y, name_x, name_w, name_ds : str or list, optional
        Names for the summary.
    latex : bool
        LaTeX summary tables.
    device, dtype, vm_traces, **logdet_kw
        See :class:`torchspreg.ML_Lag`.

    Attributes
    ----------
    betas : array, shape (k + 1, 1)
        Coefficients; lambda is last.
    lam : float
        Spatial autoregressive coefficient of the error.
    u, predy, e_filtered : array, shape (n, 1)
        Residuals, predicted values and spatially filtered residuals.
    sig2 : array, shape (1, 1)
        ML residual variance (an array, as in spreg).
    logll, aic, schwarz, pr2 : float
        Fit statistics.
    vm : array, shape (k + 1, k + 1)
        Variance-covariance matrix of ``betas`` (block diagonal, as in spreg).
    vm1 : array, shape (2, 2)
        Variance-covariance matrix of (lambda, sigma^2).
    std_err : array
        Standard errors.
    z_stat : list of tuple
        z statistics and p-values.
    summary : str
        spreg-formatted summary.
    torch_fit : MLFit
        The underlying torchspreg result.

    Examples
    --------
    >>> import geopandas as gpd, libpysal, numpy as np, torchspreg
    >>> from libpysal.graph import Graph
    >>> gdf = gpd.read_file(libpysal.examples.get_path("columbus.shp"))
    >>> w = Graph.build_contiguity(gdf, rook=False).transform("r")
    >>> y = gdf[["HOVAL"]].to_numpy()
    >>> x = gdf[["INC", "CRIME"]].to_numpy()
    >>> m = torchspreg.ML_Error(y, x, w, name_y="HOVAL", name_x=["INC", "CRIME"])
    >>> round(float(m.lam), 4)
    0.3578
    """

    def __init__(
        self,
        y,
        x,
        w,
        slx_lags=0,
        slx_vars="All",  # noqa: ARG002
        regimes=None,
        method="full",
        epsilon=0.0000001,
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
        C.check_unsupported(slx_lags, regimes)
        method_upper = C.check_method(method)
        y, x, _, _ = self._check_data(
            y, x, name_y=name_y, name_x=name_x, name_ds=name_ds
        )
        op = self._set_weights(w, name_w, device=device, dtype=dtype)
        # spreg's title keeps the method as typed (before upper-casing)
        self.title = "ML SPATIAL ERROR (METHOD = " + method + ")"

        tr3 = (
            "symmetrized" if method_upper == "ORD" and op.symmetric_pattern else "exact"
        )
        model = SpatialError(
            op,
            method=method_upper.lower(),
            epsilon=epsilon,
            vm_traces=vm_traces,
            tr3=tr3,
            **logdet_kw,
        )
        fit = model.fit(y, x)

        self._set_fit(
            fit,
            op,
            y=y,
            x=x,
            method=method_upper,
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

        self.name_x.append("lambda")
        self._ml_criteria()
        self._set_output(
            self.name_x, ["o"] + ["x"] * (len(self.name_x) - 2) + ["lambda"]
        )
        self.other_top = self._ml_top()
        self._summarize(vm=vm, latex=latex)
