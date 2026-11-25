"""spreg-compatible ML spatial error model backed by the torch core."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import _spreg_compat as C  # noqa: N812
from ._config import as_cpu64
from .models import SpatialError
from .operators import as_operator

__all__ = ["ML_Error"]


class ML_Error(C.RegressionPropsY, C.RegressionPropsVM):
    """ML spatial error and SLX-error models, with spreg's interface.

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
        Number of spatial lags of ``x`` to include. With ``slx_lags > 0`` the
        model is the SLX-error model; the lags are built on the device
        (:func:`torchspreg.spatial_lags`).
    slx_vars : "All" or list of bool
        Which columns of ``x`` are lagged.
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
        Coefficients (``x``, then their spatial lags); lambda is last.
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
    >>> slx = torchspreg.ML_Error(y, x, w, slx_lags=1, name_x=["INC", "CRIME"])
    >>> slx.name_x[3:]
    ['W_INC', 'W_CRIME', 'lambda']
    """

    def __init__(
        self,
        y,
        x,
        w,
        slx_lags=0,
        slx_vars="All",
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
        C.check_unsupported(regimes)
        method_upper = C.check_method(method)
        n = C.USER.check_arrays(y, x)
        y, name_y = C.USER.check_y(y, n, name_y)
        x_constant, name_x, warn = C.USER.check_constant(x, name_x)
        name_x = C.USER.set_name_x(name_x, x_constant)
        C.set_warn(self, warn)
        op = as_operator(w, n=n, device=device, dtype=dtype)
        X = x_constant
        self.title = "ML SPATIAL ERROR"
        if slx_lags > 0:
            X, name_x, _ = C.flex_wx(op, x_constant, name_x, slx_lags, slx_vars)
            x_constant = as_cpu64(X)
            self.title += " WITH SLX (SLX-Error)"
        # spreg's title keeps the method as typed (before upper-casing)
        self.title += " (METHOD = " + method + ")"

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
        fit = model.fit(y, X)

        self.y = y
        self.x = x_constant
        self.n, self.k = x_constant.shape
        self.method = method_upper
        self.epsilon = epsilon
        self.lam = np.float64(fit.spatial)
        self.logll = np.float64(fit.logll)
        self.betas = fit.betas
        self.u = fit.u
        self.predy = fit.predy
        self.e_filtered = fit.extra["e_filtered"]
        self.sig2 = np.array([[fit.sig2]])
        self.vm1 = fit.vm1
        self.vm = fit.vm

        self.name_ds = C.USER.set_name_ds(name_ds)
        self.name_y = C.USER.set_name_y(name_y)
        self.name_x = name_x
        self.name_x.append("lambda")
        self.name_w = C.name_w(name_w, w)
        self.aic = C.DIAG.akaike(reg=self)
        self.schwarz = C.DIAG.schwarz(reg=self)
        self.output = pd.DataFrame(self.name_x, columns=["var_names"])
        self.output["var_type"] = ["o"] + ["x"] * (len(self.name_x) - 2) + ["lambda"]
        self.output["regime"], self.output["equation"] = (0, 0)
        self.other_top = C._nonspat_top(self, ml=True)
        C.quiet_output(reg=self, vm=vm, robust=False, other_end=False, latex=latex)

        self.device = op.device
        self.dtype = op.dtype
        self.torch_fit = fit
