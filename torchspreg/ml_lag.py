"""spreg-compatible ML spatial lag model backed by the torch core."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import _spreg_compat as C  # noqa: N812
from .models import SpatialLag
from .operators import as_operator

__all__ = ["ML_Lag"]


class ML_Lag(C.RegressionPropsY, C.RegressionPropsVM):
    """ML estimation of the spatial lag model, with spreg's interface.

    A drop-in counterpart of :class:`spreg.ML_Lag`: same arguments, attribute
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
        Must be 0 (spatial Durbin is not supported in v0.1).
    slx_vars : str or list
        Unused (kept for spreg compatibility).
    regimes : None
        Must be None (regimes are not supported in v0.1).
    method : {"full", "lu", "ord", "cheb", "mc"}
        Log-determinant method. ``"full"``, ``"lu"`` and ``"ord"`` are exact
        and reproduce spreg; ``"cheb"`` and ``"mc"`` are matrix-free and scale
        to millions of observations.
    epsilon : float
        Tolerance on rho for the bounded scalar search.
    spat_impacts : str, list of str, or None
        Spatial impacts to report: ``"simple"``, ``"full"``, ``"power"`` or
        ``"all"`` (or a list), as ``spreg``. ``"full"`` and ``"power"`` are
        matrix-free (see :mod:`torchspreg.impacts`).
    vm : bool
        Include the variance-covariance matrix in the summary.
    spat_diag : bool
        Unused without ``slx_lags`` (kept for spreg compatibility).
    name_y, name_x, name_w, name_ds : str or list, optional
        Names for the summary.
    latex : bool
        LaTeX summary tables.
    device : str or torch.device, optional
        Device for n-length computation (``"cpu"``, ``"cuda"``, ``"mps"``).
    dtype : torch.dtype, optional
        Floating dtype (float64 by default; float32 on MPS).
    vm_traces : {"auto", "dense", "stochastic"}
        How the information-matrix traces are computed (dense up to n = 5000).
    impacts_kw : dict, optional
        Options for :func:`torchspreg.impacts.spatial_impacts`: ``durbin``
        (``"spreg"`` or ``"lesage-pace"``), ``draws`` (simulated standard
        errors), ``series``, ``how``, ``probes``, ... The defaults reproduce
        ``spreg``.
    **logdet_kw
        Options for ``"cheb"``/``"mc"`` (``order``, ``probes``, ``probe_batch``,
        ``seed``).

    Attributes
    ----------
    betas : array, shape (k + 1, 1)
        Coefficients; rho is last.
    rho : float
        Spatial autoregressive coefficient.
    u, predy, predy_e, e_pred : array, shape (n, 1)
        Residuals, predicted values, reduced-form predictions and their errors.
    sig2 : float
        ML residual variance.
    logll, aic, schwarz, pr2, pr2_e : float
        Fit statistics.
    vm : array, shape (k + 1, k + 1)
        Variance-covariance matrix of ``betas``.
    vm1 : array, shape (k + 2, k + 2)
        Variance-covariance matrix including sigma^2.
    std_err : array
        Standard errors.
    z_stat : list of tuple
        z statistics and p-values.
    sp_multipliers : dict
        Spatial multipliers ``(adi, aii, ati)`` by method (when
        ``spat_impacts`` is set).
    impacts : dict
        :class:`torchspreg.impacts.Impacts` by method, with simulated standard
        errors when ``impacts_kw["draws"]`` is set (when ``spat_impacts`` is
        set).
    summary : str
        spreg-formatted summary.
    torch_fit : MLFit
        The underlying torchspreg result (traces, error bounds, ...).

    Examples
    --------
    >>> import geopandas as gpd, libpysal, numpy as np, torchspreg
    >>> from libpysal.graph import Graph
    >>> gdf = gpd.read_file(libpysal.examples.get_path("columbus.shp"))
    >>> w = Graph.build_contiguity(gdf, rook=False).transform("r")
    >>> y = gdf[["HOVAL"]].to_numpy()
    >>> x = gdf[["INC", "CRIME"]].to_numpy()
    >>> m = torchspreg.ML_Lag(y, x, w, name_y="HOVAL", name_x=["INC", "CRIME"])
    >>> round(float(m.rho), 4)
    0.1748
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
        spat_impacts="simple",
        vm=False,
        spat_diag=True,  # noqa: ARG002
        name_y=None,
        name_x=None,
        name_w=None,
        name_ds=None,
        latex=False,
        device=None,
        dtype=None,
        vm_traces="auto",
        impacts_kw=None,
        **logdet_kw,
    ):
        C.check_unsupported(slx_lags, regimes)
        method = C.check_method(method)
        n = C.USER.check_arrays(y, x)
        y, name_y = C.USER.check_y(y, n, name_y)
        x_constant, name_x, warn = C.USER.check_constant(x, name_x)
        name_x = C.USER.set_name_x(name_x, x_constant)
        C.set_warn(self, warn)
        op = as_operator(w, n=n, device=device, dtype=dtype)

        # spreg's 'ord' replaces W by its symmetric similar matrix when the
        # neighbour pattern is symmetric, which makes tr(M'M) equal tr(M^2)
        tr3 = "symmetrized" if method == "ORD" and op.symmetric_pattern else "exact"
        model = SpatialLag(
            op,
            method=method.lower(),
            epsilon=epsilon,
            vm_traces=vm_traces,
            tr3=tr3,
            **logdet_kw,
        )
        fit = model.fit(y, x_constant)

        self.y = y
        self.x = x_constant
        self.method = method
        self.epsilon = epsilon
        self.n, self.k = x_constant.shape
        self.rho = np.float64(fit.spatial)
        self.logll = np.float64(fit.logll)
        self.betas = fit.betas
        self.u = fit.u
        self.predy = fit.predy
        self.predy_e = fit.extra["predy_e"]
        self.e_pred = fit.extra["e_pred"]
        self._cache = {}
        self.sig2 = self.sig2n  # no allowance for division by n-k (as spreg)
        self.vm1 = fit.vm1
        self.vm = fit.vm
        self.k += 1

        self.title = "MAXIMUM LIKELIHOOD SPATIAL LAG (METHOD = " + method + ")"
        var_types = ["o"] + ["x"] * (len(name_x) - 1) + ["rho"]
        self.slx_lags = slx_lags
        self.slx_vars = slx_vars
        self.name_ds = C.USER.set_name_ds(name_ds)
        self.name_y = C.USER.set_name_y(name_y)
        self.name_x = name_x
        self.name_x.append(C.USER.set_name_yend_sp(self.name_y))
        self.name_w = C.name_w(name_w, w)
        self.aic = C.DIAG.akaike(reg=self)
        self.schwarz = C.DIAG.schwarz(reg=self)
        self.output = pd.DataFrame(self.name_x, columns=["var_names"])
        self.output["var_type"] = var_types
        self.output["regime"], self.output["equation"] = (0, 0)
        self.other_top = C._spat_pseudo_r2(self)
        self.other_top += C._nonspat_top(self, ml=True)
        diag_out = None
        if spat_impacts:
            self.sp_multipliers, diag_out, self.impacts = C.summary_impacts(
                self,
                op,
                spat_impacts,
                slx_lags,
                slx_vars,
                logdet=model.logdet,
                **(impacts_kw or {}),
            )
        C.quiet_output(reg=self, vm=vm, robust=False, other_end=diag_out, latex=latex)

        self.device = op.device
        self.dtype = op.dtype
        self.torch_fit = fit
