"""spreg-compatible ML spatial lag model backed by the torch core."""

from __future__ import annotations

import numpy as np

from . import _spreg_compat as C  # noqa: N812
from ._facade import SpregFacade
from .models import SpatialLag

__all__ = ["ML_Lag"]


class ML_Lag(SpregFacade):
    """ML spatial lag and spatial Durbin models, with spreg's interface.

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
        Number of spatial lags of ``x`` to include. With ``slx_lags > 0`` the
        model is the spatial Durbin model; the lags are built on the device
        (:func:`torchspreg.spatial_lags`).
    slx_vars : "All" or list of bool
        Which columns of ``x`` are lagged.
    regimes : None
        Must be None (regimes are not supported).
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
        With ``slx_lags == 1``, report the common factor hypothesis test
        (only when ``slx_vars`` is "All", as spreg; switched off when some
        ``x`` are not lagged).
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
        Coefficients (``x``, then their spatial lags); rho is last.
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
    cfh_test : tuple
        Common factor hypothesis test (Wald statistic, p-value), when reported.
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

    The spatial Durbin model adds ``W_INC`` and ``W_CRIME``:

    >>> sdm = torchspreg.ML_Lag(y, x, w, slx_lags=1, name_x=["INC", "CRIME"])
    >>> sdm.name_x[3:]
    ['W_INC', 'W_CRIME', 'W_dep_var']
    >>> round(float(sdm.cfh_test[0]), 3)
    0.933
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
        spat_diag=True,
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
        C.check_unsupported(regimes)
        method = C.check_method(method)
        y, x, _, _ = self._check_data(
            y, x, name_y=name_y, name_x=name_x, name_ds=name_ds
        )
        op = self._set_weights(w, name_w, device=device, dtype=dtype)
        kx = len(self.name_x)
        X, x, k_lagged = self._slx(op, x, slx_lags, slx_vars)
        # spreg switches the common factor test off when some x are not lagged
        spat_diag = spat_diag and slx_lags == 1 and k_lagged == kx - 1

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
        fit = model.fit(y, X)

        self._set_fit(
            fit,
            op,
            y=y,
            x=x,
            method=method,
            epsilon=epsilon,
            rho=np.float64(fit.spatial),
            logll=np.float64(fit.logll),
            betas=fit.betas,
            u=fit.u,
            predy=fit.predy,
            predy_e=fit.extra["predy_e"],
            e_pred=fit.extra["e_pred"],
            vm1=fit.vm1,
            vm=fit.vm,
        )
        self.sig2 = self.sig2n  # no allowance for division by n-k (as spreg)
        self.k += 1

        self.title = "MAXIMUM LIKELIHOOD SPATIAL LAG"
        var_types = ["o"] + ["x"] * (kx - 1) + ["wx"] * k_lagged * slx_lags + ["rho"]
        if slx_lags > 0:
            self.title += " WITH SLX - SPATIAL DURBIN MODEL"
        self.title += " (METHOD = " + method + ")"
        self.name_x.append(C.USER.set_name_yend_sp(self.name_y))
        self._ml_criteria()
        self._set_output(self.name_x, var_types)
        self.other_top = self._spatial_pr2() + self._ml_top()
        other_end = self._ml_spat_diag() if spat_diag else ""
        impacts = self._impacts(
            spat_impacts,
            op,
            slx_lags,
            slx_vars,
            **{"logdet": model.logdet, **(impacts_kw or {})},
        )
        other_end += impacts or ""
        self._summarize(vm=vm, other_end=other_end or None, latex=latex)
