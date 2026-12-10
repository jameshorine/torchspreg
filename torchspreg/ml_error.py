"""spreg-compatible ML spatial error model backed by the torch core."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import _spreg_compat as C  # noqa: N812
from . import regimes as R  # noqa: N812
from ._attrdoc import attributes
from ._facade import RegimeResult, SpregFacade
from .models import SpatialError

__all__ = ["ML_Error", "ML_Error_Regimes"]


@attributes(
    (
        "device dtype epsilon k mean_y method n name_ds name_w name_x name_y other_top "
        "output sig2n sig2n_k slx_lags slx_vars std_y title utu x y"
    ),
    warning="warning",
)
class ML_Error(SpregFacade):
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
    regimes : list, array or Series, optional
        Regime of each observation: the object becomes an
        :class:`ML_Error_Regimes` (its options pass through ``**logdet_kw``).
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
        if regimes is not None:  # as spreg: become ML_Error_Regimes
            self.__class__ = ML_Error_Regimes
            self.__init__(
                y=y,
                x=x,
                regimes=regimes,
                w=w,
                slx_lags=slx_lags,
                slx_vars=slx_vars,
                method=method,
                epsilon=epsilon,
                vm=vm,
                name_y=name_y,
                name_x=name_x,
                name_w=name_w,
                name_ds=name_ds,
                latex=latex,
                device=device,
                dtype=dtype,
                vm_traces=vm_traces,
                **logdet_kw,
            )
            return
        method_upper = C.check_method(method)
        y, x, _, _ = self._check_data(
            y, x, name_y=name_y, name_x=name_x, name_ds=name_ds
        )
        op = self._set_weights(w, name_w, device=device, dtype=dtype)
        X, x, _ = self._slx(op, x, slx_lags, slx_vars)
        self.title = "ML SPATIAL ERROR"
        if slx_lags > 0:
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


@attributes(
    (
        "cols2regi constant_regi device dtype mean_y n name_ds name_regimes name_w "
        "name_x name_x_r name_y output regime_err_sep regimes regimes_set sig2n std_y "
        "utu y"
    ),
    sep="epsilon k method other_top sig2n_k std_err title z_stat",
    warning="warning",
    chow="output_chow",
)
class ML_Error_Regimes(SpregFacade):
    """ML spatial error and SLX-error models with regimes, with spreg's interface.

    A drop-in counterpart of :class:`spreg.ML_Error_Regimes`. By default the
    coefficients vary by regime and lambda is global, from the implicit regime
    design (:class:`torchspreg.regimes.RegimeDesign`). With
    ``regime_err_sep=True`` each regime is a separate model on its own weights
    (:func:`torchspreg.regimes.separate_ml`).

    Parameters
    ----------
    y : array, shape (n, 1)
        Dependent variable.
    x : array, shape (n, k)
        Independent variables, excluding the constant.
    regimes : list, array or Series, shape (n,)
        Regime of each observation.
    w : libpysal.graph.Graph, libpysal.weights.W, sparse matrix, or WeightsOperator
        Spatial weights (row-standardized).
    slx_lags : int
        Spatial lags of ``x`` (SLX-error model), from the full ``W`` as spreg.
    slx_vars : "all" or list of bool
        Which columns of ``x`` are lagged.
    constant_regi : {"many", "one"}
        A constant per regime or one global constant.
    cols2regi : "all" or list of bool
        Which variables vary by regime.
    method : {"full", "lu", "ord", "cheb", "mc"}
        Log-determinant method (see :class:`torchspreg.ML_Lag`).
    epsilon : float
        Tolerance on lambda for the bounded scalar search.
    regime_err_sep : bool
        One model per regime (needs every coefficient to vary by regime).
    regime_lag_sep, cores : bool
        Ignored, as in spreg.
    vm : bool
        Include the variance-covariance matrix in the summary.
    name_y, name_x, name_w, name_ds, name_regimes : str or list, optional
        Names for the summary.
    latex : bool
        LaTeX summary tables.
    spreg_compat : bool
        Pooled fits: filter with :math:`(W X)_r`, the lag of the full columns
        split by regime, as spreg (``True``), or with :math:`W X_r`, the lag
        of each regime's columns, which is the model as written (``False``;
        forms the ``n x K`` design). See
        :meth:`torchspreg.SpatialError.fit` (``wx``).
    device, dtype, vm_traces, **logdet_kw
        See :class:`torchspreg.ML_Lag`.

    Attributes
    ----------
    betas : array, shape (K + 1, 1) or (nr kr, 1)
        Coefficients by regime, then lambda (separate fits: per regime).
    lam : float
        Global lambda. Not set when the regimes are fitted separately.
    vm, u, predy, e_filtered
        As :class:`torchspreg.ML_Error` (separate fits: ``vm`` block
        diagonal).
    vm1, logll, sig2, aic, schwarz, pr2
        As :class:`torchspreg.ML_Error`. Not set when the regimes are fitted
        separately; see ``multi``.
    chow : torchspreg.regimes.Chow
        Chow tests across regimes (lambda included for separate fits).
    kr, kf, kryd, nr : int
        spreg's regime counts (separate fits: ``kr`` coefficients per regime,
        the constant and the spatial parameter included).
    multi : dict
        Separate fits: ``{regime: RegimeResult}``. Only when the regimes are
        fitted separately.
    x : scipy.sparse.csr_array, shape (n, K)
        The regime design (spreg's is dense). Not set when the regimes are
        fitted separately.
    summary : str
        spreg-formatted summary.
    torch_fit : MLFit or dict of MLFit
        The underlying torchspreg result(s).

    Examples
    --------
    >>> import geopandas as gpd, libpysal, torchspreg
    >>> from libpysal.graph import Graph
    >>> gdf = gpd.read_file(libpysal.examples.get_path("columbus.shp"))
    >>> w = Graph.build_contiguity(gdf, rook=False).transform("r")
    >>> y = gdf[["HOVAL"]].to_numpy()
    >>> x = gdf[["INC", "CRIME"]].to_numpy()
    >>> m = torchspreg.ML_Error_Regimes(y, x, gdf["NSA"], w)
    >>> round(float(m.lam), 4)
    0.225
    >>> exact = torchspreg.ML_Error_Regimes(y, x, gdf["NSA"], w, spreg_compat=False)
    >>> bool(exact.lam != m.lam)
    True
    """

    def __init__(
        self,
        y,
        x,
        regimes,
        w=None,
        slx_lags=0,
        slx_vars="all",
        constant_regi="many",
        cols2regi="all",
        method="full",
        epsilon=0.0000001,
        regime_err_sep=False,
        regime_lag_sep=False,  # noqa: ARG002 (ignored, as spreg)
        cores=False,  # noqa: ARG002 (spreg's multiprocessing option)
        vm=False,
        name_y=None,
        name_x=None,
        name_w=None,
        name_ds=None,
        name_regimes=None,
        latex=False,
        spreg_compat=True,
        device=None,
        dtype=None,
        vm_traces="auto",
        **logdet_kw,
    ):
        method_u = C.check_method(method)
        self.n = n = C.USER.check_arrays(y, x)
        y, name_y = C.USER.check_y(y, n, name_y)
        op = self._set_weights(w, name_w, device=device, dtype=dtype)
        self.constant_regi = constant_regi
        self.name_ds = C.USER.set_name_ds(name_ds)
        self.name_y = C.USER.set_name_y(name_y)
        regimes, name_regimes = R.check_reg_list(regimes, name_regimes, n)
        self.name_regimes = C.USER.set_name_ds(name_regimes)
        self.y = y
        x_constant, name_x, warn = C.USER.check_constant(x, name_x, just_rem=True)
        C.set_warn(self, warn)
        name_x = C.USER.set_name_x(name_x, x_constant, constant=True)
        k0 = x_constant.shape[1]
        x_constant, name_x = self._regimes_slx(
            op, x_constant, name_x, slx_lags, slx_vars
        )
        self.name_x_r = C.USER.set_name_x(name_x, x_constant)
        cols2regi = R.check_cols2regi(constant_regi, cols2regi, x_constant)
        self.cols2regi = cols2regi
        self.regimes_set, index = R.regime_index(regimes)
        self.regimes = regimes
        R.check_regimes(self.regimes_set, n, k0)
        self.regime_err_sep = regime_err_sep
        fit_kw = dict(epsilon=epsilon, vm_traces=vm_traces, **logdet_kw)
        title = "ML SPATIAL ERROR" + (" WITH SLX (SLX-Error)" if slx_lags > 0 else "")

        if regime_err_sep:
            if set(cols2regi) != {True}:
                raise ValueError(
                    "All coefficients must vary across regimes if "
                    "regime_err_sep = True."
                )
            self._multi(
                y, x_constant, name_x, index, w, op, method, method_u, title,
                fit_kw, vm, latex,
            )  # fmt: skip
            return

        design = R.RegimeDesign(
            regimes,
            k=x_constant.shape[1],
            constant_regi=constant_regi,
            cols2regi=cols2regi[1:],
            name_x=name_x,
            regimes_set=self.regimes_set,
        )
        Z = design.columns(x_constant, device=op.device, dtype=op.dtype)
        tr3 = "symmetrized" if method_u == "ORD" and op.symmetric_pattern else "exact"
        model = SpatialError(op, method=method_u.lower(), tr3=tr3, **fit_kw)
        fit = model.fit(y, Z, design=design, wx="split" if spreg_compat else "lag")
        self._set_fit(
            fit,
            op,
            y=y,
            x=design.expand(design.columns(x_constant)),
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
        self.kr, self.kryd, self.nr = design.kr, design.kryd, design.nr
        self.kf = design.kf + 1  # lambda is a global coefficient in the Chow tests
        self.title = f"{title} - REGIMES (METHOD = {method})"
        self.name_x = design.name_x + ["lambda"]
        self.chow = R.Chow(self)
        self._ml_criteria()
        self.output = pd.DataFrame(self.name_x, columns=["var_names"])
        self.output["var_type"] = design.x_types + ["lambda"]
        self.output["regime"] = design.x_rlist + ["_Global"]
        self.output["equation"] = 0
        self.other_top = self._ml_top()
        self._summarize(vm=vm, latex=latex)

    def _multi(
        self, y, x, name_x, index, w, op, method, method_u, title, fit_kw, vm,
        latex,
    ):  # fmt: skip
        """spreg's ``_error_regimes_multi``: one ML error model per regime."""
        regi_ids = dict(
            zip(
                self.regimes_set,
                R._regime_ids(index, len(self.regimes_set)),
                strict=True,
            )
        )
        x, name_x, warn = R.check_const_regi(x, name_x, index, self.regimes_set)
        C.set_warn(self, warn)
        self.name_x_r = name_x
        transform = R._spreg_transform(w, op, True)
        w_i, warns = {}, {}
        for r in self.regimes_set:
            w_i[r], warns[r] = R.w_regime(op, regi_ids[r], r, transform=transform)
        fits = R.separate_ml(
            "error", w_i, regi_ids, y, x, method=method_u.lower(), tr3="spreg", **fit_kw
        )
        results, frames = {}, {}
        for r, (est, fit) in fits.items():
            ids = regi_ids[r]
            res = RegimeResult()
            res._set_fit(
                fit,
                est.op,
                y=y[ids],
                x=x[ids],
                method=method,
                epsilon=fit_kw["epsilon"],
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
            C.set_warn(res, warns[r])
            res.w = est.op
            res.title = f"{title} - REGIME {r} (METHOD = {method})"
            res.name_ds = self.name_ds
            res.name_y = f"{r}_{self.name_y}"
            res.name_x = [f"{r}_{v}" for v in [*name_x, "lambda"]]
            res.name_w = self.name_w
            res.name_regimes = self.name_regimes
            res._ml_criteria()
            res.other_top = res._ml_top()
            types = ["o"] + ["x"] * (len(res.name_x) - 2) + ["lambda"]
            frames[r] = pd.DataFrame(
                {"var_names": res.name_x, "var_type": types, "regime": r, "equation": r}
            )
            results[r] = res
        self.kr = len(name_x) + 1  # with lambda
        arrays = ("u", "predy", "e_filtered")
        self._stack_regimes(results, regi_ids, arrays, frames)
        self._summarize(vm=vm, latex=latex)
