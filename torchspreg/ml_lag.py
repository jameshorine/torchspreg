"""spreg-compatible ML spatial lag model backed by the torch core."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import _spreg_compat as C  # noqa: N812
from . import regimes as R  # noqa: N812
from ._attrdoc import attributes
from ._facade import RegimeResult, SpregFacade
from .models import SpatialLag

__all__ = ["ML_Lag", "ML_Lag_Regimes"]


@attributes(
    (
        "device dtype epsilon k mean_y method n name_ds name_w name_x name_y other_top "
        "output sig2n sig2n_k slx_lags slx_vars std_y title utu x y"
    ),
    warning="warning",
)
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
    regimes : list, array or Series, optional
        Regime of each observation: the object becomes an
        :class:`ML_Lag_Regimes` (its options pass through ``**logdet_kw``).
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
        ``seed``), and for stochastic traces with any method (``trace_probes``,
        ``trace_probe_batch``, ``trace_seed``; see
        :class:`torchspreg.SpatialLag`).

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
        Spatial multipliers ``(adi, aii, ati)`` by method. Only when
        ``spat_impacts`` is not None.
    impacts : dict
        :class:`torchspreg.impacts.Impacts` by method, with simulated standard
        errors when ``impacts_kw["draws"]`` is set. Only when
        ``spat_impacts`` is not None.
    cfh_test : tuple
        Common factor hypothesis test (Wald statistic, p-value). Only with
        ``slx_lags=1`` and ``slx_vars='All'``.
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
        if regimes is not None:  # as spreg: become ML_Lag_Regimes
            self.__class__ = ML_Lag_Regimes
            self.__init__(
                y=y,
                x=x,
                regimes=regimes,
                w=w,
                slx_lags=slx_lags,
                slx_vars=slx_vars,
                method=method,
                epsilon=epsilon,
                spat_impacts=spat_impacts,
                vm=vm,
                spat_diag=spat_diag,
                name_y=name_y,
                name_x=name_x,
                name_w=name_w,
                name_ds=name_ds,
                latex=latex,
                device=device,
                dtype=dtype,
                vm_traces=vm_traces,
                impacts_kw=impacts_kw,
                **logdet_kw,
            )
            return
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


@attributes(
    (
        "cols2regi constant_regi device dtype epsilon mean_y method n name_ds "
        "name_regimes name_w name_x name_x_r name_y output regime_lag_sep regimes "
        "regimes_set sig2n std_y utu y"
    ),
    cfh="cfh_test",
    options="impacts sp_multipliers",
    sep="k other_top sig2n_k slx_lags std_err title z_stat",
    warning="warning",
    chow="output_chow",
)
class ML_Lag_Regimes(SpregFacade):
    """ML spatial lag and Durbin models with regimes, with spreg's interface.

    A drop-in counterpart of :class:`spreg.ML_Lag_Regimes`. By default the
    coefficients vary by regime and rho is global; the regime design stays
    implicit (:class:`torchspreg.regimes.RegimeDesign`), so the fit forms
    nothing ``n x K``. With ``regime_lag_sep=True`` each regime is a separate
    model on its own weights (:func:`torchspreg.regimes.w_regimes`), with its
    own rho and log-determinant (:func:`torchspreg.regimes.separate_ml`).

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
    constant_regi : {"many", "one"}
        A constant per regime or one global constant.
    cols2regi : "all" or list of bool
        Which variables of ``x`` (then of its spatial lags) vary by regime.
    method : {"full", "lu", "ord", "cheb", "mc"}
        Log-determinant method (see :class:`torchspreg.ML_Lag`).
    epsilon : float
        Tolerance on rho for the bounded scalar search.
    slx_lags : int
        Spatial lags of ``x`` (spatial Durbin model), built from the full
        ``W`` as in spreg.
    slx_vars : "all" or list of bool
        Which columns of ``x`` are lagged.
    regime_lag_sep : bool
        One model per regime (needs ``constant_regi="many"`` and
        ``cols2regi="all"``).
    cores : bool
        Ignored (spreg's multiprocessing option).
    spat_diag : bool
        With ``slx_lags == 1``, report the common factor test.
    spat_impacts : str, list of str, or None
        Spatial impacts, as :class:`torchspreg.ML_Lag` (the full ``W``
        for pooled fits, each regime's weights for separate fits).
    vm : bool
        Include the variance-covariance matrix in the summary.
    name_y, name_x, name_w, name_ds, name_regimes : str or list, optional
        Names for the summary.
    latex : bool
        LaTeX summary tables.
    device, dtype, vm_traces, impacts_kw, **logdet_kw
        See :class:`torchspreg.ML_Lag`.

    Attributes
    ----------
    betas : array, shape (K + 1, 1) or (nr kr, 1)
        Coefficients by regime (spreg's order), then rho; for separate fits,
        each regime's coefficients and rho.
    rho : float
        Global rho. Not set when the regimes are fitted separately.
    vm, u, predy, predy_e, e_pred
        As :class:`torchspreg.ML_Lag` (separate fits: ``vm`` block diagonal).
    vm1, logll, sig2, aic, schwarz, pr2, pr2_e
        As :class:`torchspreg.ML_Lag`. Not set when the regimes are fitted
        separately; see ``multi``.
    chow : torchspreg.regimes.Chow
        Chow tests that each coefficient (and all jointly) is equal across
        regimes.
    kr, kf, kryd, nr : int
        spreg's regime counts (separate fits: ``kr`` coefficients per regime,
        the constant and the spatial parameter included).
    multi : dict
        Separate fits: ``{regime: RegimeResult}`` with spreg's per-regime
        attributes (``betas``, ``rho``, ``vm``, ``summary`` parts, ``w``, ...).
        Only when the regimes are fitted separately.
    x : scipy.sparse.csr_array, shape (n, K)
        The regime design (built for output only). Not set when the regimes
        are fitted separately.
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
    >>> m = torchspreg.ML_Lag_Regimes(y, x, gdf["NSA"], w, name_x=["INC", "CRIME"])
    >>> m.name_x[-1], round(float(m.rho), 4)
    ('_Global_W_dep_var', 0.1453)
    >>> round(float(m.chow.joint[0]), 3)
    7.998
    """

    def __init__(
        self,
        y,
        x,
        regimes,
        w=None,
        constant_regi="many",
        cols2regi="all",
        method="full",
        epsilon=0.0000001,
        slx_lags=0,
        slx_vars="all",
        regime_lag_sep=False,
        cores=False,  # noqa: ARG002 (spreg's multiprocessing option)
        spat_diag=True,
        spat_impacts="simple",
        vm=False,
        name_y=None,
        name_x=None,
        name_w=None,
        name_ds=None,
        name_regimes=None,
        latex=False,
        device=None,
        dtype=None,
        vm_traces="auto",
        impacts_kw=None,
        **logdet_kw,
    ):
        method_u = C.check_method(method)
        self.n = n = C.USER.check_arrays(y, x)
        y, name_y = C.USER.check_y(y, n, name_y)
        op = self._set_weights(w, name_w, device=device, dtype=dtype)
        self.name_y = name_y = C.USER.set_name_y(name_y)
        x_constant, name_x, warn = C.USER.check_constant(x, name_x, just_rem=True)
        C.set_warn(self, warn)
        name_x = C.USER.set_name_x(name_x, x_constant, constant=True)
        k0 = x_constant.shape[1]
        x_constant, name_x = self._regimes_slx(
            op, x_constant, name_x, slx_lags, slx_vars
        )
        kwx = x_constant.shape[1] - k0
        name_wy = C.USER.set_name_yend_sp(name_y)
        self.name_x_r = C.USER.set_name_x(name_x, x_constant) + [name_wy]
        self.method, self.epsilon = method, epsilon
        regimes, name_regimes = R.check_reg_list(regimes, name_regimes, n)
        self.name_regimes = C.USER.set_name_ds(name_regimes)
        self.constant_regi = constant_regi
        cols2regi = R.check_cols2regi(
            constant_regi, cols2regi, x_constant, add_cons=False
        )
        self.cols2regi = cols2regi
        self.regimes_set, index = R.regime_index(regimes)
        self.regimes = regimes
        self.regime_lag_sep = regime_lag_sep
        self.name_ds = C.USER.set_name_ds(name_ds)
        R.check_regimes(self.regimes_set, n, x_constant.shape[1])
        fit_kw = dict(epsilon=epsilon, vm_traces=vm_traces, **logdet_kw)
        out_kw = dict(vm=vm, latex=latex, impacts_kw=impacts_kw)

        if regime_lag_sep:
            if not (set(cols2regi) == {True} and constant_regi == "many"):
                raise ValueError(
                    "All variables must vary by regimes if regime_lag_sep = True."
                )
            cols2regi += [True]
            w_i, regi_ids, warn = R.w_regimes(
                op,
                regimes,
                self.regimes_set,
                transform=R._spreg_transform(w, op, True),
                get_ids=True,
                min_n=len(cols2regi) + 1,
            )
            C.set_warn(self, warn)
            self.y = y
            names = dict(name_y=name_y, name_w=name_w, name_ds=name_ds)
            self._multi(
                y, x_constant, name_x, index, w_i, regi_ids, slx_lags, slx_vars,
                method_u, spat_diag, spat_impacts, names, fit_kw, out_kw,
            )  # fmt: skip
            return

        cols2regi += [False]
        design = R.RegimeDesign(
            regimes,
            k=x_constant.shape[1],
            constant_regi=constant_regi,
            cols2regi=cols2regi[:-1],
            name_x=name_x,
            regimes_set=self.regimes_set,
        )
        Z = design.columns(x_constant, device=op.device, dtype=op.dtype)
        tr3 = "symmetrized" if method_u == "ORD" and op.symmetric_pattern else "exact"
        model = SpatialLag(op, method=method_u.lower(), tr3=tr3, **fit_kw)
        fit = model.fit(y, Z, design=design)
        self._set_fit(
            fit,
            op,
            y=y,
            x=design.expand(design.columns(x_constant)),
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
        self.sig2 = self.sig2n
        self.name_x = design.name_x + ["_Global_" + name_wy]
        self.kr, self.kf, self.kryd, self.nr = (
            design.kr,
            design.kf + 1,  # rho is a global coefficient in the Chow tests
            design.kryd,
            design.nr,
        )
        self.k += 1
        self.chow = R.Chow(self)
        self._ml_criteria()
        self.output = pd.DataFrame(self.name_x, columns=["var_names"])
        self.output["regime"] = design.x_rlist + ["_Global"]
        self.output["var_type"] = design.x_types + ["rho"]
        self.output["equation"] = 0
        self.slx_lags = slx_lags
        diag_out = None
        kind = "SPATIAL DURBIN" if slx_lags > 0 else "SPATIAL LAG"
        self.title = f"MAXIMUM LIKELIHOOD {kind} - REGIMES (METHOD = {method})"
        if slx_lags > 0:
            fixed_wx = cols2regi[-(kwx + 1) : -1].count(False)
            kwx -= fixed_wx
            out = self.output
            if kwx > 0:
                for m in self.regimes_set:
                    sel = (out["regime"] == str(m)) & out["var_type"].isin(["x", "o"])
                    out.loc[out[sel].index[-kwx:], "var_type"] = "wx"
            if fixed_wx > 0:
                out.loc[out.index[-(fixed_wx + 1) : -1], "var_type"] = "wx"
            if spat_diag and slx_lags == 1:
                diag_out = C.regime_spat_diag_out(self, slx_vars)
        if spat_impacts:
            S, imp_names = C.regime_impact_selection(self, slx_lags)
            self.sp_multipliers, text, self.impacts = C.summary_impacts(
                self,
                op,
                spat_impacts,
                slx_lags,
                selection=S,
                names=imp_names,
                **{"logdet": model.logdet, **(impacts_kw or {})},
            )
            diag_out = (diag_out or "") + text
        self.other_top = self._spatial_pr2() + self._ml_top()
        self._summarize(vm=vm, other_end=diag_out, latex=latex)

    def _multi(
        self, y, x, name_x, index, w_i, regi_ids, slx_lags, slx_vars, method_u,
        spat_diag, spat_impacts, names, fit_kw, out_kw,
    ):  # fmt: skip
        """spreg's ``ML_Lag_Regimes_Multi``: one ML lag model per regime."""
        x, name_x, warn = R.check_const_regi(x, name_x, index, self.regimes_set)
        C.set_warn(self, warn)
        name_x = name_x + [C.USER.set_name_yend_sp(names["name_y"])]
        fits = R.separate_ml(
            "lag", w_i, regi_ids, y, x, method=method_u.lower(), tr3="spreg", **fit_kw
        )
        kind = "SPATIAL DURBIN" if slx_lags > 0 else "SPATIAL LAG"
        results, frames = {}, {}
        for r, (est, fit) in fits.items():
            ids = regi_ids[r]
            res = RegimeResult()
            res._set_fit(
                fit,
                est.op,
                y=y[ids],
                x=x[ids],
                method=self.method,
                epsilon=self.epsilon,
                logll=np.float64(fit.logll),
                betas=fit.betas,
                u=fit.u,
                predy=fit.predy,
                predy_e=fit.extra["predy_e"],
                e_pred=fit.extra["e_pred"],
                vm1=fit.vm1,
                vm=fit.vm,
            )
            res.sig2 = res.sig2n
            res.title = (
                f"MAXIMUM LIKELIHOOD {kind} - REGIME {r} (METHOD = {self.method})"
            )
            res.name_ds = names["name_ds"]
            res.name_y = f"{r}_{names['name_y']}"
            res.name_x = [f"{r}_{v}" for v in name_x]
            res.name_w = names["name_w"]
            res.name_regimes = self.name_regimes
            res.k += 1  # rho, for the degrees of freedom and criteria
            res._ml_criteria()
            res.slx_lags, res.slx_vars = slx_lags, slx_vars
            res.w = est.op
            res.rho = res.betas[-1]
            res.other_top = res._spatial_pr2() + res._ml_top()
            res.other_mid = ""
            if slx_lags > 0:
                kx = (len(res.name_x) - 1) // (slx_lags + 1)
                types = ["o"] + ["x"] * kx + ["wx"] * kx * slx_lags + ["rho"]
            else:
                types = ["o"] + ["x"] * (len(res.name_x) - 2) + ["rho"]
            res._set_output(res.name_x, types)
            res.output["regime"], res.output["equation"] = r, r
            frames[r] = res.output
            if spat_diag and slx_lags == 1:
                res.other_mid += res._ml_spat_diag()
            if spat_impacts:
                kw = {"logdet": est.logdet, **(out_kw["impacts_kw"] or {})}
                res.other_mid += res._impacts(
                    spat_impacts, est.op, slx_lags, slx_vars, **kw
                )
            results[r] = res
        self.kr = len(name_x)
        self.name_x_r = name_x
        arrays = ("u", "predy", "predy_e", "e_pred")
        self._stack_regimes(results, regi_ids, arrays, frames)
        self._summarize(vm=out_kw["vm"], other_end=False, latex=out_kw["latex"])
