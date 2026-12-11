r"""Spatial two-stage least squares with regimes (``spreg.twosls_sp_regimes``).

:class:`GM_Lag_Regimes` mirrors ``spreg.GM_Lag_Regimes``: the spatial lag (or
spatial Durbin) model with coefficients by regime, estimated by S2SLS on
:class:`~torchspreg.TSLS_Regimes` (Anselin 1988, 1990).

======================  ==================================================
Option                  Fit
======================  ==================================================
default                 one pooled regression, a global :math:`\rho`
``regime_lag_sep``      a :math:`\rho` per regime with ``W`` restricted to
                        the regime and re-standardized: one fit per regime
                        when every coefficient varies, else one pooled fit
                        on the union of the regime ``W``'s
======================  ==================================================

Every ``W`` product is one operator product: the regime-restricted ``W`` is
the block-diagonal operator of :func:`~torchspreg.regimes.w_regimes_union`, so
:math:`W_r y_r` and :math:`W_r X_r` of all regimes come from one product, and
the separate fits share one pass of segment Grams. ``predy_e`` is one
resolvent solve per regime on its restricted operator. Nothing ``n x n`` is
formed.

Differences from spreg (``spreg_compat=False``, the default):

- those of :class:`~torchspreg.TSLS_Regimes` (Chow test with a global
  exogenous variable, ``utu`` after pooled OGMM);
- with ``regime_lag_sep`` and ``slx_lags > 0``, :math:`W y` and its
  instruments use the regime-restricted ``W`` (spreg's use the full ``W``);
  in all fits the instruments with ``slx_lags = s`` are
  :math:`W_\rho^j [W^s X, q]`, ``j = 1..w_lags``, as
  :func:`~torchspreg.twosls_sp.set_endog`;
- pooled ``regime_lag_sep``: ``rho`` holds every regime's coefficient, the
  impacts use each regime's ``rho`` and ``W`` (global variables average the
  regimes, weighted by size) and ``hard_bound`` applies (spreg keeps the last
  regime's ``rho`` and ignores ``hard_bound``);
- with SLX, the ``wx`` rows of ``output`` and the impacts are located by name
  (spreg miscounts them with ``constant_regi="one"`` or ``slx_vars``);
- with ``slx_vars="all"`` every instrument is named (spreg names three).

``spreg_compat=True`` reproduces all of these. In both modes: spreg's
separate fits with ``w_lags >= 3`` duplicate instruments (singular
:math:`H'H`); here they are :math:`W, \dots, W^{w}`. The common factor test is
skipped when it is undefined (``slx_vars`` a list or unequal counts), where
spreg raises.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import torch
from scipy.stats import chi2

from . import _spreg_compat as C  # noqa: N812
from . import impacts as I  # noqa: N812
from . import regimes as R  # noqa: N812
from ._attrdoc import attributes
from ._config import as_cpu64, to_device
from .error_sp import _check_slx, _dev, _lags
from .models import comfac_test
from .operators import as_operator, spreg_matmat
from .robust import check_robust
from .twosls_regimes import _OGMM_WARN, TSLS_Regimes, _make_design, regime_tsls
from .twosls_sp import set_endog, sp_att

__all__ = ["GM_Lag_Regimes"]

#: spreg helpers this module reimplements: spreg name -> how torchspreg does
#: it. Collected into :data:`torchspreg._spreg_compat.REIMPLEMENTED`.
_REIMPLEMENTED: dict[str, str] = {
    "spreg.twosls_sp_regimes.GM_Lag_Regimes": (
        "torchspreg.twosls_sp_regimes.GM_Lag_Regimes: W y and the instruments by "
        "products with the block-diagonal regime operator; separate fits batched "
        "by regime_tsls (no w_subset per regime, no multiprocessing)"
    ),
    "spreg.twosls_sp_regimes.GM_Lag_Regimes.sp_att_reg": (
        "GM_Lag_Regimes._rho_by_regime: one resolvent solve per regime on its "
        "restricted operator"
    ),
    "spreg.output._summary_impacts (GM_Lag_Regimes)": (
        "GM_Lag_Regimes._pooled_impacts: torchspreg.impacts.spmultiplier on the "
        "operator; spreg's _sp_effects with spreg_compat, else by name and by "
        "regime with regime_lag_sep"
    ),
    "spreg.output._spat_diag_out (GM_Lag_Regimes)": (
        "twosls_sp_regimes._diag_out: AK from W [u, Z] on the (regime) "
        "operator and the common factor test on vm"
    ),
}

_SEP_WARN = "regime_err_sep set to True when regime_lag_sep=True."
_GROUPWISE_WARN = (
    "Groupwise heteroskedasticity is not currently available for this method,\n"
    " so regime_err_sep has been set to False."
)
_HAC_WARN = (
    "Error by regimes is not available for HAC estimation. The error by regimes "
    "has been disabled for this model."
)
_SLX_WARN = "WX is computed using the complete W, i.e. not trimmed by regimes."
_PR2_OMIT = (
    "Spatial Pseudo R-squared: omitted due to rho outside the boundary (-1, 1).\n"
)
_OMIT = (
    "Omitted since spatial autoregressive parameter is outside the boundary (-1, 1).\n"
)


def _ak(op, u, z, varb, sig2n) -> tuple[np.float64, np.float64]:
    """Anselin-Kelejian test (general case) from ``W u`` and ``W Z``."""
    dev, dt = op.device, op.dtype
    uz = np.hstack([u, z])
    with torch.no_grad():
        wuz = as_cpu64(spreg_matmat(op, to_device(torch.from_numpy(uz), dev, dt)))
    uwu = float(u.ravel() @ wuz[:, 0])
    g = u.ravel() @ wuz[:, 1:]
    stat = (uwu / sig2n) ** 2 / (op.s1 + 4.0 * float(g @ varb @ g) / sig2n)
    return np.float64(stat), np.float64(chi2.sf(stat, 1))


def _diag_out(reg, ak, slx_vars) -> str:
    """spreg's ``_spat_diag_out(reg, w, 'yend')``: AK and common factor tests."""
    reg.ak_test = ak
    out = "\nDIAGNOSTICS FOR SPATIAL DEPENDENCE\n"
    out += "TEST                              DF         VALUE           PROB\n"
    out += "%-27s      %2d   %12.3f        %9.4f\n" % (  # noqa: UP031 (spreg's)
        "Anselin-Kelejian Test",
        1,
        *ak,
    )
    o = reg.output
    vt = o["var_type"]
    if (
        (vt == "rho").any()
        and reg.slx_lags == 1
        and not (vt == "yend").any()
        and not isinstance(slx_vars, list)
    ):
        iw = o.index[(vt == "wx") & (o["regime"] != "_Global")].tolist()
        ix = []
        for m in o["regime"].unique():
            ix.extend(o.index[(o["regime"] == m) & (vt == "x")])
        if len(ix) == len(iw):  # spreg raises otherwise
            idx = ix + iw + o.index[vt == "rho"].tolist()
            reg.cfh_test = comfac_test(
                reg.rho, reg.betas[ix], reg.betas[iw], reg.vm[np.ix_(idx, idx)]
            )
            out += "%-27s    %2d   %12.3f        %9.4f\n" % (  # noqa: UP031
                "Common Factor Hypothesis Test",
                len(iw),
                *reg.cfh_test,
            )
    return out


def _impact_table(text, method, names, bdir, bind, btot) -> str:
    text += "Impacts computed using the '" + method + "' method.\n"
    text += "            Variable         Direct        Indirect          Total\n"
    for i, nm in enumerate(names):
        text += f"{nm:>20}   {bdir[i]:12.4f}    {bind[i]:12.4f}    {btot[i]:12.4f}\n"
    return text


def _methods(spat_impacts) -> list[str]:
    m = [spat_impacts] if isinstance(spat_impacts, str) else list(spat_impacts)
    m = [s.lower() for s in m]
    return ["simple", "full", "power"] if "all" in m else m


@attributes(
    (
        "cols2regi constant_regi device dtype k mean_y n name_ds name_gwk name_h "
        "name_q name_regimes name_w name_x name_x_r name_y name_yend name_z regimes "
        "sig2n sig2n_k std_y utu y"
    ),
    options=(
        "h hac_var hth hthi htz kstar other_top pfora1a2 q robust sig2 slx_lags "
        "std_err varb x yend z z_stat zthhthi"
    ),
    warning="warning",
    chow="output_chow",
)
class GM_Lag_Regimes(TSLS_Regimes):  # noqa: N801 (spreg's name)
    r"""Spatial two-stage least squares with regimes (``spreg.GM_Lag_Regimes``).

    A drop-in counterpart of :class:`spreg.GM_Lag_Regimes`: same arguments,
    attributes and summary (see the module notes for the differences).

    Parameters
    ----------
    y : array or pandas object, shape (n, 1)
        Dependent variable.
    x : array or pandas object, shape (n, k)
        Exogenous variables, excluding the constant.
    regimes : list, array or pandas.Series, shape (n,)
        Regime of each observation.
    yend, q : array or pandas object, optional
        Other endogenous variables and their external instruments.
    w : libpysal.graph.Graph, libpysal.weights.W, sparse matrix or WeightsOperator
        Spatial weights.
    w_lags : int
        Orders of ``W`` in the instruments of :math:`W y`.
    slx_lags : int
        Spatial lags of ``x`` (spatial Durbin), from the full ``W``.
    slx_vars : "all" or list of bool
        Columns of ``x`` to lag.
    lag_q : bool
        Also lag ``q`` as instruments.
    robust : {"white", None, "hac", "ogmm"}
        ``"white"`` by default, as spreg's code (its docstring says None).
        ``"hac"`` switches ``regime_err_sep`` off.
    gwk : kernel weights, optional
        For HAC.
    sig2n_k : bool
        ``n - k`` degrees of freedom for ``sig2``.
    spat_diag : bool
        Anselin-Kelejian test: per regime with the regime ``W`` for separate
        fits; on the stacked design with the full ``W`` (the union of the
        regime ``W``'s with ``regime_lag_sep``) for pooled fits.
    spat_impacts : str, list of str or None
        ``"simple"``, ``"full"``, ``"power"`` or ``"all"``.
    constant_regi : {"many", "one"}
        A constant per regime or one global constant.
    cols2regi : "all" or list of bool
        Whether each column of ``x`` then ``yend`` varies by regime.
    regime_lag_sep : bool
        A ``rho`` per regime on the regime-restricted, re-standardized ``W``
        (forces ``regime_err_sep``).
    regime_err_sep : bool
        Reset to False unless ``regime_lag_sep`` (no group-wise
        heteroskedasticity here).
    cores : bool
        Ignored: the regimes are batched.
    vm : bool
        Include the covariance matrix in the summary.
    name_y, name_x, name_yend, name_q : str or list
        Variable names.
    name_regimes, name_w, name_gwk, name_ds : str
        Names of the regimes variable, weights, kernel and data set.
    latex : bool
        LaTeX coefficient tables.
    hard_bound : bool
        Raise if a ``rho`` is outside (-1, 1).
    spreg_compat : bool
        Reproduce spreg (module notes).
    device : str or torch.device, optional
        Device of the n-length work.
    dtype : torch.dtype, optional
        Its floating dtype (float64 by default; float32 on MPS).
    impacts_kw : dict, optional
        Options of :func:`~torchspreg.impacts.spmultiplier` (``how``,
        ``series``, ``probes``, ...); ``draws`` only for separate fits.

    Attributes
    ----------
    betas, vm, u, predy
        Coefficients, covariance, residuals and structural predictions.
    rho : numpy.ndarray
        Global ``rho``, shape (1,); with pooled ``regime_lag_sep``, one per
        regime. Not set when the regimes are fitted separately.
    predy_e, e_pred : numpy.ndarray, shape (n, 1)
        Reduced-form predictions and their errors.
    pr2, pr2_e : float
        Pseudo and spatial pseudo R-squared. Not set when the regimes are
        fitted separately; ``pr2_e`` also not when :math:`|\rho| \ge 1`.
    chow : Chow
        Chow test.
    ak_test, cfh_test : tuple of float
        Anselin-Kelejian and common factor tests; per regime in ``multi``.
        Only for some combinations of options, as in spreg.
    sp_multipliers : dict
        Multipliers by impacts method. Only for some combinations of options,
        as in spreg.
    multi : dict
        Per-regime fits, each with ``rho``, ``w``, ``ak_test``, ``predy_e``,
        ``sp_multipliers``, ... Only when the regimes are fitted separately.
    regime_lag_sep, regime_err_sep, regimes_set, kr, kf, kryd, nr
        As in spreg.
    summary, output
        spreg-formatted summary and coefficient table.
    title : str
        Model title. Not set when the regimes are fitted separately.
    torch_fit : RegimeTSLSFit
        The torch result.

    Examples
    --------
    >>> import geopandas as gpd, libpysal
    >>> from libpysal.graph import Graph
    >>> gdf = gpd.read_file(libpysal.examples.get_path("columbus.shp"))
    >>> w = Graph.build_contiguity(gdf, rook=False).transform("r")
    >>> reg = GM_Lag_Regimes(gdf[["HOVAL"]], gdf[["INC", "CRIME"]],
    ...                      gdf["NSA"].tolist(), w=w)
    >>> reg.name_z[-1], round(float(reg.rho[0]), 4)
    ('_Global_W_HOVAL', 0.0262)

    A ``rho`` per regime (one fit per regime):

    >>> sep = GM_Lag_Regimes(gdf[["HOVAL"]], gdf[["INC", "CRIME"]],
    ...                      gdf["NSA"].tolist(), w=w, regime_lag_sep=True)
    >>> [round(float(sep.multi[r].rho[0]), 4) for r in sep.regimes_set]
    [-0.067, 0.3941]
    """

    def __init__(
        self,
        y,
        x,
        regimes,
        yend=None,
        q=None,
        w=None,
        w_lags=1,
        slx_lags=0,
        slx_vars="all",
        lag_q=True,
        robust="white",
        gwk=None,
        sig2n_k=False,
        spat_diag=True,
        spat_impacts="simple",
        constant_regi="many",
        cols2regi="all",
        regime_lag_sep=False,
        regime_err_sep=False,
        cores=False,  # noqa: ARG002
        vm=False,
        name_y=None,
        name_x=None,
        name_yend=None,
        name_q=None,
        name_regimes=None,
        name_w=None,
        name_gwk=None,
        name_ds=None,
        latex=False,
        hard_bound=False,
        spreg_compat=False,
        device=None,
        dtype=None,
        impacts_kw=None,
    ):
        U = C.USER  # noqa: N806
        compat = self._compat = bool(spreg_compat)
        n = U.check_arrays(y, x)
        y, name_y = U.check_y(y, n, name_y)
        yend, q, name_yend, name_q = U.check_endog([yend, q], [name_yend, name_q])
        if w is None:
            raise ValueError("A weights matrix w must be provided for this model.")
        op = as_operator(w, n=n, device=device, dtype=dtype)
        device, dtype = op.device, op.dtype
        check_robust(robust, gwk, n, device, dtype)
        robust = robust.lower() if robust else robust
        if regime_lag_sep and not regime_err_sep:
            C.set_warn(self, _SEP_WARN)
            regime_err_sep = True
        if regime_err_sep and not regime_lag_sep:
            C.set_warn(self, _GROUPWISE_WARN)
            regime_err_sep = False
        if robust == "hac" and regime_err_sep:
            C.set_warn(self, _HAC_WARN)
            regime_err_sep = False
        spat_diag, warn = U.check_spat_diag(
            spat_diag=spat_diag, w=w, robust=robust, slx_lags=slx_lags
        )
        C.set_warn(self, warn)
        x_constant, name_x, warn = U.check_constant(x, name_x, just_rem=True)
        C.set_warn(self, warn)
        name_x = U.set_name_x(name_x, x_constant, constant=True)
        name_y = U.set_name_y(name_y)
        name_yend = U.set_name_yend(name_yend, yend)
        name_q = U.set_name_q(name_q, q)
        regimes, name_regimes = R.check_reg_list(regimes, name_regimes, n)
        self.name_regimes = U.set_name_ds(name_regimes)
        self.constant_regi = constant_regi
        if isinstance(slx_vars, str):
            slx_vars = slx_vars.lower()
        mask = _check_slx(slx_lags, slx_vars, x_constant.shape[1])

        with torch.no_grad():
            t = dict(
                y=_dev(y, op),
                x=_dev(x_constant, op),
                yend=None if yend is None else _dev(yend, op),
                q=None if q is None else _dev(q, op),
            )
        endog = None  # spreg's [yend, W y] and [q, instruments] from the full W
        name_slx = []
        base = t["x"]  # what the instruments lag
        kstar = 0 if yend is None else yend.shape[1]
        if slx_lags > 0:
            with torch.no_grad():
                if compat:
                    *endog, wx = set_endog(
                        op, t["y"], t["x"], t["yend"], t["q"], w_lags, lag_q,
                        slx_lags, slx_vars, spreg_compat=True,
                    )  # fmt: skip
                else:
                    lags = _lags(op, t["x"], slx_lags)
                    base, wx = lags[-1], torch.cat(lags, 1)
                    if mask is not None:
                        keep = np.tile(np.asarray(mask, bool), slx_lags)
                        wx = wx[:, torch.as_tensor(keep, device=wx.device)]
            C.set_warn(self, _SLX_WARN)
            x_constant = np.hstack([x_constant, as_cpu64(wx)])
            name_slx = U.set_name_spatial_lags(name_x, slx_lags, slx_vars=slx_vars)
            it = iter(name_slx)
            flags = mask if mask is not None else ("all" if compat else name_x)
            # spreg zips with the string "all": three names at most
            pairs = zip(name_x, flags, strict=False)
            name_q_temp = [next(it) if k else nm for nm, k in pairs]
            name_q.extend(
                U.set_name_q_sp(name_q_temp, w_lags, name_q, lag_q, force_all=True)
            )
            name_x = name_x + name_slx
            # spreg checks the list against [yend, W y]; 'all' drops W y
            ye = np.empty((1, kstar + 1)) if compat else yend
            c2r = R.check_cols2regi(constant_regi, cols2regi, x_constant, ye, False)
            if compat and cols2regi == "all":
                c2r = c2r[:-1]
        else:
            name_q.extend(
                U.set_name_q_sp(name_x, w_lags, name_q, lag_q, force_all=True)
            )
            c2r = R.check_cols2regi(constant_regi, cols2regi, x_constant, yend, False)
        self.n = n
        self.cols2regi = c2r
        self.regimes_set, index = R.regime_index(regimes)
        self.regimes = regimes
        R.check_regimes(self.regimes_set, n, x_constant.shape[1])
        self.regime_err_sep, self.regime_lag_sep = regime_err_sep, regime_lag_sep
        w_i = None
        if regime_lag_sep:
            c2r += [True]
            w_i, _, warn = R.w_regimes(
                op, regimes, self.regimes_set,
                transform=R._spreg_transform(w, op, True), min_n=len(c2r) + 1,
            )  # fmt: skip
            C.set_warn(self, warn)
        else:
            c2r += [False]
        args = dict(
            y=y, x_constant=x_constant, t=t, base=base, endog=endog, op=op,
            w_i=w_i, index=index, w_lags=w_lags, lag_q=lag_q, slx_lags=slx_lags,
            slx_vars=slx_vars, robust=robust, sig2n_k=sig2n_k, spat_diag=spat_diag,
            spat_impacts=spat_impacts, vm=vm, latex=latex, hard_bound=hard_bound,
            impacts_kw=dict(impacts_kw or {}), name_y=name_y, name_x=name_x,
            name_yend=name_yend, name_q=name_q, name_w=name_w, name_gwk=name_gwk,
            name_ds=name_ds, gwk=gwk, name_slx=name_slx, w=w,
        )  # fmt: skip
        if regime_err_sep and set(c2r) == {True} and constant_regi == "many":
            self._fit_multi(**args)
        else:
            self._fit_pooled(c2r, regime_err_sep, name_regimes, **args)

    # -- instruments -------------------------------------------------------------
    @staticmethod
    def _endog(op_lag, t, x, endog, w_lags, lag_q, slx_lags):
        """``[yend, W y]`` and the instruments; spreg's from the full W if given."""
        if endog is not None and slx_lags > 0:
            return endog
        with torch.no_grad():
            yend2, q2, _ = set_endog(
                op_lag, t["y"], x, t["yend"], t["q"], w_lags, lag_q
            )
        return yend2, q2

    # -- one pooled regression ---------------------------------------------------
    def _fit_pooled(self, c2r, regime_err_sep, name_regimes, **a) -> None:
        op, w_i, compat = a["op"], a["w_i"], self._compat
        lag_sep = w_i is not None
        op_lag = _union(a["w"], op, w_i, self.regimes_set) if lag_sep else op
        yend2, q2 = self._endog(
            op_lag, a["t"], a["base"], a["endog"], a["w_lags"], a["lag_q"],
            a["slx_lags"],
        )  # fmt: skip
        name_yend = a["name_yend"] + [C.USER.set_name_yend_sp(a["name_y"])]
        TSLS_Regimes.__init__(
            self, y=a["y"], x=a["x_constant"], yend=as_cpu64(yend2), q=as_cpu64(q2),
            regimes=self.regimes, w=op_lag, robust=a["robust"], gwk=a["gwk"],
            sig2n_k=a["sig2n_k"], spat_diag=a["spat_diag"], vm=a["vm"],
            constant_regi=self.constant_regi, cols2regi=c2r,
            regime_err_sep=regime_err_sep, name_y=a["name_y"], name_x=a["name_x"],
            name_yend=name_yend, name_q=a["name_q"], name_regimes=name_regimes,
            name_w=a["name_w"], name_gwk=a["name_gwk"], name_ds=a["name_ds"],
            summ=False, spreg_compat=compat, device=op.device, dtype=op.dtype,
        )  # fmt: skip
        wy = yend2[:, -1:]
        design = self.torch_fit.design
        jy = design.p - 1  # base column of W y
        cols = design.cols
        if lag_sep:
            pos = [
                int(np.flatnonzero((cols[:, 0] == jy) & (cols[:, 1] == k))[0])
                for k in range(design.nr)
            ]
            self._rho_by_regime(pos, w_i, wy, a["hard_bound"])
        else:
            self.rho = self.betas[-1]
            self.output.iat[-1, self.output.columns.get_loc("var_type")] = "rho"
            self.predy_e, self.e_pred, warn = sp_att(
                op, self.y, self.predy, wy, self.rho, hard_bound=a["hard_bound"]
            )
            C.set_warn(self, warn)
        self.regime_lag_sep = lag_sep
        self.title = "SPATIAL " + self.title
        slx_lags = a["slx_lags"]
        if slx_lags > 0:
            self._label_wx(a["name_slx"], slx_lags)
            self.title = " SPATIAL 2SLS WITH SLX (SPATIAL DURBIN MODEL) - REGIMES"
        top = self._pr2_e(lag_sep and not compat)
        self.other_top = top + getattr(self, "other_top", "")
        self.slx_lags = slx_lags
        diag_out = None
        if a["spat_diag"]:
            ak = self.torch_fit.ak_test(op_lag, self.utu)
            diag_out = _diag_out(self, ak, a["slx_vars"])
        if a["spat_impacts"]:
            if lag_sep and not compat:
                ops = [w_i[r] for r in self.regimes_set]
                rhos = np.asarray(self.rho, np.float64)
            else:
                ops, rhos = [op_lag], np.asarray(self.rho, np.float64).ravel()[:1]
            text = self._pooled_impacts(a["spat_impacts"], ops, rhos, a["impacts_kw"])
            diag_out = text if diag_out is None else diag_out + text
        self._summarize(
            vm=a["vm"], robust=a["robust"], other_end=diag_out, latex=a["latex"]
        )

    def _rho_by_regime(self, pos, w_i, wy, hard_bound) -> None:
        """Per-regime ``rho`` and ``predy_e`` (spreg's ``sp_att_reg``)."""
        self.predy_e = np.zeros((self.n, 1))
        self.e_pred = np.zeros((self.n, 1))
        ids_all = R._regime_ids(self.torch_fit.design.index, len(self.regimes_set))
        warns = []
        for k, r in enumerate(self.regimes_set):
            ids = ids_all[k]
            rho = self.betas[pos[k]]
            sel = torch.as_tensor(ids, device=wy.device)
            pe, ep, warn = sp_att(
                w_i[r], self.y[ids], self.predy[ids], wy[sel], rho,
                hard_bound=hard_bound and not self._compat,
            )  # fmt: skip
            self.predy_e[ids], self.e_pred[ids] = pe, ep
            warns.append(warn)
        if self._compat:
            self.rho = rho  # spreg keeps the last regime's
        else:
            self.rho = self.betas[pos].ravel()
            for warn in dict.fromkeys(wn for wn in warns if wn):
                C.set_warn(self, warn)

    def _label_wx(self, name_slx, slx_lags) -> None:
        """Mark the SLX rows of ``output`` as ``wx``."""
        o = self.output
        if self._compat:  # spreg's count per regime
            for m in self.regimes_set:
                r_out = o[(o["regime"] == str(m)) & (o["var_type"].isin(["x", "o"]))]
                wx_index = r_out.index[
                    -((len(r_out) - 1) // (slx_lags + 1)) * slx_lags :
                ]
                o.loc[wx_index, "var_type"] = "wx"
            return
        lagged = set(name_slx)
        for i, (nm, rg) in enumerate(zip(o["var_names"], o["regime"], strict=True)):
            if o.at[i, "var_type"] == "x" and nm[len(str(rg)) + 1 :] in lagged:
                o.at[i, "var_type"] = "wx"

    def _pr2_e(self, by_regime: bool) -> str:
        """Spatial pseudo R-squared line (spreg's ``_spat_pseudo_r2``)."""
        if not by_regime:
            return C._spat_pseudo_r2(self)
        if np.all(np.abs(self.rho) < 1):
            from ._output import pr2_spatial

            self.pr2_e = pr2_spatial(self)
            return f"{'Spatial Pseudo R-squared':<20s}:  {self.pr2_e:5.4f}\n"
        return _PR2_OMIT

    def _pooled_impacts(self, spat_impacts, ops, rhos, kw) -> str:
        """spreg's ``_summary_impacts(..., regimes=True)``; sets ``sp_multipliers``."""
        if kw.pop("draws", 0):
            raise ValueError("impacts draws are not available for pooled regimes")
        if kw.pop("durbin", "spreg") != "spreg":
            raise ValueError("pooled regimes impacts use durbin='spreg'")
        kw.setdefault("_backend_cache", {})
        o, slx_lags = self.output, self.slx_lags
        text = f"\nSPATIAL {'DURBIN' if slx_lags else 'LAG'} MODEL IMPACTS\n"
        if np.any(np.abs(rhos) >= 1):
            self.sp_multipliers = None
            return text + _OMIT
        variables = o[o["var_type"] == "x"]
        variables = variables[~variables["var_names"].str.endswith("_CONSTANT")]
        names = variables["var_names"].tolist()
        by_regime = len(ops) > 1
        if by_regime:
            caches = [{} for _ in ops]
            kw.pop("_backend_cache")
            beta, theta = self._effects_by_name(variables.index, slx_lags)
            regi = variables["regime"].astype(str).to_numpy()
            tags = [str(r) for r in self.regimes_set]
            counts = np.array([op.n for op in ops], np.float64)
        self.sp_multipliers = {}
        for m in _methods(spat_impacts):
            if m not in I.METHODS:
                text += "Method '" + m + "' not supported for spatial impacts.\n"
                m = "simple"  # noqa: PLW2901
            if not by_regime:
                mult = I.spmultiplier(ops[0], float(rhos[0]), m, **kw)
                text += mult.warn
                self.sp_multipliers[m] = _types(m, mult.adi, mult.aii, mult.ati)
                if self._compat:
                    spmult = dict(adi=mult.adi, aii=mult.aii, ati=mult.ati)
                    eff = C._sp_effects(self, variables, spmult, slx_lags, "All")
                    btot, bdir, bind = (np.asarray(e, np.float64).ravel() for e in eff)
                else:
                    beta, theta = self._effects_by_name(variables.index, slx_lags)
                    bdir, bind, btot = _effects(mult, beta, theta)
                text = _impact_table(text, m, names, bdir, bind, btot)
                continue
            bdir, bind, btot = (np.zeros(len(names)) for _ in range(3))
            mults, warns = {}, []
            for k, op in enumerate(ops):
                mult = I.spmultiplier(
                    op, float(rhos[k]), m, _backend_cache=caches[k], **kw
                )
                warns.append(mult.warn)
                mults[self.regimes_set[k]] = _types(m, mult.adi, mult.aii, mult.ati)
                d, i, tt = _effects(mult, beta, theta)
                own = regi == tags[k]
                glob = regi == "_Global"
                share = counts[k] / counts.sum()
                for arr, e in ((bdir, d), (bind, i), (btot, tt)):
                    arr[own] = e[own]
                    arr[glob] += share * e[glob]
            text += "".join(dict.fromkeys(warns))
            self.sp_multipliers[m] = mults
            text = _impact_table(text, m, names, bdir, bind, btot)
        return text

    def _effects_by_name(self, index, slx_lags):
        """``beta`` of the impact variables and ``theta`` of their lags, by name."""
        o = self.output
        names = o["var_names"].tolist()
        pos = {nm: i for i, nm in enumerate(names)}
        b = np.asarray(self.betas, np.float64).ravel()
        beta = b[np.asarray(index)]
        theta = np.zeros((slx_lags, len(index)))
        for c, i in enumerate(index):
            prefix = str(o.at[i, "regime"]) + "_"
            nm = names[i]
            base = nm[len(prefix) :] if nm.startswith(prefix) else nm
            for j in range(slx_lags):
                lag = prefix + ("W_" if j == 0 else f"W{j + 1}_") + base
                if lag in pos:
                    theta[j, c] = b[pos[lag]]
        return beta, theta

    # -- one regression per regime ---------------------------------------------
    def _fit_multi(self, **a) -> None:
        op, w_i, compat = a["op"], a["w_i"], self._compat
        U = C.USER  # noqa: N806
        self.y = y = a["y"]
        self.name_ds = U.set_name_ds(a["name_ds"])
        name_yend = a["name_yend"] + [U.set_name_yend_sp(a["name_y"])]
        self.name_w = C.name_w(a["name_w"], w_i)
        self.name_gwk = C.name_w(a["name_gwk"], a["gwk"])
        index, tags = a["index"], self.regimes_set
        Xc, name_x, warn = R.check_const_regi(a["x_constant"], a["name_x"], index, tags)
        C.set_warn(self, warn)
        op_u = _union(a["w"], op, w_i, tags)
        slx_lags = a["slx_lags"]
        if slx_lags == 0:
            with torch.no_grad():
                base = _dev(Xc[:, 1:], op)
        else:
            base = a["base"]
        yend2, q2 = self._endog(
            op_u, a["t"], base, a["endog"] if compat else None, a["w_lags"],
            a["lag_q"], slx_lags,
        )  # fmt: skip
        Y2, Q2 = as_cpu64(yend2), as_cpu64(q2)
        design = _make_design(
            index, tags, Xc.shape[1] - 1, "many", "all", name_x[1:], Y2.shape[1], None
        )
        robust = a["robust"]
        fit = regime_tsls(
            y, Xc[:, 1:], Y2, Q2, design, regime_err_sep=True, robust=robust,
            sig2n_k=a["sig2n_k"], device=op.device, dtype=op.dtype,
        )  # fmt: skip
        nr = len(tags)
        self.kryd, self.kr, self.kf, self.nr = 0, Xc.shape[1] + Y2.shape[1], 0, nr
        self.k = self.kr * nr
        self.name_x_r = name_x + name_yend
        self.vm, self.betas, self.u, self.predy = fit.vm, fit.betas, fit.u, fit.predy
        self.predy_e, self.e_pred = np.zeros((self.n, 1)), np.zeros((self.n, 1))
        self.name_y, self.name_x, self.name_yend = [], [], []
        self.name_q, self.name_z, self.name_h = [], [], []
        frames, self.multi = [], {}
        kw = a["impacts_kw"]
        title = (
            "SPATIAL 2SLS WITH SLX (SPATIAL DURBIN MODEL) - REGIME %s"
            if slx_lags
            else "SPATIAL TWO STAGE LEAST SQUARES ESTIMATION - REGIME %s"
        )
        for tag in tags:
            r = fit.multi[tag]
            m = self._regime_model(
                r, tag, None, robust, slx_lags, a["sig2n_k"], (y, Xc, Y2, Q2),
                (a["name_y"], name_x, name_yend, a["name_q"]),
            )  # fmt: skip
            m.title = title % tag
            m.rho = m.betas[-1]
            m.slx_lags = slx_lags
            ids = r.ids
            m.predy_e, m.e_pred, warn = sp_att(
                w_i[tag], m.y, m.predy, Y2[ids, -1:], m.rho, hard_bound=a["hard_bound"]
            )
            C.set_warn(m, warn)
            m.w = w_i[tag]
            self.predy_e[ids], self.e_pred[ids] = m.predy_e, m.e_pred
            self.name_y += m.name_y  # spreg's += on a string
            self.name_x += m.name_x
            self.name_yend += m.name_yend
            self.name_q += m.name_q
            self.name_z += m.name_z
            self.name_h += m.name_h
            if tag == tags[0]:
                self.hac_var = np.zeros((self.n, m.h.shape[1]))
            self.hac_var[ids] = m.h
            m.other_top = getattr(self, "other_top", "") + C._spat_pseudo_r2(m)
            m.other_mid = ""
            lagged = {f"{tag}_{nm}" for nm in a["name_slx"]}
            types = (
                ["o"]
                + ["wx" if nm in lagged else "x" for nm in m.name_x[1:]]
                + ["yend"] * (len(m.name_yend) - 1)
                + ["rho"]
            )
            m.output = pd.DataFrame(
                {
                    "var_names": m.name_x + m.name_yend,
                    "var_type": types,
                    "regime": tag,
                    "equation": tag,
                }
            )
            frames.append(m.output)
            if a["spat_diag"]:
                ak = _ak(m.w, m.u, m.z, m.varb, m.sig2n)
                m.other_mid += _diag_out(m, ak, a["slx_vars"])
            if a["spat_impacts"]:
                sel = a["slx_vars"] if isinstance(a["slx_vars"], list) else "All"
                mult, text, m.impacts = C.summary_impacts(
                    m, m.w, a["spat_impacts"], slx_lags, sel, **dict(kw)
                )
                m.sp_multipliers = mult and {k: _types(k, *v) for k, v in mult.items()}
                m.other_mid += text
            self.multi[tag] = m
        empty = pd.DataFrame(columns=["var_names", "var_type", "regime", "equation"])
        with warnings.catch_warnings():  # spreg concatenates onto an empty frame
            warnings.simplefilter("ignore", FutureWarning)
            self.output = pd.concat([empty, *frames], ignore_index=True)
        if robust == "ogmm":
            C.set_warn(self, _OGMM_WARN)
        self.chow = R.Chow(self)
        self.torch_fit, self.device, self.dtype = fit, fit.device, fit.dtype
        self._summarize(vm=a["vm"], robust=robust, other_end=False, latex=a["latex"])


def _types(method, adi, aii, ati):
    """spreg's multiplier types (``adi`` of 'full' is a NumPy scalar)."""
    return (np.float64(adi) if method == "full" else float(adi), float(aii), float(ati))


def _union(w, op, w_i, tags):
    """The union of the regime W's with the transform of the input ``w``."""
    return R.w_regimes_union(w, w_i, tags).to(op.device, op.dtype)


def _effects(mult, beta, theta):
    """Direct, indirect and total effects (spreg's convention)."""
    bdir = mult.adi * beta
    if theta.shape[0]:
        btot = mult.ati * (beta + theta.sum(0))
        return bdir, btot - bdir, btot
    return bdir, mult.aii * beta, mult.ati * beta
