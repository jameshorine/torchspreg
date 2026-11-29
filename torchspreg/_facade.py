"""Shared base of the spreg-compatible facades.

:class:`SpregFacade` carries everything a facade shares with spreg: input
checks, names, weights, result attributes, the ``output`` DataFrame, pseudo
R-squared, warnings and the printed summary. An estimator writes only its fit::

    class ML_Lag(SpregFacade):
        def __init__(self, y, x, w, ..., name_y=None, name_x=None, ...):
            y, x, _, _ = self._check_data(y, x, name_y=name_y, name_x=name_x)
            op = self._set_weights(w, name_w, device=device, dtype=dtype)
            X, x, _ = self._slx(op, x, slx_lags, slx_vars)  # optional W^j X
            fit = SpatialLag(op, ...).fit(y, X)            # the estimator
            self._set_fit(fit, op, y=y, x=x, betas=fit.betas, u=fit.u, ...)
            self.name_x.append(...)                        # model-specific names
            self._set_output(self.name_x, ["o", "x", ..., "rho"])
            self.other_top = self._spatial_pr2() + self._ml_top()
            self._summarize(vm=vm, latex=latex)

Everything is host side: the n-length results come back to NumPy float64 once
(in the fit), and the weights enter only through
:func:`~torchspreg.operators.as_operator`, so nothing ``n x n`` is formed.

Reuse of spreg helpers
----------------------
==========================================  ================================
spreg helper                                torchspreg
==========================================  ================================
``spreg.output.output``                     reused (``quiet_output``)
``out_part_top`` / ``_middle`` / ``_end``   reused (through ``output``)
``_nonspat_top``, ``_spat_pseudo_r2``       reused
``_summary_impacts``                        reimplemented (``_impacts``)
``spmultiplier``, ``_sp_effects``           reimplemented (:mod:`torchspreg.impacts`)
``user_output.check_*``, ``set_name_*``     reused
``user_output.check_weights``               reimplemented (``as_operator``)
``flex_wx``, ``utils.get_lags``             reimplemented (``_slx``, ``spatial_lags``)
``diagnostics_sp.comfac_test``              reimplemented (``_ml_spat_diag``)
``utils.RegressionPropsY`` / ``VM``         reused (base classes)
``utils.RegressionProps_basic``             reimplemented (``_set_fit``)
``utils.set_warn``                          reused
``diagnostics_tsls.pr2_aspatial``           reused (``pr2``, in the summary)
``diagnostics_tsls.pr2_spatial``            reused (``pr2_e``)
``diagnostics.akaike`` / ``schwarz``        reused
``_summary_dwh``                            reused (TSLS)
``_spat_diag_out`` ('yend')                 reimplemented (``twosls._ak_summary``)
==========================================  ================================

The full list with the parameters torchspreg passes is
``torchspreg._spreg_compat.REUSED``; a change there fails
``test_facade.py::test_spreg_helper_drift``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from . import _spreg_compat as C  # noqa: N812
from ._config import as_cpu64, to_device
from .models import spatial_lags
from .operators import WeightsOperator, as_operator

__all__ = ["RegimeResult", "SpregFacade"]

#: spreg helpers this module reimplements: spreg name -> how torchspreg does
#: it. Collected into :data:`torchspreg._spreg_compat.REIMPLEMENTED`.
_REIMPLEMENTED: dict[str, str] = {
    "spreg.utils.RegressionProps_basic": (
        "SpregFacade._set_fit: arrays come back from the torch fit"
    ),
}


class SpregFacade(C.RegressionPropsY, C.RegressionPropsVM):
    """Base class of the spreg-compatible estimators.

    Subclasses call the helpers below in order: :meth:`_check_data`,
    :meth:`_set_weights`, their own fit, :meth:`_set_fit`, :meth:`_set_output`
    and :meth:`_summarize`. ``mean_y``, ``std_y``, ``utu``, ``sig2n``,
    ``sig2n_k`` and ``vm`` are spreg's cached properties.

    Attributes
    ----------
    y : ndarray, shape (n, 1)
        Dependent variable.
    x : ndarray, shape (n, k)
        Exogenous variables including the constant.
    n, k : int
        Number of observations and of variables.
    name_y, name_x, name_ds, name_w : str or list of str
        Names used in the summary.
    output : pandas.DataFrame
        Coefficient table (``var_names``, ``coefficients``, ``std_err``,
        ``zt_stat``, ``prob``).
    summary : str
        spreg-formatted summary.
    warning : str
        Accumulated input warnings (only set when there is one).
    device, dtype
        Torch device and dtype the fit ran on.
    torch_fit : object
        The underlying torchspreg result.
    """

    title: str

    # -- inputs ----------------------------------------------------------------
    def _check_data(
        self,
        y,
        x,
        yend=None,
        q=None,
        *,
        name_y=None,
        name_x=None,
        name_yend=None,
        name_q=None,
        name_ds=None,
    ):
        """Run spreg's input checks and set the variable names.

        Parameters
        ----------
        y : array or pandas object, shape (n, 1) or (n,)
        x : array or pandas object, shape (n, k)
            Exogenous variables without the constant; constant columns are
            dropped with a warning and a constant is prepended.
        yend, q : array or pandas object, optional
            Endogenous variables and external instruments.
        name_y, name_x, name_yend, name_q, name_ds : str or list, optional
            User names; pandas inputs supply their column names.

        Returns
        -------
        y, x, yend, q : ndarray or None
            ``x`` includes the constant.
        """
        self.n = n = C.USER.check_arrays(y, x, yend, q)
        y, name_y = C.USER.check_y(y, n, name_y)
        yend, q, name_yend, name_q = C.USER.check_endog([yend, q], [name_yend, name_q])
        x, name_x, warn = C.USER.check_constant(x, name_x)
        C.set_warn(self, warn)
        self.name_ds = C.USER.set_name_ds(name_ds)
        self.name_y = C.USER.set_name_y(name_y)
        self.name_x = C.USER.set_name_x(name_x, x)
        # only models with endogenous variables have these (they change the summary)
        if yend is not None:
            self.name_yend = C.USER.set_name_yend(name_yend, yend)
        if q is not None:
            self.name_q = C.USER.set_name_q(name_q, q)
            self.name_h = C.USER.set_name_h(self.name_x, self.name_q)
        return y, x, yend, q

    def _set_weights(
        self, w, name_w=None, *, n=None, device=None, dtype=None, required=True
    ) -> WeightsOperator | None:
        """Wrap the weights as an operator (never densified) and name them.

        Parameters
        ----------
        w : Graph, W, sparse matrix, WeightsOperator or None
            Spatial weights.
        name_w : str, optional
            Name for the summary (``"unknown"`` by default).
        n : int, optional
            Number of observations (``self.n`` from :meth:`_check_data` by
            default).
        device, dtype
            Device and dtype of the operator.
        required : bool
            Raise if ``w`` is None.

        Returns
        -------
        WeightsOperator or None
        """
        self.name_w = C.name_w(name_w, w)
        if w is None:
            if required:
                raise ValueError("A weights matrix w must be provided for this model.")
            return None
        n = getattr(self, "n", None) if n is None else n
        return as_operator(w, n=n, device=device, dtype=dtype)

    def _slx(self, op, x, slx_lags=0, slx_vars="All"):
        """Append the spatial lags of ``x`` (spreg's ``flex_wx``) on the device.

        Sets ``slx_lags`` and ``slx_vars`` and extends ``name_x`` with
        ``W_x``, ``W2_x``, ... (:func:`torchspreg.spatial_lags`); nothing
        ``n x n`` is formed.

        Parameters
        ----------
        op : WeightsOperator
            Spatial weights.
        x : ndarray, shape (n, k)
            Regressors including the constant (from :meth:`_check_data`).
        slx_lags : int
            Number of lag orders (0 for none).
        slx_vars : "All" or list of bool
            Columns of ``x`` (without the constant) to lag.

        Returns
        -------
        X : torch.Tensor or ndarray
            Regressors for the fit, on ``op.device`` when lags are added.
        x : ndarray, shape (n, k + k_lagged * slx_lags)
            spreg's ``x``: the original columns exact, then their lags.
        k_lagged : int
            Number of lagged variables per order (0 without lags).
        """
        self.slx_lags, self.slx_vars = slx_lags, slx_vars
        if not slx_lags:
            return x, x, 0
        X, x, self.name_x, k_lagged = C.flex_wx(op, x, self.name_x, slx_lags, slx_vars)
        return X, x, k_lagged

    # -- results ---------------------------------------------------------------
    def _set_fit(self, fit, op=None, **attrs) -> None:
        """Store the result arrays (spreg's ``RegressionProps_basic``).

        Parameters
        ----------
        fit : object
            The torchspreg result, kept as ``torch_fit``.
        op : WeightsOperator, optional
            Operator the fit ran on (sets ``device`` and ``dtype``).
        **attrs
            Attributes to set (``y``, ``x``, ``betas``, ``u``, ``predy``,
            ``sig2``, ``vm``, ...). ``n`` and ``k`` follow ``x`` unless given.
        """
        if "x" in attrs:
            self.n, self.k = attrs["x"].shape
        for key, val in attrs.items():
            setattr(self, key, val)
        self.torch_fit = fit
        if op is not None:
            self.device, self.dtype = op.device, op.dtype

    def _set_output(self, var_names, var_types) -> None:
        """Start spreg's ``output`` table (one equation, no regimes).

        Parameters
        ----------
        var_names : list of str
            Coefficient names in the order of ``betas``.
        var_types : list of str
            spreg's variable types (``"o"`` constant, ``"x"``, ``"yend"``,
            ``"rho"``, ``"lambda"``, ...), one per name.
        """
        self.output = pd.DataFrame(list(var_names), columns=["var_names"])
        self.output["var_type"] = var_types
        self.output["regime"], self.output["equation"] = (0, 0)

    def _ml_criteria(self) -> None:
        """Set ``aic`` and ``schwarz`` from ``logll``, ``n`` and ``k``."""
        self.aic = C.DIAG.akaike(reg=self)
        self.schwarz = C.DIAG.schwarz(reg=self)

    def _ml_top(self) -> str:
        """Log likelihood, sigma^2 and information criteria (summary top)."""
        return C._nonspat_top(self, ml=True)

    def _spatial_pr2(self) -> str:
        """Set ``pr2_e`` from ``predy_e`` (needs ``rho``); return its line."""
        return C._spat_pseudo_r2(self)

    def _ml_spat_diag(self) -> str:
        """spreg's ML spatial-dependence block; sets ``cfh_test`` as spreg.

        The common factor test is reported for ``slx_lags == 1`` and
        ``slx_vars="All"`` (:func:`torchspreg.comfac_test` on ``vm``).
        Needs ``rho``, ``betas``, ``vm`` and the ``output`` table.
        """
        return C.spat_diag_out(self)

    def _impacts(
        self, spat_impacts, op=None, slx_lags=0, slx_vars="All", **kw
    ) -> str | None:
        """Set ``sp_multipliers`` and ``impacts``; return the summary block.

        The multipliers are matrix-free (:mod:`torchspreg.impacts`): the
        weights stay an operator, and ``'full'`` and ``'power'`` come from
        eigenvalues (small ``n``) or trace moments, never a dense inverse.

        Parameters
        ----------
        spat_impacts : str, list of str or None
            spreg's ``spat_impacts``: ``"simple"``, ``"full"``, ``"power"``,
            ``"all"`` or a list of them.
        op : WeightsOperator
            Weights the model was fitted with (required with impacts).
        slx_lags : int
            Number of SLX lags (spatial Durbin impacts when positive).
        slx_vars : "All" or list of bool
            Variables with SLX lags.
        **kw
            Passed to :func:`torchspreg.impacts.spatial_impacts` (``durbin``,
            ``draws``, ``series``, ``how``, ``logdet``, ...).

        Returns
        -------
        str or None
            The impacts block for ``other_end``, or None without impacts.
        """
        if not spat_impacts:
            return None
        if op is None:
            raise ValueError("impacts need the weights operator op")
        self.sp_multipliers, out, self.impacts = C.summary_impacts(
            self, op, spat_impacts, slx_lags, slx_vars, **kw
        )
        return out

    def _summarize(self, vm=False, robust=False, other_end=None, latex=False) -> None:
        """Build ``summary`` and fill ``output`` (also sets ``pr2``, ``z_stat``).

        spreg's ``output`` branches on the class name (``"OLS"`` in it gives
        t statistics and R-squared, any other name z statistics and pseudo
        R-squared), so a facade keeps its spreg counterpart's class name.

        Parameters
        ----------
        vm : bool
            Append the coefficient variance matrix.
        robust : str or bool
            spreg's ``robust`` label for the standard errors.
        other_end : str, optional
            Text appended at the end (diagnostics, impacts).
        latex : bool
            Format the coefficient table for LaTeX.
        """
        C.quiet_output(reg=self, vm=vm, robust=robust, other_end=other_end, latex=latex)

    # -- regimes -----------------------------------------------------------------
    def _regimes_slx(self, op, x, name_x, slx_lags, slx_vars):
        """spreg's ``flex_wx(..., constant=False)`` in a regimes model.

        ``x`` has no constant; the lags use the full weights, with spreg's
        warning. Returns ``x`` with the lags appended (float64) and the names.
        """
        if not slx_lags:
            return x, name_x
        sel = slx_vars if isinstance(slx_vars, list) else "All"
        X = to_device(torch.from_numpy(np.ascontiguousarray(x)), op.device, op.dtype)
        WX, names = spatial_lags(op, X, slx_lags, vars=sel, names=name_x)
        C.set_warn(
            self, "WX is computed using the complete W, i.e. not trimmed by regimes."
        )
        return np.hstack([x, as_cpu64(WX)]), name_x + names

    def _stack_regimes(self, results: dict, regi_ids: dict, arrays, frames: dict):
        """Stack separate regime fits as spreg's ``*_Regimes_Multi``.

        Sets ``kryd``, ``kf``, ``nr``, ``betas``, ``vm`` (block diagonal), the
        n-length ``arrays`` in the original order, ``name_y``, ``name_x``,
        ``output`` (from each regime's ``frames`` table), ``multi``, ``chow``,
        ``torch_fit``, ``device`` and ``dtype``. Needs ``kr``.
        """
        from .regimes import Chow

        self.kryd, self.kf, self.nr = 0, 0, len(results)
        kr = self.kr
        self.vm = np.zeros((self.nr * kr, self.nr * kr), float)
        self.betas = np.zeros((self.nr * kr, 1), float)
        for a in arrays:
            setattr(self, a, np.zeros((self.n, 1), float))
        self.name_y, self.name_x = [], []
        cols = ["var_names", "var_type", "regime", "equation"]
        self.output = pd.DataFrame(columns=cols)
        for c, (r, res) in enumerate(results.items()):
            blk = slice(c * kr, (c + 1) * kr)
            self.vm[blk, blk] = res.vm
            self.betas[blk] = res.betas
            for a in arrays:
                getattr(self, a)[regi_ids[r]] = getattr(res, a)
            self.name_y += res.name_y  # a string: spreg extends by characters
            self.name_x += res.name_x
            self.output = pd.concat([self.output, frames[r]], ignore_index=True)
        self.multi = results
        self.chow = Chow(self)
        self.torch_fit = {r: res.torch_fit for r, res in results.items()}
        self.device, self.dtype = res.device, res.dtype


class RegimeResult(SpregFacade):
    """One regime's model in a separate-regimes fit (an entry of ``multi``).

    Carries spreg's attributes of that regime's ``BaseML_Lag`` or
    ``BaseML_Error`` (``betas``, ``vm``, ``u``, ``name_x``, ``title``, ...)
    and ``torch_fit``.
    """

    def __init__(self, **attrs):
        for key, val in attrs.items():
            setattr(self, key, val)
