r"""Spatial two-stage least squares with spreg's interface (``spreg.twosls_sp``).

:class:`BaseGM_Lag` and :class:`GM_Lag` mirror ``spreg.twosls_sp.BaseGM_Lag``
and ``spreg.GM_Lag``: the spatial lag model

.. math::

    y = \rho W y + X\beta + \sum_{j=1}^{s} W^j X\theta_j + Y_e\gamma
        + \varepsilon,

estimated by two-stage least squares (Anselin, 1988; Kelejian and Prucha,
1998), with :math:`W y` instrumented by the spatial lags of the exogenous
variables. With ``slx_lags = s > 0`` it is the spatial Durbin model by IV.

Everything that scales with ``n`` is an operator product on the device of the
weights: :math:`W y`, the instruments :math:`W^j X` (and :math:`W^j q`), one
streamed Gram for the 2SLS cross products (:func:`torchspreg.twosls.tsls_fit`),
the Anselin-Kelejian test from :math:`W u`, :math:`W Z` and the exact trace
:math:`S_1`, and one resolvent solve for the reduced-form predictions
:math:`(I - \rho W)^{-1}(\hat y - \rho W y)`. Nothing ``n x n`` is formed.

Instruments
-----------
Without ``yend`` the instruments for :math:`W y` are
:math:`W^{s+1} X, \dots, W^{s+w} X` (``w = w_lags``), as in spreg. With
``yend`` and ``slx_lags = s > 0``, spreg's ``set_endog`` lags
:math:`W^{s+1} X` once more, so its instruments start at :math:`W^{s+2} X`
while their names say :math:`W^{s+1} X`. :func:`set_endog` uses
:math:`W^{s+1} X, \dots, W^{s+w} X` (and the lags of ``q``) by default, which
the names describe; ``spreg_compat=True`` reproduces spreg's instruments.

References
----------
Anselin, L. (1988). *Spatial Econometrics: Methods and Models*. Kluwer.

Kelejian, H. H. and Prucha, I. R. (1998). A generalized spatial two-stage
least squares procedure for estimating a spatial autoregressive model with
autoregressive disturbances. *Journal of Real Estate Finance and Economics*
17(1), 99-121.

Anselin, L. and Kelejian, H. H. (1997). Testing for spatial error
autocorrelation in the presence of endogenous regressors. *International
Regional Science Review* 20(1-2), 153-182.
"""

from __future__ import annotations

from itertools import compress

import numpy as np
import torch

from . import _spreg_compat as C  # noqa: N812
from ._attrdoc import attributes
from ._config import as_cpu64
from .diagnostics_sp import SpatialDiagCache
from .error_sp import _check_slx, _dev, _lags
from .models import comfac_test
from .operators import WeightsOperator, as_operator, spreg_matmat
from .robust import as_kernel, check_robust
from .solve import resolvent
from .twosls import BaseTSLS, _ak_summary, _is_float_tensor

__all__ = ["BaseGM_Lag", "GM_Lag", "set_endog", "sp_att"]

#: spreg helpers this module reimplements: spreg name -> how torchspreg does
#: it. Collected into :data:`torchspreg._spreg_compat.REIMPLEMENTED`.
_REIMPLEMENTED: dict[str, str] = {
    "spreg.utils.set_endog (GM_Lag)": (
        "twosls_sp.set_endog: W y and W^j X by WeightsOperator products; with "
        "yend and slx_lags the instruments start at W^(s+1) X unless "
        "spreg_compat=True"
    ),
    "spreg.utils.sp_att (GM_Lag)": (
        "twosls_sp.sp_att: (I - rho W)^-1 (predy - rho W y) by one resolvent "
        "solve on the device, with hard_bound"
    ),
    "spreg.output._spat_diag_out (GM_Lag)": (
        "GM_Lag._spat_diag: the AK test from W [u, Z] and S1, and the common "
        "factor test on vm, without a libpysal W"
    ),
    "spreg.utils.set_endog_sparse": (
        "twosls_sp.set_endog on the union of the regime W's: W_r y_r and "
        "W_r X_r of every regime from one product (spreg's duplicates "
        "instruments for w_lags >= 3)"
    ),
}

_OUT_OF_BOUNDS = (
    "*** WARNING: Estimate for spatial lag coefficient is outside the "
    "boundary (-1, 1). ***"
)


def set_endog(
    op: WeightsOperator,
    y: torch.Tensor,
    x: torch.Tensor,
    yend: torch.Tensor | None,
    q: torch.Tensor | None,
    w_lags: int = 1,
    lag_q: bool = True,
    slx_lags: int = 0,
    slx_vars="All",
    *,
    spreg_compat: bool = False,
):
    r"""Spatial lag of ``y`` and the spatial instruments (``spreg.utils.set_endog``).

    Every product is one product with ``W`` on the device of ``op`` (SciPy's
    CSR kernel for CPU float64 sparse weights, as spreg; see
    :func:`~torchspreg.operators.spreg_matmat`).

    Parameters
    ----------
    op : WeightsOperator
        Spatial weights.
    y : torch.Tensor, shape (n, 1)
        Dependent variable.
    x : torch.Tensor, shape (n, kx)
        Exogenous variables without the constant.
    yend, q : torch.Tensor or None
        Additional endogenous variables and their external instruments.
    w_lags : int
        Orders of spatial lags used as instruments for :math:`W y`.
    lag_q : bool
        Also lag ``q`` (only with ``yend``).
    slx_lags : int
        Number of SLX lags :math:`W^j X` in the model.
    slx_vars : "All" or list of bool
        Columns of ``x`` with SLX lags; the selection applies to every lag
        order. The instruments lag every column of ``x``, as spreg.
    spreg_compat : bool
        With ``yend`` and ``slx_lags = s > 0``, spreg's instruments start at
        :math:`W^{s+2} X` (while their names say :math:`W^{s+1} X`).
        ``False`` (default) gives :math:`W^{s+1} X, \dots, W^{s+w} X`;
        ``True`` reproduces spreg.

    Returns
    -------
    yend : torch.Tensor, shape (n, kstar + 1)
        ``[yend, W y]``.
    q : torch.Tensor
        ``[q, spatial instruments]``.
    wx : torch.Tensor or None
        The SLX lags :math:`[W X_s, \dots, W^s X_s]` (None without SLX).

    Examples
    --------
    >>> import libpysal, torch, torchspreg
    >>> w = libpysal.weights.lat2W(3, 3)
    >>> w.transform = "r"
    >>> op = torchspreg.as_operator(w)
    >>> y = torch.ones(9, 1, dtype=torch.float64)
    >>> x = torch.eye(9, 2, dtype=torch.float64)
    >>> yend, q, wx = set_endog(op, y, x, None, None, w_lags=2)
    >>> yend.shape, q.shape, wx
    (torch.Size([9, 1]), torch.Size([9, 4]), None)
    """
    if not isinstance(w_lags, int | np.integer) or w_lags < 1:
        raise ValueError(f"w_lags must be a positive int, got {w_lags!r}")
    mask = _check_slx(slx_lags, slx_vars, x.shape[1]) if slx_lags else None
    yl = spreg_matmat(op, y)
    lag_x = None
    if yend is not None:
        if slx_lags > 0:
            lags = _lags(op, x, slx_lags + (1 if spreg_compat else 0))
            lag_x, lag_xq = torch.cat(lags[:slx_lags], 1), lags[-1]
        else:
            lag_xq = x
        lag_vars = torch.cat([lag_xq, q], 1) if lag_q else lag_xq
        q = torch.cat([q, *_lags(op, lag_vars, w_lags)], 1)
        yend = torch.cat([yend, yl], 1)
    else:
        lags = _lags(op, x, slx_lags + w_lags)
        if slx_lags > 0:
            lag_x = torch.cat(lags[:slx_lags], 1)
        q = torch.cat(lags[slx_lags:], 1)
        yend = yl
    if lag_x is not None and mask is not None:
        keep = torch.as_tensor(np.tile(np.asarray(mask, bool), slx_lags))
        lag_x = lag_x[:, keep.to(lag_x.device)]
    return yend, q, lag_x


def sp_att(op: WeightsOperator, y, predy, w_y, rho, hard_bound: bool = False):
    r"""Reduced-form predictions (``spreg.utils.sp_att``), matrix-free.

    .. math::

        \hat y_e = (I - \rho W)^{-1}(\hat y - \rho W y),

    by one :func:`~torchspreg.solve.resolvent` solve (spreg sums the Neumann
    series to an increment norm of 1e-10).

    Parameters
    ----------
    op : WeightsOperator
        Spatial weights.
    y : array, shape (n, 1)
        Dependent variable (NumPy float64).
    predy : array or torch.Tensor, shape (n, 1)
        Structural predictions :math:`Z\hat\beta`.
    w_y : array or torch.Tensor, shape (n, 1)
        :math:`W y`.
    rho : float or array of shape (1,)
        Spatial autoregressive coefficient.
    hard_bound : bool
        Raise when :math:`|\rho| \ge 1`; otherwise return zeros and a warning.

    Returns
    -------
    predy_e, e_pred : numpy.ndarray, shape (n, 1)
        Reduced-form predictions and ``y - predy_e`` (zeros outside the
        bounds).
    warn : str or None
        spreg's warning when :math:`|\rho| \ge 1`.

    Raises
    ------
    ValueError
        If ``hard_bound`` and :math:`|\rho| \ge 1`.
    """
    r = float(np.asarray(rho).ravel()[0])
    if abs(r) < 1:
        with torch.no_grad():
            xb = _dev(predy, op) - r * _dev(w_y, op)
            predy_e = as_cpu64(resolvent(op, r, xb))
        return predy_e, y - predy_e, None
    if hard_bound:
        raise ValueError(
            "Spatial autoregressive parameter is outside the maximum/minimum bounds."
        )
    return np.zeros(y.shape, float), np.zeros(y.shape, float), _OUT_OF_BOUNDS


@attributes(
    "device dtype k kstar mean_y n sig2n sig2n_k std_y torch_fit utu y",
)
class BaseGM_Lag(BaseTSLS):
    r"""Spatial two-stage least squares without checks, names or diagnostics.

    The counterpart of ``spreg.twosls_sp.BaseGM_Lag`` (no constant is added):
    :class:`~torchspreg.twosls.BaseTSLS` on ``z = [x, W^j x, yend, W y]``
    with the spatial instruments of :func:`set_endog`.

    Parameters
    ----------
    y : array or torch.Tensor, shape (n, 1)
        Dependent variable.
    x : array or torch.Tensor, shape (n, kx)
        Exogenous variables, including the constant in column 0.
    yend, q : array or torch.Tensor, optional
        Additional endogenous variables and their external instruments.
    w : libpysal.graph.Graph, libpysal.weights.W, sparse matrix or WeightsOperator
        Spatial weights (row-standardized).
    w_lags : int
        Orders of spatial lags of ``x`` used as instruments for :math:`W y`.
    slx_lags : int
        Number of spatial lags of ``x`` in the model (spatial Durbin).
    slx_vars : "All" or list of bool
        Columns of ``x`` (without the constant) with SLX lags.
    lag_q : bool
        Also use the spatial lags of ``q`` as instruments.
    robust : {None, "white", "hac", "ogmm"}
        Robust covariance (``gwk`` given means HAC, as spreg).
    gwk : kernel weights, optional
        Kernel weights for HAC.
    sig2n_k : bool
        Use ``n - k`` for ``sig2``.
    spreg_compat : bool
        Reproduce spreg's instruments with ``yend`` and ``slx_lags > 0``
        (see :func:`set_endog`).
    device, dtype
        Device and floating dtype of the n-length work (those of ``w`` when
        it is a :class:`~torchspreg.WeightsOperator`, else of ``y`` when it
        is a tensor, else CPU float64).

    Attributes
    ----------
    betas : numpy.ndarray, shape (k, 1)
        Coefficients of ``z``; rho is last.
    u, predy : numpy.ndarray, shape (n, 1)
        Residuals and predicted values.
    x, yend, q, z, h : array or torch.Tensor
        ``x`` with its SLX lags, ``[yend, W y]``, ``[q, spatial
        instruments]``, ``[x, yend]`` and ``[x, q]``: NumPy float64 for NumPy
        inputs, tensors on the device for a tensor ``y``.
    vm, varb, hth, hthi, htz, zthhthi, pfora1a2, sig2
        As :class:`~torchspreg.twosls.BaseTSLS`.

    Examples
    --------
    >>> import geopandas as gpd, libpysal, numpy as np
    >>> from libpysal.graph import Graph
    >>> gdf = gpd.read_file(libpysal.examples.get_path("columbus.shp"))
    >>> w = Graph.build_contiguity(gdf, rook=True).transform("r")
    >>> y = gdf[["HOVAL"]].to_numpy(float)
    >>> x = np.column_stack([np.ones(49), gdf[["INC", "CRIME"]]])
    >>> reg = BaseGM_Lag(y, x, w=w, w_lags=2)
    >>> reg.betas.ravel().round(5).tolist()
    [45.30171, 0.62089, -0.48072, 0.02836]
    """

    def __init__(
        self,
        y,
        x,
        yend=None,
        q=None,
        w=None,
        w_lags=1,
        slx_lags=0,
        slx_vars="All",
        lag_q=True,
        robust=None,
        gwk=None,
        sig2n_k=False,
        spreg_compat=False,
        device=None,
        dtype=None,
    ):
        if w is None:
            raise ValueError("A weights matrix w must be provided for this model.")
        if (
            device is None
            and dtype is None
            and _is_float_tensor(y)
            and not isinstance(w, WeightsOperator)
        ):
            device, dtype = y.device, y.dtype
        n = y.shape[0]
        op = as_operator(w, n=n, device=device, dtype=dtype)
        device, dtype = op.device, op.dtype
        kernel = check_robust(robust, gwk, n, device, dtype)
        if robust and kernel is None and gwk is not None:
            kernel = as_kernel(gwk, n, device, dtype)
        self._fit_lag(
            op,
            y,
            x,
            yend,
            q,
            w_lags,
            lag_q,
            slx_lags,
            slx_vars,
            robust,
            kernel,
            sig2n_k,
            spreg_compat,
        )

    def _fit_lag(
        self,
        op,
        y,
        x,
        yend,
        q,
        w_lags,
        lag_q,
        slx_lags,
        slx_vars,
        robust,
        gwk,
        sig2n_k,
        spreg_compat,
    ) -> torch.Tensor:
        """Instruments, 2SLS and spreg's attributes; returns ``W y`` on the device."""
        if (yend is None) != (q is None):
            raise ValueError("yend and q must be given together")
        tensors = _is_float_tensor(y)
        with torch.no_grad():
            yt, xt = _dev(y, op), _dev(x, op)
            yendt = None if yend is None else _dev(yend, op)
            qt = None if q is None else _dev(q, op)
            yend2, q2, wx = set_endog(
                op,
                yt,
                xt[:, 1:],
                yendt,
                qt,
                w_lags,
                lag_q,
                slx_lags,
                slx_vars,
                spreg_compat=spreg_compat,
            )
            X = xt if wx is None else torch.cat([xt, wx], 1)
        self._fit_tsls(
            yt, X, yend2, q2, None, robust, gwk, sig2n_k, op.device, op.dtype
        )
        self.y = y
        if not tensors:  # spreg's NumPy attributes; x keeps its columns exact
            x = np.asarray(x, dtype=np.float64)
            self.x = x if wx is None else np.hstack((x, as_cpu64(wx)))
            self.yend, self.q = as_cpu64(yend2), as_cpu64(q2)
            self.z = np.hstack((self.x, self.yend))
            self.h = np.hstack((self.x, self.q))
        return yend2[:, -1:]


@attributes(
    (
        "device dtype h hth hthi htz k kstar mean_y n name_ds name_gwk name_w name_x "
        "name_y name_yend other_top pfora1a2 q robust sig2 sig2n sig2n_k slx_lags "
        "slx_vars std_y utu varb x y yend z zthhthi"
    ),
    warning="warning",
)
class GM_Lag(BaseGM_Lag):
    r"""Spatial two-stage least squares with results and diagnostics (``spreg.GM_Lag``).

    A drop-in counterpart of :class:`spreg.GM_Lag`: same arguments, attribute
    names, shapes and summary. The spatial lag model
    :math:`y = \rho W y + X\beta + \varepsilon` (with ``slx_lags``, the
    spatial Durbin model) is estimated by 2SLS with :math:`W y` instrumented
    by :math:`W^j X`. Every n-length product runs on the device of the
    weights, which are never densified.

    Parameters
    ----------
    y : array or pandas object, shape (n, 1)
        Dependent variable.
    x : array or pandas object, shape (n, kx)
        Exogenous variables, excluding the constant.
    yend, q : array or pandas object, optional
        Additional endogenous variables and their external instruments.
    w : libpysal.graph.Graph, libpysal.weights.W, sparse matrix or WeightsOperator
        Spatial weights (row-standardized).
    w_lags : int
        Orders of spatial lags of ``x`` used as instruments for :math:`W y`.
    lag_q : bool
        Also use the spatial lags of ``q`` as instruments.
    slx_lags : int
        Number of spatial lags of ``x`` in the model (spatial Durbin model).
    slx_vars : "All" or list of bool
        Columns of ``x`` with SLX lags.
    regimes : list, array or pandas.Series, optional
        Regime of each observation: the result is a
        :class:`~torchspreg.GM_Lag_Regimes` (spreg's dispatch; ``robust``
        keeps GM_Lag's default None and ``slx_vars`` is passed on, which spreg
        drops).
    robust : {None, "white", "hac", "ogmm"}
        Robust covariance. As in spreg, ``gwk`` is used whenever ``robust``
        is set.
    gwk : kernel weights, optional
        Kernel weights for HAC: a libpysal ``Kernel``, a Graph with unit
        self-weights, a sparse matrix or :class:`~torchspreg.robust.KernelWeights`.
    sig2n_k : bool
        Use ``n - k`` for ``sig2``.
    spat_diag : bool
        Anselin-Kelejian test and, for ``slx_lags == 1`` with every ``x``
        lagged and no ``yend``, the common factor hypothesis test (disabled
        with a warning for HAC).
    spat_impacts : str, list of str, or None
        ``"simple"``, ``"full"``, ``"power"``, ``"all"`` or a list (see
        :mod:`torchspreg.impacts`; ``"full"`` and ``"power"`` are matrix-free).
    vm : bool
        Include the variance-covariance matrix in the summary.
    name_y, name_x, name_yend, name_q, name_w, name_gwk, name_ds : str or list
        Names for the summary.
    latex : bool
        LaTeX summary tables.
    hard_bound : bool
        Raise if the estimated rho is outside (-1, 1); otherwise ``predy_e``
        and ``e_pred`` are zeros, with a warning, and ``pr2_e`` is omitted.
    spreg_compat : bool
        With ``yend`` and ``slx_lags = s > 0``, spreg's instruments start at
        :math:`W^{s+2} X` while their names say :math:`W^{s+1} X`. ``False``
        (default) uses the instruments the names describe; ``True``
        reproduces spreg (see :func:`set_endog`).
    device : str or torch.device, optional
        Device for the n-length work (``"cpu"``, ``"cuda"``, ``"mps"``).
    dtype : torch.dtype, optional
        Floating dtype (float64 by default; float32 on MPS).
    impacts_kw : dict, optional
        Options for :func:`torchspreg.impacts.spatial_impacts` (``durbin``,
        ``draws``, ``series``, ``how``, ``probes``, ...). The defaults
        reproduce spreg.
    **kwargs
        Passed to ``GM_Lag_Regimes`` with ``regimes``; otherwise ignored.

    Attributes
    ----------
    betas : numpy.ndarray, shape (k, 1)
        Coefficients of ``z = [x, W^j x, yend, W y]``; rho is last.
    rho : numpy.ndarray, shape (1,)
        Spatial autoregressive coefficient.
    u, predy : numpy.ndarray, shape (n, 1)
        Residuals and structural predictions.
    predy_e, e_pred : numpy.ndarray, shape (n, 1)
        Reduced-form predictions :math:`(I - \rho W)^{-1}(\hat y - \rho W
        y)` and their errors.
    pr2 : float
        Pseudo R-squared.
    pr2_e : float
        Spatial pseudo R-squared. Not set when :math:`|\rho| \ge 1`.
    vm, std_err, z_stat
        Variance-covariance matrix, standard errors and z statistics.
    ak_test : tuple of float
        Anselin-Kelejian test (statistic, p-value). Only with
        ``spat_diag=True`` (not with HAC standard errors).
    cfh_test : tuple of float
        Common factor hypothesis test. Only with ``spat_diag=True``,
        ``slx_lags=1``, ``slx_vars='All'`` and no other endogenous variables.
    sp_multipliers : dict
        ``(adi, aii, ati)`` by method. Only when ``spat_impacts`` is not None.
    impacts : dict
        :class:`torchspreg.impacts.Impacts` by method. Only when
        ``spat_impacts`` is not None.
    name_z, name_h, name_q : list of str
        spreg's names.
    name_x0 : list of str
        Names of the unlagged regressors. Only with ``slx_lags > 0``.
    title, summary : str
        Model title and spreg-formatted summary.
    output : pandas.DataFrame
        Coefficient table.
    torch_fit : TSLSFit
        The underlying 2SLS result.

    Notes
    -----
    Two spreg naming quirks are reproduced: with ``slx_vars`` a list, the
    instruments lag every column of ``x`` while their names follow
    ``name_x0`` (unlagged variables first); with ``slx_lags >= 2``,
    ``set_name_q_sp`` names :math:`W^{s+1} X` as ``W_W2_x`` and so on.

    Examples
    --------
    >>> import geopandas as gpd, libpysal
    >>> from libpysal.graph import Graph
    >>> from torchspreg import GM_Lag
    >>> gdf = gpd.read_file(libpysal.examples.get_path("columbus.shp"))
    >>> w = Graph.build_contiguity(gdf, rook=False).transform("r")
    >>> y, x = gdf[["HOVAL"]], gdf[["INC", "CRIME"]]
    >>> reg = GM_Lag(y, x, w=w, w_lags=2)
    >>> reg.name_z[-1], round(float(reg.rho[0]), 4)
    ('W_HOVAL', -0.0975)
    >>> round(float(reg.ak_test[0]), 3)
    1.447

    The spatial Durbin model by IV, with the common factor test:

    >>> sdm = GM_Lag(y, x, w=w, slx_lags=1)
    >>> sdm.name_q, round(float(sdm.cfh_test[0]), 3)
    (['W2_INC', 'W2_CRIME'], 0.11)
    """

    def __init__(
        self,
        y,
        x,
        yend=None,
        q=None,
        w=None,
        w_lags=1,
        lag_q=True,
        slx_lags=0,
        slx_vars="All",
        regimes=None,
        robust=None,
        gwk=None,
        sig2n_k=False,
        spat_diag=True,
        spat_impacts="simple",
        vm=False,
        name_y=None,
        name_x=None,
        name_yend=None,
        name_q=None,
        name_w=None,
        name_gwk=None,
        name_ds=None,
        latex=False,
        hard_bound=False,
        spreg_compat=False,
        device=None,
        dtype=None,
        impacts_kw=None,
        **kwargs,
    ):
        if regimes is not None:
            from .twosls_sp_regimes import GM_Lag_Regimes

            self.__class__ = GM_Lag_Regimes
            self.__init__(
                y=y,
                x=x,
                regimes=regimes,
                yend=yend,
                q=q,
                w=w,
                w_lags=w_lags,
                slx_lags=slx_lags,
                slx_vars=slx_vars,
                lag_q=lag_q,
                robust=robust,
                gwk=gwk,
                sig2n_k=sig2n_k,
                spat_diag=spat_diag,
                spat_impacts=spat_impacts,
                vm=vm,
                name_y=name_y,
                name_x=name_x,
                name_yend=name_yend,
                name_q=name_q,
                name_w=name_w,
                name_gwk=name_gwk,
                name_ds=name_ds,
                latex=latex,
                hard_bound=hard_bound,
                spreg_compat=spreg_compat,
                device=device,
                dtype=dtype,
                impacts_kw=impacts_kw,
                **kwargs,
            )
            return
        spat_diag, warn = C.USER.check_spat_diag(
            spat_diag=spat_diag, w=w, robust=robust, slx_lags=slx_lags
        )
        C.set_warn(self, warn)
        y, x, yend, q = self._check_data(
            y,
            x,
            yend,
            q,
            name_y=name_y,
            name_x=name_x,
            name_yend=name_yend,
            name_q=name_q,
            name_ds=name_ds,
        )
        op = self._set_weights(w, name_w, device=device, dtype=dtype)
        device, dtype = op.device, op.dtype
        kernel = check_robust(robust, gwk, self.n, device, dtype)
        if robust and kernel is None and gwk is not None:
            kernel = as_kernel(gwk, self.n, device, dtype)  # spreg's robust_vm
        name_x, kx, wkx = self._slx_names(slx_lags, slx_vars)
        w_y = self._fit_lag(
            op,
            y,
            x,
            yend,
            q,
            w_lags,
            lag_q,
            slx_lags,
            slx_vars,
            robust,
            kernel,
            sig2n_k,
            spreg_compat,
        )

        self.rho = self.betas[-1]
        self.predy_e, self.e_pred, warn = sp_att(
            op, self.y, self.predy, w_y, self.rho, hard_bound=hard_bound
        )
        C.set_warn(self, warn)
        self.title = "SPATIAL TWO STAGE LEAST SQUARES"
        if slx_lags > 0:
            self.title += " WITH SLX (SPATIAL DURBIN MODEL)"
        var_types = self._lag_names(
            name_x,
            name_yend,
            yend,
            name_q,
            q,
            slx_lags,
            slx_vars,
            kx,
            wkx,
            w_lags,
            lag_q,
        )
        self.robust = C.USER.set_robust(robust)
        self.name_gwk = C.name_w(name_gwk, gwk)
        self.slx_lags, self.slx_vars = slx_lags, slx_vars
        self._set_output(self.name_x + self.name_yend, var_types)
        self.other_top = self._spatial_pr2()

        diag_out = None
        if spat_diag:
            diag_out = self._spat_diag(op)
        if spat_impacts:
            impacts = self._impacts(
                spat_impacts, op, slx_lags, slx_vars, **(impacts_kw or {})
            )
            diag_out = impacts if diag_out is None else diag_out + impacts
        self._summarize(vm=vm, robust=robust, other_end=diag_out, latex=latex)

    def _slx_names(self, slx_lags, slx_vars):
        """spreg's ``name_x`` with the SLX names, ``kx`` and ``wkx``."""
        name_x = self.name_x
        kx = wkx = len(name_x) - 1
        if slx_lags > 0:
            names = name_x[1:]
            if isinstance(slx_vars, list):
                if len(slx_vars) != kx:
                    raise ValueError("slx_vars incompatible with x column dimensions")
                names = list(compress(names, slx_vars))
                wkx = len(names)
            name_x = name_x + C.USER.set_name_spatial_lags(names, slx_lags)
        return name_x, kx, wkx

    def _lag_names(
        self,
        name_x,
        name_yend,
        yend,
        name_q,
        q,
        slx_lags,
        slx_vars,
        kx,
        wkx,
        w_lags,
        lag_q,
    ) -> list[str]:
        """Set spreg's names (``name_x0``, ``name_q``, ...); return the var types."""
        self.name_x = name_x
        self.name_yend = C.USER.set_name_yend(name_yend, yend)
        self.name_yend.append(C.USER.set_name_yend_sp(self.name_y))
        self.name_z = self.name_x + self.name_yend
        self.name_q = C.USER.set_name_q(name_q, q)
        n_yend = len(self.name_yend) - 1
        if slx_lags > 0:
            self.name_x0 = [self.name_x[0]]
            if isinstance(slx_vars, list):
                unlagged = [not i for i in slx_vars]
                self.name_x0.extend(compress(self.name_x[1:], unlagged))
                self.name_x0.extend(self.name_x[-wkx:])
            else:
                okx = int((self.k - self.kstar - 1) / (slx_lags + 1))
                self.name_x0.extend(self.name_x[-okx:])
            base = self.name_x0
            var_types = ["o"] + ["x"] * kx + ["wx"] * wkx * slx_lags
        else:
            base = self.name_x
            var_types = ["o"] + ["x"] * (len(self.name_x) - 1)
        self.name_q.extend(C.USER.set_name_q_sp(base, w_lags, self.name_q, lag_q))
        self.name_h = C.USER.set_name_h(self.name_x, self.name_q)
        return var_types + ["yend"] * n_yend + ["rho"]

    def _spat_diag(self, op) -> str:
        """spreg's ``_spat_diag_out(reg, w, 'yend')``: AK test and common factor test.

        The Anselin-Kelejian test (general case) needs ``W u``, ``W Z`` and the
        exact trace ``S1``; the common factor test is ``k x k`` algebra on
        ``vm``, reported for ``slx_lags == 1``, ``slx_vars="All"`` and no
        ``yend``, as spreg.
        """
        res = SpatialDiagCache(self.u, self.z, op).ak(self.varb, case="gen")
        self.ak_test = np.float64(res["ak"]), np.float64(res["p"])
        out = _ak_summary(*self.ak_test)
        vt = self.output["var_type"]
        if (
            self.slx_lags == 1
            and not (vt == "yend").any()
            and not isinstance(self.slx_vars, list)
        ):
            ix, iw, ir = (
                self.output.index[vt == t].tolist() for t in ("x", "wx", "rho")
            )
            idx = ix + iw + ir
            self.cfh_test = comfac_test(
                self.rho, self.betas[ix], self.betas[iw], self.vm[np.ix_(idx, idx)]
            )
            stat, p = self.cfh_test
            name = "Common Factor Hypothesis Test"
            out += f"{name:<27s}    {len(iw):2d}   {stat:12.3f}        {p:9.4f}\n"
        return out
