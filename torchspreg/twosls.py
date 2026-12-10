r"""Two-stage least squares with spreg's interface (``spreg.twosls``).

:class:`BaseTSLS` and :class:`TSLS` mirror ``spreg.twosls.BaseTSLS`` and
``spreg.TSLS``: the engine of S2SLS and of every GM model with endogenous
variables. With :math:`Z = [X, Y_e]` (exogenous and endogenous regressors) and
the instruments :math:`H = [X, Q]` (or a given ``H``),

.. math::

    \hat\beta = \left[Z'H (H'H)^{-1} H'Z\right]^{-1} Z'H (H'H)^{-1} H'y .

The only work that scales with ``n`` is one streamed pass over the distinct
columns of ``[Z, H, y]`` on the device, which gives every cross product
(:math:`H'H`, :math:`Z'H`, :math:`H'y` and, for the Durbin-Wu-Hausman test,
the rest), and the residuals :math:`u = y - Z\hat\beta`. Each row block is
centred before its products are formed, and the sums are accumulated in
float64 on the CPU, so float32 (MPS) stays accurate. The ``k x l`` algebra is
float64 on the CPU. The spatial weights enter only through the SLX lags
:math:`W^j X` and the Anselin-Kelejian test, as products with a
:class:`~torchspreg.WeightsOperator`; nothing ``n x n`` is formed.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import compress

import numpy as np
import torch

from . import _spreg_compat as C  # noqa: N812
from . import diagnostics as D  # noqa: N812
from ._attrdoc import attributes
from ._config import as_cpu64, resolve_device_dtype, to_device
from ._facade import SpregFacade
from .diagnostics_sp import SpatialDiagCache
from .models import _as_column_tensor
from .operators import spreg_matmat
from .robust import as_kernel, check_robust, robust_vm

__all__ = ["BaseTSLS", "TSLS", "TSLSFit", "tsls_fit"]

#: spreg helpers this module reimplements: spreg name -> how torchspreg does
#: it. Collected into :data:`torchspreg._spreg_compat.REIMPLEMENTED`.
_REIMPLEMENTED: dict[str, str] = {
    "spreg.output._spat_diag_out (TSLS)": (
        "torchspreg.twosls._ak_summary (type 'yend'): spreg's spDcache needs a "
        "libpysal W and forms (W' + W) W"
    ),
    "spreg.user_output.flex_wx (TSLS)": (
        "torchspreg.twosls._slx: W^j X through the WeightsOperator on the device"
    ),
}


@dataclass
class TSLSFit:
    """Result of :func:`tsls_fit`.

    Attributes
    ----------
    betas : numpy.ndarray, shape (k, 1)
        Coefficients of ``Z = [X, Y_e]``.
    predy, u : numpy.ndarray, shape (n, 1)
        Predicted values ``Z betas`` and residuals (float64).
    hth, hthi : numpy.ndarray, shape (l, l)
        :math:`H'H` and its inverse.
    htz : numpy.ndarray, shape (l, k)
        :math:`H'Z`.
    zthhthi : numpy.ndarray, shape (k, l)
        :math:`Z'H (H'H)^{-1}`.
    varb : numpy.ndarray, shape (k, k)
        :math:`[Z'H (H'H)^{-1} H'Z]^{-1}`.
    gram : numpy.ndarray, shape (k + l + 1, k + l + 1)
        Gram matrix of ``[Z, H, y]`` (float64), from which the
        Durbin-Wu-Hausman test follows without another pass over the data.
    n, k, l, kstar : int
        Observations, columns of ``Z`` and of ``H``, endogenous variables.
    device : torch.device
        Device of the n-length work.
    dtype : torch.dtype
        Its floating dtype.
    """

    betas: np.ndarray
    predy: np.ndarray
    u: np.ndarray
    hth: np.ndarray
    hthi: np.ndarray
    htz: np.ndarray
    zthhthi: np.ndarray
    varb: np.ndarray
    gram: np.ndarray
    n: int
    k: int
    l: int  # noqa: E741
    kstar: int
    device: torch.device
    dtype: torch.dtype

    def dwh(self) -> tuple[float, float]:
        """Durbin-Wu-Hausman test (see :func:`torchspreg.diagnostics.dwh`)."""
        return D.dwh(self.gram, self.k, self.kstar, self.n)


def _inv(a: np.ndarray, message: str) -> np.ndarray:
    try:
        return np.linalg.inv(a)
    except np.linalg.LinAlgError as err:
        raise np.linalg.LinAlgError(message) from err


def tsls_fit(y, x, yend, q=None, h=None, *, device=None, dtype=None) -> TSLSFit:
    r"""Fit two-stage least squares on the device.

    Parameters
    ----------
    y : array-like or torch.Tensor, shape (n,) or (n, 1)
        Dependent variable.
    x : array-like or torch.Tensor, shape (n, kx)
        Exogenous regressors, including the constant if there is one.
    yend : array-like or torch.Tensor, shape (n, kstar)
        Endogenous regressors.
    q : array-like or torch.Tensor, shape (n, kq), optional
        External instruments; the instruments are ``H = [x, q]``.
    h : array-like or torch.Tensor, shape (n, l), optional
        All instruments (may contain columns of ``x``). Exactly one of ``q``
        and ``h`` is given.
    device, dtype
        Device and floating dtype of the n-length work (CPU float64 by
        default; float32 on MPS).

    Returns
    -------
    TSLSFit

    Raises
    ------
    ValueError
        If both or neither of ``q`` and ``h`` are given.
    numpy.linalg.LinAlgError
        If :math:`H'H` or :math:`Z'H (H'H)^{-1} H'Z` is singular.

    Notes
    -----
    One streamed pass gives the Gram of the distinct columns ``[x, yend, q,
    y]`` (or ``[x, yend, h, y]``); every block of
    :math:`[Z, H, y]'[Z, H, y]` is a selection from it. The coefficients follow
    spreg's sequence of inverses, so they agree with spreg to rounding.

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> n = 500
    >>> q = rng.normal(size=(n, 1))
    >>> v = rng.normal(size=(n, 1))
    >>> yend = q + v
    >>> x = np.hstack([np.ones((n, 1)), rng.normal(size=(n, 1))])
    >>> y = x @ [[1.0], [2.0]] - yend + v + rng.normal(size=(n, 1))
    >>> fit = tsls_fit(y, x, yend, q=q)
    >>> fit.betas.shape
    (3, 1)
    """
    if (q is None) == (h is None):
        raise ValueError("provide exactly one of the external instruments q or h")
    device, dtype = resolve_device_dtype(device, dtype)
    inst = ("q", q) if h is None else ("h", h)
    cols = [
        _as_column_tensor(a, device, dtype, name)
        for name, a in (("x", x), ("yend", yend), inst, ("y", y))
    ]
    X, E, I, Y = cols  # noqa: E741
    n = X.shape[0]
    if any(c.shape[0] != n for c in cols):
        raise ValueError("y, x, yend and the instruments must have the same rows")
    if Y.shape[1] != 1:
        raise ValueError("y must be a single column")
    kx, kstar, ki = X.shape[1], E.shape[1], I.shape[1]
    p = kx + kstar + ki + 1
    with torch.no_grad():
        G = D._stream(lambda r: torch.cat([c[r] for c in cols], dim=1), n, p).G
    iz = np.arange(kx + kstar)
    ii = np.arange(kx + kstar, kx + kstar + ki)
    ih = ii if h is not None else np.concatenate([np.arange(kx), ii])
    iy = p - 1
    hth = G[np.ix_(ih, ih)]
    zth = G[np.ix_(iz, ih)]
    hty = G[ih, iy : iy + 1]
    hthi = _inv(hth, "H'H singular - no inverse")
    factor_1 = zth @ hthi
    varb = _inv(
        factor_1 @ zth.T,
        "Singular matrix Z'H(H'H)^-1H'Z - endogenous variable(s) may be part of X",
    )
    betas = varb @ factor_1 @ hty
    with torch.no_grad():
        b = to_device(torch.from_numpy(betas), device, dtype)
        predy = X @ b[:kx] + E @ b[kx:]
        u = Y - predy
    order = np.concatenate([iz, ih, [iy]])
    return TSLSFit(
        betas=betas,
        predy=as_cpu64(predy),
        u=as_cpu64(u),
        hth=hth,
        hthi=hthi,
        htz=zth.T.copy(),
        zthhthi=factor_1,
        varb=varb,
        gram=G[np.ix_(order, order)],
        n=n,
        k=kx + kstar,
        l=ih.size,
        kstar=kstar,
        device=device,
        dtype=dtype,
    )


def _is_float_tensor(a) -> bool:
    return isinstance(a, torch.Tensor) and a.is_floating_point()


def _hstack(a, b):
    """``[a, b]`` as NumPy, or on the device and dtype of the tensor operand."""
    ref = a if isinstance(a, torch.Tensor) else b
    if not isinstance(ref, torch.Tensor):
        return np.hstack((a, b))

    dtype = ref.dtype if ref.is_floating_point() else torch.float64

    def col(t):
        if not isinstance(t, torch.Tensor):
            t = torch.from_numpy(np.asarray(t, dtype=np.float64))
        t = t.to(dtype).to(ref.device)  # cast first: MPS has no float64
        return t.reshape(t.shape[0], -1)

    return torch.cat([col(a), col(b)], dim=1)


class BaseTSLS(SpregFacade):
    r"""Two-stage least squares without checks, names or diagnostics.

    The counterpart of ``spreg.twosls.BaseTSLS`` (no constant is added). The
    cross products run on ``device``; arrays may be NumPy or torch tensors.

    Parameters
    ----------
    y : array or torch.Tensor, shape (n, 1)
        Dependent variable.
    x : array or torch.Tensor, shape (n, kx)
        Exogenous variables, including the constant.
    yend : array or torch.Tensor, shape (n, kstar)
        Endogenous variables.
    q : array or torch.Tensor, shape (n, kq), optional
        External instruments (not containing columns of ``x``); ``H = [x, q]``.
    h : array or torch.Tensor, shape (n, l), optional
        All instruments (may contain columns of ``x``). Give ``q`` or ``h``.
    robust : {None, "white", "hac", "ogmm"}
        Robust covariance. Whenever ``robust`` is set, ``gwk`` given means
        HAC and no ``gwk`` means White, as in spreg (so ``"ogmm"`` is White
        here).
    gwk : kernel weights, optional
        Kernel weights for HAC (anything :func:`torchspreg.robust.as_kernel`
        accepts).
    sig2n_k : bool
        Use ``n - k`` instead of ``n`` in ``sig2`` (and in White's estimator).
    device : str or torch.device, optional
        Device of the n-length work. Defaults to that of ``y`` when it is a
        tensor, else the CPU.
    dtype : torch.dtype, optional
        Its floating dtype (float64 by default; float32 on MPS).

    Attributes
    ----------
    betas : numpy.ndarray, shape (k, 1)
        Coefficients of ``z``.
    u, predy : numpy.ndarray, shape (n, 1)
        Residuals and predicted values.
    n, k, kstar : int
        Observations, columns of ``z`` and endogenous variables.
    y, x, yend, q : array or torch.Tensor
        The inputs (``q`` is None when ``h`` was given).
    z, h : array or torch.Tensor
        ``[x, yend]`` and the instruments ``[x, q]`` (or the given ``h``); on
        the device when the inputs are tensors.
    hth, hthi : numpy.ndarray, shape (l, l)
        :math:`H'H` and its inverse.
    htz : numpy.ndarray, shape (l, k)
        :math:`H'Z`.
    varb : numpy.ndarray, shape (k, k)
        :math:`[Z'H (H'H)^{-1} H'Z]^{-1}`.
    zthhthi : numpy.ndarray, shape (k, l)
        :math:`Z'H (H'H)^{-1}`.
    sig2 : float
        ``sig2n`` (``u'u / n``), or ``sig2n_k`` with ``sig2n_k=True``.
    utu, sig2n, sig2n_k, mean_y, std_y : float
        spreg's cached properties.
    torch_fit : TSLSFit
        The torch result (with the Gram of ``[Z, H, y]``).
    device, dtype
        Device and dtype the fit ran on.

    Examples
    --------
    >>> import geopandas as gpd, libpysal, numpy as np
    >>> gdf = gpd.read_file(libpysal.examples.get_path("columbus.shp"))
    >>> y, yd, q = (gdf[[c]].to_numpy() for c in ("CRIME", "HOVAL", "DISCBD"))
    >>> x = np.column_stack([np.ones(49), gdf["INC"]])
    >>> reg = BaseTSLS(y, x, yd, q=q)
    >>> print(np.round(reg.betas.T, 5))
    [[88.4658   0.52004 -1.58217]]
    """

    def __init__(
        self,
        y,
        x,
        yend,
        q=None,
        h=None,
        robust=None,
        gwk=None,
        sig2n_k=False,
        device=None,
        dtype=None,
    ):
        if device is None and dtype is None and _is_float_tensor(y):
            device, dtype = y.device, y.dtype
        device, dtype = resolve_device_dtype(device, dtype)
        self._fit_tsls(y, x, yend, q, h, robust, gwk, sig2n_k, device, dtype)

    def _fit_tsls(self, y, x, yend, q, h, robust, gwk, sig2n_k, device, dtype):
        """Fit and store spreg's ``BaseTSLS`` attributes."""
        if q is not None and h is not None:
            raise ValueError("Please do not provide 'q' and 'h' together")
        if q is None and h is None:
            raise ValueError("Please provide either 'q' or 'h'")
        fit = tsls_fit(y, x, yend, q, h, device=device, dtype=dtype)
        self._set_fit(
            fit,
            None,
            y=y,
            x=x,
            n=fit.n,
            k=fit.k,
            kstar=fit.kstar,
            z=_hstack(x, yend),
            h=_hstack(x, q) if h is None else h,
            q=q,
            yend=yend,
            betas=fit.betas,
            varb=fit.varb,
            zthhthi=fit.zthhthi,
            predy=fit.predy,
            u=fit.u,
            hth=fit.hth,
            hthi=fit.hthi,
            htz=fit.htz,
        )
        self.device, self.dtype = fit.device, fit.dtype
        if robust:
            self.vm = robust_vm(self, gwk, sig2n_k, device=device, dtype=dtype)
        self.sig2 = self.sig2n_k if sig2n_k else self.sig2n

    def _y_stat(self, key: str, f):
        """spreg's cached ``mean_y`` / ``std_y``, also for a tensor ``y``."""
        cache = self.__dict__.setdefault("_cache", {})
        if key not in cache:
            y = self.y
            cache[key] = f(as_cpu64(y) if isinstance(y, torch.Tensor) else y)
        return cache[key]

    @property
    def mean_y(self) -> float:
        """Mean of ``y``."""
        return self._y_stat("mean_y", np.mean)

    @mean_y.setter
    def mean_y(self, val) -> None:
        self.__dict__.setdefault("_cache", {})["mean_y"] = val

    @property
    def std_y(self) -> float:
        """Standard deviation of ``y`` (``ddof=1``)."""
        return self._y_stat("std_y", lambda y: np.std(y, ddof=1))

    @std_y.setter
    def std_y(self, val) -> None:
        self.__dict__.setdefault("_cache", {})["std_y"] = val

    @property
    def pfora1a2(self) -> np.ndarray:
        r""":math:`n\,(Z'H (H'H)^{-1})'\,\mathrm{varb}`, shape ``(l, k)``."""
        cache = self.__dict__.setdefault("_cache", {})
        if "pfora1a2" not in cache:
            cache["pfora1a2"] = self.n * np.dot(self.zthhthi.T, self.varb)
        return cache["pfora1a2"]

    @property
    def vm(self) -> np.ndarray:
        """Variance-covariance of ``betas``: ``sig2 * varb`` unless robust."""
        cache = self.__dict__.setdefault("_cache", {})
        if "vm" not in cache:
            cache["vm"] = np.dot(self.sig2, self.varb)
        return cache["vm"]

    @vm.setter
    def vm(self, val) -> None:
        self.__dict__.setdefault("_cache", {})["vm"] = val


def _slx(op, x, name_x, slx_lags, slx_vars):
    """``[x, W x_s, ..., W^p x_s]`` and names (spreg's ``flex_wx``) on the device."""
    xwork, names = x[:, 1:], name_x[1:]
    if isinstance(slx_vars, list):
        if len(slx_vars) != len(names):
            raise ValueError("Mismatch number of columns and length slx_vars")
        xwork = xwork[:, slx_vars]
        names = list(compress(names, slx_vars))
    lag = _as_column_tensor(np.ascontiguousarray(xwork), op.device, op.dtype, "x")
    lags = []
    with torch.no_grad():
        for _ in range(slx_lags):
            lag = spreg_matmat(op, lag)
            lags.append(as_cpu64(lag))
    return np.hstack([x, *lags]), name_x + C.USER.set_name_spatial_lags(names, slx_lags)


def _ak_summary(ak: float, p: float) -> str:
    """spreg's ``_spat_diag_out(reg, w, "yend")`` block for 2SLS."""
    out = "\nDIAGNOSTICS FOR SPATIAL DEPENDENCE\n"
    out += "TEST                              DF         VALUE           PROB\n"
    out += "%-27s      %2d   %12.3f        %9.4f\n" % (  # noqa: UP031 (spreg's)
        "Anselin-Kelejian Test",
        1,
        ak,
        p,
    )
    return out


@attributes(
    (
        "device dtype h k kstar mean_y n name_ds name_gwk name_q name_w name_x name_y "
        "name_yend q sig2 sig2n sig2n_k std_y torch_fit utu x y yend z"
    ),
    warning="warning",
)
class TSLS(BaseTSLS):
    r"""Two-stage least squares with results and diagnostics (``spreg.TSLS``).

    A drop-in counterpart of :class:`spreg.TSLS`: same arguments, attribute
    names, shapes and summary. The cross products run on the torch device and
    the weights are never densified.

    Parameters
    ----------
    y : array or pandas object, shape (n, 1)
        Dependent variable.
    x : array or pandas object, shape (n, kx)
        Exogenous variables, excluding the constant.
    yend : array or pandas object, shape (n, kstar)
        Endogenous variables.
    q : array or pandas object, shape (n, kq)
        External instruments (not containing variables of ``x``).
    w : libpysal.graph.Graph, libpysal.weights.W, sparse matrix or WeightsOperator
        Spatial weights; required for ``spat_diag`` and ``slx_lags > 0``.
    robust : {None, "white", "hac", "ogmm"}
        Robust covariance. ``"ogmm"`` is White's estimator for TSLS, as in
        spreg (only the summary label differs).
    gwk : kernel weights, optional
        Kernel weights for HAC: a libpysal ``Kernel``, a Graph with unit
        self-weights, a sparse matrix or :class:`~torchspreg.robust.KernelWeights`.
    slx_lags : int
        Spatial lags of ``x`` to add (SLX); ``W^j x`` for ``j = 1..slx_lags``.
    slx_vars : "All" or list of bool
        Columns of ``x`` to lag.
    sig2n_k : bool
        Use ``n - k`` for ``sig2``.
    spat_diag : bool
        Compute the Anselin-Kelejian test (needs ``w``; disabled with a
        warning for HAC).
    nonspat_diag : bool
        Compute the Durbin-Wu-Hausman test.
    regimes : list, array or pandas.Series, optional
        Regime of each observation: the result is a
        :class:`~torchspreg.TSLS_Regimes` (spreg's dispatch; ``slx_vars`` is
        passed on, which spreg drops).
    vm : bool
        Include the variance-covariance matrix in the summary.
    name_y, name_x, name_yend, name_q, name_w, name_gwk, name_ds : str or list
        Names for the summary.
    latex : bool
        LaTeX summary tables.
    device : str or torch.device, optional
        Device for n-length computation (``"cpu"``, ``"cuda"``, ``"mps"``).
    dtype : torch.dtype, optional
        Floating dtype (float64 by default; float32 on MPS).
    **kwargs
        Passed to ``TSLS_Regimes`` with ``regimes``; otherwise ignored.

    Attributes
    ----------
    betas, u, predy, vm, varb, hth, hthi, htz, zthhthi, pfora1a2
        As in :class:`BaseTSLS`.
    pr2 : float
        Squared correlation of ``y`` and ``predy``.
    std_err : numpy.ndarray
        Standard errors.
    z_stat : list of tuple
        z statistics and p-values.
    dwh : tuple of float
        Durbin-Wu-Hausman statistic (F with ``kstar`` and ``n - k - kstar``
        degrees of freedom) and p-value. Only with ``nonspat_diag=True``.
    ak_test : tuple of float
        Anselin-Kelejian statistic and p-value. Only with ``spat_diag=True``
        (not with HAC standard errors). It is the general case of
        :class:`~torchspreg.diagnostics_sp.AKtest` (``case="gen"``), as in
        spreg's summary, whereas ``AKtest`` defaults to ``case="nosp"``: on
        columbus (CRIME on INC and HOVAL, HOVAL instrumented by DISCBD, queen
        weights) ``ak_test[0]`` is 1.096 while ``AKtest(reg, w).ak`` is 3.751.
    robust : str
        ``"unadjusted"`` or the ``robust`` argument.
    name_z, name_h : list of str
        Names of ``z`` and of the instruments.
    title, summary : str
        Model title and spreg-formatted summary.
    output : pandas.DataFrame
        Coefficient table.

    Notes
    -----
    As in spreg, ``gwk`` is used whenever ``robust`` is set: ``robust="white"``
    (or ``"ogmm"``) with ``gwk`` gives the HAC estimate under a "White" label.

    Examples
    --------
    >>> import geopandas as gpd, libpysal
    >>> from libpysal.graph import Graph
    >>> gdf = gpd.read_file(libpysal.examples.get_path("columbus.shp"))
    >>> w = Graph.build_contiguity(gdf, rook=False).transform("r")
    >>> reg = TSLS(gdf[["CRIME"]], gdf[["INC"]], gdf[["HOVAL"]], gdf[["DISCBD"]],
    ...            w=w, spat_diag=True)
    >>> print(np.round(reg.betas.T, 5))
    [[88.4658   0.52004 -1.58217]]
    >>> round(float(reg.ak_test[0]), 3), round(float(reg.dwh[0]), 3)
    (1.096, 16.53)
    """

    def __init__(
        self,
        y,
        x,
        yend,
        q,
        w=None,
        robust=None,
        gwk=None,
        slx_lags=0,
        slx_vars="All",
        sig2n_k=False,
        spat_diag=False,
        nonspat_diag=True,
        regimes=None,
        vm=False,
        name_y=None,
        name_x=None,
        name_yend=None,
        name_q=None,
        name_w=None,
        name_gwk=None,
        name_ds=None,
        latex=False,
        device=None,
        dtype=None,
        **kwargs,
    ):
        if regimes is not None:
            from .twosls_regimes import TSLS_Regimes

            self.__class__ = TSLS_Regimes
            self.__init__(
                y=y,
                x=x,
                yend=yend,
                q=q,
                regimes=regimes,
                w=w,
                robust=robust,
                gwk=gwk,
                slx_lags=slx_lags,
                slx_vars=slx_vars,
                sig2n_k=sig2n_k,
                spat_diag=spat_diag,
                vm=vm,
                name_y=name_y,
                name_x=name_x,
                name_yend=name_yend,
                name_q=name_q,
                name_w=name_w,
                name_gwk=name_gwk,
                name_ds=name_ds,
                latex=latex,
                device=device,
                dtype=dtype,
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
        op = self._set_weights(
            w, name_w, device=device, dtype=dtype, required=spat_diag or slx_lags > 0
        )
        if op is not None:
            device, dtype = op.device, op.dtype
        else:
            device, dtype = resolve_device_dtype(device, dtype)
        kernel = check_robust(robust, gwk, self.n, device, dtype)
        if robust and kernel is None and gwk is not None:
            kernel = as_kernel(gwk, self.n, device, dtype)  # spreg's robust_vm
        if slx_lags > 0:
            x, self.name_x = _slx(op, x, self.name_x, slx_lags, slx_vars)
        self._fit_tsls(y, x, yend, q, None, robust, kernel, sig2n_k, device, dtype)

        self.title = "TWO STAGE LEAST SQUARES"
        if slx_lags > 0:
            self.title += " WITH SPATIALLY LAGGED X (2SLS-SLX)"
        self.name_z = self.name_x + self.name_yend
        self.name_h = C.USER.set_name_h(self.name_x, self.name_q)
        self.robust = C.USER.set_robust(robust)
        self.name_gwk = C.name_w(name_gwk, gwk)
        self._set_output(
            self.name_z,
            ["o"] + ["x"] * (len(self.name_x) - 1) + ["yend"] * len(self.name_yend),
        )
        diag_out = ""
        if nonspat_diag:
            self.dwh = tuple(np.float64(v) for v in self.torch_fit.dwh())
            diag_out += C._summary_dwh(self)
        if spat_diag:
            cache = SpatialDiagCache(self.u, self.z, op)
            res = cache.ak(self.varb, case="gen")
            self.ak_test = np.float64(res["ak"]), np.float64(res["p"])
            diag_out += _ak_summary(*self.ak_test)
        self._summarize(vm=vm, robust=robust, other_end=diag_out, latex=latex)
