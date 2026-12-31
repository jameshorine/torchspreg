"""Spatial panels: the block-diagonal weights operator, data preparation and
spreg's non-spatial panel estimators.

A balanced panel stacks ``T`` periods of ``N`` cross-sectional units, period
by period (time-major), so observation ``t * N + i`` is unit ``i`` in period
``t`` and the panel weights are :math:`I_T \\otimes W`.
:class:`PanelOperator` applies them to ``(N T, p)`` tensors through a
``(T, N, p)`` reshape: one product with ``W`` on an ``(N, T p)`` block, never
the Kronecker product. Its traces are ``T`` times those of ``W``.

:func:`prepare_panel` reproduces ``spreg.panel_utils.prepare_panel``: wide
(``N x T``) or long (time-major) input, variable names, first-omitted time
dummies and spatial lags of ``X`` per period (SLX). :class:`PooledOLS`,
:class:`PanelFE` and :class:`PanelRE` mirror the spreg classes of the same
name (``spreg.panel``), with the Swamy-Arora variance components and the
Hausman test in :class:`PanelRE`. The estimators only need means over ``T``
of ``(T, N, k)`` tensors and ``k x k`` solves; nothing ``N x N`` (or
``NT x NT``) is formed.

spreg helpers
-------------
==========================================  ================================
spreg helper                                torchspreg
==========================================  ================================
``panel_utils.prepare_panel``               :func:`prepare_panel` (any
                                            weights; lags on the device)
``panel_utils.check_panel``                 :func:`check_panel`
``panel_utils.demean_panel``                :func:`demean_panel` (no
                                            ``kron(J, I_N)``)
``panel_utils.time_inv_check``              :func:`time_inv_check`
``utils.get_lags(..., panel=True)``         :class:`PanelOperator`
``ols.BaseOLS``                             ``_ols`` (``k x k`` Gram on the
                                            device)
``output._nonspat_top``, ``output.output``  reused
``output._nonspat_mid``                     reimplemented (:mod:`torchspreg.
                                            diagnostics`)
==========================================  ================================

``spat_diag`` runs the Baltagi-Song-Koh LM tests
(:func:`~torchspreg.BSK_tests`), as spreg.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from scipy import stats

from . import _spreg_compat as C  # noqa: N812
from . import diagnostics as D  # noqa: N812
from ._attrdoc import attributes
from ._config import as_cpu64, to_cpu64, to_device
from ._facade import SpregFacade
from .models import spatial_lags
from .operators import WeightsOperator, as_operator, spreg_matmat
from .robust import robust_psi0

__all__ = [
    "PanelData",
    "PanelFE",
    "PanelFit",
    "PanelOperator",
    "PanelRE",
    "PooledOLS",
    "check_panel",
    "demean_panel",
    "hausman",
    "panel_means",
    "prepare_panel",
    "time_inv_check",
]

#: spreg helpers this module reimplements: spreg name -> how torchspreg does
#: it. Collected into :data:`torchspreg._spreg_compat.REIMPLEMENTED`.
_REIMPLEMENTED: dict[str, str] = {
    "spreg.panel_utils.prepare_panel": (
        "panel.prepare_panel: takes any weights; SLX lags by PanelOperator"
    ),
    "spreg.panel_utils.check_panel": (
        "panel.check_panel: the number of units instead of a libpysal W"
    ),
    "spreg.panel_utils.demean_panel": (
        "panel.demean_panel: means of a (T, N, k) view, no kron(J_T, I_N)"
    ),
    "spreg.panel_utils.time_inv_check": (
        "panel.time_inv_check: also on tensors, with a float32 threshold"
    ),
    "spreg.utils.get_lags (panel)": (
        "panel.PanelOperator: W per period on (N, T p) blocks, no kron(I_T, W)"
    ),
    "spreg.output._nonspat_mid (PooledOLS)": (
        "PooledOLS._nonspat_mid: torchspreg.diagnostics on the device"
    ),
}

_WIDE_WARN = (
    "Assuming panel is in wide format.\n"
    "y[:, 0] refers to T0, y[:, 1] refers to T1, etc.\n"
    "x[:, 0:T] refers to T periods of k1, x[:, T+1:2T] refers "
    "to k2, etc."
)
_LONG_WARN = (
    "Assuming panel is in long format.\n"
    "y[0:N] refers to T0, y[N+1:2N] refers to T1, etc.\n"
    "x[0:N] refers to T0, x[N+1:2N] refers to T1, etc."
)
_NOT_ROW_STD = "The weights are not row-standardized"
#: spreg's threshold on the variance of a demeaned column (time invariance)
_TIME_INV_TOL = 1e-12


# ---------------------------------------------------------------------------
# the (I_T kron W) operator
# ---------------------------------------------------------------------------
class PanelOperator(WeightsOperator):
    r"""Panel weights :math:`I_T \otimes W` for a balanced, time-major panel.

    Products act on ``(N T, p)`` tensors whose rows stack ``T`` periods of
    ``N`` units. They are computed through a ``(T, N, p)`` reshape as one
    product of ``W`` with an ``(N, T p)`` block, so the Kronecker product is
    never formed. Traces, diagonals and Hadamard forms come from the
    cross-sectional operator: every trace is ``T`` times that of ``W``.

    Parameters
    ----------
    op : WeightsOperator, Graph, W or sparse matrix
        Cross-sectional ``N x N`` weights (converted with
        :func:`~torchspreg.as_operator`).
    T : int
        Number of periods (at least 1).

    Attributes
    ----------
    op : WeightsOperator
        The cross-sectional operator.
    T, N : int
        Periods and cross-sectional units; ``n = N * T``.
    n_unit, n_negunit, n_isolates : int
        ``T`` times those of ``op`` (each eigenvalue of ``W`` has multiplicity
        ``T`` in :math:`I_T \otimes W`).

    Examples
    --------
    >>> import numpy as np, scipy.sparse as sp, torch
    >>> W = sp.csr_array(np.array([[0, 1.0], [1.0, 0]]))
    >>> P = PanelOperator(W, T=2)
    >>> P.matmat(torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float64))
    tensor([2., 1., 4., 3.], dtype=torch.float64)
    >>> P.n, P.trace_wtw
    (4, 4.0)
    """

    def __init__(self, op, T: int):
        if isinstance(op, PanelOperator):
            raise TypeError("op is already a PanelOperator; pass its .op")
        if not isinstance(op, WeightsOperator):
            op = as_operator(op)
        if int(T) != T or T < 1:
            raise ValueError(f"T must be a positive integer, got {T!r}")
        self.op, self.T, self.N = op, int(T), op.n
        self.n = self.T * op.n
        self.device, self.dtype = op.device, op.dtype
        # an operator that only implements products may not know its structure
        for key in ("row_standardized", "symmetric_pattern", "symmetrizable"):
            setattr(self, key, getattr(op, key, False))
        for key in ("n_unit", "n_negunit", "n_isolates"):
            setattr(self, key, self.T * getattr(op, key, 0))
        self._structure = {}

    # -- blocks ----------------------------------------------------------------
    def to_blocks(self, X):
        """View ``(N T, ...)`` data as ``(T, N, p)`` period blocks."""
        return X.reshape(self.T, self.N, -1)

    def from_blocks(self, B):
        """Stack ``(T, N, p)`` period blocks back into ``(N T, p)`` rows."""
        return B.reshape(self.T * self.N, -1)

    def _per_period(self, fn, X):
        p = X.shape[1]
        Z = X.reshape(self.T, self.N, p).permute(1, 0, 2).reshape(self.N, -1)
        Z = fn(Z.contiguous())
        return Z.reshape(self.N, self.T, p).permute(1, 0, 2).reshape(self.n, p)

    def _matmat(self, X):
        # SciPy's CSR kernel on the CPU in float64, as spreg's kron(I_T, W)
        return self._per_period(lambda Z: spreg_matmat(self.op, Z), X)

    def _rmatmat(self, X):
        return self._per_period(self.op._rmatmat, X)

    # -- traces (T times those of W) ---------------------------------------------
    def _compute_scalar(self, name):
        value = self.T * self.op._scalar(name)
        if name in self.op.estimate_se:
            self.estimate_se[name] = self.T * self.op.estimate_se[name]
        return value

    def _diag_wtw64(self):
        if "diag_wtw" not in self._structure:
            self._structure["diag_wtw"] = np.tile(self.op._diag_wtw64(), self.T)
            se = self.op.estimate_se.get("diag_wtw")
            if se is not None:
                self.estimate_se["diag_wtw"] = np.tile(se, self.T)
        return self._structure["diag_wtw"]

    def _form(self, e, kind):
        total, var, inexact = 0.0, 0.0, False
        for t in range(self.T):
            total += float(self.op._form(e[t * self.N : (t + 1) * self.N], kind))
            se = self.op.estimate_se.get(kind)
            if se is not None:
                inexact, var = True, var + se**2
        if inexact:
            self.estimate_se[kind] = math.sqrt(var)
        return total

    # -- conversion --------------------------------------------------------------
    def to(self, device=None, dtype=None) -> PanelOperator:
        """Return the panel operator on another device or dtype."""
        return PanelOperator(self.op.to(device, dtype), self.T)

    def to_scipy(self) -> sp.csr_array:
        r"""Return :math:`I_T \otimes W` as a float64 SciPy CSR array (CPU)."""
        W = sp.csr_array(self.op.to_scipy())
        return sp.csr_array(sp.block_diag([W] * self.T, format="csr"))

    def __repr__(self) -> str:
        return f"PanelOperator(T={self.T}, op={self.op!r})"


# ---------------------------------------------------------------------------
# period means, demeaning, time invariance
# ---------------------------------------------------------------------------
def panel_means(arr, t: int):
    """Means over the ``t`` periods of time-major panel data.

    Parameters
    ----------
    arr : ndarray or torch.Tensor, shape (n * t,) or (n * t, k)
        Panel data stacked period by period.
    t : int
        Number of periods.

    Returns
    -------
    ndarray or torch.Tensor, shape (n, k)
        Unit means :math:`\\bar z_i = T^{-1}\\sum_t z_{it}`, same type as
        ``arr``.
    """
    rows = arr.shape[0]
    if rows % t:
        raise ValueError(f"{rows} rows are not a multiple of t = {t}")
    return arr.reshape(t, rows // t, -1).mean(0)


def demean_panel(arr, n: int, t: int, phi: float = 0):
    """Within (or quasi-) demeaning of time-major panel data.

    ``spreg.panel_utils.demean_panel`` without the ``kron(J_T, I_N)`` matrix:
    the unit means come from a ``(t, n, k)`` view.

    Parameters
    ----------
    arr : ndarray or torch.Tensor, shape (n * t,) or (n * t, k)
        Panel data stacked period by period.
    n, t : int
        Cross-sectional units and periods.
    phi : float
        Weight from 0 to 1 kept on the unit means: ``0`` is the within
        transformation, ``1`` leaves the data unchanged and ``1 - theta`` is
        random-effects quasi-demeaning.

    Returns
    -------
    ndarray or torch.Tensor
        :math:`z_{it} - (1 - \\phi)\\bar z_i`, shape and type of ``arr``.

    Examples
    --------
    >>> import numpy as np
    >>> demean_panel(np.array([[1.0], [2.0], [3.0], [6.0]]), n=2, t=2).ravel()
    array([-1., -2.,  1.,  2.])
    """
    if arr.shape[0] != n * t:
        raise ValueError(f"expected {n * t} rows, got {arr.shape[0]}")
    blocks = arr.reshape(t, n, -1)
    out = blocks - (1 - phi) * blocks.mean(0)
    return out.reshape(arr.shape)


def _column_var(dem_x, x=None) -> tuple[np.ndarray, np.ndarray]:
    """Population variance of each demeaned column and its threshold.

    spreg's absolute ``1e-12`` assumes float64. On a float32 tensor the
    demeaning leaves rounding noise of order ``eps * |x|`` in a time-invariant
    column, so with the undemeaned ``x`` the threshold is raised to
    ``(64 eps max|x|)^2`` per column.
    """
    if isinstance(dem_x, torch.Tensor):
        X = dem_x.detach().reshape(dem_x.shape[0], -1)
        acc = torch.float32 if X.device.type == "mps" else torch.float64
        var = to_cpu64(X.to(acc).var(0, unbiased=False)).numpy()
        eps = torch.finfo(dem_x.dtype).eps
    else:
        X = np.asarray(dem_x, dtype=np.float64).reshape(np.shape(dem_x)[0], -1)
        var, eps = np.var(X, axis=0), np.finfo(np.float64).eps
    if eps < 1e-10 or x is None or X.shape[0] == 0:
        return var, np.full_like(var, _TIME_INV_TOL)
    x = torch.as_tensor(x).detach().reshape(X.shape[0], -1)
    scale = to_cpu64(x.abs().amax(0)).numpy()
    return var, np.maximum(_TIME_INV_TOL, (64 * eps * scale) ** 2)


def time_inv_check(dem_x, name_x, x=None) -> None:
    """Reject time-invariant regressors after the within transformation.

    ``spreg.panel_utils.time_inv_check``: a demeaned column with variance at
    most ``1e-12`` cannot be estimated by fixed effects.

    Parameters
    ----------
    dem_x : ndarray or torch.Tensor, shape (n * t, k)
        Demeaned regressors.
    name_x : list of str
        Their names.
    x : ndarray or torch.Tensor, shape (n * t, k), optional
        The regressors before demeaning. For a float32 ``dem_x`` their
        magnitude raises the threshold above the rounding of the demeaning
        (``(64 eps max|x|)^2``); without them float32 noise can pass.

    Raises
    ------
    ValueError
        Naming the time-invariant variables.
    """
    var, tol = _column_var(dem_x, x)
    invalid = np.flatnonzero(var <= tol)
    if invalid.size > 0:
        names = [name_x[i] for i in invalid]
        raise ValueError(
            f"Time-invariant variables detected: {', '.join(names)}. "
            "These cannot be estimated using the Within transformation. "
            "Please remove them from the input variables (x)."
        )


# ---------------------------------------------------------------------------
# data preparation
# ---------------------------------------------------------------------------
def _strip_digits(name: str) -> str:
    return "".join(c for c in name if not c.isdigit())


def check_panel(y, x, n, name_y=None, name_x=None):
    """Check a balanced panel and convert wide input to long (time-major).

    ``spreg.panel_utils.check_panel`` with the number of units ``n`` (or any
    weights with an ``n`` attribute) instead of a libpysal ``W``.

    Parameters
    ----------
    y : array or pandas object, shape (n, t) or (n * t, 1)
        Dependent variable, wide (one column per period) or long.
    x : array or pandas object, shape (n, k * t) or (n * t, k)
        Regressors without a constant. Wide columns are grouped by variable:
        ``x[:, 0:t]`` are the ``t`` periods of the first variable, and so on.
    n : int or object with ``n``
        Cross-sectional units.
    name_y : str or list of str, optional
        With ``t`` wide names (``HR70, HR80, ...``) the digits of the first
        are dropped (``HR``).
    name_x : list of str, optional
        ``k`` or ``k * t`` names; with ``k * t`` the digits of the first name
        of each variable are dropped.

    Returns
    -------
    bigy : ndarray, shape (n * t, 1)
    bigx : ndarray, shape (n * t, k)
    name_y, name_x
        Names (None when not given).
    t : int
        Number of periods.
    warn : str
        spreg's note on the assumed format.
    """
    n = int(getattr(n, "n", n))
    if isinstance(y, pd.Series | pd.DataFrame):
        if name_y is None:
            try:
                name_y = y.columns.to_list()
            except AttributeError:
                name_y = y.name
        y = y.to_numpy()
    if isinstance(x, pd.Series | pd.DataFrame):
        if name_x is None:
            try:
                name_x = x.columns.to_list()
            except AttributeError:
                name_x = x.name
        x = x.to_numpy()
    y, x = np.asarray(y), np.asarray(x)
    if y.ndim == 1:
        y = y.reshape(-1, 1)
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    if y.shape[0] % n:
        raise ValueError("y must be ntx1 or nxt, and w must be an nxn weights object.")
    if y.shape[1] > 1:  # wide
        warn = _WIDE_WARN
        N, T = y.shape
        k = x.shape[1] // T
        bigy = y.reshape((y.size, 1), order="F")
        bigx = np.hstack(
            [x[:, T * i : T * (i + 1)].reshape((N * T, 1), order="F") for i in range(k)]
        )
        if k == 0:
            bigx = np.empty((N * T, 0))
    else:  # long
        warn = _LONG_WARN
        T = y.shape[0] // n
        k = x.shape[1]
        bigy, bigx = y, x
    if name_y:
        if not isinstance(name_y, str | list):
            raise TypeError("name_y must either be strings or a list of strings.")
        if isinstance(name_y, list) and len(name_y) > 1:
            name_y = _strip_digits(name_y[0])
        elif isinstance(name_y, list) and len(name_y) == 1:
            name_y = name_y[0]
    if name_x:
        if len(name_x) != k * T and len(name_x) != k:
            raise ValueError(
                "Names of columns in X must have exactly either k or k*t elements."
            )
        if len(name_x) > k:
            name_x = [_strip_digits(name_x[i * T]) for i in range(k)]
    return bigy, bigx, name_y, name_x, T, warn


@dataclass
class PanelData:
    """Panel data prepared for estimation (:func:`prepare_panel`).

    Attributes
    ----------
    y : ndarray, shape (N T, 1)
        Dependent variable, time-major, float64.
    x : ndarray, shape (N T, k)
        Regressors: the constant (when added), the variables, the time
        dummies, then their spatial lags. float64.
    Y, X : torch.Tensor
        ``y`` and ``x`` on the operator's device and dtype.
    op : PanelOperator
        :math:`I_T \\otimes W`.
    N, T : int
        Units and periods.
    name_y : str
    name_x : list of str
    kx : int
        Columns of ``x`` before the spatial lags (constant and time dummies
        included).
    kwx : int
        Number of spatially lagged columns.
    kt : int
        Number of time dummies.
    slx_lags : int
    slx_vars : "all" or list of bool
        As spreg returns it (extended with False for the time dummies).
    title : str
        The model title with spreg's SLX suffix.
    warn : list of str or None
        spreg's input warnings.
    """

    y: np.ndarray
    x: np.ndarray
    Y: torch.Tensor
    X: torch.Tensor
    op: PanelOperator
    N: int
    T: int
    name_y: str
    name_x: list
    kx: int
    kwx: int
    kt: int
    slx_lags: int
    slx_vars: object
    title: str
    warn: list = field(default_factory=list)


def _as_tensor(a: np.ndarray) -> torch.Tensor:
    """Share memory with ``a`` unless it is read-only (e.g. from pandas)."""
    return torch.from_numpy(a if a.flags.writeable else a.copy())


def _cross_section(w, device, dtype) -> WeightsOperator:
    if w is None:
        raise ValueError("A weights matrix w must be provided to run this method.")
    if isinstance(w, PanelOperator):
        w = w.op
    with warnings.catch_warnings():  # panel OLS needs no row-standardized W
        warnings.filterwarnings("ignore", _NOT_ROW_STD)
        return as_operator(w, device=device, dtype=dtype)


def prepare_panel(
    y,
    x,
    w,
    name_y=None,
    name_x=None,
    slx_lags: int = 0,
    slx_vars="all",
    title: str = "",
    time_effects: bool = False,
    add_constant: bool = True,
    device=None,
    dtype=None,
) -> PanelData:
    """Prepare panel data as ``spreg.panel_utils.prepare_panel``.

    Converts wide input to long (time-major), drops constant columns, adds
    the constant, the time dummies (first period omitted) and the spatial
    lags of ``x`` per period (with :class:`PanelOperator`, on the device).

    Parameters
    ----------
    y : array or pandas object, shape (N, T) or (N T, 1)
        Dependent variable.
    x : array or pandas object, shape (N, k T) or (N T, k)
        Regressors without a constant (see :func:`check_panel`).
    w : Graph, W, sparse matrix, WeightsOperator or PanelOperator
        Cross-sectional weights (``N x N``); never densified.
    name_y, name_x : optional
        Names (see :func:`check_panel`).
    slx_lags : int
        Number of spatial lags of ``x``.
    slx_vars : "all" or list of bool
        Variables to lag (not the constant or the time dummies).
    title : str
        Model title; ``" WITH SLX"`` is appended with lags.
    time_effects : bool
        Add ``T - 1`` time dummies ``time_2, ..., time_T``.
    add_constant : bool
        Prepend a constant column.
    device, dtype
        Device and dtype of the tensors and the operator.

    Returns
    -------
    PanelData
    """
    warn = []
    C.USER.check_arrays(y, x)
    cross = _cross_section(w, device, dtype)
    periods = np.shape(y)[1] if np.ndim(y) == 2 else 1
    w0 = None
    if np.ndim(x) == 2 and np.shape(x)[1] % periods:  # wide, with a constant column
        x, name_x, w0 = C.USER.check_constant(x, name_x, just_rem=True)
        if x.shape[1] % periods:
            raise ValueError(
                f"wide x needs {periods} columns per variable, as y, but has "
                f"{x.shape[1]} columns that are not constant."
            )
    bigy, bigx, name_y, name_x, T, w1 = check_panel(y, x, cross.n, name_y, name_x)
    # after the conversion to long: a wide column is one period of a regressor,
    # which may be constant there only (spreg removes the column, #289)
    bigx, name_x, w2 = C.USER.check_constant(bigx, name_x, just_rem=True)
    warn.append(w0 or w2)
    if bigy.shape[0] != cross.n * T:  # spreg's check_weights(time=True)
        raise ValueError(
            f"y has {bigy.shape[0]} observations, not N * T = {cross.n} * {T}."
        )
    warn.append(w1)
    if add_constant:
        bigx, name_x, w2 = C.USER.check_constant(bigx, name_x)
        warn.append(w2)
    name_x = C.USER.set_name_x(name_x, bigx, constant=not add_constant)
    name_y = C.USER.set_name_y(name_y)
    bigy = np.asarray(bigy, dtype=np.float64)
    bigx = np.asarray(bigx, dtype=np.float64)
    N = cross.n

    kt = 0
    if time_effects and T > 1:
        dummies = np.repeat(np.eye(T), N, axis=0)[:, 1:]
        bigx = np.hstack((bigx, dummies))
        name_x = list(name_x) + [f"time_{t}" for t in range(2, T + 1)]
        kt = T - 1
    if slx_lags > 0 and kt > 0:
        n_orig = bigx.shape[1] - (1 if add_constant else 0) - kt
        if isinstance(slx_vars, str) and slx_vars.lower() == "all":
            slx_vars = [True] * n_orig + [False] * kt
        elif isinstance(slx_vars, list):
            if len(slx_vars) != n_orig:
                raise ValueError(
                    f"slx_vars length ({len(slx_vars)}) must equal the number of "
                    "exogenous variables excluding constant and time effects "
                    f"({n_orig})."
                )
            slx_vars = list(slx_vars) + [False] * kt
        else:
            raise ValueError("slx_vars must be 'all' or a list of booleans.")
    kx = bigx.shape[1]

    op = PanelOperator(cross, T)
    X = to_device(_as_tensor(bigx), op.device, op.dtype)
    Y = to_device(_as_tensor(bigy), op.device, op.dtype)
    if slx_lags > 0:
        title += " WITH SLX"
        start = 1 if add_constant else 0
        names = list(name_x[start:])
        if isinstance(slx_vars, list) and len(slx_vars) != len(names):
            raise ValueError("Mismatch number of columns and length slx_vars")
        sel = slx_vars if isinstance(slx_vars, list) else "All"
        with torch.no_grad(), warnings.catch_warnings():
            warnings.filterwarnings("ignore", _NOT_ROW_STD)
            WX, lag_names = spatial_lags(
                op, X[:, start:], slx_lags, vars=sel, names=names
            )
        bigx = np.hstack([bigx, as_cpu64(WX)])
        # on the CPU in float64, share bigx instead of holding a second copy
        cpu64 = X.device.type == "cpu" and X.dtype == torch.float64
        X = torch.from_numpy(bigx) if cpu64 else torch.cat([X, WX], dim=1)
        name_x = list(name_x) + lag_names
    kwx = bigx.shape[1] - kx
    return PanelData(
        y=bigy,
        x=bigx,
        Y=Y,
        X=X,
        op=op,
        N=N,
        T=T,
        name_y=name_y,
        name_x=list(name_x),
        kx=kx,
        kwx=kwx,
        kt=kt,
        slx_lags=slx_lags,
        slx_vars=slx_vars,
        title=title,
        warn=warn,
    )


# ---------------------------------------------------------------------------
# k x k algebra
# ---------------------------------------------------------------------------
@dataclass
class _OLS:
    xtx: np.ndarray
    xtxi: np.ndarray
    betas: np.ndarray
    U: torch.Tensor
    utu: float


def _sumsq(U: torch.Tensor) -> float:
    return float(to_cpu64(U.detach()).square().sum())


#: relative eigenvalue below which the equilibrated X'X is singular (#145)
_RANK_RTOL = 1e-10


def _gram_solve(xtx: np.ndarray, xty: np.ndarray, solve=np.linalg.solve) -> np.ndarray:
    """``np.linalg.solve(xtx, xty)``, or the pseudo-inverse when the Gram
    matrix ``xtx`` is singular (#145).

    The rank is decided on ``D^-1/2 X'X D^-1/2`` (D = diag X'X), so it does not
    depend on the columns' scales, with a cut at 1e-10 of the largest
    eigenvalue: ``X'X`` squares ``cond(X)``, so its null directions sit ~1e-16
    relative, within 10x of numpy's default ``k * eps`` cut, where the decision
    would follow the BLAS's rounding.
    """
    d = np.diag(xtx)
    s = np.where(d > 0, 1 / np.sqrt(np.where(d > 0, d, 1)), 0.0)
    xs = s[:, None] * xtx * s
    if np.linalg.matrix_rank(xs, hermitian=True, rtol=_RANK_RTOL) < len(d):
        pinv = np.linalg.pinv(xs, hermitian=True, rtol=_RANK_RTOL)
        return s[:, None] * (pinv @ (s[:, None] * xty))
    return solve(xtx, xty)


def _ols(Y: torch.Tensor, X: torch.Tensor, *, solve: bool = False) -> _OLS:
    """``spreg.ols.BaseOLS`` core: Gram on the device, ``k x k`` on the CPU.

    ``solve`` uses ``np.linalg.solve`` (spreg's between regression) and the
    pseudo-inverse, spreg's fallback, for a rank-deficient ``X'X``
    (:func:`_gram_solve`). The rank is checked first: ``solve`` on a
    numerically singular ``X'X`` (the time dummies of a two-way model, whose
    unit means are constant) returns a rounding-dependent answer instead of
    raising.
    """
    k = X.shape[1]
    G = D.gram(X, Y)
    xtx, xty = G[:k, :k], G[:k, k:]
    if solve:
        xtxi = None
        betas = _gram_solve(xtx, xty)
    else:
        xtxi = np.linalg.inv(xtx)
        betas = xtxi @ xty
    U = Y - X @ to_device(torch.from_numpy(betas), X.device, X.dtype)
    return _OLS(xtx, xtxi, betas, U, _sumsq(U))


def hausman(beta_fe, vm_fe, beta_re, vm_re):
    """Classic Hausman (1978) test of random against fixed effects.

    :math:`H = (b_{FE} - b_{RE})'(V_{FE} - V_{RE})^{-1}(b_{FE} - b_{RE})`,
    chi-squared with ``len(beta_fe)`` degrees of freedom; not robust to
    spatial autocorrelation.

    Parameters
    ----------
    beta_fe, beta_re : array_like, shape (q, 1)
        Within and random-effects coefficients of the time-varying regressors.
    vm_fe, vm_re : array_like, shape (q, q)
        Their covariance matrices.

    Returns
    -------
    stat, pvalue : float
        NaN when :math:`V_{FE} - V_{RE}` is singular; ``stat`` is negative
        when it is indefinite.
    ok : bool
        False when the inversion failed.

    Examples
    --------
    >>> import numpy as np
    >>> stat, p, ok = hausman([[1.0]], [[2.0]], [[0.0]], [[1.0]])
    >>> float(stat), ok
    (1.0, True)
    """
    b_diff = np.asarray(beta_fe, dtype=np.float64) - np.asarray(
        beta_re, dtype=np.float64
    )
    v_diff = np.asarray(vm_fe, dtype=np.float64) - np.asarray(vm_re, dtype=np.float64)
    try:
        stat = (b_diff.T @ np.linalg.inv(v_diff) @ b_diff)[0, 0]
    except np.linalg.LinAlgError:
        return np.nan, np.nan, False
    return stat, 1 - stats.chi2.cdf(stat, df=b_diff.shape[0]), True


@dataclass
class PanelFit:
    """Torch-side result of a panel estimator (``torch_fit`` of the facades).

    Attributes
    ----------
    data : PanelData
        Prepared data, with the tensors and the :class:`PanelOperator`.
    betas : ndarray, shape (k, 1)
    vm : ndarray, shape (k, k)
    U : torch.Tensor, shape (N T, 1)
        The model's residuals on the device (within residuals for
        :class:`PanelFE`).
    extra : dict
        Model-specific quantities (variance components, within and between
        fits).
    """

    data: PanelData
    betas: np.ndarray
    vm: np.ndarray
    U: torch.Tensor
    extra: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# facades
# ---------------------------------------------------------------------------
_TEST_HEAD = "TEST                             DF        VALUE           PROB\n"


def _f64(d: dict) -> dict:
    return {k: (v if isinstance(v, int) else np.float64(v)) for k, v in d.items()}


def _bsk(reg, data: PanelData, which, spreg_compat=False):
    """The BSK table on the fit's panel operator, and its summary rows."""
    from .diagnostics_panel import _bsk, _bsk_text

    reg.bsk = _bsk(reg, data.op, which, spreg_compat=spreg_compat)
    return _bsk_text(reg.bsk)


class _PanelFacade(SpregFacade):
    """Shared steps of the panel facades."""

    def _prepare(self, y, x, w, *, title, add_constant, **kw) -> PanelData:
        data = prepare_panel(y, x, w, title=title, add_constant=add_constant, **kw)
        self.title = data.title
        self.name_y, self.name_x = data.name_y, data.name_x
        self.slx_lags, self.slx_vars = data.slx_lags, data.slx_vars
        self.t = data.T
        for warn in data.warn:
            C.set_warn(self, warn)
        self.k = data.x.shape[1]
        return data

    def _names(self, name_ds, name_w, w) -> None:
        self.name_ds = C.USER.set_name_ds(name_ds)
        self.name_w = C.name_w(name_w, w)

    def _top(self) -> str:
        """spreg's ``_nonspat_top`` without the F test's division warning.

        The F test divides by ``k - 1``: zero for PanelFE with one regressor.
        """
        with np.errstate(divide="ignore", invalid="ignore"):
            return C._nonspat_top(self)

    def _var_types(self, data: PanelData, constant: bool) -> list:
        head = ["o"] + ["x"] * (data.kx - 1) if constant else ["x"] * data.kx
        return head + ["wx"] * data.kwx


@attributes(
    (
        "device dtype mean_y name_ds name_w name_x name_y other_mid other_top output "
        "robust sig2ML sig2n sig2n_k slx_lags slx_vars std_y title utu warning x y"
    ),
    nonspat_diag="breusch_pagan jarque_bera koenker_bassett mulColli",
)
class PooledOLS(_PanelFacade):
    """Pooled OLS for panel data, with spreg's interface.

    The counterpart of :class:`spreg.PooledOLS`: the ``T`` periods are
    stacked and estimated by OLS, optionally with time dummies and spatial
    lags of ``x``. The Gram matrix is formed on the device; the rest is
    ``k x k``.

    Parameters
    ----------
    y : array or pandas object, shape (N, T) or (N T, 1)
        Dependent variable, wide or long (time-major).
    x : array or pandas object, shape (N, k T) or (N T, k)
        Regressors without a constant (see :func:`check_panel`).
    w : Graph, W, sparse matrix, WeightsOperator or PanelOperator
        Cross-sectional weights; required (as in spreg) for the panel size
        and the spatial lags.
    slx_lags : int
        Number of spatial lags of ``x`` (SLX).
    slx_vars : "all" or list of bool
        Variables to lag.
    time_effects : bool
        Include time dummies (first period omitted).
    robust : {None, "white"}
        White standard errors. spreg's ``PooledOLS`` takes no ``gwk``, so
        ``"hac"`` is rejected.
    vm : bool
        Include the variance-covariance matrix in the summary.
    nonspat_diag : bool
        Multicollinearity, normality and heteroskedasticity tests
        (:mod:`torchspreg.diagnostics`).
    spat_diag : bool
        Run the Baltagi-Song-Koh tests in ``BSK_list``
        (:func:`~torchspreg.BSK_tests`); stored as ``bsk``.
    BSK_list : "all", str or list of str
        Tests for ``spat_diag``.
    spreg_compat : bool
        spreg main's LMJ p-value (see :func:`~torchspreg.BSK_tests`).
    name_y, name_x, name_w, name_ds : optional
        Names for the summary.
    latex : bool
        LaTeX summary tables.
    device : str or torch.device, optional
        Device for the n-length work.
    dtype : torch.dtype, optional
        Floating dtype (float64 by default; float32 on MPS).

    Attributes
    ----------
    betas : ndarray, shape (k, 1)
    u, predy : ndarray, shape (N T, 1)
    vm, xtx, xtxi : ndarray, shape (k, k)
    sig2 : float
        ``u'u / (n - k)``.
    n, t, k : int
        Observations (``N T``), periods and coefficients.
    r2, ar2, f_stat, logll, aic, schwarz, std_err, t_stat
        Fit statistics, as spreg.
    bsk : pandas.DataFrame
        The BSK tests. Only with ``spat_diag=True``.
    summary : str
    torch_fit : PanelFit

    Examples
    --------
    >>> import numpy as np, scipy.sparse as sp
    >>> rng = np.random.default_rng(0)
    >>> N, T = 50, 3
    >>> W = sp.diags_array([np.ones(N - 1), np.ones(N - 1)], offsets=[-1, 1])
    >>> x = rng.normal(size=(N * T, 1))
    >>> y = 1.0 + 2.0 * x + rng.normal(scale=0.1, size=(N * T, 1))
    >>> m = PooledOLS(y, x, W)
    >>> np.round(m.betas.ravel(), 1)
    array([1., 2.])
    """

    def __init__(
        self,
        y,
        x,
        w,
        slx_lags=0,
        slx_vars="all",
        time_effects=False,
        robust=None,
        vm=False,
        nonspat_diag=False,
        spat_diag=True,
        BSK_list=("LMJ", "LM1", "LM2"),  # noqa: N803 (spreg's name)
        name_y=None,
        name_x=None,
        name_w=None,
        name_ds=None,
        latex=False,
        device=None,
        dtype=None,
        spreg_compat=False,
    ):
        if robust is not None and robust != "white":
            raise ValueError(
                f"robust={robust!r} is not supported by PooledOLS: use None or "
                "'white' (spreg's PooledOLS takes no kernel weights for HAC)."
            )
        data = self._prepare(
            y,
            x,
            w,
            title="POOLED OLS PANEL",
            add_constant=True,
            name_y=name_y,
            name_x=name_x,
            slx_lags=slx_lags,
            slx_vars=slx_vars,
            time_effects=time_effects,
            device=device,
            dtype=dtype,
        )
        if time_effects:
            self.title += " WITH TIME DUMMIES"
        fit = _ols(data.Y, data.X)
        n, k = data.x.shape
        U = fit.U
        if robust is not None:
            psi0 = robust_psi0(data.X, U) * (n / (n - k))
            vmat = fit.xtxi @ psi0 @ fit.xtxi
        else:
            vmat = (fit.utu / (n - k)) * fit.xtxi
        u = as_cpu64(U)
        self._set_fit(
            PanelFit(data, fit.betas, vmat, U),
            data.op,
            x=data.x,
            xtx=fit.xtx,
            xtxi=fit.xtxi,
            betas=fit.betas,
            u=u,
            predy=data.y - u,
            y=data.y,
        )
        self.sig2 = self.sig2n_k
        self.vm = vmat
        self._names(name_ds, name_w, w)
        self.robust = C.USER.set_robust(robust)
        self._set_output(self.name_x, self._var_types(data, constant=True))
        self.other_top = self._top()
        self.other_mid = self._nonspat_mid(U, data.X) if nonspat_diag else ""
        other_end = ""
        if spat_diag:
            other_end = "\nSPATIAL DIAGNOSTIC TESTS\n" + f"{'-' * 84}\n" + _TEST_HEAD
            which = BSK_list if isinstance(BSK_list, str) else list(BSK_list)
            other_end += _bsk(self, data, which, spreg_compat)
        self._summarize(vm=vm, robust=robust, other_end=other_end, latex=latex)

    def _nonspat_mid(self, U, X) -> str:
        """spreg's ``_nonspat_mid`` (without the White test) on the device."""
        self.mulColli = D.condition_index(self.xtx)
        self.jarque_bera = _f64(D.jarque_bera(U))
        self.breusch_pagan = _f64(D.breusch_pagan(U, X))
        self.koenker_bassett = _f64(D.koenker_bassett(U, X))
        jb, bp, kb = self.jarque_bera, self.breusch_pagan, self.koenker_bassett
        out = "\nREGRESSION DIAGNOSTICS\n"
        if self.mulColli:
            out += f"MULTICOLLINEARITY CONDITION NUMBER {self.mulColli:15.3f}\n\n"
        out += "TEST ON NORMALITY OF ERRORS\n" + _TEST_HEAD
        out += f"{'Jarque-Bera':<27s}      {jb['df']:2d} {jb['jb']:14.3f}"
        out += f"        {jb['pvalue']:9.4f}\n\n"
        out += "DIAGNOSTICS FOR HETEROSKEDASTICITY\nRANDOM COEFFICIENTS\n" + _TEST_HEAD
        for name, d, key in (
            ("Breusch-Pagan test", bp, "bp"),
            ("Koenker-Bassett test", kb, "kb"),
        ):
            out += f"{name:<27s}      {d['df']:2d}   {d[key]:12.3f}"
            out += f"        {d['pvalue']:9.4f}\n"
        return out


@attributes(
    (
        "aic device dtype f_stat k logll mean_y n name_ds name_w name_x name_y "
        "other_mid other_top output pr2 predy schwarz sig2ML sig2n sig2n_k slx_lags "
        "slx_vars std_err std_y t title utu warning x y z_stat"
    ),
)
class PanelFE(_PanelFacade):
    """Fixed effects (within) panel regression, with spreg's interface.

    The counterpart of :class:`spreg.PanelFE`: one-way (unit effects) or,
    with ``time_effects``, two-way through time dummies. The data are
    demeaned by unit with means over the ``T`` periods of ``(T, N, k)``
    tensors; time-invariant regressors raise ``ValueError``.

    Parameters
    ----------
    y, x, w, slx_lags, slx_vars, time_effects, vm
        As :class:`PooledOLS` (no constant is added).
    name_y, name_x, name_w, name_ds, latex
        As :class:`PooledOLS`.
    device : str or torch.device, optional
        Device for the n-length work.
    dtype : torch.dtype, optional
        Floating dtype (float64 by default; float32 on MPS).

    Attributes
    ----------
    betas : ndarray, shape (k, 1)
        Within estimates.
    u : ndarray, shape (N T, 1)
        Within residuals (spreg's ``u``); ``predy = y - u``.
    fixed_effects, mu_i : ndarray, shape (N, 1)
        Unit effects :math:`\\bar y_i - \\bar x_i'\\beta` (the same array).
    mean_mu_i : float
        Their mean.
    sig2 : float
        ``u'u / (N T - N - k)``.
    df_resid : int
        ``N T - N - k``.
    vm, xtxi : ndarray, shape (k, k)
    summary : str
    torch_fit : PanelFit

    Examples
    --------
    >>> import numpy as np, scipy.sparse as sp
    >>> rng = np.random.default_rng(0)
    >>> N, T = 50, 4
    >>> W = sp.diags_array([np.ones(N - 1), np.ones(N - 1)], offsets=[-1, 1])
    >>> mu = np.tile(rng.normal(size=(N, 1)), (T, 1))
    >>> x = rng.normal(size=(N * T, 1)) + mu
    >>> y = 2.0 * x + mu + rng.normal(scale=0.1, size=(N * T, 1))
    >>> m = PanelFE(y, x, W)
    >>> np.round(m.betas.ravel(), 1)
    array([2.])

    Difference-in-differences with spatial spillovers: ``slx_lags`` adds the
    exposure :math:`W D_t` to a two-way model (true effects 1.0 and 0.6).

    >>> W = sp.csr_array(W / W.sum(1)[:, None])
    >>> d = np.outer(np.arange(T) >= 2, rng.random(N) < 0.4).astype(float)
    >>> y = mu.reshape(T, N) + 1.0 * d + 0.6 * d @ W.T
    >>> y = y.reshape(-1, 1) + rng.normal(scale=0.01, size=(N * T, 1))
    >>> m = PanelFE(
    ...     y, d.reshape(-1, 1), W, slx_lags=1, time_effects=True, name_x=["D"]
    ... )
    >>> effects = dict(zip(m.name_x, m.betas.ravel().round(1).tolist()))
    >>> effects["D"], effects["W_D"]
    (1.0, 0.6)
    """

    def __init__(
        self,
        y,
        x,
        w,
        slx_lags=0,
        slx_vars="all",
        time_effects=False,
        vm=False,
        name_y=None,
        name_x=None,
        name_w=None,
        name_ds=None,
        latex=False,
        device=None,
        dtype=None,
    ):
        data = self._prepare(
            y,
            x,
            w,
            title="FIXED EFFECTS PANEL ",
            add_constant=False,
            name_y=name_y,
            name_x=name_x,
            slx_lags=slx_lags,
            slx_vars=slx_vars,
            time_effects=time_effects,
            device=device,
            dtype=dtype,
        )
        self.title += "(TWO-WAY)" if time_effects else "(ONE-WAY)"
        N, T = data.N, data.T
        NT, k = data.x.shape
        Y, X = data.Y, data.X
        Yd, Xd = demean_panel(Y, N, T), demean_panel(X, N, T)
        time_inv_check(Xd, self.name_x, X)
        fit = _ols(Yd, Xd)
        del Yd, Xd
        b = to_device(torch.from_numpy(fit.betas), X.device, X.dtype)
        mu = as_cpu64(panel_means(Y - X @ b, T)).reshape(-1, 1)
        u = as_cpu64(fit.U)
        df_resid = NT - N - k
        sig2 = np.float64(fit.utu) / df_resid
        vmat = sig2 * fit.xtxi
        self._set_fit(
            PanelFit(data, fit.betas, vmat, fit.U, {"fixed_effects": mu}),
            data.op,
            y=data.y,
            x=data.x,
            betas=fit.betas,
            fixed_effects=mu,
            u=u,
            predy=data.y - u,
            xtxi=fit.xtxi,
            df_resid=df_resid,
            sig2=sig2,
        )
        self.vm = vmat
        self.std_err = np.sqrt(np.diag(vmat))
        self._names(name_ds, name_w, w)
        self._set_output(self.name_x, self._var_types(data, constant=False))
        self.other_top, self.other_mid = self._top(), ""
        self.mean_mu_i = self.fixed_effects.mean()
        self.mu_i = self.fixed_effects
        self.other_top += f"{'Individual FE mean':<20s}:{self.mean_mu_i:12.4f}\n"
        self._summarize(vm=vm, other_end="", latex=latex)


@attributes(
    (
        "aic device dtype f_stat k logll mean_y n name_ds name_w name_x name_y "
        "other_mid other_top output pr2 schwarz sig2ML sig2n sig2n_k slx_lags slx_vars "
        "std_err std_y t title utu warning x y z_stat"
    ),
)
class PanelRE(_PanelFacade):
    """Random effects (GLS) panel regression, with spreg's interface.

    The counterpart of :class:`spreg.PanelRE`: Swamy-Arora variance
    components from the within and between regressions, quasi-demeaning with
    :math:`\\theta = 1 - \\sqrt{\\sigma^2_\\varepsilon /
    (\\sigma^2_\\varepsilon + T\\sigma^2_\\mu)}`, and the classic Hausman
    test of the random against the fixed effects estimator (not robust to
    spatial autocorrelation). A negative :math:`\\sigma^2_\\mu` is set to 0
    with a warning in the summary (pooled OLS); a singular Hausman difference
    gives NaN with a warning.

    Parameters
    ----------
    y, x, w, slx_lags, slx_vars, time_effects, vm
        As :class:`PooledOLS`.
    name_y, name_x, name_w, name_ds, latex
        As :class:`PooledOLS`.
    spat_diag : bool
        Run the Baltagi-Song-Koh ``LMC_spatial`` test
        (:func:`~torchspreg.BSK_tests`); stored as ``bsk``.
    device : str or torch.device, optional
        Device for the n-length work.
    dtype : torch.dtype, optional
        Floating dtype (float64 by default; float32 on MPS).

    Attributes
    ----------
    betas : ndarray, shape (k, 1)
    u, predy : ndarray, shape (N T, 1)
        Residuals and predictions of the untransformed model.
    vm : ndarray, shape (k, k)
    sig2 : float
        Residual variance of the quasi-demeaned regression (divided by n).
    sigma2_epsilon, sigma2_mu : float
        Idiosyncratic and individual variance components.
    theta : float
        Quasi-demeaning weight (0 is pooled OLS, 1 fixed effects).
    hausman_stat, hausman_p : float
        Hausman statistic and p-value (NaN when it cannot be computed). As in
        spreg, the statistic is negative when :math:`V_{FE} - V_{RE}` is not
        positive definite (often when RE is badly inconsistent).
    hausman_df : int
        Number of time-varying regressors compared.
    bsk : pandas.DataFrame
        The ``LMC_spatial`` test. Only with ``spat_diag=True``.
    summary : str
    torch_fit : PanelFit

    Examples
    --------
    >>> import numpy as np, scipy.sparse as sp
    >>> rng = np.random.default_rng(0)
    >>> N, T = 200, 4
    >>> W = sp.diags_array([np.ones(N - 1), np.ones(N - 1)], offsets=[-1, 1])
    >>> mu = np.tile(rng.normal(size=(N, 1)), (T, 1))
    >>> x = rng.normal(size=(N * T, 1))
    >>> y = 1.0 + 2.0 * x + mu + rng.normal(size=(N * T, 1))
    >>> m = PanelRE(y, x, W)
    >>> bool(np.abs(m.betas.ravel() - [1.0, 2.0]).max() < 0.2), bool(0 < m.theta < 1)
    (True, True)
    """

    def __init__(
        self,
        y,
        x,
        w,
        slx_lags=0,
        slx_vars="all",
        time_effects=False,
        spat_diag=True,
        vm=False,
        name_y=None,
        name_x=None,
        name_w=None,
        name_ds=None,
        latex=False,
        device=None,
        dtype=None,
    ):
        data = self._prepare(
            y,
            x,
            w,
            title="RANDOM EFFECTS PANEL ",
            add_constant=True,
            name_y=name_y,
            name_x=name_x,
            slx_lags=slx_lags,
            slx_vars=slx_vars,
            time_effects=time_effects,
            device=device,
            dtype=dtype,
        )
        self.title += "(TWO-WAY)" if time_effects else "(ONE-WAY)"
        N, T = data.N, data.T
        NT, k = data.x.shape
        Y, X = data.Y, data.X
        ym, xm = panel_means(Y, T), panel_means(X, T)

        # within estimation on the time-varying columns
        Xd = demean_panel(X, N, T)
        var, tol = _column_var(Xd, X)
        valid = var > tol
        n_valid = int(valid.sum())
        beta_fe = xtxi_fe = None
        Yd = demean_panel(Y, N, T)
        if n_valid > 0:
            within = _ols(
                Yd, Xd[:, torch.from_numpy(np.flatnonzero(valid)).to(X.device)]
            )
            beta_fe, xtxi_fe, sse_fe = within.betas, within.xtxi, within.utu
        else:
            sse_fe = _sumsq(Yd)
        del Xd, Yd
        df_fe = NT - N - np.sum(valid)
        self.sigma2_epsilon = np.float64(sse_fe) / df_fe

        # between estimation on the unit means (without the time dummies)
        non_time = np.ones(k, dtype=bool)
        if time_effects:
            non_time[(data.kx - (T - 1)) : data.kx] = False
        cols = torch.from_numpy(np.flatnonzero(non_time)).to(X.device)
        between = _ols(ym, xm[:, cols], solve=True)
        sigma2_b = np.float64(between.utu) / (N - int(non_time.sum()))
        self.sigma2_mu = sigma2_b - (self.sigma2_epsilon / T)
        if self.sigma2_mu < 0:
            self.sigma2_mu = 0.0
            C.set_warn(
                self, "WARNING: Random effects variance is negative (Sigma2_mu=0)."
            )
        denom = self.sigma2_epsilon + T * self.sigma2_mu
        self.theta = 1 - np.sqrt(self.sigma2_epsilon / denom)

        # GLS by quasi-demeaning
        theta = float(self.theta)
        gls = _ols(demean_panel(Y, N, T, 1 - theta), demean_panel(X, N, T, 1 - theta))
        b = to_device(torch.from_numpy(gls.betas), X.device, X.dtype)
        U = Y - X @ b
        u = as_cpu64(U)
        sig2 = np.float64(gls.utu) / NT
        vmat = sig2 * gls.xtxi
        self._set_fit(
            PanelFit(
                data,
                gls.betas,
                vmat,
                U,
                {"beta_fe": beta_fe, "xtxi_fe": xtxi_fe, "beta_between": between.betas},
            ),
            data.op,
            y=data.y,
            x=data.x,
            betas=gls.betas,
            predy=data.y - u,
            u=u,
            sig2=sig2,
        )
        self.sig2n = sig2
        self.vm = vmat
        self.std_err = np.sqrt(np.diag(vmat))

        # Hausman test
        self.hausman_df = np.sum(valid)
        self.hausman_stat = self.hausman_p = np.nan
        if beta_fe is not None and self.hausman_df > 0:
            self.hausman_stat, self.hausman_p, ok = hausman(
                beta_fe,
                self.sigma2_epsilon * xtxi_fe,
                gls.betas[valid],
                vmat[np.ix_(valid, valid)],
            )
            if not ok:
                C.set_warn(self, "Hausman test failed (matrix inversion error).")

        self._names(name_ds, name_w, w)
        self._set_output(self.name_x, self._var_types(data, constant=True))
        self.other_top, self.other_mid = self._top(), ""
        rule = f"{'-' * 84}\n"
        other_end = "\nVARIANCE COMPONENTS ESTIMATES\n" + rule
        other_end += f"Sigma2_epsilon (Idiosyncratic)    {self.sigma2_epsilon:12.4f}\n"
        other_end += f"Sigma2_mu (Individual)            {self.sigma2_mu:12.4f}\n"
        other_end += f"Theta (Quasi-demeaning weight)    {self.theta:12.4f}\n"
        other_end += rule
        if spat_diag or not np.isnan(self.hausman_stat):
            other_end += "\nDIAGNOSTIC TESTS\n" + rule + _TEST_HEAD
        if not np.isnan(self.hausman_stat):
            other_end += (
                f"Hausman Specification Test     {self.hausman_df:3d}   "
                f"{self.hausman_stat:12.4f}       {self.hausman_p:8.5f}\n"
            )
        if spat_diag:
            other_end += _bsk(self, data, ["LMC_spatial"])
        self._summarize(vm=vm, other_end=other_end, latex=latex)
