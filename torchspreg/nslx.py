r"""Nonlinear SLX model with distance-decay weights (``spreg.nslx``).

The nonlinear SLX model of spreg lags selected regressors with weights that
decay with distance at an estimated rate:

.. math::

    y = X \beta + \sum_{i=1}^{h} W(\alpha_i) x_i + \varepsilon,
    \qquad W(\alpha)_{ij} = \exp(-\alpha\, d_{ij})
    \ \text{or}\ (1 - d_{ij})^{\alpha},

where :math:`d_{ij}` is the distance from :math:`i` to its :math:`j`-th of
``k`` nearest neighbours divided by the distance to the ``k``-th one (the
``"exponential"`` and ``"power"`` transforms of ``spreg.utils.make_wnslx``).
The lag enters with coefficient one, so each :math:`\alpha_i` is the only
parameter of its term. The parameters minimize the sum of squared residuals.

Both transforms are :math:`m_{ij} \exp(\alpha a_{ij})`, with
:math:`a = -d` (exponential) or :math:`a = \log(1 - d)` (power; entries with
zero weight are masked by :math:`m`), so the weights are recomputed on the
device elementwise from ``n x k`` arrays: the neighbour graph is built once
(a k-d tree on the CPU, :func:`nslx_weights`), and nothing ``n x n`` is formed.

Estimation (:func:`fit_nslx`)
-----------------------------
For given :math:`\alpha`, :math:`\beta` is the least-squares fit of
:math:`y - \sum_i W(\alpha_i) x_i` on :math:`X` (variable projection), so the
search is over :math:`\alpha` alone: Levenberg-Marquardt with Kaufman's
Jacobian :math:`-M_X G`, where :math:`G = [\partial W(\alpha_i) x_i /
\partial \alpha_i]` comes from reverse-mode autograd: row :math:`r` of
column :math:`i` depends on :math:`\alpha_i` alone, so one backward pass
through a per-row copy of :math:`\alpha` gives all of :math:`G` (forward-mode
AD would load TorchScript, deprecated on Python 3.14). Each iteration is
``n``-length work on the device; the ``h x h`` step is float64 algebra on the
CPU.

The covariance is the Gauss-Newton matrix
:math:`\hat\sigma^2 (J'J)^{-1}` with :math:`J = [X, G]` and
:math:`\hat\sigma^2 = \mathrm{SSR}/n` (``var_flag=1``), or
:math:`\hat\sigma^2 (\tfrac12 H)^{-1}` with :math:`H` the exact Hessian of the
sum of squares (``var_flag=0``; the second derivatives also from autograd).

Differences from spreg
----------------------
The coefficients reproduce spreg's wherever its BFGS search converges (spreg
stops with "precision loss" about 1e-6 relative from the minimum). The
covariance does not, by design:

* spreg's analytic exponential gradient carries an extra
  :math:`\log(\alpha d)` factor, and its power gradient is NaN (the ``k``-th
  neighbour has weight zero and its log is taken);
* its ``var_flag=1`` matrix drops the covariance between :math:`\beta` and
  :math:`\alpha`;
* its ``var_flag=0`` matrix (BFGS ``hess_inv`` of the sum of squares times
  :math:`\hat\sigma^2`) is about half the variance.

``NSLX(..., spreg_compat=True)`` reproduces spreg's ``var_flag=1`` matrix
(block diagonal, spreg's gradients) and, for ``var_flag=0``,
:math:`\hat\sigma^2 H^{-1}` with the exact Hessian in place of BFGS's
approximation. The power transform also fails in spreg whenever its BFGS
search makes an :math:`\alpha` negative (zero weights raised to a negative
power); here zero weights stay zero.

Examples
--------
>>> import geopandas as gpd, libpysal, numpy as np, torchspreg
>>> dfs = gpd.read_file(libpysal.examples.get_path("Chi-SDOH.shp"))  # doctest: +SKIP
>>> reg = torchspreg.NSLX(
...     dfs[["HIS_ct"]], dfs[["Blk14P", "Hisp14P", "EP_NOHSDP"]],
...     dfs[["COORD_X", "COORD_Y"]], params=[(6, np.inf, "exponential")],
...     slx_vars=[False, False, True],
... )  # doctest: +SKIP
>>> np.round(reg.betas, 4)  # doctest: +SKIP
array([17.8788,  0.1806,  0.0562,  0.6471,  6.9692])

References
----------
Halleck Vega, S. and Elhorst, J. P. (2015). The SLX model. *Journal of
Regional Science* 55(3), 339-363.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from itertools import compress

import numpy as np
import pandas as pd
import torch
from scipy.sparse import csr_array
from scipy.spatial import cKDTree

from . import _spreg_compat as C  # noqa: N812
from . import diagnostics as D  # noqa: N812
from ._attrdoc import attributes
from ._config import as_cpu64, resolve_device_dtype, to_device
from ._facade import SpregFacade
from .ols import _cross

__all__ = [
    "NSLX",
    "BaseNSLX",
    "NSLXFit",
    "NSLXWeights",
    "fit_nslx",
    "nslx_weights",
]

#: spreg helpers this module reimplements: spreg name -> how torchspreg does
#: it. Collected into :data:`torchspreg._spreg_compat.REIMPLEMENTED`.
_REIMPLEMENTED: dict[str, str] = {
    "spreg.utils.make_wnslx (NSLX)": (
        "nslx.nslx_weights: one multithreaded scipy k-d tree query into n x k "
        "arrays (arc distances as libpysal's Arc_KDTree); to_csr() gives "
        "spreg's matrix"
    ),
    "spreg.user_output.check_coords (NSLX)": (
        "nslx._check_coords: arrays, DataFrame columns or a point GeoSeries "
        "(any index; spreg's reads data[0])"
    ),
    "spreg.nslx.nlmod, _nltransform, nslxobj (NSLX)": (
        "nslx.fit_nslx: W(alpha) x from n x k arrays on the device, the "
        "Jacobian by reverse-mode autograd (spreg's analytic gradients are "
        "wrong: an extra log(alpha d) for 'exponential', NaN for 'power')"
    ),
    "spreg.diagnostics.log_likelihood, akaike, schwarz (NSLX)": (
        "torchspreg.diagnostics.log_likelihood, akaike, schwarz from utu, n, k"
    ),
}

TRANSFORMS = ("exponential", "power")
METRICS = ("euclidean", "arc")
#: libpysal's ``RADIUS_EARTH_KM``, the radius of spreg's arc distances
RADIUS_EARTH_KM = 6371.0
DEFAULT_PARAMS = [(10, np.inf, "exponential")]
#: optimizer options: name -> default (see :func:`fit_nslx`)
OPTIONS = {"maxiter": 200, "xtol": 1e-10, "ftol": 1e-14, "disp": False}

_MESSAGES = {
    0: "Converged: the relative step in alpha is below xtol.",
    1: "Converged: the relative reduction of the sum of squares is below ftol.",
    2: "Maximum number of iterations reached.",
    3: "No step reduces the sum of squares.",
}


def _check_transform(transform: str) -> str:
    if not isinstance(transform, str) or transform.lower() not in TRANSFORMS:
        raise ValueError(
            f"transform must be 'exponential' or 'power', got {transform!r}"
        )
    return transform.lower()


def _check_coords(data, name_coords):
    """``(n, 2)`` float coordinates and their names (spreg's ``check_coords``).

    Accepts an array, a two-column DataFrame or a GeoSeries of points (any
    index; spreg's version reads ``data[0]``).
    """
    if isinstance(data, pd.DataFrame):
        xy = data.to_numpy(dtype=np.float64)
        name_coords = name_coords or data.columns.to_list()
    elif hasattr(data, "geom_type") and hasattr(data, "get_coordinates"):
        if not (np.asarray(data.geom_type) == "Point").all():
            raise ValueError("coords as a GeoSeries must hold points only")
        xy = data.get_coordinates().to_numpy(dtype=np.float64)
        name_coords = name_coords or data.name or "unknown"
    elif isinstance(data, np.ndarray):
        xy = data
        name_coords = name_coords or "unknown"
    else:
        raise TypeError(
            "coords must be an array, a DataFrame or a GeoSeries of points, "
            f"got {type(data).__name__}"
        )
    if xy.ndim != 2 or xy.shape[1] != 2:
        raise ValueError(f"coords must have shape (n, 2), got {xy.shape}")
    return xy, name_coords


# --- the neighbour graph -------------------------------------------------------


def _to_xyz(lnglat: np.ndarray) -> np.ndarray:
    """libpysal's ``sphere.toXYZ`` for an ``(n, 2)`` array of (lng, lat)."""
    phi = np.radians(lnglat[:, 0]) + math.pi
    theta = np.radians(lnglat[:, 1]) + math.pi / 2
    return np.column_stack(
        [np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)]
    )


def _arc2linear(arc: float, radius: float = RADIUS_EARTH_KM) -> float:
    """libpysal's ``sphere.arcdist2linear``."""
    circumference = 2 * math.pi * radius
    return (2 - (2 * math.cos(math.radians((arc * 360.0) / circumference)))) ** 0.5


def _linear2arc(d: np.ndarray, radius: float = RADIUS_EARTH_KM) -> np.ndarray:
    """libpysal's ``sphere.linear2arcdist``, elementwise (``inf`` stays)."""
    circumference = 2 * math.pi * radius
    fin = np.isfinite(d)
    a2 = np.where(fin, np.minimum(d, 2.0), 0.0) ** 2
    theta = np.degrees(np.arccos((2 - a2) / 2.0))
    return np.where(fin, (theta * circumference) / 360.0, d)


@dataclass
class NSLXWeights:
    """Distance-decay neighbour graph of the nonlinear SLX model.

    The ``n x K`` arrays hold, row by row, the neighbours and spreg's
    transformed distances (``make_wnslx``): the distance divided by the
    largest one in the row for ``"exponential"``, one minus that for
    ``"power"``. The weights for a decay ``alpha`` are ``exp(-alpha * value)``
    or ``value ** alpha``; nothing ``n x n`` is stored.

    Parameters
    ----------
    neighbors : ndarray of int, shape (n, K)
        Neighbour ids (padding entries point at the row itself).
    values : ndarray, shape (n, K)
        Transformed distances (0 in padding entries).
    transform : {"exponential", "power"}
        Distance-decay function.
    mask : ndarray of bool, shape (n, K), optional
        Which entries are neighbours (None when every row has ``K``).
    k : int, optional
        Number of nearest neighbours requested.
    distance_upper_bound : float
        Bandwidth (``np.inf`` for none).
    distance_metric : str
        ``"Euclidean"`` or ``"Arc"``.
    """

    neighbors: np.ndarray
    values: np.ndarray
    transform: str
    mask: np.ndarray | None = None
    k: int | None = None
    distance_upper_bound: float = np.inf
    distance_metric: str = "Euclidean"

    def __post_init__(self) -> None:
        self.transform = _check_transform(self.transform)
        if self.neighbors.shape != self.values.shape or self.neighbors.ndim != 2:
            raise ValueError("neighbors and values must both have shape (n, K)")
        if self.mask is not None and self.mask.shape != self.values.shape:
            raise ValueError("mask must have the shape of values")

    @property
    def n(self) -> int:
        """Number of observations."""
        return self.values.shape[0]

    @property
    def nnz(self) -> int:
        """Number of neighbour pairs."""
        return self.values.size if self.mask is None else int(self.mask.sum())

    def to_csr(self) -> csr_array:
        """spreg's ``make_wnslx`` matrix: the transformed distances as CSR.

        Column indices are sorted within rows, as spreg's; the ``power``
        weight of the farthest neighbour is an explicit zero.

        Returns
        -------
        scipy.sparse.csr_array, shape (n, n)
        """
        n, K = self.values.shape
        m = np.ones((n, K), bool) if self.mask is None else self.mask
        order = np.argsort(np.where(m, self.neighbors, n), axis=1, kind="stable")
        vals = np.take_along_axis(self.values, order, 1)
        nbrs = np.take_along_axis(self.neighbors, order, 1)
        m = np.take_along_axis(m, order, 1)
        indptr = np.concatenate([[0], np.cumsum(m.sum(1))])
        return csr_array((vals[m], nbrs[m], indptr), shape=(n, n))

    @classmethod
    def from_csr(cls, w, transform: str) -> NSLXWeights:
        """Wrap a transformed-distance matrix such as spreg's ``make_wnslx``.

        Parameters
        ----------
        w : scipy sparse matrix or array, shape (n, n)
            Transformed distances (stored entries are the neighbours).
        transform : {"exponential", "power"}
            Decay function the values were made for.

        Returns
        -------
        NSLXWeights
        """
        w = csr_array(w)
        n = w.shape[0]
        counts = np.diff(w.indptr)
        K = max(int(counts.max()) if n else 0, 1)
        rows = np.repeat(np.arange(n), counts)
        pos = np.arange(w.nnz) - w.indptr[rows]
        nbrs = np.repeat(np.arange(n)[:, None], K, axis=1)
        vals = np.zeros((n, K))
        mask = np.zeros((n, K), dtype=bool)
        nbrs[rows, pos], vals[rows, pos], mask[rows, pos] = w.indices, w.data, True
        return cls(nbrs, vals, transform, None if mask.all() else mask)

    def exponents(self, device, dtype):
        """Device tensors ``(neighbors, a, m)`` with weights ``m * exp(alpha a)``.

        ``a`` is ``-value`` (exponential) or ``log(value)`` (power); ``m`` is
        None when every entry is a neighbour with a positive power weight.
        """
        m = np.ones(self.values.shape, bool) if self.mask is None else self.mask
        if self.transform == "exponential":
            a = -self.values
        else:
            pos = self.values > 0
            a = np.log(np.where(pos, self.values, 1.0))
            m = m & pos
        idx = torch.from_numpy(np.ascontiguousarray(self.neighbors, dtype=np.int64))
        mt = None if m.all() else to_device(torch.from_numpy(m * 1.0), device, dtype)
        return idx.to(device), to_device(torch.from_numpy(a), device, dtype), mt


def nslx_weights(
    coords,
    k: int = 10,
    distance_upper_bound: float = np.inf,
    transform: str = "exponential",
    *,
    distance_metric: str = "Euclidean",
    leafsize: int = 30,
    workers: int = -1,
) -> NSLXWeights:
    """k-nearest-neighbour distance-decay graph (``spreg.utils.make_wnslx``).

    One k-d tree query (``scipy.spatial.cKDTree``, the tree libpysal's
    ``KDTree`` wraps, on all CPU cores) for ``k + 1`` neighbours, of which the
    first (the point itself) is dropped, as spreg. Each row's distances are
    divided by its largest one (within the bound).

    Parameters
    ----------
    coords : array, shape (n, 2)
        Point coordinates (longitude, latitude in degrees for ``"Arc"``).
    k : int
        Number of nearest neighbours.
    distance_upper_bound : float
        Bandwidth: farther neighbours are dropped (``np.inf`` for none; in
        kilometres for ``"Arc"``).
    transform : {"exponential", "power"}
        ``"exponential"`` keeps the distance fraction, ``"power"`` takes one
        minus it (triangular kernel weights).
    distance_metric : {"Euclidean", "Arc"}
        Euclidean distance or great-circle distance on a sphere of radius
        6371 km (libpysal's ``Arc_KDTree``).
    leafsize : int
        Leaf size of the k-d tree.
    workers : int
        Threads for the query (-1 for all cores).

    Returns
    -------
    NSLXWeights
    """
    transform = _check_transform(transform)
    metric = str(distance_metric).lower()
    if metric not in METRICS:
        raise ValueError(
            f"distance_metric must be 'Euclidean' or 'Arc', got {distance_metric!r}"
        )
    coords = np.asarray(coords, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] != 2:
        raise ValueError("coords must have shape (n, 2)")
    n = coords.shape[0]
    if not 1 <= int(k) < n:
        raise ValueError(f"k must be between 1 and n - 1 = {n - 1}, got {k}")
    k = int(k)
    bounded = not np.isinf(distance_upper_bound)
    pts, ub = coords, distance_upper_bound
    if metric == "arc":
        pts = _to_xyz(coords)
        ub = _arc2linear(distance_upper_bound) if bounded else np.inf
    tree = cKDTree(pts, leafsize)
    dis, nbrs = tree.query(pts, k=k + 1, distance_upper_bound=ub, workers=workers)
    if metric == "arc":
        dis = _linear2arc(dis)
    dis, nbrs = dis[:, 1:], nbrs[:, 1:]
    mask = None
    if bounded:  # neighbours beyond the bound have id n and distance inf
        mask = nbrs != n
        dis = np.where(mask, dis, 0.0)
        nbrs = np.where(mask, nbrs, np.arange(n)[:, None])
        if mask.all():
            mask = None
    with np.errstate(divide="ignore", invalid="ignore"):
        fdis = dis / dis.max(axis=1, keepdims=True)
    if mask is not None:
        fdis = np.where(mask, fdis, 0.0)
    if not np.isfinite(fdis).all():
        raise ValueError(
            "coincident points: a point's neighbours are all at distance zero"
        )
    if transform == "power":
        fdis = -fdis + 1.0
        if mask is not None:
            fdis = np.where(mask, fdis, 0.0)
    return NSLXWeights(
        nbrs.astype(np.int64, copy=False),
        fdis,
        transform,
        mask,
        k,
        distance_upper_bound,
        "Arc" if metric == "arc" else "Euclidean",
    )


# --- the fit -------------------------------------------------------------------


@dataclass
class NSLXFit:
    """Result of :func:`fit_nslx`.

    Attributes
    ----------
    betas : ndarray, shape (k + h,)
        Coefficients of ``x``, then the decay parameters ``alpha``.
    alpha : ndarray, shape (h,)
        Decay parameters.
    predy, u : ndarray, shape (n, 1)
        Fitted values and residuals.
    utu, sig2 : float
        Sum of squared residuals and ``utu / n``.
    vm : ndarray, shape (k + h, k + h)
        Covariance of ``betas`` (Gauss-Newton for ``var_flag=1``, inverse
        observed information for ``var_flag=0``).
    ihess : ndarray or None
        Inverse Hessian of the sum of squares (``var_flag=0`` only).
    wx : ndarray, shape (n, h)
        The lagged columns ``W(alpha_i) x_i``.
    success : bool
        Whether a convergence criterion was met.
    status : int
        0 (xtol), 1 (ftol), 2 (maxiter) or 3 (no reducing step).
    message : str
        Description of ``status``.
    nit : int
        Number of Levenberg-Marquardt iterations.
    device, dtype
        Device and dtype of the ``n``-length work.
    """

    betas: np.ndarray
    alpha: np.ndarray
    predy: np.ndarray
    u: np.ndarray
    utu: float
    sig2: float
    vm: np.ndarray
    ihess: np.ndarray | None
    wx: np.ndarray
    success: bool
    status: int
    message: str
    nit: int
    device: torch.device
    dtype: torch.dtype


def _as_weights(w, transform, h: int) -> list[NSLXWeights]:
    """One :class:`NSLXWeights` per lagged column (or one shared)."""
    ws = list(w) if isinstance(w, list | tuple) else [w]
    if isinstance(transform, str):
        transform = [transform]
    transform = list(transform) if transform is not None else [None] * len(ws)
    if len(ws) not in (1, h) or len(transform) != len(ws):
        raise ValueError(
            f"need one weights object (and transform) or one per lagged column "
            f"({h}); got {len(ws)} weights and {len(transform)} transforms"
        )
    out = []
    for wi, tr in zip(ws, transform, strict=True):
        if isinstance(wi, NSLXWeights):
            if tr is not None and _check_transform(tr) != wi.transform:
                raise ValueError("transform does not match the weights' transform")
            out.append(wi)
        else:
            if tr is None:
                raise ValueError("a transform is needed for sparse-matrix weights")
            out.append(NSLXWeights.from_csr(wi, tr))
    return out


def _inv_equilibrated(A: np.ndarray, what: str) -> np.ndarray:
    """Inverse of a symmetric matrix after scaling its diagonal to one."""
    d = np.sqrt(np.abs(np.diag(A)))
    if not np.all(d > 0.0) or not np.isfinite(A).all():
        raise np.linalg.LinAlgError(f"Singular variance matrix for {what}")
    try:
        return np.linalg.inv(A / np.outer(d, d)) / np.outer(d, d)
    except np.linalg.LinAlgError as err:
        raise np.linalg.LinAlgError(f"Singular variance matrix for {what}") from err


class _Problem:
    """``n``-length work of the variable-projection least squares on the device."""

    def __init__(self, y, x, xw, weights, device, dtype):
        self.device, self.dtype = device, dtype
        self.n, self.h = xw.shape
        self.Y = to_device(torch.from_numpy(y[:, 0].copy()), device, dtype)
        self.X = to_device(torch.from_numpy(np.ascontiguousarray(x)), device, dtype)
        self.XW = to_device(torch.from_numpy(np.ascontiguousarray(xw)), device, dtype)
        self.xtx = x.T @ x
        self.xtxi = _inv_equilibrated(self.xtx, "x")
        shared = len(weights) == 1
        graphs = [w.exponents(device, dtype) for w in weights]
        self.cols = [graphs[0 if shared else i] for i in range(self.h)]
        for w in weights:
            if w.n != self.n:
                raise ValueError(f"weights have n = {w.n}, the data n = {self.n}")

    def lag(self, alpha: np.ndarray, order: int = 0) -> list[torch.Tensor]:
        """``[W(alpha_i) x_i]`` and its first ``order`` derivatives in alpha_i.

        Each is ``(n, h)``. Row ``r`` of column ``i`` depends on alpha_i alone,
        so with a copy of alpha per row the gradient of the column sums is the
        whole Jacobian column: one reverse-mode pass per derivative order.
        """
        A = self._alpha(alpha).expand(self.n, self.h).clone()
        with torch.enable_grad():
            A.requires_grad_(order > 0)
            out = []
            for i, (idx, a, m) in enumerate(self.cols):
                w = torch.exp(A[:, i : i + 1] * a)
                if m is not None:
                    w = w * m
                out.append((w * self.XW[:, i][idx]).sum(1))
            res = [torch.stack(out, 1)]
            for j in range(order):
                (d,) = torch.autograd.grad(res[-1].sum(), A, create_graph=j + 1 < order)
                res.append(d)
        return [t.detach() for t in res]

    def _alpha(self, alpha: np.ndarray) -> torch.Tensor:
        return to_device(torch.from_numpy(np.asarray(alpha, float)), *self._dd)

    @property
    def _dd(self):
        return self.device, self.dtype

    def times(self, b: np.ndarray) -> torch.Tensor:
        return self.X @ to_device(torch.from_numpy(np.ascontiguousarray(b)), *self._dd)

    def state(self, alpha: np.ndarray) -> dict:
        """Residuals, ``beta`` and the projected Jacobian at ``alpha``."""
        g, G = self.lag(alpha, 1)
        z = self.Y - g.sum(1)
        beta = self.xtxi @ _cross(self.X, z[:, None])[:, 0]
        r = (z - self.times(beta))[:, None]
        ssr = float(_cross(r, r)[0, 0])
        MG = G - self.times(self.xtxi @ _cross(self.X, G))
        A, b = _cross(MG, MG), _cross(MG, r)[:, 0]
        return {
            "alpha": np.asarray(alpha, float),
            "beta": beta,
            "ssr": ssr,
            "A": A,
            "b": b,
            "g": g,
            "G": G,
            "r": r,
        }

    def curvature(self, alpha: np.ndarray) -> torch.Tensor:
        """Second derivatives ``d^2 W(alpha_i) x_i / d alpha_i^2``, (n, h)."""
        return self.lag(alpha, 2)[2]


def _spreg_gradient(weights: list[NSLXWeights], alpha, xw: np.ndarray) -> np.ndarray:
    """spreg's ``nlmod(..., gradflag=1)``: its analytic gradient, NaNs included.

    Exponential: ``-exp(-a v) log(a v) v`` (the correct derivative has no
    ``log(a v)``); power: ``v**a log(v)``, NaN at the zero weight of the
    ``k``-th neighbour.
    """
    n, h = xw.shape
    out = np.zeros((n, h))
    for i in range(h):
        w = weights[0 if len(weights) == 1 else i]
        v, a = w.values, float(alpha[i])
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            if w.transform == "exponential":
                g = -np.exp(-a * v) * np.log(a * v) * v
            else:
                g = v**a * np.log(v)
        if w.mask is not None:
            g = np.where(w.mask, g, 0.0)
        with np.errstate(invalid="ignore"):
            out[:, i] = (g * xw[w.neighbors, i]).sum(1)
    return out


def _spreg_vm(fit: NSLXFit, x, xw, weights, var_flag) -> np.ndarray:
    """spreg's covariance: block diagonal with its gradients, or sig2 H^-1."""
    if int(var_flag) == 0:
        return fit.sig2 * fit.ihess
    k, h = x.shape[1], xw.shape[1]
    vb = np.zeros((k + h, k + h))
    vb[:k, :k] = np.linalg.inv(x.T @ x)
    G = _spreg_gradient(weights, fit.alpha, xw)
    try:
        vb[k:, k:] = np.linalg.inv(G.T @ G)
    except np.linalg.LinAlgError as err:
        raise np.linalg.LinAlgError(
            "Singular variance matrix for nonlinear part"
        ) from err
    return vb * fit.sig2


def _lm(prob: _Problem, alpha0, maxiter, xtol, ftol, verbose):
    """Levenberg-Marquardt on the projected problem (Nielsen's damping)."""
    st = prob.state(alpha0)
    scale = np.zeros(prob.h)
    lam, nu, nit, status = 1e-3, 2.0, 0, 2
    while nit < maxiter:
        nit += 1
        scale = np.maximum(scale, np.diag(st["A"]))
        floor = np.maximum(scale, 1e-30 * max(scale.max(), 1e-300))
        done = False
        while True:
            try:
                delta = np.linalg.solve(st["A"] + lam * np.diag(floor), st["b"])
            except np.linalg.LinAlgError:
                delta = None
            if delta is not None and np.all(np.isfinite(delta)):
                alpha = st["alpha"]
                if np.all(np.abs(delta) <= xtol * (xtol + np.abs(alpha))):
                    status, done = 0, True
                    break
                trial = prob.state(alpha + delta)
                actual = st["ssr"] - trial["ssr"]
                if np.isfinite(trial["ssr"]) and actual > 0:
                    pred = 2 * delta @ st["b"] - delta @ st["A"] @ delta
                    rho = actual / pred if pred > 0 else 1.0
                    lam *= max(1 / 3, 1 - (2 * rho - 1) ** 3)
                    nu = 2.0
                    small = actual <= ftol * st["ssr"] and pred <= ftol * st["ssr"]
                    st = trial
                    if small:
                        status, done = 1, True
                    break
            lam, nu = lam * nu, nu * 2
            if lam > 1e300:
                status, done = 3, True
                break
        if verbose:
            print("iteration", nit, "alpha", st["alpha"], "ssr", st["ssr"])
        if done:
            break
    return st, status, nit


def fit_nslx(
    y,
    x,
    xw,
    weights,
    *,
    transform=None,
    var_flag: int = 1,
    alpha0=None,
    maxiter: int = 200,
    xtol: float = 1e-10,
    ftol: float = 1e-14,
    verbose: bool = False,
    device=None,
    dtype=None,
) -> NSLXFit:
    r"""Least-squares fit of the nonlinear SLX model on any device.

    Minimizes :math:`\lVert y - X\beta - \sum_i W(\alpha_i) x_i \rVert^2` by
    Levenberg-Marquardt over :math:`\alpha` with :math:`\beta` profiled out
    (see the module docstring). The Jacobian columns
    :math:`\partial W(\alpha_i) x_i / \partial \alpha_i` come from one
    reverse-mode autograd pass.

    Parameters
    ----------
    y : array, shape (n, 1) or (n,)
        Dependent variable.
    x : array, shape (n, k)
        Regressors, including the constant if wanted (none is added).
    xw : array, shape (n, h)
        Columns to lag with the decay weights.
    weights : NSLXWeights, sparse matrix, or list of them
        One graph for all columns of ``xw`` or one per column (sparse
        matrices are spreg's ``make_wnslx`` output and need ``transform``).
    transform : str or list of str, optional
        Transform of each sparse-matrix ``weights`` entry.
    var_flag : {1, 0}
        1: Gauss-Newton covariance :math:`\hat\sigma^2 (J'J)^{-1}`;
        0: inverse observed information :math:`\hat\sigma^2 (H/2)^{-1}`.
    alpha0 : array, shape (h,), optional
        Starting values (ones, as spreg).
    maxiter : int
        Maximum number of iterations.
    xtol : float
        Stop when every step in ``alpha`` is below ``xtol`` relative.
    ftol : float
        Stop when the actual and predicted relative reductions of the sum of
        squares are below ``ftol``.
    verbose : bool
        Print ``alpha`` and the sum of squares at each iteration.
    device : str or torch.device, optional
        Device of the ``n``-length work.
    dtype : torch.dtype, optional
        Floating dtype (float64 by default; float32 on MPS).

    Returns
    -------
    NSLXFit
    """
    device, dtype = resolve_device_dtype(device, dtype)
    y = np.asarray(y, dtype=np.float64).reshape(-1, 1)
    x = np.asarray(x, dtype=np.float64)
    xw = np.asarray(xw, dtype=np.float64)
    if x.ndim != 2 or xw.ndim != 2 or not (len(y) == len(x) == len(xw)):
        raise ValueError("y, x and xw must have n rows (x and xw 2-D)")
    n, k = x.shape
    h = xw.shape[1]
    if h == 0:
        raise ValueError("there must be at least one lagged variable")
    if int(var_flag) not in (0, 1):
        raise ValueError(f"var_flag must be 0 or 1, got {var_flag!r}")
    prob = _Problem(y, x, xw, _as_weights(weights, transform, h), device, dtype)
    a0 = np.ones(h) if alpha0 is None else np.asarray(alpha0, float).reshape(h)
    st, status, nit = _lm(prob, a0, maxiter, xtol, ftol, verbose)

    alpha, beta, r = st["alpha"], st["beta"], st["r"]
    utu = st["ssr"]
    sig2 = utu / n
    XtG, GtG = _cross(prob.X, st["G"]), _cross(st["G"], st["G"])
    info = np.block([[prob.xtx, XtG], [XtG.T, GtG]])
    ihess = None
    if int(var_flag) == 0:  # SSR/2 Hessian: J'J minus r' d2g/dalpha2
        H2 = prob.curvature(alpha)
        info[k:, k:] -= np.diag(_cross(r, H2)[0])
        ihess = _inv_equilibrated(info, "the nonlinear SLX model") / 2.0
        vm = 2.0 * sig2 * ihess
    else:
        vm = sig2 * _inv_equilibrated(info, "the nonlinear SLX model")
    predy = as_cpu64(prob.times(beta) + st["g"].sum(1))[:, None]
    return NSLXFit(
        betas=np.concatenate([beta, alpha]),
        alpha=alpha,
        predy=predy,
        u=y - predy,
        utu=utu,
        sig2=sig2,
        vm=vm,
        ihess=ihess,
        wx=as_cpu64(st["g"]),
        success=status in (0, 1),
        status=status,
        message=_MESSAGES[status],
        nit=nit,
        device=device,
        dtype=dtype,
    )


# --- spreg-compatible classes --------------------------------------------------


def _options(options) -> dict:
    """Search options from spreg's ``options`` dictionary.

    Keys other than :data:`OPTIONS` (BFGS settings such as ``gtol`` that spreg
    passes to ``scipy.optimize.minimize``) are ignored with a warning, as
    SciPy does for unknown solver options.
    """
    options = dict(options or {})
    unknown = sorted(set(options) - set(OPTIONS))
    if unknown:
        warnings.warn(
            f"NSLX ignores the options {unknown}; it uses Levenberg-Marquardt "
            f"with {sorted(OPTIONS)}",
            UserWarning,
            stacklevel=3,
        )
    return OPTIONS | {key: options[key] for key in OPTIONS.keys() & options.keys()}


@attributes(
    "mean_y sig2n sig2n_k std_y",
)
class BaseNSLX(SpregFacade):
    """Nonlinear SLX model without checks or summary (``spreg.nslx.BaseNSLX``).

    Parameters
    ----------
    y : array, shape (n, 1)
        Dependent variable.
    x : array, shape (n, k)
        Regressors including the constant.
    xw : array, shape (n, h)
        Columns of ``x`` to lag with the decay weights.
    w : list of NSLXWeights or sparse matrices
        One graph for all columns or one per column (spreg's ``make_wnslx``
        matrices are accepted).
    transform : list of str
        Transform per entry of ``w`` (``"exponential"`` or ``"power"``).
    var_flag : {1, 0}
        1: Gauss-Newton covariance; 0: inverse observed information (see
        :func:`fit_nslx`).
    verbose : bool
        Print ``alpha`` and the sum of squares at each iteration.
    options : dict, optional
        ``maxiter``, ``xtol``, ``ftol`` and ``disp`` (print the convergence
        message) for the Levenberg-Marquardt search.
    device : str or torch.device, optional
        Device of the ``n``-length work.
    dtype : torch.dtype, optional
        Floating dtype (float64 by default; float32 on MPS).
    spreg_compat : bool
        Reproduce spreg's covariance (see :mod:`torchspreg.nslx`); off by
        default because spreg's gradients are wrong.

    Attributes
    ----------
    betas : ndarray, shape (k + h,)
        Coefficients of ``x``, then the decay parameters (flat, as spreg).
    utu : float
        Sum of squared residuals.
    sign, sig2 : float
        ``utu / n``.
    vm : ndarray, shape (k + h, k + h)
        Covariance of ``betas``.
    ihess : ndarray
        Inverse Hessian of the sum of squares. Only with ``var_flag=0`` and
        when the optimizer returns it.
    predy, u : ndarray, shape (n, 1)
        Fitted values and residuals.
    success, status, message, nit
        Convergence of the search.
    y, x, xw, w, n, k, transform, verbose, options
        The inputs; ``k`` counts ``x`` and ``xw``.
    torch_fit : NSLXFit
        The underlying result.
    device, dtype
        Device and dtype of the fit.
    """

    # plain attributes as in spreg's BaseNSLX, not RegressionPropsVM's cache
    utu = None
    vm = None

    def __init__(
        self,
        y,
        x,
        xw,
        w,
        transform=("exponential",),
        var_flag=1,
        verbose=False,
        options=None,
        device=None,
        dtype=None,
        spreg_compat=False,
    ):
        self._fit_base(
            y,
            x,
            xw,
            w,
            transform,
            var_flag,
            verbose,
            options,
            device,
            dtype,
            spreg_compat,
        )

    def _fit_base(
        self,
        y,
        x,
        xw,
        w,
        transform,
        var_flag,
        verbose,
        options,
        device,
        dtype,
        spreg_compat,
    ) -> None:
        opts = _options(options)
        transform = [transform] if isinstance(transform, str) else list(transform)
        y = np.asarray(y, dtype=np.float64).reshape(-1, 1)
        x = np.asarray(x, dtype=np.float64)
        xw = np.asarray(xw, dtype=np.float64)
        weights = _as_weights(w, transform, xw.shape[1])
        fit = fit_nslx(
            y,
            x,
            xw,
            weights,
            var_flag=var_flag,
            maxiter=opts["maxiter"],
            xtol=opts["xtol"],
            ftol=opts["ftol"],
            verbose=verbose,
            device=device,
            dtype=dtype,
        )
        if opts["disp"]:
            print(fit.message)
            print("         Current function value:", fit.utu)
            print("         Iterations:", fit.nit)
        self._set_fit(fit, y=y, x=x, betas=fit.betas, predy=fit.predy, u=fit.u)
        self.xw = xw
        self.k = self.x.shape[1] + xw.shape[1]
        ws = list(w) if isinstance(w, list | tuple) else [w]
        self.w = [wi.to_csr() if isinstance(wi, NSLXWeights) else wi for wi in ws]
        self.transform = transform
        self.verbose, self.options = verbose, options
        self.utu = np.float64(fit.utu)
        self.sign = self.sig2 = self.utu / self.n
        self.success, self.status = fit.success, fit.status
        self.message, self.nit = fit.message, fit.nit
        if fit.ihess is not None:
            self.ihess = fit.ihess
        self.vm = _spreg_vm(fit, x, xw, weights, var_flag) if spreg_compat else fit.vm
        self.device, self.dtype = fit.device, fit.dtype


@attributes(
    (
        "device dtype k mean_y n name_ds name_x name_y options other_mid other_top "
        "sig2n sig2n_k std_y title verbose x xw y"
    ),
    ihess="ihess",
)
class NSLX(BaseNSLX):
    """Nonlinear SLX model with spreg's interface (``spreg.NSLX``).

    A drop-in counterpart of :class:`spreg.NSLX`: same arguments, attribute
    names, shapes and summary. The decay weights are recomputed on the device
    from a ``k``-nearest-neighbour graph built once (no ``n x n`` object), and
    the covariance comes from the exact autograd Jacobian, so it differs from
    spreg's (see :mod:`torchspreg.nslx`).

    Parameters
    ----------
    y : array or pandas object, shape (n, 1)
        Dependent variable.
    x : array or pandas object, shape (n, k)
        Independent variables, excluding the constant.
    coords : array, DataFrame or GeoSeries
        ``(n, 2)`` coordinates: an array, two DataFrame columns, or a
        GeoSeries of points.
    params : list of tuple
        ``(k, distance_upper_bound, transform)`` per lagged variable, or one
        tuple for all (default ``[(10, np.inf, "exponential")]``). With a
        ``slx_vars`` list, one tuple per column of ``x`` is also accepted.
    distance_metric : {"Euclidean", "Arc"}
        Distance between points (``"Arc"`` for longitude, latitude).
    leafsize : int
        Leaf size of the k-d tree.
    slx_vars : "All" or list of bool
        Columns of ``x`` to lag.
    var_flag : {1, 0}
        1: Gauss-Newton covariance (default); 0: inverse observed information.
    conv_flag : {0, 1}
        Print the convergence characteristics.
    verbose : bool
        Print ``alpha`` and the sum of squares at each iteration.
    options : dict, optional
        ``maxiter``, ``xtol``, ``ftol`` and ``disp`` for the search (spreg
        passes its options to ``scipy.optimize.minimize``).
    vm : bool
        Include the covariance matrix in the summary.
    name_y, name_x, name_ds, name_coords : str or list, optional
        Names for the summary.
    latex : bool
        LaTeX summary tables.
    device : str or torch.device, optional
        Device of the ``n``-length work (``"cpu"``, ``"cuda"``, ``"mps"``).
    dtype : torch.dtype, optional
        Floating dtype (float64 by default; float32 on MPS).
    spreg_compat : bool
        Reproduce spreg's covariance (block diagonal with spreg's gradients
        for ``var_flag=1``); off by default because spreg's gradients are
        wrong.

    Attributes
    ----------
    betas : ndarray, shape (k + h,)
        Coefficients (constant, ``x``), then one decay parameter per lagged
        variable (``We_...`` or ``Wp_...``).
    vm : ndarray
        Covariance of ``betas``.
    std_err, z_stat
        Standard errors, z statistics and p-values.
    utu, sign, sig2, ll, aic, schwarz : float
        Fit statistics (``ll`` is the Gaussian log likelihood).
    predy, u : ndarray, shape (n, 1)
        Fitted values and residuals.
    w : list of scipy.sparse.csr_array
        spreg's transformed-distance matrices (``n k`` entries each).
    transform, knn, d_upper_bound : list
        The ``params`` columns.
    distance_metric, name_coords
        As given.
    success, status, message, nit
        Convergence of the search.
    output : pandas.DataFrame
        Coefficient table.
    summary : str
        spreg-formatted summary.
    torch_fit : NSLXFit
        The underlying result.

    Examples
    --------
    Simulate a lag of the second variable with decay ``alpha = 3``:

    >>> import numpy as np
    >>> from torchspreg.nslx import NSLX, nslx_weights
    >>> rng = np.random.default_rng(0)
    >>> coords, x = rng.uniform(size=(500, 2)), rng.standard_normal((500, 2))
    >>> w = nslx_weights(coords, 8).to_csr()
    >>> w.data = np.exp(-3.0 * w.data)
    >>> y = 1 + x @ [1.0, -1.0] + w @ x[:, 1] + 0.1 * rng.standard_normal(500)
    >>> reg = NSLX(y, x, coords, params=[(8, np.inf, "exponential")],
    ...            slx_vars=[False, True])
    >>> reg.name_x
    ['CONSTANT', 'var_1', 'var_2', 'We_var_2']
    >>> bool(abs(reg.betas[-1] - 3.0) < 3 * reg.std_err[-1])
    True
    """

    def __init__(
        self,
        y,
        x,
        coords,
        params=None,
        distance_metric="Euclidean",
        leafsize=30,
        slx_vars="All",
        var_flag=1,
        conv_flag=0,
        verbose=False,
        options=None,
        vm=False,
        name_y=None,
        name_x=None,
        name_ds=None,
        name_coords=None,
        latex=False,
        device=None,
        dtype=None,
        spreg_compat=False,
    ):
        params = list(DEFAULT_PARAMS if params is None else params)
        y, x_constant, _, _ = self._check_data(
            y, x, name_y=name_y, name_x=name_x, name_ds=name_ds
        )
        coords, name_coords = _check_coords(coords, name_coords)
        name_x = self.name_x
        transform = [p[2] for p in params]
        for tr in transform:
            _check_transform(tr)

        # spreg's selection and names (nslx.NSLX)
        xw = x_constant[:, 1:]
        xw_name = name_x[1:]
        if isinstance(slx_vars, list):
            if len(slx_vars) != xw.shape[1]:
                raise ValueError("slx_vars needs one boolean per column of x")
            xw = xw[:, slx_vars]
            xw_name = list(compress(xw_name, slx_vars))
            if len(params) > 1:
                if len(params) == len(slx_vars):  # one tuple per column of x
                    params = list(compress(params, slx_vars))
                    transform = list(compress(transform, slx_vars))
                elif len(params) != len(xw_name):
                    raise ValueError("Mismatch dimension params and slx_vars")
        if not xw_name:
            raise ValueError("slx_vars selects no variable to lag")
        if len(params) == 1:
            xw_name = ["W" + transform[0][0] + "_" + i for i in xw_name]
        elif len(transform) != len(xw_name):
            raise ValueError(
                f"params has {len(params)} entries for {len(xw_name)} lagged variables"
            )
        else:
            xw_name = [
                "W" + t[0] + "_" + j for t, j in zip(transform, xw_name, strict=True)
            ]
        self.name_x = name_x + xw_name

        weights = [
            nslx_weights(
                coords,
                p[0],
                p[1],
                p[2],
                distance_metric=distance_metric,
                leafsize=leafsize,
            )
            for p in params
        ]
        self._fit_base(
            y,
            x_constant,
            xw,
            weights,
            transform,
            var_flag,
            verbose,
            options,
            device,
            dtype,
            spreg_compat,
        )

        if conv_flag:
            print("Convergence Characteristics")
            print("Success      :", self.success)
            print("Status       :", self.status)
            print("Message      :", self.message)
            print("Iterations   :", self.nit)

        self.ll = np.float64(D.log_likelihood(self.utu, self.n))
        self.aic = np.float64(D.akaike(self.ll, self.k))
        self.schwarz = np.float64(D.schwarz(self.ll, self.k, self.n))
        self.distance_metric = distance_metric
        self.knn = [p[0] for p in params]
        self.d_upper_bound = [p[1] for p in params]
        self.name_coords = name_coords
        self.title = "NONLINEAR SLX"
        var_types = ["o"] + ["x"] * (len(name_x) - 1) + ["wx"] * len(xw_name)
        self._set_output(self.name_x, var_types)
        self.other_top = C._nslx_out(self, "top")
        self.other_mid = C._nslx_out(self, "mid")
        self._summarize(vm=vm, latex=latex)
