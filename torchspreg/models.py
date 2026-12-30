r"""Torch-native maximum-likelihood spatial lag and spatial error models.

Spatial lag (SAR):   :math:`y = \rho W y + X\beta + \varepsilon`

Spatial error (SEM): :math:`y = X\beta + u,\; u = \lambda W u + \varepsilon`

with :math:`\varepsilon \sim N(0, \sigma^2 I)`. Both are fitted by maximizing
the concentrated log-likelihood over the spatial parameter on (-1, 1) with the
same bounded scalar search ``spreg`` uses. After a one-off pass over the data
on the device, every likelihood evaluation costs ``O(k^3)`` on the CPU, so the
search itself never touches ``n``-length data. Adding spatial lags of the
regressors (:func:`spatial_lags`) to ``X`` gives the spatial Durbin and
SLX-error models.

Standard errors come from the analytic information matrix (Anselin, 1988), in
the exact form ``spreg`` uses, with the traces it needs computed either
densely (small ``n``) or matrix-free.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import torch
from scipy.optimize import minimize_scalar
from scipy.stats import chi2

from ._attrdoc import attributes
from ._config import CPU64, as_cpu64, to_cpu64, to_device
from .logdet import LogDet, make_logdet
from .operators import SparseWeights, WeightsOperator, as_operator
from .solve import Traces, info_traces, resolvent

__all__ = ["MLFit", "SpatialLag", "SpatialError", "spatial_lags", "comfac_test"]

#: spreg helpers this module reimplements: spreg name -> how torchspreg does
#: it. Collected into :data:`torchspreg._spreg_compat.REIMPLEMENTED`.
_REIMPLEMENTED: dict[str, str] = {
    "spreg.utils.get_lags": (
        "torchspreg.spatial_lags: one operator product per lag order, on the "
        "device (also get_lags_split and the panel form)"
    ),
    "spreg.diagnostics_sp.comfac_test": (
        "torchspreg.comfac_test: the same Wald test, k x k algebra on vm"
    ),
    "spreg.ml_error.BaseML_Error.get_x_lag": (
        "SpatialError.fit(design=..., wx='split'): (W X)_r from the regime Grams "
        "of [Z, W Z], without the n x K design"
    ),
}

_LN2PI = math.log(2.0 * math.pi)


@dataclass
class MLFit:
    r"""Result of a maximum-likelihood spatial fit (NumPy, float64).

    Attributes
    ----------
    model : str
        ``"lag"``, ``"error"`` or ``"mess"``.
    betas : ndarray, shape (k + 1, 1)
        Regression coefficients followed by the spatial parameter.
    spatial : float
        :math:`\hat\rho` (lag), :math:`\hat\lambda` (error) or
        :math:`\hat\alpha` (MESS).
    sig2 : float
        ML residual variance.
    logll : float
        Maximized log-likelihood.
    u : ndarray, shape (n, 1)
        Residuals ``y - predy``.
    predy : ndarray, shape (n, 1)
        Predicted values.
    vm : ndarray
        Variance-covariance matrix of ``betas``.
    vm1 : ndarray
        Variance-covariance matrix including ``sigma^2`` (lag, MESS: (k+2, k+2);
        error: the 2 x 2 block of (lambda, sigma^2), as in ``spreg``).
    traces : Traces
        Traces used in the information matrix.
    extra : dict
        Model-specific arrays: ``predy_e`` and ``e_pred`` (lag, MESS),
        ``e_filtered`` (error).
    method : str
        Log-determinant method.
    n : int
        Number of observations.
    nfev : int
        Concentrated log-likelihood evaluations used by the optimizer.
    logdet_error_bound : float
        Truncation bound of the log-determinant at the estimate (0 if exact).
    """

    model: str
    betas: np.ndarray
    spatial: float
    sig2: float
    logll: float
    u: np.ndarray
    predy: np.ndarray
    vm: np.ndarray
    vm1: np.ndarray
    traces: Traces
    method: str
    n: int
    nfev: int
    logdet_error_bound: float
    extra: dict = field(default_factory=dict)

    @property
    def std_err(self) -> np.ndarray:
        """Standard errors of ``betas``."""
        return np.sqrt(np.diag(self.vm))


def _as_column_tensor(a, device, dtype, name):
    if isinstance(a, torch.Tensor):
        t = a.detach()
    else:
        arr = np.asarray(a, dtype=np.float64)
        if not arr.flags.writeable:  # e.g. pandas copy-on-write views
            arr = arr.copy()
        t = torch.from_numpy(arr)
    if t.ndim == 1:
        t = t.reshape(-1, 1)
    if t.ndim != 2:
        raise ValueError(f"{name} must be 1-D or 2-D")
    if not torch.isfinite(t).all():
        raise ValueError(f"{name} contains non-finite values")
    return to_device(t, device, dtype).contiguous()


#: rows per block of a float32 Gram (see ``_gram``)
_GRAM_BLOCK = 1 << 12


def _gram(Z: torch.Tensor) -> np.ndarray:
    """``Z.T @ Z`` as float64 on the CPU, accumulated from centred columns.

    Centring first keeps the products well conditioned in float32 (MPS); the
    uncentred Gram is reassembled in float64. Below float64, the products are
    also summed over blocks of ``_GRAM_BLOCK`` rows on the device and the
    blocks in float64 on the CPU: MPS's float32 matmul over 10^5 rows lost
    enough to move the error model's lambda by 1.2 standard errors at k = 128
    (its concentrated likelihood subtracts two Gram terms, #167).
    """
    n, p = Z.shape
    mean = Z.mean(0, keepdim=True)
    Zc = Z - mean
    m = as_cpu64(mean)
    if Z.dtype == torch.float64:
        Gc, s = as_cpu64(Zc.T @ Zc), np.zeros((1, p))
    else:
        nb, b = divmod(n, _GRAM_BLOCK)
        head = Zc[: nb * _GRAM_BLOCK].reshape(nb, _GRAM_BLOCK, p)
        Gc = as_cpu64(head.transpose(1, 2) @ head).sum(0)
        s = as_cpu64(head.sum(1)).sum(0, keepdims=True)
        if b:
            tail = Zc[nb * _GRAM_BLOCK :]
            Gc += as_cpu64(tail.T @ tail)
            s += as_cpu64(tail.sum(0, keepdim=True))
    # Z = Zc + 1 m exactly for the rounded mean m, so the cross terms with the
    # column sums s of Zc (zero up to rounding) keep the reassembly exact
    return Gc + s.T @ m + m.T @ s + n * (m.T @ m)


def _sum_sq(v: torch.Tensor) -> float:
    return float(_gram(v.reshape(-1, 1))[0, 0])


class _Columns:
    """Regressors of a fit: an ``(n, k)`` matrix or an implicit regime design.

    With a :class:`~torchspreg.regimes.RegimeDesign`, ``X`` holds its ``p``
    columns ``Z`` and the ``K`` coefficients vary by regime; Grams come from
    per-regime segment sums and ``X b`` from a gather, so the ``n x K``
    design is never formed.
    """

    def __init__(self, X: torch.Tensor, design=None):
        self.X, self.design = X, design
        if design is None:
            self.k = X.shape[1]
            return
        if tuple(X.shape) != (design.n, design.p):
            raise ValueError(
                f"with a design, X must be its columns Z of shape "
                f"({design.n}, {design.p}); got {tuple(X.shape)}"
            )
        self.k = design.K

    def gram(self, *extra: torch.Tensor) -> np.ndarray:
        """Gram of ``[X, extra...]``; ``extra`` columns do not vary by regime."""
        A = torch.cat([self.X, *extra], dim=1)
        if self.design is None:
            return _gram(A)
        p = self.design.p
        seg = self.design.segment_gram(A)
        return self.design.expanded_gram(seg, [("x", 0), ("g", p, A.shape[1] - p)])

    def predict(self, b: np.ndarray) -> torch.Tensor:
        """``X b`` as an ``(n, 1)`` tensor on the device of ``X``."""
        if self.design is None:
            bt = torch.from_numpy(np.ascontiguousarray(b, dtype=np.float64))
            return self.X @ to_device(bt.reshape(-1, 1), self.X.device, self.X.dtype)
        return self.design.predict(self.X, b).reshape(-1, 1)


def _lag_operator(w, lags, device, dtype) -> WeightsOperator:
    if isinstance(w, WeightsOperator):
        return as_operator(w, device=device, dtype=dtype)
    from libpysal.weights import Kernel

    if not isinstance(w, Kernel):
        return as_operator(w, device=device, dtype=dtype)
    # spreg lets kernel weights define first-order lags, with a zero diagonal
    if lags > 1:
        raise ValueError("higher-order lags are not supported for kernel weights")
    K = sp.csr_array(w.sparse, dtype=np.float64).copy()  # keep the caller's
    K.setdiag(0.0)
    return SparseWeights(K, device=device, dtype=dtype)


def _lag_names(names, lags):
    return [f"W{'' if j == 1 else j}_{s}" for j in range(1, lags + 1) for s in names]


def spatial_lags(
    w,
    X,
    lags: int = 1,
    vars="All",  # noqa: A002 (spreg's slx_vars, named as in the spec)
    split_at: int | None = None,
    names=None,
    panel: bool = False,
    device=None,
    dtype=None,
):
    r"""Spatial lags :math:`[WX, W^2X, \dots, W^{\text{lags}}X]` on the device.

    Each order costs one product with ``W``; no ``n x n`` object is formed.
    This is ``spreg``'s ``get_lags`` / ``get_lags_split`` with the names of
    ``set_name_spatial_lags`` (``W_x``, ``W2_x``, ...), and the builder used by
    the SLX, spatial Durbin and SLX-error specifications.

    Parameters
    ----------
    w : Graph, W, sparse matrix, or WeightsOperator
        Spatial weights. libpysal ``Kernel`` weights are accepted for
        ``lags = 1`` and used with a zero diagonal, as in ``spreg``.
    X : array-like or torch.Tensor, shape (n, k) or (n * T, k)
        Variables to lag, without a constant.
    lags : int
        Highest lag order (at least 1).
    vars : "All", None or list of bool
        Which columns of ``X`` to lag (``spreg``'s ``slx_vars``); "All" or
        None lags every column.
    split_at : int, optional
        Split the orders into ``1..split_at`` and ``split_at+1..lags``, as
        ``spreg``'s ``get_lags_split`` (used for instrument lags, ``q_lags``).
    names : list of str, optional
        Names of the columns of ``X`` (``var_1``, ``var_2``, ... by default).
    panel : bool
        ``X`` stacks ``T`` periods of ``n`` rows each (period-major); each
        period is lagged separately, i.e. with :math:`I_T \otimes W`.
    device, dtype
        Device and dtype; by default those of ``w`` (an operator) or ``X`` (a
        tensor), else the CPU in float64.

    Returns
    -------
    lagged : torch.Tensor or tuple of torch.Tensor
        Shape ``(rows, k_lagged * lags)`` with all lags of order 1 grouped
        first; with ``split_at``, the pair ``(low, high)``.
    lag_names : list of str or tuple of list
        Matching names; with ``split_at``, a pair of lists.

    Examples
    --------
    >>> import numpy as np, scipy.sparse as sp, torch
    >>> W = sp.csr_array(np.array([[0, 1.0], [1.0, 0]]))
    >>> X = torch.tensor([[1.0, 3.0], [2.0, 5.0]], dtype=torch.float64)
    >>> WX, names = spatial_lags(W, X, 2, vars=[True, False], names=["a", "b"])
    >>> WX.flatten().tolist(), names
    ([2.0, 1.0, 1.0, 2.0], ['W_a', 'W2_a'])
    """
    lags = int(lags)
    if lags < 1:
        raise ValueError("lags must be at least 1")
    if split_at is not None and not 0 < split_at < lags:
        raise ValueError("split_at must satisfy 0 < split_at < lags")
    if isinstance(w, WeightsOperator):
        device = w.device if device is None else device
        dtype = w.dtype if dtype is None else dtype
    elif isinstance(X, torch.Tensor):
        device = X.device if device is None else device
        if dtype is None and X.is_floating_point():
            dtype = X.dtype
    op = _lag_operator(w, lags, device, dtype)
    if isinstance(X, torch.Tensor):  # keep the autograd graph
        X_t = to_device(X.reshape(X.shape[0], -1), op.device, op.dtype)
    else:
        X_t = _as_column_tensor(X, op.device, op.dtype, "X")
    rows, k = X_t.shape
    names = [f"var_{j + 1}" for j in range(k)] if names is None else list(names)
    if len(names) != k:
        raise ValueError(f"{len(names)} names for {k} columns")
    if not (vars is None or isinstance(vars, str) and vars.lower() == "all"):
        keep = [bool(v) for v in vars]
        if len(keep) != k:
            raise ValueError("vars must have one boolean per column of X")
        X_t = X_t[:, torch.tensor(keep, device=X_t.device)]
        names = [s for s, v in zip(names, keep, strict=True) if v]
        k = len(names)
    T = rows // op.n if panel else 1
    if rows != T * op.n:
        want = f"a multiple of {op.n}" if panel else str(op.n)
        raise ValueError(f"X has {rows} rows; expected {want}")

    # periods side by side as columns, so one product lags all of them
    Z = X_t.reshape(T, op.n, k).permute(1, 0, 2).reshape(op.n, T * k)
    out = []
    for _ in range(lags):
        Z = op.matmat(Z)
        out.append(Z.reshape(op.n, T, k).permute(1, 0, 2).reshape(rows, k))
    all_names = _lag_names(names, lags)
    if split_at is None:
        return torch.cat(out, dim=1), all_names
    cut = split_at * k
    return (
        (torch.cat(out[:split_at], dim=1), torch.cat(out[split_at:], dim=1)),
        (all_names[:cut], all_names[cut:]),
    )


def comfac_test(rho, beta, gamma, vm):
    r"""Wald test of the spatial common factor hypothesis.

    Tests :math:`H_0: \gamma = -\rho\beta` in the spatial Durbin model
    :math:`y = \rho Wy + X\beta + WX\gamma + \varepsilon` (Burridge, 1981;
    Anselin, 1988, pp. 226-229), as ``spreg.diagnostics_sp.comfac_test``.
    This is ``k x k`` algebra on the fit's covariance matrix.

    Parameters
    ----------
    rho : float
        Spatial autoregressive coefficient.
    beta : array-like, shape (k,) or (k, 1)
        Coefficients of the lagged regressors (without the constant).
    gamma : array-like, shape (k,) or (k, 1)
        Coefficients of their spatial lags.
    vm : array-like, shape (2k + 1, 2k + 1)
        Covariance matrix of ``(beta, gamma, rho)`` in that order.

    Returns
    -------
    stat : float
        Wald statistic, chi-squared with ``k`` degrees of freedom under H0.
    pvalue : float

    Examples
    --------
    >>> import numpy as np
    >>> stat, p = comfac_test(0.5, [1.0], [-0.5], np.eye(3))
    >>> float(stat), float(p)
    (0.0, 1.0)
    """
    beta = np.asarray(beta, dtype=np.float64).reshape(-1, 1)
    gamma = np.asarray(gamma, dtype=np.float64).reshape(-1, 1)
    k = beta.shape[0]
    g = rho * beta + gamma
    G = np.vstack([rho * np.eye(k), np.eye(k), beta.T])
    stat = (g.T @ np.linalg.solve(G.T @ np.asarray(vm, np.float64) @ G, g))[0, 0]
    return np.float64(stat), np.float64(chi2.sf(stat, k))


class _SpatialML:
    """Shared setup for the ML estimators."""

    model = "base"

    def __init__(
        self,
        w,
        method: str = "auto",
        device=None,
        dtype=None,
        epsilon: float = 1e-7,
        vm_traces: str = "auto",
        tr3: str = "exact",
        trace_probes: int = 32,
        trace_probe_batch: int = 16,
        trace_seed: int = 1,
        **logdet_kw,
    ):
        self.op: WeightsOperator = as_operator(w, device=device, dtype=dtype)
        self.device, self.dtype = self.op.device, self.op.dtype
        self.logdet: LogDet = make_logdet(self.op, method, **logdet_kw)
        self.method = self.logdet.method
        self.epsilon = float(epsilon)
        self.vm_traces = vm_traces
        self.tr3 = tr3
        self.trace_probes = int(trace_probes)
        self.trace_probe_batch = int(trace_probe_batch)
        self.trace_seed = int(trace_seed)

    def _prepare(self, y, X):
        y_t = _as_column_tensor(y, self.device, self.dtype, "y")
        X_t = _as_column_tensor(X, self.device, self.dtype, "X")
        if y_t.shape[1] != 1:
            raise ValueError("y must be a single column")
        if y_t.shape[0] != self.op.n or X_t.shape[0] != self.op.n:
            raise ValueError(f"y and X must have {self.op.n} rows to match the weights")
        return y_t, X_t

    def _minimize(self, f):
        return minimize_scalar(
            f,
            bounds=(-1.0, 1.0),
            method="bounded",
            options={"xatol": self.epsilon},
        )

    def _traces(self, rho):
        return info_traces(
            self.op,
            rho,
            logdet=self.logdet,
            how=self.vm_traces,
            probes=self.trace_probes,
            probe_batch=self.trace_probe_batch,
            seed=self.trace_seed,
            tr3=self.tr3,
        )

    def _to_device(self, a: np.ndarray) -> torch.Tensor:
        return to_device(
            torch.from_numpy(np.ascontiguousarray(a)), self.device, self.dtype
        )


@attributes(
    "device dtype epsilon method model op tr3 trace_probe_batch trace_probes "
    "trace_seed vm_traces",
)
class SpatialLag(_SpatialML):
    r"""Maximum-likelihood spatial lag model.

    :math:`y = \rho W y + X\beta + \varepsilon`

    Parameters
    ----------
    w : libpysal.graph.Graph, libpysal.weights.W, sparse matrix, or WeightsOperator
        Row-standardized spatial weights.
    method : {"auto", "full", "ord", "lu", "cheb", "mc"}
        Log-determinant method (see :func:`torchspreg.make_logdet`).
    device : str or torch.device, optional
        Device for ``n``-length work (``"cpu"``, ``"cuda"``, ``"mps"``).
    dtype : torch.dtype, optional
        Floating dtype for ``n``-length work (float64; float32 on MPS).
    epsilon : float
        Absolute tolerance on rho for the bounded scalar search.
    vm_traces : {"auto", "dense", "stochastic"}
        How to compute the information-matrix traces.
    tr3 : {"exact", "symmetrized"}
        See :func:`torchspreg.info_traces`.
    trace_probes : int
        Hutchinson probes for stochastic traces.
    trace_probe_batch : int
        Probes solved at once: fewer need less memory. Another batch size
        draws other probes from the same seed.
    trace_seed : int
        Seed of the CPU generator that draws the trace probes. The probes of
        the log-determinant have their own ``seed``.
    **logdet_kw
        Options for matrix-free log-determinants (``order``, ``probes``, ...).

    Examples
    --------
    >>> import geopandas as gpd, libpysal, numpy as np
    >>> from libpysal.graph import Graph
    >>> gdf = gpd.read_file(libpysal.examples.get_path("columbus.shp"))
    >>> g = Graph.build_contiguity(gdf, rook=False).transform("r")
    >>> X = np.column_stack([np.ones(49), gdf[["INC", "CRIME"]]])
    >>> fit = SpatialLag(g, method="full").fit(gdf["HOVAL"], X)
    >>> round(fit.spatial, 4)
    0.1748
    """

    model = "lag"

    def fit(self, y, X, design=None) -> MLFit:
        """Fit the model.

        Parameters
        ----------
        y : array-like or torch.Tensor, shape (n,) or (n, 1)
            Dependent variable.
        X : array-like or torch.Tensor, shape (n, k)
            Regressors, including a constant column if wanted. With
            ``design``, its columns ``Z`` (:meth:`RegimeDesign.columns
            <torchspreg.regimes.RegimeDesign.columns>`).
        design : torchspreg.regimes.RegimeDesign, optional
            Coefficients by regime, rho global. The ``n x K`` regime design
            is never formed.

        Returns
        -------
        MLFit
            ``betas`` in the design's coefficient order, then rho.
        """
        y_t, X_t = self._prepare(y, X)
        n = X_t.shape[0]
        cols = _Columns(X_t, design)
        k = cols.k
        Wy = self.op.matmat(y_t)

        G = cols.gram(y_t, Wy)
        XtX = G[:k, :k]
        b0 = np.linalg.solve(XtX, G[:k, k])
        b1 = np.linalg.solve(XtX, G[:k, k + 1])
        E = torch.cat([y_t - cols.predict(b0), Wy - cols.predict(b1)], dim=1)
        GE = _gram(E)
        e00, e01, e11 = GE[0, 0], GE[0, 1], GE[1, 1]

        logdet = self.logdet

        def neg_concentrated(rho):
            sse = e00 - 2.0 * rho * e01 + rho * rho * e11
            return 0.5 * n * math.log(sse / n) - logdet.value(rho)

        res = self._minimize(neg_concentrated)
        rho = float(res.x)
        logll = -float(res.fun) - 0.5 * n * _LN2PI - 0.5 * n

        b = b0 - rho * b1
        u_t = E[:, :1] - rho * E[:, 1:2]
        sig2 = _sum_sq(u_t) / n
        xb = cols.predict(b)
        predy_e_t = resolvent(self.op, rho, xb)

        q = self.op.matmat(predy_e_t)
        Gq = cols.gram(q)
        Xq, qq = Gq[:k, k], Gq[k, k]
        tr = self._traces(rho)

        info = np.zeros((k + 2, k + 2))
        info[:k, :k] = XtX / sig2
        info[:k, k] = info[k, :k] = Xq / sig2
        info[k, k] = tr.t2 + tr.t3 + qq / sig2
        info[k, k + 1] = info[k + 1, k] = tr.t1 / sig2
        info[k + 1, k + 1] = n / (2.0 * sig2**2)
        vm1 = np.linalg.inv(info)

        y_np = as_cpu64(y_t)
        u = as_cpu64(u_t)
        predy_e = as_cpu64(predy_e_t)
        return MLFit(
            model="lag",
            betas=np.vstack([b[:, None], [[rho]]]),
            spatial=rho,
            sig2=sig2,
            logll=logll,
            u=u,
            predy=y_np - u,
            vm=vm1[:-1, :-1],
            vm1=vm1,
            traces=tr,
            method=self.method,
            n=n,
            nfev=int(res.nfev),
            logdet_error_bound=logdet.error_bound(rho),
            extra={"predy_e": predy_e, "e_pred": y_np - predy_e},
        )

    def log_likelihood(self, y, X, beta, rho, sigma2) -> torch.Tensor:
        r"""Full log-likelihood, differentiable in ``beta``, ``rho`` and ``sigma2``.

        .. math::

            \ell = -\tfrac{n}{2}\log(2\pi\sigma^2) + \log|I - \rho W|
            - \tfrac{1}{2\sigma^2}\lVert y - \rho W y - X\beta \rVert^2

        Parameters
        ----------
        y, X : array-like or torch.Tensor
            Data, as in :meth:`fit`.
        beta : torch.Tensor, shape (k,) or (k, 1)
        rho, sigma2 : torch.Tensor (scalar)

        Returns
        -------
        torch.Tensor
            Scalar float64 tensor on the CPU.
        """
        y_t, X_t = self._prepare(y, X)
        n = y_t.shape[0]
        beta = torch.as_tensor(beta, **CPU64).reshape(-1, 1)
        rho = torch.as_tensor(rho, **CPU64)
        sigma2 = torch.as_tensor(sigma2, **CPU64)
        r = (
            y_t
            - to_device(rho, self.device, self.dtype) * self.op.matmat(y_t)
            - X_t @ to_device(beta, self.device, self.dtype)
        )
        ssr = to_cpu64((r * r).sum())
        return (
            -0.5 * n * (_LN2PI + torch.log(sigma2))
            + self.logdet(rho)
            - 0.5 * ssr / sigma2
        )


@attributes(
    "device dtype epsilon method model op tr3 trace_probe_batch trace_probes "
    "trace_seed vm_traces",
)
class SpatialError(_SpatialML):
    r"""Maximum-likelihood spatial error model
    :math:`y = X\beta + u,\; u = \lambda W u + \varepsilon`.

    Parameters are the same as :class:`SpatialLag`.
    """

    model = "error"

    def fit(self, y, X, design=None, wx: str = "lag") -> MLFit:
        """Fit the model.

        Parameters
        ----------
        y : array-like or torch.Tensor, shape (n,) or (n, 1)
            Dependent variable.
        X : array-like or torch.Tensor, shape (n, k)
            Regressors, including a constant column if wanted. With
            ``design``, its columns ``Z``.
        design : torchspreg.regimes.RegimeDesign, optional
            Coefficients by regime, lambda global.
        wx : {"lag", "split"}
            Filtered regressors with ``design``. ``"lag"``: :math:`W X_r`, the
            lag of each regime's columns (the model as written; forms the
            ``n x K`` design). ``"split"``: :math:`(W X)_r`, the lag of the
            full columns split by regime, as ``spreg.ML_Error_Regimes``
            (``get_x_lag``); no ``n x K`` array. Ignored without ``design``.

        Returns
        -------
        MLFit
            ``betas`` in the design's coefficient order, then lambda.
        """
        if wx not in ("lag", "split"):
            raise ValueError(f"wx must be 'lag' or 'split', got {wx!r}")
        y_t, X_t = self._prepare(y, X)
        n = X_t.shape[0]
        if design is not None and wx == "lag":
            _Columns(X_t, design)  # shape check
            X_t, design = design.expand_dense(X_t), None
        cols = _Columns(X_t, design)
        k = cols.k
        WX = self.op.matmat(X_t)
        Wy = self.op.matmat(y_t)
        if design is None:
            G = _gram(torch.cat([X_t, y_t, WX, Wy], dim=1))
        else:  # [X, y, WX, Wy] from the regime Grams of [Z, WZ, y, Wy]
            p = design.p
            seg = design.segment_gram(torch.cat([X_t, WX, y_t, Wy], dim=1))
            layout = [("x", 0), ("g", 2 * p, 1), ("x", p), ("g", 2 * p + 1, 1)]
            G = design.expanded_gram(seg, layout)
        ix, iy = slice(0, k), k
        iwx, iwy = slice(k + 1, 2 * k + 1), 2 * k + 1
        XX, Xy = G[ix, ix], G[ix, iy]
        XWX, XWy = G[ix, iwx], G[ix, iwy]
        WXy, WXWX, WXWy = G[iwx, iy], G[iwx, iwx], G[iwx, iwy]
        yy, yWy, WyWy = G[iy, iy], G[iy, iwy], G[iwy, iwy]

        def parts(lam):
            XsXs = XX - lam * (XWX + XWX.T) + lam * lam * WXWX
            Xsys = Xy - lam * (XWy + WXy) + lam * lam * WXWy
            ysys = yy - 2.0 * lam * yWy + lam * lam * WyWy
            b = np.linalg.solve(XsXs, Xsys)
            return XsXs, b, ysys - Xsys @ b

        logdet = self.logdet

        def neg_concentrated(lam):
            _, _, ssr = parts(lam)
            return 0.5 * n * math.log(ssr / n) - logdet.value(lam)

        res = self._minimize(neg_concentrated)
        lam = float(res.x)
        logll = -float(res.fun) - 0.5 * n * _LN2PI - 0.5 * n
        XsXs, b, _ = parts(lam)

        u_t = y_t - cols.predict(b)
        ef_t = u_t - lam * self.op.matmat(u_t)
        sig2 = _sum_sq(ef_t) / n
        varb = sig2 * np.linalg.inv(XsXs)
        tr = self._traces(lam)

        omega = np.array(
            [[tr.t2 + tr.t3, tr.t1 / sig2], [tr.t1 / sig2, n / (2.0 * sig2**2)]]
        )
        vm1 = np.linalg.inv(omega)
        vm = np.zeros((k + 1, k + 1))
        vm[:k, :k] = varb
        vm[k, k] = vm1[0, 0]

        y_np = as_cpu64(y_t)
        u = as_cpu64(u_t)
        return MLFit(
            model="error",
            betas=np.vstack([b[:, None], [[lam]]]),
            spatial=lam,
            sig2=sig2,
            logll=logll,
            u=u,
            predy=y_np - u,
            vm=vm,
            vm1=vm1,
            traces=tr,
            method=self.method,
            n=n,
            nfev=int(res.nfev),
            logdet_error_bound=logdet.error_bound(lam),
            extra={"e_filtered": as_cpu64(ef_t)},
        )

    def log_likelihood(self, y, X, beta, lam, sigma2) -> torch.Tensor:
        r"""Full log-likelihood, differentiable in ``beta``, ``lam`` and ``sigma2``.

        .. math::

            \ell = -\tfrac{n}{2}\log(2\pi\sigma^2) + \log|I - \lambda W|
            - \tfrac{1}{2\sigma^2}\lVert (I - \lambda W)(y - X\beta) \rVert^2

        Returns
        -------
        torch.Tensor
            Scalar float64 tensor on the CPU.
        """
        y_t, X_t = self._prepare(y, X)
        n = y_t.shape[0]
        beta = torch.as_tensor(beta, **CPU64).reshape(-1, 1)
        lam = torch.as_tensor(lam, **CPU64)
        sigma2 = torch.as_tensor(sigma2, **CPU64)
        u = y_t - X_t @ to_device(beta, self.device, self.dtype)
        e = u - to_device(lam, self.device, self.dtype) * self.op.matmat(u)
        ssr = to_cpu64((e * e).sum())
        return (
            -0.5 * n * (_LN2PI + torch.log(sigma2))
            + self.logdet(lam)
            - 0.5 * ssr / sigma2
        )
