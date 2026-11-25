r"""Torch-native maximum-likelihood spatial lag and spatial error models.

Spatial lag (SAR):   :math:`y = \rho W y + X\beta + \varepsilon`

Spatial error (SEM): :math:`y = X\beta + u,\; u = \lambda W u + \varepsilon`

with :math:`\varepsilon \sim N(0, \sigma^2 I)`. Both are fitted by maximizing
the concentrated log-likelihood over the spatial parameter on (-1, 1) with the
same bounded scalar search ``spreg`` uses. After a one-off pass over the data
on the device, every likelihood evaluation costs ``O(k^3)`` on the CPU, so the
search itself never touches ``n``-length data.

Standard errors come from the analytic information matrix (Anselin, 1988), in
the exact form ``spreg`` uses, with the traces it needs computed either
densely (small ``n``) or matrix-free.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch
from scipy.optimize import minimize_scalar

from ._config import CPU64, as_cpu64, to_cpu64, to_device
from .logdet import LogDet, make_logdet
from .operators import WeightsOperator, as_operator
from .solve import Traces, info_traces, resolvent

__all__ = ["MLFit", "SpatialLag", "SpatialError"]

_LN2PI = math.log(2.0 * math.pi)


@dataclass
class MLFit:
    r"""Result of a maximum-likelihood spatial fit (NumPy, float64).

    Attributes
    ----------
    model : str
        ``"lag"`` or ``"error"``.
    betas : ndarray, shape (k + 1, 1)
        Regression coefficients followed by the spatial parameter.
    spatial : float
        :math:`\hat\rho` (lag) or :math:`\hat\lambda` (error).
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
        Variance-covariance matrix including ``sigma^2`` (lag: (k+2, k+2);
        error: the 2 x 2 block of (lambda, sigma^2), as in ``spreg``).
    traces : Traces
        Traces used in the information matrix.
    extra : dict
        Model-specific arrays: ``predy_e`` and ``e_pred`` (lag), ``e_filtered``
        (error).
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


def _gram(Z: torch.Tensor) -> np.ndarray:
    """``Z.T @ Z`` as float64 on the CPU, accumulated from centred columns.

    Centring first keeps the products well conditioned in float32 (MPS); the
    uncentred Gram is reassembled in float64.
    """
    n = Z.shape[0]
    mean = Z.mean(0, keepdim=True)
    Zc = Z - mean
    Gc = as_cpu64(Zc.T @ Zc)
    m = as_cpu64(mean)
    return Gc + n * (m.T @ m)


def _sum_sq(v: torch.Tensor) -> float:
    return float(_gram(v.reshape(-1, 1))[0, 0])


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
            tr3=self.tr3,
        )

    def _to_device(self, a: np.ndarray) -> torch.Tensor:
        return to_device(
            torch.from_numpy(np.ascontiguousarray(a)), self.device, self.dtype
        )


class SpatialLag(_SpatialML):
    r"""Maximum-likelihood spatial lag model.

    :math:`y = \rho W y + X\beta + \varepsilon`

    Parameters
    ----------
    w : libpysal.graph.Graph, libpysal.weights.W, sparse matrix, or WeightsOperator
        Row-standardized spatial weights.
    method : {"auto", "full", "ord", "lu", "cheb", "mc"}
        Log-determinant method (see :func:`torchspreg.logdet.make_logdet`).
    device : str or torch.device, optional
        Device for ``n``-length work (``"cpu"``, ``"cuda"``, ``"mps"``).
    dtype : torch.dtype, optional
        Floating dtype for ``n``-length work (float64; float32 on MPS).
    epsilon : float
        Absolute tolerance on rho for the bounded scalar search.
    vm_traces : {"auto", "dense", "stochastic"}
        How to compute the information-matrix traces.
    tr3 : {"exact", "symmetrized"}
        See :func:`torchspreg.solve.info_traces`.
    trace_probes : int
        Hutchinson probes for stochastic traces.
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

    def fit(self, y, X) -> MLFit:
        """Fit the model.

        Parameters
        ----------
        y : array-like or torch.Tensor, shape (n,) or (n, 1)
            Dependent variable.
        X : array-like or torch.Tensor, shape (n, k)
            Regressors, including a constant column if wanted.

        Returns
        -------
        MLFit
        """
        y_t, X_t = self._prepare(y, X)
        n, k = X_t.shape
        Wy = self.op.matmat(y_t)

        G = _gram(torch.cat([X_t, y_t, Wy], dim=1))
        XtX = G[:k, :k]
        b0 = np.linalg.solve(XtX, G[:k, k])
        b1 = np.linalg.solve(XtX, G[:k, k + 1])
        E = torch.cat(
            [
                y_t - X_t @ self._to_device(b0[:, None]),
                Wy - X_t @ self._to_device(b1[:, None]),
            ],
            dim=1,
        )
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
        xb = X_t @ self._to_device(b[:, None])
        predy_e_t = resolvent(self.op, rho, xb)

        q = self.op.matmat(predy_e_t)
        Gq = _gram(torch.cat([X_t, q], dim=1))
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


class SpatialError(_SpatialML):
    r"""Maximum-likelihood spatial error model
    :math:`y = X\beta + u,\; u = \lambda W u + \varepsilon`.

    Parameters are the same as :class:`SpatialLag`.
    """

    model = "error"

    def fit(self, y, X) -> MLFit:
        """Fit the model.

        Parameters
        ----------
        y : array-like or torch.Tensor, shape (n,) or (n, 1)
            Dependent variable.
        X : array-like or torch.Tensor, shape (n, k)
            Regressors, including a constant column if wanted.

        Returns
        -------
        MLFit
        """
        y_t, X_t = self._prepare(y, X)
        n, k = X_t.shape
        WX = self.op.matmat(X_t)
        Wy = self.op.matmat(y_t)
        G = _gram(torch.cat([X_t, y_t, WX, Wy], dim=1))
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

        u_t = y_t - X_t @ self._to_device(b[:, None])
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
