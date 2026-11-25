r"""Log-determinant of :math:`I - \rho W` as a differentiable function of rho.

Every estimator returns a CPU float64 tensor that autograd can differentiate
with respect to ``rho``. Derivatives give the traces the ML information matrix
needs:

.. math::

    t_1 = \mathrm{tr}(W A^{-1}) = -\frac{d}{d\rho}\log|A|, \qquad
    t_2 = \mathrm{tr}((W A^{-1})^2) = -\frac{d^2}{d\rho^2}\log|A|,
    \qquad A = I - \rho W.

Exact methods (CPU float64, small ``n``):

* ``"full"`` -- dense ``slogdet`` at every evaluation (as ``spreg``).
* ``"ord"`` -- eigenvalues once (Ord, 1975), then ``sum(log(1 - rho * lam))``.
* ``"lu"`` -- sparse LU at every evaluation (as ``spreg``); not differentiable.

Matrix-free methods (any device, any ``n``):

* ``"cheb"`` -- Chebyshev expansion (Pace and LeSage, 2004) with
  Hutchinson trace estimates and exact deflation of the eigenvalues
  +1, -1 and 0. Needs a real spectrum (``op.symmetrizable``).
* ``"mc"`` -- Taylor series with Monte Carlo traces (Barry and Pace, 1999);
  works for any row-standardized ``W``.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import scipy.sparse as sp
import torch
from scipy.sparse.linalg import splu

from ._config import CPU64, as_cpu64, to_cpu64
from ._probes import probe_batches
from .operators import WeightsOperator, _structure_from_csr

__all__ = [
    "LogDet",
    "DenseLogDet",
    "EigLogDet",
    "LULogDet",
    "ChebLogDet",
    "TaylorLogDet",
    "make_logdet",
    "chebyshev_a",
]


def _rho(rho) -> torch.Tensor:
    if isinstance(rho, torch.Tensor):
        return to_cpu64(rho)
    return torch.tensor(float(rho), **CPU64)


def chebyshev_a(rho):
    r"""Return :math:`a = \rho / (1 + \sqrt{1 - \rho^2})`, the series ratio."""
    if isinstance(rho, torch.Tensor):
        return rho / (1.0 + torch.sqrt(1.0 - rho * rho))
    return rho / (1.0 + math.sqrt(1.0 - rho * rho))


class LogDet:
    """Base class: ``log|I - rho W|`` for a fixed ``W``.

    Attributes
    ----------
    method : str
        Method name.
    exact : bool
        Whether values are exact (up to floating point).
    differentiable : bool
        Whether autograd can differentiate the value with respect to ``rho``.
    """

    method = "base"
    exact = True
    differentiable = True

    def __init__(self, op: WeightsOperator):
        self.op = op
        self.n = op.n

    def __call__(self, rho) -> torch.Tensor:
        """Return ``log|I - rho W|`` as a CPU float64 tensor."""
        return self._logdet(_rho(rho))

    def _logdet(self, rho: torch.Tensor) -> torch.Tensor:  # pragma: no cover
        raise NotImplementedError

    def value(self, rho: float) -> float:
        """Return ``log|I - rho W|`` as a Python float (no autograd graph)."""
        with torch.no_grad():
            return float(self(rho))

    def traces(self, rho: float) -> tuple[float, float]:
        """Return ``(tr(W A^-1), tr((W A^-1)^2))`` from the derivatives in rho."""
        if not self.differentiable:
            raise NotImplementedError(f"method {self.method!r} is not differentiable")
        r = torch.tensor(float(rho), requires_grad=True, **CPU64)
        (g,) = torch.autograd.grad(self(r), r, create_graph=True)
        (h,) = torch.autograd.grad(g, r)
        return -float(g.detach()), -float(h.detach())

    def error_bound(self, rho: float) -> float:  # noqa: ARG002
        """Upper bound on the truncation error at ``rho`` (0 for exact methods)."""
        return 0.0

    def __repr__(self) -> str:
        return f"{type(self).__name__}(n={self.n})"


class DenseLogDet(LogDet):
    """Exact log-determinant from a dense ``slogdet`` (``method="full"``)."""

    method = "full"

    def __init__(self, op: WeightsOperator):
        super().__init__(op)
        self._W = torch.from_numpy(op.to_scipy().toarray())
        self._I = torch.eye(self.n, **CPU64)

    def _logdet(self, rho):
        return torch.linalg.slogdet(self._I - rho * self._W).logabsdet


class EigLogDet(LogDet):
    """Exact log-determinant from the eigenvalues of ``W`` (``method="ord"``).

    When ``W`` is similar to a symmetric matrix, the eigenvalues are computed
    from that symmetric matrix with ``eigvalsh`` (real); otherwise with
    ``eigvals`` (complex), as in ``spreg``.
    """

    method = "ord"

    def __init__(self, op: WeightsOperator):
        super().__init__(op)
        W = op.to_scipy()
        s = op._structure
        sym_d = s.get("sym_d")
        if op.symmetrizable and sym_d is None:
            sym_d = _structure_from_csr(W)["sym_d"]
        if sym_d is not None:
            r = np.sqrt(sym_d)
            S = sp.diags_array(r) @ W @ sp.diags_array(1.0 / r)
            S = S.toarray()
            evals = np.linalg.eigvalsh(0.5 * (S + S.T))
            self._evals = torch.from_numpy(evals)
            self.real = True
        else:
            evals = np.linalg.eigvals(W.toarray())
            self._evals = torch.from_numpy(evals.astype(np.complex128))
            self.real = False
        self.eigenvalues = evals

    def _logdet(self, rho):
        if self.real:
            return torch.log1p(-rho * self._evals).sum()
        return torch.log(1.0 - rho.to(torch.complex128) * self._evals).real.sum()


class LULogDet(LogDet):
    """Exact log-determinant from a sparse LU factorization (``method="lu"``).

    Not differentiable; the information-matrix traces fall back to dense or
    Hutchinson estimates (see :func:`torchspreg.solve.info_traces`).
    """

    method = "lu"
    differentiable = False

    def __init__(self, op: WeightsOperator):
        super().__init__(op)
        self._W = sp.csc_array(op.to_scipy())
        self._I = sp.eye_array(self.n, format="csc")

    def _logdet(self, rho):
        lu = splu(sp.csc_array(self._I - float(rho) * self._W))
        return torch.tensor(np.sum(np.log(np.abs(lu.U.diagonal()))), **CPU64)


class _MomentLogDet(LogDet):
    """Shared machinery for series estimators built on trace moments."""

    exact = False

    def __init__(self, op, order, probes, probe_batch, seed):
        super().__init__(op)
        if not op.row_standardized:
            raise ValueError(
                f"method {self.method!r} requires a row-standardized W "
                "(spectral radius 1)."
            )
        if order < 3:
            raise ValueError("order must be at least 3")
        self.order = int(order)
        self.probes = probes
        self.probe_batch = int(probe_batch)
        self.seed = int(seed)
        self.n_unit = op.n_unit
        self.n_negunit = op.n_negunit
        self.n_isolates = op.n_isolates
        self.n_rest = self.n - self.n_unit - self.n_negunit - self.n_isolates
        moments, per_probe = self._estimate_moments()
        self.moments = moments  # deflated moments, float64 numpy (order + 1,)
        self._mom = torch.from_numpy(moments)
        self._per_probe = per_probe  # (order + 1, probes) deflated, or None

    # -- subclasses define the polynomial recurrence and exact low moments ----
    def _first_two(self, Z):  # pragma: no cover
        raise NotImplementedError

    def _next(self, P_prev, P_cur):  # pragma: no cover
        raise NotImplementedError

    def _exact_low(self) -> dict[int, float]:  # pragma: no cover
        raise NotImplementedError

    def _deflation(self, j: int) -> float:  # pragma: no cover
        raise NotImplementedError

    def _estimate_moments(self):
        q = self.order
        op = self.op
        totals = np.zeros(q + 1)
        per_probe = []
        exact_probes = False
        count = 0
        for Z, exact in probe_batches(
            self.n, self.probes, self.probe_batch, self.seed, op.device, op.dtype
        ):
            exact_probes = exact
            vals = np.zeros((q + 1, Z.shape[1]))
            P_prev, P_cur = self._first_two(Z)
            vals[0] = as_cpu64((Z * P_prev).sum(0))
            vals[1] = as_cpu64((Z * P_cur).sum(0))
            for j in range(2, q + 1):
                P_prev, P_cur = P_cur, self._next(P_prev, P_cur)
                vals[j] = as_cpu64((Z * P_cur).sum(0))
            totals += vals.sum(1)
            count += Z.shape[1]
            if not exact:
                per_probe.append(vals)
        raw = totals if exact_probes else totals / count
        per = None if exact_probes else np.concatenate(per_probe, axis=1)
        for j, v in self._exact_low().items():
            raw[j] = v
            if per is not None:
                per[j] = v
        defl = np.array([self._deflation(j) for j in range(q + 1)])
        moments = raw - defl
        if per is not None:
            per = per - defl[:, None]
        if np.any(np.abs(moments[3:]) > 1.5 * max(self.n_rest, 1)):
            warnings.warn(
                "Trace moment estimates exceed their theoretical bound; the "
                "log-determinant approximation may be unreliable. Increase "
                "probes or check that W has a real spectrum in [-1, 1].",
                RuntimeWarning,
                stacklevel=3,
            )
        return moments, per

    def _series_weights(self, rho: torch.Tensor) -> torch.Tensor:  # pragma: no cover
        raise NotImplementedError

    def _known(self, rho: torch.Tensor) -> torch.Tensor:
        out = torch.zeros((), **CPU64)
        if self.n_unit:
            out = out + self.n_unit * torch.log1p(-rho)
        if self.n_negunit:
            out = out + self.n_negunit * torch.log1p(rho)
        return out

    def stochastic_sd(self, rho: float) -> float:
        """Monte Carlo standard error of the log-determinant estimate at rho."""
        if self._per_probe is None:
            return 0.0
        with torch.no_grad():
            w = self._series_weights(_rho(rho)).numpy()
        per = w @ self._per_probe  # (probes,)
        return float(np.std(per, ddof=1) / math.sqrt(per.size))


class ChebLogDet(_MomentLogDet):
    r"""Matrix-free log-determinant from a Chebyshev expansion.

    Uses the closed-form expansion, valid for :math:`x \in [-1, 1]`,

    .. math::

        \log(1 - \rho x) = -\log(1 + a^2) - 2\sum_{j \ge 1} \frac{a^j}{j}
        T_j(x), \qquad a = \frac{\rho}{1 + \sqrt{1 - \rho^2}},

    summed over the eigenvalues of ``W`` through the trace moments
    :math:`\mu_j = \mathrm{tr}\,T_j(W)`. :math:`\mu_0, \mu_1, \mu_2` are exact;
    higher moments use Hutchinson estimates. The eigenvalues +1 (one per
    connected component), -1 (one per bipartite component) and 0 (isolates)
    are removed and added back exactly, which keeps the estimate accurate as
    :math:`|\rho| \to 1`. The truncation error is at most
    :math:`2 n' |a|^{q+1} / ((q + 1)(1 - |a|))`.

    Parameters
    ----------
    op : WeightsOperator
        Row-standardized weights with a real spectrum (``op.symmetrizable``).
    order : int
        Number of Chebyshev terms ``q``.
    probes : int or "exact"
        Number of Rademacher probes, or ``"exact"`` for identity probes
        (exact traces; only sensible for small ``n``).
    probe_batch : int
        Probes processed together (memory is ``~4 * n * probe_batch`` values).
    seed : int
        Seed of the CPU generator that draws the probes.
    """

    method = "cheb"

    def __init__(self, op, order=120, probes=32, probe_batch=16, seed=0):
        if not op.symmetrizable:
            raise ValueError(
                "method 'cheb' needs W similar to a symmetric matrix (real "
                "spectrum), e.g. row-standardized contiguity. Use method='mc' "
                "for other weights such as k-nearest neighbours."
            )
        super().__init__(op, order, probes, probe_batch, seed)

    def _first_two(self, Z):
        return Z, self.op.matmat(Z)

    def _next(self, P_prev, P_cur):
        return 2.0 * self.op.matmat(P_cur) - P_prev

    def _exact_low(self):
        return {0: float(self.n), 1: 0.0, 2: 2.0 * self.op.trace_w2 - self.n}

    def _deflation(self, j):
        # T_j(1) = 1, T_j(-1) = (-1)^j, T_j(0) = cos(j pi / 2)
        t0 = (1.0, 0.0, -1.0, 0.0)[j % 4]
        return self.n_unit + self.n_negunit * (-1.0) ** j + self.n_isolates * t0

    def _series_weights(self, rho):
        a = chebyshev_a(rho)
        j = torch.arange(1, self.order + 1, **CPU64)
        powers = torch.cumprod(a.expand(self.order), 0)
        w = torch.zeros(self.order + 1, **CPU64)
        w[1:] = -2.0 * powers / j
        return w

    def _logdet(self, rho):
        a = chebyshev_a(rho)
        j = torch.arange(1, self.order + 1, **CPU64)
        powers = torch.cumprod(a.expand(self.order), 0)
        series = -self.n_rest * torch.log1p(a * a) - 2.0 * torch.sum(
            powers / j * self._mom[1:]
        )
        return self._known(rho) + series

    def error_bound(self, rho):
        a = abs(chebyshev_a(float(rho)))
        q = self.order
        return 2.0 * self.n_rest * a ** (q + 1) / ((q + 1) * (1.0 - a))


class TaylorLogDet(_MomentLogDet):
    r"""Matrix-free log-determinant from a Taylor series (Barry and Pace, 1999).

    .. math::

        \log|I - \rho W| = -\sum_{k \ge 1} \frac{\rho^k}{k}\,\mathrm{tr}(W^k)

    with Monte Carlo traces. Works for any row-standardized ``W`` (complex
    spectrum allowed) but converges at rate :math:`|\rho|`, slower than
    :class:`ChebLogDet`. Truncation error is at most
    :math:`n' |\rho|^{q+1} / ((q+1)(1 - |\rho|))`.

    Parameters
    ----------
    op : WeightsOperator
        Row-standardized weights.
    order, probes, probe_batch, seed
        See :class:`ChebLogDet`.
    """

    method = "mc"

    def __init__(self, op, order=100, probes=32, probe_batch=16, seed=0):
        super().__init__(op, order, probes, probe_batch, seed)

    def _first_two(self, Z):
        return Z, self.op.matmat(Z)

    def _next(self, P_prev, P_cur):  # noqa: ARG002
        return self.op.matmat(P_cur)

    def _exact_low(self):
        return {0: float(self.n), 1: 0.0, 2: self.op.trace_w2}

    def _deflation(self, j):
        # eigenvalue 0 contributes 0^k = 0 for k >= 1
        if j == 0:
            return self.n_unit + self.n_negunit + self.n_isolates
        return self.n_unit + self.n_negunit * (-1.0) ** j

    def _series_weights(self, rho):
        k = torch.arange(1, self.order + 1, **CPU64)
        powers = torch.cumprod(rho.expand(self.order), 0)
        w = torch.zeros(self.order + 1, **CPU64)
        w[1:] = -powers / k
        return w

    def _logdet(self, rho):
        k = torch.arange(1, self.order + 1, **CPU64)
        powers = torch.cumprod(rho.expand(self.order), 0)
        return self._known(rho) - torch.sum(powers / k * self._mom[1:])

    def error_bound(self, rho):
        r = abs(float(rho))
        q = self.order
        return self.n_rest * r ** (q + 1) / ((q + 1) * (1.0 - r))


_METHODS = {
    "full": DenseLogDet,
    "ord": EigLogDet,
    "lu": LULogDet,
    "cheb": ChebLogDet,
    "mc": TaylorLogDet,
}


def make_logdet(op: WeightsOperator, method: str = "auto", **kwargs) -> LogDet:
    """Create a log-determinant estimator for ``op``.

    Parameters
    ----------
    op : WeightsOperator
        Spatial weights.
    method : {"auto", "full", "ord", "lu", "cheb", "mc"}
        ``"auto"`` picks ``"ord"`` for ``n <= 3000``, otherwise ``"cheb"`` when
        ``W`` has a real spectrum and ``"mc"`` when it does not.
    **kwargs
        Passed to :class:`ChebLogDet` or :class:`TaylorLogDet`
        (``order``, ``probes``, ``probe_batch``, ``seed``).

    Returns
    -------
    LogDet
    """
    method = method.lower()
    if method == "auto":
        if op.n <= 3000:
            method = "ord"
        elif op.symmetrizable and op.row_standardized:
            method = "cheb"
        else:
            method = "mc"
    if method not in _METHODS:
        raise ValueError(
            f"unknown method {method!r}; expected one of {sorted(_METHODS)} or 'auto'"
        )
    cls = _METHODS[method]
    if method in ("cheb", "mc"):
        return cls(op, **kwargs)
    if kwargs:
        raise TypeError(f"method {method!r} takes no options, got {sorted(kwargs)}")
    return cls(op)
