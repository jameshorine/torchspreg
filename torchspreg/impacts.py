r"""Spatial multipliers and direct, indirect and total impacts.

For the spatial lag model :math:`y = \rho W y + X\beta + \varepsilon` and the
spatial Durbin model :math:`y = \rho W y + X\beta + \sum_j W^j X\theta_j +
\varepsilon`, the effect of variable :math:`r` is the matrix

.. math::

    S_r = A^{-1}\Big(\beta_r I + \sum_j \theta_{jr} W^j\Big),
    \qquad A = I - \rho W.

Its average row sum is the total impact and its average diagonal the direct
impact (LeSage and Pace, 2009). With a row-standardized ``W`` everything
reduces to scalars: the average total multiplier :math:`1/(1-\rho)` and the
traces :math:`\mathrm{tr}(W^j A^{-1})/n`. ``spreg`` computes the latter from a
dense inverse (``'full'``) or from sparse powers of ``W`` (``'power'``); here
they come from eigenvalues (small ``n``) or from the trace moments and
Hutchinson estimates that the log-determinants already use, so no ``n x n``
object is formed on the large-``n`` path.

:func:`i_multipliers` gives the same effects for each observation (the
diagonal, row sums and column sums of :math:`A^{-1}`) from two resolvent solves
and a diagonal estimated by probing or Rademacher probes.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from ._config import CPU64, as_cpu64
from ._probes import probe_batches
from .logdet import ChebLogDet, EigLogDet, LogDet, TaylorLogDet
from .operators import (
    RasterWeights,
    SparseWeights,
    WeightsOperator,
    _to_csr,
    as_operator,
)
from .solve import _DENSE_TRACE_MAX_N, resolvent

__all__ = [
    "Multipliers",
    "Impacts",
    "spmultiplier",
    "spatial_impacts",
    "i_multipliers",
]

#: spreg helpers this module reimplements: spreg name -> how torchspreg does
#: it. Collected into :data:`torchspreg._spreg_compat.REIMPLEMENTED`.
_REIMPLEMENTED: dict[str, str] = {
    "spreg.sputils.spmultiplier": (
        "torchspreg.impacts.spmultiplier: 'full' and 'power' multipliers from "
        "eigenvalues or trace moments, without the dense inverse or powers of W"
    ),
    "spreg.sputils.i_multipliers": (
        "torchspreg.impacts.i_multipliers: row and column sums from two "
        "resolvent solves, the diagonal by probing or Rademacher probes"
    ),
    "spreg.sputils._sp_effects": (
        "torchspreg.impacts.spatial_impacts: direct, indirect and total "
        "effects, spatial Durbin included (spreg or LeSage-Pace convention)"
    ),
}

METHODS = ("simple", "full", "power")
_MAX_ORDER = {"stochastic": 1000, "dense": 20000}  # matvecs vs eigenvalue powers


@dataclass
class Multipliers:
    r"""Average spatial multipliers, as ``spreg.sputils.spmultiplier``.

    Attributes
    ----------
    method : str
        ``"simple"``, ``"full"`` or ``"power"``.
    adi, aii, ati : float
        Average direct, indirect (``ati - adi``) and total (:math:`1/(1-\rho)`)
        multipliers.
    pow : int
        Highest power of ``W`` used by ``"power"``: where ``spreg``'s series
        stops, or the order of the trace moments for ``series="exact"`` (0
        for ``"simple"``, ``"full"`` and dense ``series="exact"``).
    adi_se : float
        Monte Carlo standard error of ``adi`` (0 when exact).
    durbin : tuple of float
        :math:`\mathrm{tr}(W^j A^{-1})/n` for ``j = 1, ..., slx_lags``: the
        direct multipliers of the spatially lagged regressors under the
        LeSage-Pace convention (empty unless requested).
    durbin_se : tuple of float
        Their Monte Carlo standard errors.
    how : str
        ``"exact"`` (simple), ``"dense"`` or ``"stochastic"``.
    warn : str
        Warning text, as ``spreg`` (for example a truncated power series).
    """

    method: str
    adi: float
    aii: float
    ati: float
    pow: int = 0
    adi_se: float = 0.0
    durbin: tuple = ()
    durbin_se: tuple = ()
    how: str = "exact"
    warn: str = ""

    def as_spreg(self) -> dict:
        """Return the dictionary ``spreg.sputils.spmultiplier`` returns."""
        return {
            "ati": self.ati,
            "adi": self.adi,
            "aii": self.aii,
            "method": self.method,
            "warn": self.warn,
            "pow": self.pow,
        }


@dataclass
class Impacts:
    """Direct, indirect and total impacts of each regressor.

    Attributes
    ----------
    method : str
        Multiplier method (``"simple"``, ``"full"`` or ``"power"``).
    durbin : str
        Convention for the lagged regressors: ``"spreg"`` or ``"lesage-pace"``.
    names : list of str
        Variable names.
    direct, indirect, total : ndarray, shape (k,)
        Point estimates.
    multipliers : Multipliers
        Multipliers at the estimated rho.
    se : dict or None
        ``{"direct", "indirect", "total"}`` -> ndarray of simulated standard
        errors (``None`` without simulation).
    draws : dict or None
        The simulated effects, each of shape ``(draws, k)``.
    """

    method: str
    durbin: str
    names: list
    direct: np.ndarray
    indirect: np.ndarray
    total: np.ndarray
    multipliers: Multipliers
    se: dict | None = None
    draws: dict | None = field(default=None, repr=False)

    def to_frame(self) -> pd.DataFrame:
        """Return the impacts (and standard errors, if simulated) as a table."""
        cols = {"Direct": self.direct, "Indirect": self.indirect, "Total": self.total}
        if self.se is not None:
            for key in ("direct", "indirect", "total"):
                cols[f"SE {key.capitalize()}"] = self.se[key]
        return pd.DataFrame(cols, index=pd.Index(self.names, name="Variable"))


# -- trace backends --------------------------------------------------------------
class _Dense:
    """Exact traces from the eigenvalues of ``W`` (CPU, small ``n``)."""

    how = "dense"

    def __init__(self, op, logdet):
        ld = logdet if isinstance(logdet, EigLogDet) else EigLogDet(op)
        self.lam = np.asarray(ld.eigenvalues)

    def power_per_probe(self, P: int) -> None:  # noqa: ARG002
        return None  # exact

    def power(self, P: int) -> np.ndarray:
        """``tr(W^p) / n`` for ``p = 0, ..., P``."""
        m = np.empty(P + 1)
        lp = np.ones_like(self.lam)
        m[0] = 1.0
        for p in range(1, P + 1):
            lp = lp * self.lam
            m[p] = lp.real.mean()
        return m

    def resolvent(self, rhos: np.ndarray, j: int) -> np.ndarray:
        """``tr(W^j A^-1) / n`` for each rho, from ``mean(lam^j / (1 - rho lam))``."""
        lj = self.lam**j
        out = np.empty(rhos.size)
        for s in range(0, rhos.size, 256):
            r = rhos[s : s + 256, None]
            out[s : s + 256] = (lj / (1.0 - r * self.lam)).real.mean(1)
        return out


def _cheb_to_power(q: int) -> np.ndarray:
    """``C`` with ``x^p = sum_j C[p, j] T_j(x)`` for ``p, j <= q``."""
    C = np.zeros((q + 1, q + 1))
    C[0, 0] = 1.0
    for p in range(q):  # x T_0 = T_1; x T_j = (T_{j-1} + T_{j+1}) / 2
        C[p + 1, 1] += C[p, 0]
        C[p + 1, :-2] += 0.5 * C[p, 1:-1]
        C[p + 1, 2:] += 0.5 * C[p, 1:-1]
    return C


class _Moments:
    r"""Power-trace moments :math:`\mathrm{tr}(W^p)` from Hutchinson probes.

    Reuses the moments of a Chebyshev or Taylor log-determinant when they reach
    the order needed, otherwise estimates Taylor moments. The eigenvalues +1,
    -1 and 0 known from the graph structure are summed in closed form.
    """

    how = "stochastic"

    def __init__(self, op, logdet, order, probes, probe_batch, seed):
        src = logdet
        if not (isinstance(src, (ChebLogDet, TaylorLogDet)) and src.order >= order):
            src = TaylorLogDet(
                op, order=order, probes=probes, probe_batch=probe_batch, seed=seed
            )
        mom, per = src.moments, src._per_probe
        if isinstance(src, ChebLogDet):
            C = _cheb_to_power(src.order)
            mom = C @ mom
            per = None if per is None else C @ per
        self.q, self.n = src.order, op.n
        self.mom, self.per_mom = mom, per
        self.n_unit, self.n_negunit = src.n_unit, src.n_negunit
        self.n_isolates = src.n_isolates

    def _defl(self, p):
        return self.n_unit + self.n_negunit * (-1.0) ** p + self.n_isolates * (p == 0)

    def power(self, P: int) -> np.ndarray:
        P = min(P, self.q)
        p = np.arange(P + 1)
        return (self.mom[: P + 1] + self._defl(p)) / self.n

    def power_per_probe(self, P: int) -> np.ndarray | None:
        if self.per_mom is None:
            return None
        P = min(P, self.q)
        return (self.per_mom[: P + 1] + self._defl(np.arange(P + 1))[:, None]) / self.n

    def resolvent(self, rhos: np.ndarray, j: int) -> np.ndarray:
        known = self.n_unit / (1.0 - rhos) + self.n_negunit * (-1.0) ** j / (1.0 + rhos)
        if j == 0:
            known = known + self.n_isolates
        powers = rhos[:, None] ** np.arange(self.q + 1 - j)
        return (known + powers @ self.mom[j:]) / self.n


def _backend(op, logdet, how, order, probes, probe_batch, seed):
    if how == "dense":
        return _Dense(op, logdet)
    return _Moments(op, logdet, order, probes, probe_batch, seed)


def _needed_order(rho_max: float, mtol: float, how: str) -> int:
    """Powers after which :math:`|\\rho|^p \\le` ``mtol`` (``|tr W^p| / n <= 1``)."""
    if rho_max == 0.0:
        return 3
    need = math.ceil(math.log(mtol) / math.log(rho_max)) + 1
    return int(min(max(need, 3), _MAX_ORDER[how]))


# -- 'power': spreg's loop, vectorized over rho -------------------------------------
def _power_spreg(rhos, m, mtol):
    """spreg's power loop: start at ``adi = 1`` (no ``p = 1`` term), add
    :math:`\\rho^p\\,\\mathrm{tr}(W^p)/n` for ``p = 2, 3, ...`` and stop after the
    first increment that is not above ``mtol`` (so after ``p = 3`` when
    ``rho < 0``). Returns ``adi``, ``pow`` and whether the moments ran out."""
    P = m.size - 1
    p = np.arange(2, P + 1)
    inc = rhos[:, None] ** p * m[2:]
    stop = ~(inc > mtol)
    done = stop.any(1)
    last = np.where(done, stop.argmax(1), P - 2)
    keep = np.arange(P - 1)[None, :] <= last[:, None]
    return 1.0 + (inc * keep).sum(1), last + 2, not bool(done.all())


def _power_durbin(rhos, m, pows, j):
    """:math:`\\sum_{p=0}^{pow-j} \\rho^p\\,\\mathrm{tr}(W^{p+j})/n`."""
    P = m.size - 1 - j
    terms = rhos[:, None] ** np.arange(P + 1) * m[j:]
    keep = np.arange(P + 1)[None, :] <= (pows - j)[:, None]
    return (terms * keep).sum(1)


# -- 'full', matrix-free ---------------------------------------------------------
def _logdet_t1_se(logdet: LogDet, rho: float) -> float:
    """Monte Carlo SE of :math:`t_1 = -d\\log|A|/d\\rho` from the per-probe moments."""
    per = getattr(logdet, "_per_probe", None)
    if per is None:
        return 0.0
    r = torch.tensor(float(rho), **CPU64)
    dw = torch.autograd.functional.jacobian(logdet._series_weights, r).numpy()
    vals = dw @ per
    return float(np.std(vals, ddof=1) / math.sqrt(vals.size))


def _hutchinson(op, rho, js, probes, probe_batch, seed):
    r"""Hutchinson estimates of :math:`\mathrm{tr}(W^j A^{-1})/n` and their SEs."""
    top = max(js)
    vals = {j: [] for j in js}
    exact = False
    for Z, is_exact in probe_batches(
        op.n, probes, probe_batch, seed, op.device, op.dtype
    ):
        exact = is_exact
        R = resolvent(op, rho, Z)
        for j in range(1, top + 1):
            R = op.matmat(R)
            if j in vals:
                vals[j].append(as_cpu64((Z * R).sum(0)))
    est, se = {}, {}
    for j, v in vals.items():
        v = np.concatenate(v)
        if exact:
            est[j], se[j] = float(v.sum()) / op.n, 0.0
        else:
            est[j] = float(v.mean()) / op.n
            se[j] = (
                float(v.std(ddof=1) / math.sqrt(v.size)) / op.n if v.size > 1 else 0.0
            )
    return est, se


def _full_stochastic(op, rho, lags, logdet, probes, probe_batch, seed):
    est, se = {}, {}
    if logdet is not None and logdet.differentiable:
        t1, _ = logdet.traces(rho)
        est[1], se[1] = t1 / op.n, _logdet_t1_se(logdet, rho) / op.n
    need = [j for j in range(1, max(lags, 1) + 1) if j not in est]
    if need:
        e, s = _hutchinson(op, rho, need, probes, probe_batch, seed)
        est.update(e)
        se.update(s)
    return est, se


def _check(op, rho, method, how):
    rho = float(rho)
    if not abs(rho) < 1.0:
        raise ValueError(f"impacts require |rho| < 1, got {rho}")
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    if how == "auto":
        how = "dense" if op.n <= _DENSE_TRACE_MAX_N else "stochastic"
    if how not in ("dense", "stochastic"):
        raise ValueError(f"how must be 'auto', 'dense' or 'stochastic', got {how!r}")
    return rho, how


def spmultiplier(
    op: WeightsOperator,
    rho: float,
    method: str = "full",
    *,
    slx_lags: int = 0,
    mtol: float = 1e-8,
    series: str = "spreg",
    logdet: LogDet | None = None,
    how: str = "auto",
    probes: int | str = 32,
    probe_batch: int = 16,
    seed: int = 1,
    _backend_cache: dict | None = None,
) -> Multipliers:
    r"""Average spatial multipliers without the dense inverse or powers of ``W``.

    The matrix-free counterpart of ``spreg.sputils.spmultiplier``.

    Parameters
    ----------
    op : WeightsOperator
        Row-standardized spatial weights.
    rho : float
        Spatial autoregressive coefficient, ``|rho| < 1``.
    method : {"simple", "full", "power"}
        ``"simple"``: ``adi = 1`` (Kim, Phipps and Anselin, 2003).
        ``"full"``: :math:`\mathrm{adi} = \mathrm{tr}(A^{-1})/n = 1 + \rho\,
        t_1/n` with :math:`t_1 = \mathrm{tr}(W A^{-1})`.
        ``"power"``: :math:`1 + \sum_{p \ge 2} \rho^p\,\mathrm{tr}(W^p)/n`.
    slx_lags : int
        Also return :math:`\mathrm{tr}(W^j A^{-1})/n` for ``j = 1, ...,
        slx_lags`` in :attr:`Multipliers.durbin` (needed for LeSage-Pace
        direct effects of a spatial Durbin model; ``"simple"`` gives
        :math:`\mathrm{tr}(W^j)/n` and ``"power"`` the series truncated at
        ``pow``).
    mtol : float
        Tolerance of the power series.
    series : {"spreg", "exact"}
        For ``"power"``. ``"spreg"`` reproduces ``spreg``: no ``p = 1`` term
        and a stop after the first increment that is not above ``mtol``, which
        truncates the series at ``p = 3`` when ``rho < 0``. ``"exact"`` sums
        the whole series :math:`\sum_{p \ge 0} \rho^p\,\mathrm{tr}(W^p)/n`
        (the eigenvalues +1 and -1 in closed form), which converges to the
        ``"full"`` value.
    logdet : LogDet, optional
        The fitted log-determinant. Its eigenvalues (``"ord"``), derivative
        (``t1`` for ``"full"``) and trace moments (``"cheb"``, ``"mc"``) are
        reused.
    how : {"auto", "dense", "stochastic"}
        ``"dense"`` uses the eigenvalues of ``W`` (exact, ``O(n^3)``, CPU).
        ``"stochastic"`` is matrix-free: for ``"full"``, ``t1`` comes from a
        differentiable ``logdet`` or from Hutchinson estimates with resolvent
        solves; for ``"power"``, from Taylor or Chebyshev trace moments.
        ``"auto"`` is dense for ``n <= 5000``.
    probes, probe_batch, seed
        Hutchinson settings when new estimates are needed.

    Returns
    -------
    Multipliers

    Examples
    --------
    >>> import libpysal, torchspreg
    >>> from torchspreg.impacts import spmultiplier
    >>> w = libpysal.weights.lat2W(10, 10, rook=True)
    >>> w.transform = "r"
    >>> op = torchspreg.as_operator(w)
    >>> round(spmultiplier(op, 0.5, "full").adi, 6)
    1.083837

    A rook lattice is bipartite, so ``tr(W^3) = 0`` stops spreg's power
    series at ``p = 3``; ``series="exact"`` recovers the full value:

    >>> m = spmultiplier(op, 0.5, "power")
    >>> round(m.adi, 6), m.pow
    (1.070556, 3)
    >>> round(spmultiplier(op, 0.5, "power", series="exact").adi, 6)
    1.083837
    """
    method = method.lower()
    rho, how = _check(op, rho, method, how)
    if series not in ("spreg", "exact"):
        raise ValueError(f"series must be 'spreg' or 'exact', got {series!r}")
    lags = int(slx_lags)
    rhos = np.array([rho])
    ati = 1.0 / (1.0 - rho)
    cache = {} if _backend_cache is None else _backend_cache

    def backend(order):
        key = (how, order if how == "stochastic" else 0)
        if key not in cache:
            cache[key] = _backend(op, logdet, how, order, probes, probe_batch, seed)
        return cache[key]

    adi, adi_se, pw, warn = 1.0, 0.0, 0, ""
    durbin, durbin_se = [0.0] * lags, [0.0] * lags
    used = "exact"
    if method == "simple":
        if lags:
            b = backend(max(lags, 3))
            durbin = list(b.power(lags)[1:])
            used = b.how
    elif method == "full":
        used = how
        if how == "dense":
            b = backend(0)
            adi = float(b.resolvent(rhos, 0)[0])
            durbin = [float(b.resolvent(rhos, j)[0]) for j in range(1, lags + 1)]
        else:
            est, se = _full_stochastic(op, rho, lags, logdet, probes, probe_batch, seed)
            adi, adi_se = 1.0 + rho * est[1], abs(rho) * se[1]
            durbin = [est[j] for j in range(1, lags + 1)]
            durbin_se = [se[j] for j in range(1, lags + 1)]
    else:
        order = _needed_order(abs(rho), mtol, how)
        b = backend(order + lags)  # the Durbin terms reach W^(pow + j)
        used = b.how
        if series == "exact":
            adi = float(b.resolvent(rhos, 0)[0])
            durbin = [float(b.resolvent(rhos, j)[0]) for j in range(1, lags + 1)]
            pw = getattr(b, "q", 0)
        else:
            m = b.power(order + lags)
            a, pows, short = _power_spreg(rhos, m[: m.size - lags], mtol)
            adi, pw = float(a[0]), int(pows[0])
            if short:
                warn = f"Power series truncated at order {pw}; increase the order.\n"
                warnings.warn(warn.strip(), RuntimeWarning, stacklevel=2)
            durbin = [
                float(_power_durbin(rhos, m, pows, j)[0]) for j in range(1, lags + 1)
            ]
            per = b.power_per_probe(pw)
            if per is not None:

                def mc_se(lo, hi, j):  # SE of sum_{p=lo}^{hi} rho^p tr(W^(p+j))/n
                    v = (rho ** np.arange(lo, hi + 1)) @ per[lo + j : hi + j + 1]
                    return float(np.std(v, ddof=1) / math.sqrt(v.size))

                adi_se = mc_se(2, pw, 0)
                durbin_se = [mc_se(0, pw - j, j) for j in range(1, lags + 1)]
    return Multipliers(
        method=method,
        adi=adi,
        aii=ati - adi,
        ati=ati,
        pow=pw,
        adi_se=adi_se,
        durbin=tuple(durbin),
        durbin_se=tuple(durbin_se),
        how=used,
        warn=warn,
    )


def _multiplier_draws(op, rhos, method, lags, mult, series, mtol, how, kw, cache):
    """``adi`` and the Durbin traces at each simulated rho (vectorized)."""
    D = rhos.size
    if method == "simple":
        return np.ones(D), np.tile(np.array(mult.durbin)[:, None], (1, D))
    order = _needed_order(float(np.abs(rhos).max()), mtol, how)
    key = (how, order + lags if how == "stochastic" else 0)
    if key not in cache:
        cache[key] = _backend(op, kw.get("logdet"), how, key[1], *_probe_kw(kw))
    b = cache[key]
    if method == "full" or series == "exact":
        adi = b.resolvent(rhos, 0)
        dur = np.array([b.resolvent(rhos, j) for j in range(1, lags + 1)])
        return adi, dur.reshape(lags, D)
    m = b.power(order + lags)
    adi, pows, short = _power_spreg(rhos, m[: m.size - lags], mtol)
    dur = np.array([_power_durbin(rhos, m, pows, j) for j in range(1, lags + 1)])
    return adi, dur.reshape(lags, D)


def _probe_kw(kw):
    return kw.get("probes", 32), kw.get("probe_batch", 16), kw.get("seed", 1)


def spatial_impacts(
    op: WeightsOperator,
    rho: float,
    beta,
    theta=None,
    *,
    method: str = "full",
    durbin: str = "spreg",
    names=None,
    cov=None,
    draws: int = 0,
    draw_seed: int = 0,
    **kw,
) -> Impacts:
    r"""Direct, indirect and total impacts of a spatial lag or Durbin model.

    Parameters
    ----------
    op : WeightsOperator
        Row-standardized spatial weights.
    rho : float
        Spatial autoregressive coefficient.
    beta : array-like, shape (k,)
        Coefficients of the regressors ``X`` (without the constant).
    theta : array-like, shape (slx_lags, k), optional
        Coefficients of :math:`W^j X` for ``j = 1, ..., slx_lags``, with zeros
        for regressors that are not lagged.
    method : {"simple", "full", "power"}
        Multiplier method (see :func:`spmultiplier`).
    durbin : {"spreg", "lesage-pace"}
        Treatment of the lagged regressors. ``"spreg"`` (as ``spreg``):
        direct :math:`= \mathrm{adi}\,\beta_r`, so every effect of ``WX`` is
        indirect. ``"lesage-pace"``: direct :math:`= \mathrm{tr}(S_r)/n =
        \mathrm{adi}\,\beta_r + \sum_j \theta_{jr}\,\mathrm{tr}(W^j A^{-1})/n`.
        Totals are the same: :math:`(\beta_r + \sum_j \theta_{jr})/(1-\rho)`.
    names : list of str, optional
        Variable names.
    cov : array-like, optional
        Covariance matrix of ``(beta, theta.ravel(), rho)``, of size
        ``k + slx_lags * k + 1`` (zero rows and columns for coefficients that
        are fixed at zero). Required when ``draws > 0``.
    draws : int
        Number of draws from the asymptotic normal distribution of the
        estimates used to simulate standard errors (LeSage and Pace, 2009,
        sec. 2.7). Draws with ``|rho| >= 1`` are discarded. Each draw
        re-evaluates the multipliers at its own rho, from the eigenvalues
        (dense) or the trace moments (stochastic).
    draw_seed : int
        Seed of the NumPy generator for the draws.
    **kw
        Passed to :func:`spmultiplier` (``mtol``, ``series``, ``logdet``,
        ``how``, ``probes``, ``probe_batch``, ``seed``).

    Returns
    -------
    Impacts
    """
    method = method.lower()
    if durbin not in ("spreg", "lesage-pace"):
        raise ValueError(f"durbin must be 'spreg' or 'lesage-pace', got {durbin!r}")
    beta = np.asarray(beta, dtype=np.float64).ravel()
    k = beta.size
    theta = (
        np.zeros((0, k))
        if theta is None
        else np.asarray(theta, dtype=np.float64).reshape(-1, k)
    )
    lags = theta.shape[0]
    lp = durbin == "lesage-pace"
    rho = float(rho)
    _, how = _check(op, rho, method, kw.get("how", "auto"))
    cache = kw.pop("_backend_cache", None)
    cache = {} if cache is None else cache
    mult = spmultiplier(
        op, rho, method, slx_lags=lags if lp else 0, _backend_cache=cache, **kw
    )
    names = [f"x{i + 1}" for i in range(k)] if names is None else list(names)

    def effects(adi, ati, dur, b, t):
        total = ati[:, None] * (b + t.sum(1))
        direct = adi[:, None] * b
        if lp and lags:
            direct = direct + np.einsum("jd,djk->dk", dur, t)
        return direct, total - direct, total

    one = np.ones(1)
    dur0 = np.array(mult.durbin).reshape(-1, 1)
    direct, indirect, total = (
        e[0]
        for e in effects(mult.adi * one, mult.ati * one, dur0, beta[None], theta[None])
    )
    if not lags:  # spreg multiplies by aii directly
        indirect = mult.aii * beta

    se = sims = None
    if draws:
        if cov is None:
            raise ValueError("cov is required when draws > 0")
        mean = np.concatenate([beta, theta.ravel(), [rho]])
        cov = np.asarray(cov, dtype=np.float64)
        if cov.shape != (mean.size, mean.size):
            raise ValueError(f"cov must have shape {(mean.size, mean.size)}")
        rng = np.random.default_rng(draw_seed)
        P = rng.multivariate_normal(mean, cov, size=int(draws), method="eigh")
        P = P[np.abs(P[:, -1]) < 1.0]
        if P.shape[0] < 2:
            raise ValueError("fewer than two draws have |rho| < 1")
        rhos = P[:, -1]
        adi_d, dur_d = _multiplier_draws(
            op,
            rhos,
            method,
            lags if lp else 0,
            mult,
            kw.get("series", "spreg"),
            kw.get("mtol", 1e-8),
            how,
            kw,
            cache,
        )
        if not lp:
            dur_d = np.zeros((lags, rhos.size))
        d, i, t = effects(
            adi_d,
            1.0 / (1.0 - rhos),
            dur_d,
            P[:, :k],
            P[:, k:-1].reshape(rhos.size, lags, k),
        )
        sims = {"direct": d, "indirect": i, "total": t}
        se = {key: v.std(0, ddof=1) for key, v in sims.items()}
    return Impacts(
        method=mult.method,
        durbin=durbin,
        names=names,
        direct=direct,
        indirect=indirect,
        total=total,
        multipliers=mult,
        se=se,
        draws=sims,
    )


# -- observation-level multipliers -------------------------------------------------
I_MODELS = ("lag", "slx", "kernel", "power", "exponential")
DIAG_METHODS = ("auto", "exact", "probing", "stochastic")
_EXACT_BATCH = 256  # unit vectors per solve on the exact path
_PROBING_DISTANCE = 4  # default colouring distance of diag="probing"


def _as_csr(w) -> sp.csr_array:
    """CSR float64 weights; explicitly stored zeros of a sparse input are kept."""
    if isinstance(w, WeightsOperator):
        w = w.to_scipy()
    if sp.issparse(w):  # copy: the transforms below work on .data in place
        return sp.csr_array(w, dtype=np.float64).copy()
    return _to_csr(w)


def _distance_pattern(csr: sp.csr_array, distance: int) -> sp.csr_array:
    """Pattern of the pairs ``i != j`` joined by a path of at most ``distance``
    links (in either direction) in the graph of ``csr``."""
    n = csr.shape[0]
    S = sp.csr_array(abs(csr) + abs(csr.T) + sp.eye_array(n, format="csr"))
    S = S.astype(np.float32)  # a pattern: counts below 2**24 are exact
    S.data[:] = 1.0
    P = S
    for _ in range(distance - 1):
        P = sp.csr_array(P @ S)
        P.data[:] = 1.0
    P = sp.csr_array(P - sp.diags_array(P.diagonal()))
    P.eliminate_zeros()
    P.sort_indices()
    return P


def _segments(ptr: np.ndarray, nodes: np.ndarray):
    """Positions of the CSR entries of the rows ``nodes`` and the index of the
    row (in ``nodes``) that each belongs to."""
    cnt = ptr[nodes + 1] - ptr[nodes]
    grp = np.repeat(np.arange(nodes.size), cnt)
    pos = ptr[nodes][grp] + np.arange(cnt.sum()) - (np.cumsum(cnt) - cnt)[grp]
    return pos, grp


def _graph_colouring(P: sp.csr_array, seed: int) -> np.ndarray:
    """Colour the symmetric graph ``P`` so that no two adjacent nodes share a
    colour.

    Greedy first-fit colouring in random priority order, run in parallel
    rounds (Jones and Plassmann, 1993): a node is coloured, with the smallest
    colour its neighbours lack, once all its neighbours of higher priority are.
    Each edge is visited a fixed number of times, so the cost is O(nnz).
    """
    n = P.shape[0]
    prio = np.random.default_rng(seed).permutation(n)
    rows = np.repeat(np.arange(n), np.diff(P.indptr))
    hi = prio[P.indices] > prio[rows]  # neighbours coloured before the row
    pred = sp.csr_array(
        (np.ones(int(hi.sum()), dtype=np.int8), (rows[hi], P.indices[hi])),
        shape=(n, n),
    )
    succ = sp.csr_array(pred.T)
    waiting = np.diff(pred.indptr)
    colour = np.full(n, -1, dtype=np.int64)
    ready = np.flatnonzero(waiting == 0)
    while ready.size:
        pos, grp = _segments(pred.indptr, ready)
        # colours used by the neighbours of each ready node, sorted per node
        g, c = np.divmod(np.unique(grp * n + colour[pred.indices[pos]]), n)
        rank = np.arange(g.size) - np.searchsorted(g, g)
        mex = np.bincount(g, minlength=ready.size)  # all of 0..k-1 used
        gap = c != rank
        np.minimum.at(mex, g[gap], rank[gap])  # first missing colour
        colour[ready] = mex
        pos, _ = _segments(succ.indptr, ready)
        nxt = succ.indices[pos]
        waiting = waiting - np.bincount(nxt, minlength=n)
        nxt = np.unique(nxt)
        ready = nxt[waiting[nxt] == 0]
    return colour


def _raster_colouring(op: RasterWeights, distance: int) -> np.ndarray:
    """Periodic colouring of the grid: cells with the same colour differ by a
    multiple of ``distance + 1`` in each coordinate, so they are more than
    ``distance`` rook or queen steps apart (a mask only lengthens paths)."""
    m = distance + 1
    r, c = np.divmod(np.flatnonzero(op.mask), op.shape[1])
    return np.unique((r % m) * m + (c % m), return_inverse=True)[1].ravel()


def _colouring(op: WeightsOperator, distance: int, seed: int) -> np.ndarray:
    if isinstance(op, RasterWeights):
        return _raster_colouring(op, distance)
    try:
        csr = op.to_scipy()
    except NotImplementedError:
        raise ValueError(
            "diag='probing' needs the sparsity pattern of W (to_scipy); use "
            "diag='stochastic' for this operator"
        ) from None
    return _graph_colouring(_distance_pattern(sp.csr_array(csr), distance), seed)


def _inverse_diag(op, apply, how, *, distance=None, probes=64, probe_batch=32, seed=1):
    r"""Diagonal of the linear map ``apply`` (on ``op.device``).

    ``"exact"`` and ``"probing"`` use indicator probes of the colour classes of
    a colouring (one class per observation for ``"exact"``): the estimate at
    ``i`` is :math:`\sum_j M_{ij}` over the ``j`` with the colour of ``i``.
    ``"stochastic"`` uses Rademacher probes, :math:`\mathrm{mean}_k\, z_k \odot
    M z_k` (Bekas, Kokiopoulou and Saad, 2007), with its Monte Carlo standard
    error; with a ``distance``, each probe is split over the colour classes,
    which removes the entries within ``distance`` links from its variance.
    Returns float64 NumPy arrays ``(diag, se)``.
    """
    n = op.n
    if how == "stochastic":
        col = None
        if distance is not None:
            colour = _colouring(op, distance, seed)
            k = int(colour.max()) + 1 if n else 0
            col = torch.from_numpy(colour).to(op.device)
        count = 0
        mean = torch.zeros(n, dtype=op.dtype, device=op.device)
        m2 = torch.zeros_like(mean)
        for Z, _ in probe_batches(n, probes, probe_batch, seed, op.device, op.dtype):
            if col is None:
                V = Z * apply(Z)
            else:  # z_c = z on colour c, 0 elsewhere; sum_c z_c * M z_c
                V = torch.zeros_like(Z)
                for c in range(k):
                    Zc = Z * (col == c).to(op.dtype)[:, None]
                    V = V + Zc * apply(Zc)
            b = V.shape[1]
            bmean = V.mean(1)
            bm2 = ((V - bmean[:, None]) ** 2).sum(1)
            delta, tot = bmean - mean, count + b
            mean = mean + delta * (b / tot)  # pooled (Chan et al.) update
            m2 = m2 + bm2 + delta**2 * (count * b / tot)
            count = tot
        if count > 1:
            se = torch.sqrt(m2 / ((count - 1) * count))
        else:
            se = torch.zeros_like(mean)
        return as_cpu64(mean), as_cpu64(se)
    if how == "exact":
        colour, batch = np.arange(n), max(probe_batch, _EXACT_BATCH)
    else:
        colour, batch = (
            _colouring(op, distance or _PROBING_DISTANCE, seed),
            probe_batch,
        )
    k = int(colour.max()) + 1 if n else 0
    col = torch.from_numpy(colour).to(op.device)
    out = torch.zeros(n, dtype=op.dtype, device=op.device)
    for s in range(0, k, batch):
        cls = torch.arange(s, min(s + batch, k), device=op.device)
        Z = (col[:, None] == cls[None, :]).to(op.dtype)
        out = out + (Z * apply(Z)).sum(1)
    return as_cpu64(out), np.zeros(n)


def _id_frame(id, n: int) -> pd.DataFrame:  # noqa: A002
    if id is None:
        return pd.DataFrame(np.arange(n, dtype=np.int32).reshape(-1, 1), columns=["ID"])
    if isinstance(id, pd.DataFrame):
        frame = id
    elif isinstance(id, pd.Series):  # also a GeoSeries
        frame = id.to_frame("ID" if id.name is None else id.name)
    else:
        frame = pd.DataFrame(np.asarray(id).reshape(-1, 1), columns=["ID"])
    if len(frame) != n:
        raise ValueError(f"id has {len(frame)} rows but the weights have {n}")
    return frame


def i_multipliers(
    w,
    coef: float = 0.0,
    model: str = "lag",
    id=None,  # noqa: A002
    *,
    diag: str = "auto",
    distance: int | None = None,
    probes: int = 64,
    probe_batch: int = 32,
    seed: int = 1,
    solver: str = "auto",
    tol: float = 1e-12,
    device=None,
    dtype=None,
) -> pd.DataFrame:
    r"""Observation-level spatial multipliers without the dense inverse.

    The matrix-free counterpart of ``spreg.sputils.i_multipliers``. For each
    observation ``i`` it returns the direct effect (diagonal entry ``i``), the
    effect of its neighbours on it (the rest of row ``i``) and its effect on
    its neighbours (the rest of column ``i``) of

    - ``"lag"``: :math:`A^{-1} = (I - \rho W)^{-1}`, the multiplier of the
      spatial lag and spatial Durbin models. The row and column sums are two
      resolvent solves, :math:`A^{-1}\mathbf 1` (:math:`1/(1-\rho)` for a
      row-standardized ``W`` without isolates) and :math:`A^{-T}\mathbf 1`.
      The diagonal comes from probes (see ``diag``).
    - ``"slx"``: ``W`` itself (direct effects zero).
    - ``"kernel"``: kernel weights with the kernel's value at zero on the
      diagonal, which is the direct effect.
    - ``"power"``, ``"exponential"``: the nonlinear SLX transforms
      :math:`d_{ij}^{\,\alpha}` and :math:`\exp(-\alpha\, d_{ij})` of the
      stored entries :math:`d_{ij}` of ``w`` (distance fractions), with
      ``alpha = coef`` (direct effects zero).

    The last four are exact sums over the stored weights, with no solve.

    Parameters
    ----------
    w : Graph, W, sparse matrix, array, or WeightsOperator
        Spatial weights. ``"lag"`` and ``"slx"`` take any of them;
        ``"kernel"``, ``"power"`` and ``"exponential"`` use the stored entries
        (for an operator, those of ``to_scipy()``). Unlike ``spreg``, every
        model accepts every input (``spreg`` takes ``"power"`` and
        ``"exponential"`` only as a sparse matrix, the others only as a W,
        Graph or array).
    coef : float
        Spatial autoregressive coefficient (``"lag"``, ``|coef| < 1``) or the
        parameter of the nonlinear SLX transform. Ignored by ``"slx"`` and
        ``"kernel"``.
    model : {"lag", "slx", "kernel", "power", "exponential"}
        Spatial model.
    id : DataFrame, Series or array-like, optional
        Observation identifiers, placed first in the result (the index of a
        DataFrame or Series is kept). Defaults to an ``int32`` column ``"ID"``
        of sequence numbers, as ``spreg``.
    diag : {"auto", "exact", "probing", "stochastic"}
        Diagonal of :math:`A^{-1}` for ``"lag"``:

        - ``"exact"``: one solve per unit vector, in batches.
        - ``"probing"``: one solve per colour of a colouring in which
          observations of a colour are more than ``distance`` links apart
          (periodic on a :class:`~torchspreg.RasterWeights` grid, greedy
          otherwise). Exact for the terms :math:`\rho^p W^p`, ``p <=
          distance``. For a row-standardized, non-negative ``W`` each entry is
          within :math:`|\rho|^{d+1}/(1-|\rho|)` (``attrs["direct_bound"]``);
          the actual error is far smaller (relative 2e-3 at ``rho = 0.6``,
          ``d = 4``, on a raster) but grows with :math:`|\rho|`.
        - ``"stochastic"``: mean of :math:`z \odot A^{-1} z` over ``probes``
          Rademacher vectors (Bekas, Kokiopoulou and Saad, 2007), unbiased,
          with Monte Carlo standard errors in ``"SE Direct"``. With a
          ``distance``, each probe is split over the probing colours, which
          removes the entries within ``distance`` links from the variance.
        - ``"auto"``: exact for ``n <= 5000``; otherwise probing for raster and
          sparse weights, stochastic for other operators.
    distance : int, optional
        Colouring distance, at least 1. Default 4 for ``"probing"``, none
        (plain probes) for ``"stochastic"``.
    probes : int
        Rademacher probes for ``diag="stochastic"``.
    probe_batch : int
        Probe vectors per solve (at least 256 on the exact path).
    seed : int
        Seed of the Rademacher probes and of the greedy colouring.
    solver : str
        Resolvent method (see :func:`~torchspreg.resolvent`).
    tol : float
        Resolvent truncation tolerance.
    device, dtype
        Device and dtype of the solves when ``w`` is not already an operator.

    Returns
    -------
    pandas.DataFrame
        Columns ``[ID, Direct, EofNbrs, EonNbrs]`` (``ID`` being the columns
        of ``id``), plus ``"SE Direct"`` for a stochastic diagonal.
        ``attrs["diag"]`` names the diagonal method (``"none"`` for the models
        without a solve).

    Notes
    -----
    ``spreg`` forms and inverts the dense ``n x n`` matrix. Here ``"lag"``
    needs two solves for the sums and one solve per batch of probes, all on
    the operator's device, and holds nothing larger than ``n x probe_batch``.

    Examples
    --------
    >>> import libpysal
    >>> from torchspreg.impacts import i_multipliers
    >>> w = libpysal.weights.lat2W(5, 5, rook=True)
    >>> w.transform = "r"
    >>> i_multipliers(w, 0.5).round(4).head(3)
       ID  Direct  EofNbrs  EonNbrs
    0   0  1.0990   0.9010   0.5734
    1   1  1.1088   0.8912   0.9081
    2   2  1.0914   0.9086   0.8475
    """
    model = str(model).lower()
    if model not in I_MODELS:
        raise ValueError(f"model must be one of {I_MODELS}, got {model!r}")
    if diag not in DIAG_METHODS:
        raise ValueError(f"diag must be one of {DIAG_METHODS}, got {diag!r}")
    if distance is not None:
        if int(distance) < 1:
            raise ValueError(f"distance must be at least 1, got {distance}")
        distance = int(distance)
    se, how, attrs = None, "none", {}
    if model == "lag":
        rho = float(coef)
        if not abs(rho) < 1.0:
            raise ValueError(f"the lag model requires |coef| < 1, got {rho}")
        op = as_operator(w, device=device, dtype=dtype)
        n = op.n
        how = diag
        if how == "auto":
            if n <= _DENSE_TRACE_MAX_N:
                how = "exact"
            elif isinstance(op, RasterWeights | SparseWeights):
                how = "probing"
            else:
                how = "stochastic"

        def apply(B, transpose=False):
            return resolvent(op, rho, B, solver, tol, transpose=transpose)

        with torch.no_grad():
            ones = torch.ones(n, dtype=op.dtype, device=op.device)
            rows = as_cpu64(apply(ones))
            cols = as_cpu64(apply(ones, transpose=True))
            direct, d_se = _inverse_diag(
                op,
                apply,
                how,
                distance=distance,
                probes=probes,
                probe_batch=probe_batch,
                seed=seed,
            )
        eof, eon = rows - direct, cols - direct
        if how == "stochastic":
            se = d_se
            if distance is not None:
                attrs["distance"] = distance
        elif how == "probing":
            distance = distance or _PROBING_DISTANCE
            attrs["distance"] = distance
            # the bound needs |W|^p row sums <= 1: row-standardized, W >= 0
            nonneg = (
                isinstance(op, RasterWeights)
                or op.to_scipy().data.min(initial=0.0) >= 0
            )
            if op.row_standardized and nonneg:
                attrs["direct_bound"] = abs(rho) ** (distance + 1) / (1 - abs(rho))
    elif model == "slx" and isinstance(w, WeightsOperator):
        n = w.n
        with torch.no_grad():
            ones = torch.ones(n, dtype=w.dtype, device=w.device)
            eof, eon = as_cpu64(w.matmat(ones)), as_cpu64(w.rmatmat(ones))
        direct = np.zeros(n)
    else:
        W = _as_csr(w)
        if W.shape[0] != W.shape[1]:
            raise ValueError(f"weights must be square, got shape {W.shape}")
        n = W.shape[0]
        direct = np.zeros(n)
        if model == "kernel":
            direct = W.diagonal().astype(np.float64)
        elif model == "power":
            W.data = W.data ** float(coef)
        elif model == "exponential":
            W.data = np.exp(-float(coef) * W.data)
        eof = np.asarray(W.sum(axis=1)).ravel() - direct
        eon = np.asarray(W.sum(axis=0)).ravel() - direct
    ids = _id_frame(id, n)
    table = {"Direct": direct, "EofNbrs": eof, "EonNbrs": eon}
    if se is not None:
        table["SE Direct"] = se
    out = pd.concat([ids, pd.DataFrame(table, index=ids.index)], axis=1)
    out.attrs.update({"diag": how, **attrs})
    return out
