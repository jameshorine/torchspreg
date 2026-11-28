r"""Fit statistics and specification tests for linear regression.

The counterparts of :mod:`spreg.diagnostics` for the non-spatial part of the
OLS report: F, t and z tests, :math:`R^2`, information criteria, likelihood
ratio tests, the Durbin-Wu-Hausman test of 2SLS, and the Jarque-Bera,
Breusch-Pagan, Koenker-Bassett and White tests, the condition index and
variance inflation factors.

The functions take arrays or tensors (``y``, ``X``, residuals ``u``, the
coefficient covariance ``vm``) or the small Gram of ``[X, y]`` instead of a
regression object, so that any estimator can call them. Work that scales with
``n`` streams over row blocks on the tensors' device; every Gram, inverse and
test statistic is float64 on the CPU, and no ``n x k^2`` array is formed.
Results use spreg's types and keys. ``X`` is assumed to hold the constant in
its first column, as spreg's regression objects do.

Examples
--------
>>> import numpy as np
>>> from torchspreg import diagnostics as D
>>> rng = np.random.default_rng(0)
>>> X = np.column_stack([np.ones(100), rng.normal(size=(100, 2))])
>>> y = X @ [1.0, 2.0, 0.0] + rng.normal(size=100)
>>> rss = D.nested_rss(D.gram(X, y))  # rss[m]: y on the first m columns of X
>>> round(D.r2(rss[-1], rss[1]), 4)
0.7417
>>> F, p = D.f_stat(D.gram(X, y), n=100)
>>> bool(p < 1e-10)
True
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
import torch
from libpysal.common import MISSINGVALUE
from scipy import stats

from ._config import as_cpu64, to_cpu64

__all__ = [
    "chisqprob",
    "gram",
    "nested_rss",
    "f_stat",
    "t_stat",
    "r2",
    "ar2",
    "se_betas",
    "log_likelihood",
    "akaike",
    "schwarz",
    "likratiotest",
    "dwh",
    "vm_trace_se",
    "condition_index",
    "jarque_bera",
    "breusch_pagan",
    "koenker_bassett",
    "white",
    "vif",
    "constant_check",
]

#: spreg helpers this module reimplements: spreg name -> how torchspreg does
#: it. Collected into :data:`torchspreg._spreg_compat.REIMPLEMENTED`.
_REIMPLEMENTED: dict[str, str] = {
    "spreg.diagnostics.dwh": (
        "torchspreg.diagnostics.dwh: first stages and the augmented regression "
        "from the Gram of [Z, H, y], without a pass over the data"
    ),
}

# elements per streamed row block (32 MB in float64)
_CHUNK = 1 << 22
_WHITE_CI_MAX = 30.0


def chisqprob(chisq, df):
    """Upper-tail probability of the chi-squared distribution.

    spreg's ``chisqprob``, as :func:`scipy.stats.chi2.sf` (no patching of
    :mod:`scipy.stats`).

    Parameters
    ----------
    chisq : float or array_like
        Statistic.
    df : int or array_like
        Degrees of freedom.

    Returns
    -------
    float or ndarray
        p-value.
    """
    return stats.chi2.sf(chisq, df)


# --------------------------------------------------------------------------
# streaming helpers


def _tensor(a) -> torch.Tensor:
    if isinstance(a, torch.Tensor):
        a = a.detach()
        if a.is_floating_point():
            return a
        return a.to(torch.float32 if a.device.type == "mps" else torch.float64)
    arr = np.ascontiguousarray(a, dtype=np.float64)
    return torch.from_numpy(arr if arr.flags.writeable else arr.copy())


def _mat(a) -> torch.Tensor:
    t = _tensor(a)
    return t.reshape(-1, 1) if t.ndim == 1 else t


def _vec(a) -> torch.Tensor:
    return _tensor(a).reshape(-1)


def _rows(n: int, p: int):
    step = max(1, _CHUNK // max(p, 1))
    for i in range(0, n, step):
        yield slice(i, min(i + step, n))


class _Moments(NamedTuple):
    G: np.ndarray  # uncentred Gram A'A
    C: np.ndarray  # centred cross products
    const: np.ndarray  # constant columns
    dups: set  # columns equal to an earlier column


def _dup_pairs(A: torch.Tensor, pairs):
    """Pairs (i < j) of exactly equal columns, refined block by block."""
    if pairs is None:  # first block: test all pairs
        ii, jj = [], []
        for i in range(A.shape[1] - 1):
            eq = (A[:, i : i + 1] == A[:, i + 1 :]).all(0)
            j = (torch.nonzero(eq).flatten() + i + 1).tolist()
            ii += [i] * len(j)
            jj += j
        return torch.tensor(ii, dtype=torch.long), torch.tensor(jj, dtype=torch.long)
    ii, jj = pairs
    if len(ii):
        dev = A.device
        keep = (A[:, ii.to(dev)] == A[:, jj.to(dev)]).all(0).cpu()
        ii, jj = ii[keep], jj[keep]
    return ii, jj


def _stream(block, n: int, p: int, dups: bool = False) -> _Moments:
    """Accumulate the Gram of the ``n x p`` matrix ``block(rows)`` in row blocks.

    Each block is shifted by the mean of the first block before its cross
    products are formed (on the device), which keeps float32 accurate; the
    sums are accumulated in float64 on the CPU. Columns that are constant in
    the first block are shifted by their value instead, so a column is constant
    exactly when its shifted sum of squares is zero.
    """
    S, s = np.zeros((p, p)), np.zeros(p)
    shift = pairs = None
    for r in _rows(n, p):
        A = block(r)
        if shift is None:
            const = A.amin(0) == A.amax(0)
            shift = torch.where(const, A[0], A.mean(0))
        D = A - shift
        S += as_cpu64(D.T @ D)
        s += as_cpu64(D.new_ones(len(D)) @ D)  # faster than D.sum(0) on the CPU
        if dups:
            pairs = _dup_pairs(A, pairs)
    mean = as_cpu64(shift) + s / n
    C = S - np.outer(s, s) / n
    G = C + n * np.outer(mean, mean)
    dup = set(pairs[1].tolist()) if dups else set()
    return _Moments(G, C, np.diag(S) == 0.0, dup)


def _power_sums(u: torch.Tensor, powers) -> np.ndarray:
    """``sum(u**p)`` for each ``p``, accumulated in float64."""
    out = np.zeros(len(powers))
    for r in _rows(u.numel(), 1):
        c = u[r]
        c = c if c.dtype == torch.float64 else to_cpu64(c)
        out += [float((c**q).sum()) for q in powers]
    return out


def _scaled(M: np.ndarray):
    d = np.sqrt(np.diag(M))
    return M / np.outer(d, d), d


def _quad(M: np.ndarray, v: np.ndarray) -> float:
    """``v' M^{-1} v`` for a symmetric positive definite ``M`` (equilibrated)."""
    Ms, d = _scaled(M)
    vs = v / d
    return float(vs @ np.linalg.solve(Ms, vs))


def gram(X, y=None) -> np.ndarray:
    """Gram matrix of ``[X, y]`` in float64 on the CPU.

    Streams over row blocks on the device of ``X``; nothing of size ``n``
    leaves the device.

    Parameters
    ----------
    X : array_like or torch.Tensor, shape (n, k)
        Regressors.
    y : array_like or torch.Tensor, shape (n,) or (n, 1), optional
        Dependent variable, appended as the last column.

    Returns
    -------
    ndarray, shape (k, k) or (k + 1, k + 1)
    """
    X = _mat(X)
    if y is not None:
        X = torch.cat([X, _mat(y).to(X)], dim=1)
    return _stream(lambda r: X[r], X.shape[0], X.shape[1]).G


# --------------------------------------------------------------------------
# fit statistics and coefficient tests


def _rss_row(G: np.ndarray) -> np.ndarray:
    Gs, d = _scaled(np.asarray(G, dtype=np.float64))
    return (d[-1] * np.linalg.cholesky(Gs)[-1]) ** 2


def nested_rss(gram) -> np.ndarray:
    r"""Residual sums of squares of ``y`` on the leading columns of ``X``.

    One Cholesky factorization :math:`LL'` of the Gram of ``[X, y]`` gives
    every nested regression: the residual sum of squares of ``y`` on the first
    ``m`` columns of ``X`` is :math:`\sum_{j \ge m} L_{kj}^2`.

    Parameters
    ----------
    gram : array_like, shape (k + 1, k + 1)
        Gram matrix of ``[X, y]`` (see :func:`gram`).

    Returns
    -------
    ndarray, shape (k + 1,)
        ``rss[m]`` for ``m = 0, ..., k``: ``rss[0] = y'y``, ``rss[k]`` is the
        residual sum of squares ``u'u`` of the full regression and, when the
        first column of ``X`` is the constant, ``rss[1]`` is the total sum of
        squares :math:`\sum (y - \bar y)^2`.
    """
    return np.cumsum(_rss_row(gram)[::-1])[::-1]


def f_stat(gram, n: int, df: int = 0) -> tuple[float, float]:
    r"""F test that the last ``df`` coefficients are zero.

    The restricted regression comes from the leading block of the same Gram,
    without a second pass over the data.

    Parameters
    ----------
    gram : array_like, shape (k + 1, k + 1)
        Gram matrix of ``[X, y]``, with the constant first in ``X``.
    n : int
        Number of observations.
    df : int
        Number of restrictions. ``0`` (spreg's default) tests all ``k - 1``
        coefficients except the constant.

    Returns
    -------
    tuple of float
        F statistic and p-value.
    """
    row = _rss_row(gram)
    k = row.size - 1
    r = k - 1 if df == 0 else int(df)
    if not 0 < r < k + 1:
        raise ValueError(f"df must be in 0..{k}, got {df}")
    utu = row[k]
    F = (row[k - r : k].sum() / r) / (utu / (n - k))
    return float(F), float(stats.f.sf(F, r, n - k))


def t_stat(
    betas,
    vm,
    n: int | None = None,
    k: int | None = None,
    z_stat: bool = False,
    all_betas: bool = False,
    var_se=None,
    level: float = 0.95,
) -> list[tuple]:
    r"""t (or z) statistics of the coefficients and their p-values.

    Parameters
    ----------
    betas : array_like, shape (p,) or (p, 1)
        Coefficients.
    vm : array_like, shape (q, q)
        Their variance-covariance matrix.
    n, k : int, optional
        Observations and parameters; the t distribution has ``n - k`` degrees
        of freedom. Required unless ``z_stat``.
    z_stat : bool
        Use the standard normal instead of the t distribution.
    all_betas : bool
        ``False`` tests the first ``q`` betas (``spreg.diagnostics.t_stat``);
        ``True`` tests all of them and requires ``q == p``
        (``spreg.diagnostics_tsls.t_stat``, exported as ``spreg.t_stat``).
    var_se : array_like, shape (q,), optional
        Monte Carlo standard error of ``diag(vm)`` (see :func:`vm_trace_se`).
        Adds an interval for each statistic.
    level : float
        Coverage of that interval.

    Returns
    -------
    list of tuple
        ``(t, pvalue)`` per coefficient, or ``(t, pvalue, (lo, hi))`` when
        ``var_se`` is given.
    """
    var = np.diag(np.asarray(vm, dtype=np.float64))
    b = np.asarray(betas, dtype=np.float64).reshape(-1)
    if all_betas and b.size != var.size:
        raise ValueError(f"{b.size} betas but vm is {var.size} x {var.size}")
    b = b[: var.size]
    t = b / np.sqrt(var)
    if z_stat:
        p = 2.0 * stats.norm.sf(np.abs(t))
    else:
        if n is None or k is None:
            raise ValueError("n and k are required for t statistics")
        p = 2.0 * stats.t.sf(np.abs(t), n - k)
    if var_se is None:
        return list(zip(t, p, strict=True))
    q = stats.norm.ppf(0.5 + level / 2.0) * np.asarray(var_se, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        lo = b / np.sqrt(np.maximum(var + q, 0.0))
        hi = b / np.sqrt(np.maximum(var - q, 0.0))
    ci = [tuple(sorted(map(float, c))) for c in zip(lo, hi, strict=True)]
    return list(zip(t, p, ci, strict=True))


def r2(utu: float, ss_tot: float) -> float:
    r""":math:`R^2 = 1 - u'u / \sum (y - \bar y)^2`.

    Parameters
    ----------
    utu : float
        Residual sum of squares.
    ss_tot : float
        Total sum of squares about the mean (``nested_rss(gram)[1]``).

    Returns
    -------
    float
    """
    return float(1.0 - utu / ss_tot)


def ar2(r2: float, n: int, k: int) -> float:
    r"""Adjusted :math:`R^2`, :math:`1 - (1 - R^2)(n - 1)/(n - k)`.

    Parameters
    ----------
    r2 : float
        :math:`R^2`.
    n, k : int
        Observations and regressors (including the constant).

    Returns
    -------
    float
    """
    return float(1.0 - (1.0 - r2) * (n - 1) / (n - k))


def se_betas(vm) -> np.ndarray:
    """Standard errors, the square roots of ``diag(vm)``.

    Parameters
    ----------
    vm : array_like, shape (k, k)
        Variance-covariance matrix of the coefficients.

    Returns
    -------
    ndarray, shape (k,)
    """
    return np.sqrt(np.diag(np.asarray(vm, dtype=np.float64)))


def log_likelihood(utu: float, n: int) -> float:
    r"""Gaussian log-likelihood of OLS at the ML variance :math:`u'u/n`.

    :math:`-\tfrac{n}{2}\,(\log 2\pi + \log(u'u/n) + 1)`.

    Parameters
    ----------
    utu : float
        Residual sum of squares.
    n : int
        Number of observations.

    Returns
    -------
    float
    """
    return float(-0.5 * n * (math.log(2.0 * math.pi) + math.log(utu / n) + 1.0))


def akaike(logll: float, k: int) -> float:
    """Akaike information criterion, ``2 k - 2 logll``.

    Parameters
    ----------
    logll : float
        Log-likelihood (:func:`log_likelihood` for OLS).
    k : int
        Number of parameters, counted as spreg does: the regressors including
        the constant, plus rho for ``ML_Lag`` (whose ``k`` includes it); for
        ``ML_Error`` lambda is not counted.

    Returns
    -------
    float
    """
    return float(2.0 * k - 2.0 * logll)


def schwarz(logll: float, k: int, n: int) -> float:
    """Schwarz (Bayesian) information criterion, ``k log(n) - 2 logll``.

    Parameters
    ----------
    logll : float
        Log-likelihood.
    k : int
        Number of parameters, counted as in :func:`akaike`.
    n : int
        Number of observations.

    Returns
    -------
    float
    """
    return float(k * math.log(n) - 2.0 * logll)


def _pair(v) -> np.ndarray:
    a = np.asarray(v, dtype=np.float64).reshape(-1)
    return np.array([0.0, a[0]]) if a.size == 1 else a


def likratiotest(
    logll0: float,
    logll1: float,
    k0: int,
    k1: int,
    logll_sd=None,
    logll_bound=0.0,
    level: float = 0.95,
) -> dict:
    r"""Likelihood ratio test of a restricted (0) against a general (1) model.

    Parameters
    ----------
    logll0, logll1 : float
        Log-likelihoods.
    k0, k1 : int
        Their ``k`` as spreg counts it (see :func:`akaike`). The degrees of
        freedom are ``k1 - k0``, and 1 when that is not positive, as in spreg:
        so OLS against ``ML_Lag`` has 1 and OLS against ``ML_Error`` also 1.
    logll_sd : float or pair of float, optional
        Monte Carlo standard error of the log-likelihoods from a stochastic
        log-determinant (``ChebLogDet.stochastic_sd`` or
        ``TaylorLogDet.stochastic_sd`` at the estimate). A single value is the
        error of ``logll1``; a pair is ``(sd0, sd1)``.
    logll_bound : float or pair of float
        Deterministic truncation bound on the log-likelihoods
        (``MLFit.logdet_error_bound``), added to the interval half-width.
    level : float
        Coverage of the interval.

    Returns
    -------
    dict
        ``"likr"`` (the statistic, made non-negative), ``"df"`` and
        ``"p-value"``; with ``logll_sd``, also ``"interval"`` for the
        statistic and ``"p-value interval"``.
    """
    lr = 2.0 * (logll1 - logll0)
    df = k1 - k0 if k1 - k0 > 0 else 1
    out = {"likr": abs(lr), "df": df, "p-value": chisqprob(abs(lr), df)}
    if logll_sd is not None:
        sd = 2.0 * math.hypot(*_pair(logll_sd))
        half = stats.norm.ppf(0.5 + level / 2.0) * sd + 2.0 * _pair(logll_bound).sum()
        lo, hi = lr - half, lr + half
        if hi <= 0.0:
            lo, hi = -hi, -lo
        elif lo < 0.0:
            lo, hi = 0.0, max(-lo, hi)
        out["interval"] = (lo, hi)
        out["p-value interval"] = (chisqprob(hi, df), chisqprob(lo, df))
    return out


def dwh(gram, k: int, kstar: int, n: int) -> tuple[float, float]:
    r"""Durbin-Wu-Hausman test of the endogeneity of regressors.

    ``spreg.diagnostics.dwh`` from the Gram of ``[Z, H, y]``: the ``kstar``
    first-stage fits :math:`\hat Y_e = H (H'H)^{-1} H'Y_e` and the augmented
    regression of ``y`` on :math:`[Z, \hat Y_e]` are all linear maps of that
    Gram, so no pass over the data is needed. The statistic is the
    :func:`f_stat` that the coefficients of :math:`\hat Y_e` are zero
    (Davidson and MacKinnon 1993, sec. 7.9). A significant value points to
    endogeneity.

    Parameters
    ----------
    gram : array_like, shape (k + l + 1, k + l + 1)
        Gram matrix of ``[Z, H, y]``: the ``k`` regressors ``Z = [X, Y_e]``
        with the ``kstar`` endogenous ones last, the ``l`` instruments ``H``
        and the dependent variable (see :func:`gram`; repeated columns are
        fine).
    k : int
        Columns of ``Z``.
    kstar : int
        Endogenous variables (the last ``kstar`` columns of ``Z``).
    n : int
        Number of observations.

    Returns
    -------
    tuple of float
        F statistic (``kstar`` and ``n - k - kstar`` degrees of freedom) and
        p-value.

    References
    ----------
    Durbin, J. (1954). Errors in variables. *Review of the International
    Statistical Institute* 22, 23-32.

    Wu, D.-M. (1973). Alternative tests of independence between stochastic
    regressors and disturbances. *Econometrica* 41(4), 733-750.

    Hausman, J. A. (1978). Specification tests in econometrics.
    *Econometrica* 46(6), 1251-1271.

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> n = 400
    >>> q, v = rng.normal(size=(2, n))
    >>> x = np.column_stack([np.ones(n), rng.normal(size=n)])
    >>> yend = q + v
    >>> y = x @ [1.0, 2.0] + yend + v + rng.normal(size=n)  # yend is endogenous
    >>> z, h = np.column_stack([x, yend]), np.column_stack([x, q])
    >>> F, p = dwh(gram(np.hstack([z, h]), y), k=3, kstar=1, n=n)
    >>> bool(p < 1e-6)
    True
    """
    G = np.asarray(gram, dtype=np.float64)
    m = G.shape[0]
    if not 0 < kstar <= k < m - 1:
        raise ValueError(f"need 0 < kstar <= k < {m - 1}, got k={k}, kstar={kstar}")
    ih = np.arange(k, m - 1)
    hth = G[np.ix_(ih, ih)]
    # first stage: Y_e on H
    pi = np.linalg.solve(hth, G[ih, k - kstar : k])
    L = np.zeros((m, k + kstar + 1))
    L[:k, :k] = np.eye(k)
    L[ih, k : k + kstar] = pi
    L[-1, -1] = 1.0
    return f_stat(L.T @ G @ L, n, df=kstar)


def vm_trace_se(fit) -> np.ndarray:
    r"""Monte Carlo standard error of ``diag(fit.vm)`` from a stochastic trace.

    With stochastic traces, :math:`\mathrm{tr}(M'M)` enters the information
    matrix only in its spatial-parameter diagonal entry, so by the delta
    method the variance of coefficient ``j`` moves by
    :math:`-V_{j\rho}^2\,\delta t_3` where :math:`V` is the inverse
    information matrix (``fit.vm1``). The Monte Carlo error of
    :math:`\mathrm{tr}(M)` and :math:`\mathrm{tr}(M^2)`, which are also
    estimated in stochastic mode, is not included.

    Parameters
    ----------
    fit : MLFit
        A spatial lag or error fit; uses ``model``, ``vm``, ``vm1`` and
        ``traces.t3_se``.

    Returns
    -------
    ndarray, shape (k + 1,)
        Pass as ``var_se`` to :func:`t_stat`.
    """
    t3_se = fit.traces.t3_se
    if fit.model == "lag":
        k = fit.vm.shape[0] - 1  # rho's position in vm1
        return fit.vm1[: k + 1, k] ** 2 * t3_se
    out = np.zeros(fit.vm.shape[0])
    out[-1] = fit.vm1[0, 0] ** 2 * t3_se
    return out


# --------------------------------------------------------------------------
# heteroskedasticity, normality and collinearity


def condition_index(xtx) -> float:
    r"""Multicollinearity condition index (Belsley, Kuh and Welsch, 1980).

    :math:`\sqrt{\lambda_{max}/\lambda_{min}}` of :math:`D^{-1/2} X'X D^{-1/2}`
    with :math:`D = \mathrm{diag}(X'X)`.

    Parameters
    ----------
    xtx : array_like, shape (k, k)
        ``X'X`` (or ``H'H`` for instrumental variables).

    Returns
    -------
    float
        ``inf`` when ``xtx`` is numerically singular.
    """
    ev = np.linalg.eigvalsh(_scaled(np.asarray(xtx, dtype=np.float64))[0])
    return float(math.sqrt(ev[-1] / ev[0])) if ev[0] > 0.0 else math.inf


def jarque_bera(u) -> dict:
    r"""Jarque-Bera test for normality of the residuals.

    :math:`n\,(S^2/6 + (K - 3)^2/24)` from moment sums accumulated in float64.

    Parameters
    ----------
    u : array_like or torch.Tensor, shape (n,) or (n, 1)
        Residuals.

    Returns
    -------
    dict
        ``"df"`` (2), ``"jb"`` and ``"pvalue"``.
    """
    u = _vec(u)
    n = u.numel()
    m2, m3, m4 = _power_sums(u, (2, 3, 4)) / n
    jb = n * ((m3 / m2**1.5) ** 2 / 6.0 + (m4 / m2**2 - 3.0) ** 2 / 24.0)
    return {"df": 2, "jb": float(jb), "pvalue": float(chisqprob(jb, 2))}


def _het(u, X, z, studentized: bool):
    """``g' Z (Z'Z)^{-1} Z' g``, df and ``g'g`` for Breusch-Pagan / Koenker."""
    u = _vec(u)
    n = u.numel()
    Z = _mat(X if z is None else z)
    p = Z.shape[1]
    ubar = _power_sums(u, (2,))[0] / n

    def block(r):
        zc = Z[r] * Z[r] if z is None else Z[r]
        e = u[r] * u[r]
        g = e - ubar if studentized else e / ubar - 1.0
        return torch.cat([zc, g.to(zc)[:, None]], dim=1)

    m = _stream(block, n, p + 1, dups=True)
    keep = [j for j in range(p) if j not in m.dups]
    q = _quad(m.G[np.ix_(keep, keep)], m.G[keep, p])
    return q, len(keep) - 1, m.G[p, p]


def breusch_pagan(u, X, z=None) -> dict:
    r"""Breusch-Pagan test for heteroskedasticity.

    :math:`\tfrac12 g'Z(Z'Z)^{-1}Z'g` with :math:`g_i = u_i^2/(u'u/n) - 1`.

    Parameters
    ----------
    u : array_like or torch.Tensor, shape (n,) or (n, 1)
        Residuals.
    X : array_like or torch.Tensor, shape (n, k)
        Regressors, with the constant. The default ``Z`` is ``X * X``.
    z : array_like or torch.Tensor, shape (n, p), optional
        Variables of the alternative, used as given (include a constant). spreg
        raises for any array ``z``; here it works.

    Returns
    -------
    dict
        ``"df"`` (columns of ``Z`` minus 1, after dropping exact duplicate
        columns as spreg does), ``"bp"`` and ``"pvalue"``.
    """
    q, df, _ = _het(u, X, z, studentized=False)
    bp = 0.5 * q
    return {"df": df, "bp": float(bp), "pvalue": float(chisqprob(bp, df))}


def koenker_bassett(u, X, z=None) -> dict:
    r"""Koenker-Bassett (studentized Breusch-Pagan) test for heteroskedasticity.

    :math:`g'Z(Z'Z)^{-1}Z'g / v` with :math:`g_i = u_i^2 - u'u/n` and
    :math:`v = g'g/n`; with a constant in ``Z`` this is :math:`nR^2` of the
    regression of :math:`u^2` on ``Z``.

    Parameters
    ----------
    u, X, z
        As in :func:`breusch_pagan`.

    Returns
    -------
    dict
        ``"kb"``, ``"df"`` and ``"pvalue"``.
    """
    u_ = _vec(u)
    q, df, gg = _het(u_, X, z, studentized=True)
    kb = q / (gg / u_.numel())
    return {"kb": float(kb), "df": df, "pvalue": float(chisqprob(kb, df))}


def white(u, X) -> dict | str:
    r"""White's general test for heteroskedasticity.

    :math:`nR^2` of the regression of :math:`u^2` on a constant, ``X`` and the
    :math:`k(k+1)/2` products :math:`x_i x_j`, after dropping constant and
    duplicate columns as spreg does. The products are formed block by block
    and only their Gram is kept.

    Parameters
    ----------
    u : array_like or torch.Tensor, shape (n,) or (n, 1)
        Residuals.
    X : array_like or torch.Tensor, shape (n, k)
        Regressors, with the constant.

    Returns
    -------
    dict or str
        ``"df"``, ``"wh"`` and ``"pvalue"``, or
        ``"Not computed due to multicollinearity."`` when the condition index
        of ``X`` exceeds 30.
    """
    X, u = _mat(X), _vec(u)
    n, k = X.shape
    if condition_index(gram(X)) > _WHITE_CI_MAX:
        return "Not computed due to multicollinearity."
    ii, jj = torch.triu_indices(k, k, device=X.device)
    p = k + ii.numel()

    def block(r):
        xc, uc = X[r], u[r]
        return torch.cat([xc, xc[:, ii] * xc[:, jj], (uc * uc).to(xc)[:, None]], dim=1)

    m = _stream(block, n, p + 1, dups=True)
    keep = [j for j in range(p) if not m.const[j] and j not in m.dups]
    C = m.C
    wh = n * _quad(C[np.ix_(keep, keep)], C[keep, p]) / C[p, p]
    df = len(keep)
    return {"df": df, "wh": float(wh), "pvalue": float(chisqprob(wh, df))}


def vif(X) -> list:
    r"""Variance inflation factors and tolerances.

    By the closed form :math:`\mathrm{VIF}_j = [(X'X)^{-1}]_{jj}
    \sum_i (x_{ij} - \bar x_j)^2`, which equals :math:`1/(1 - R_j^2)` of the
    regression of :math:`x_j` on the other columns: one inverse instead of
    ``k`` regressions. With a constant column, the block of
    :math:`(X'X)^{-1}` for the other columns is the inverse of their centred
    cross products, so the VIFs are the diagonal of the inverse correlation
    matrix, which avoids the ill-conditioning of :math:`X'X` when the means
    are large.

    Parameters
    ----------
    X : array_like or torch.Tensor, shape (n, k)
        Regressors, with the constant.

    Returns
    -------
    list
        ``(vif, tolerance)`` per column, and ``MISSINGVALUE`` for a constant
        column, as in spreg.
    """
    X = _mat(X)
    m = _stream(lambda r: X[r], *X.shape)
    if (m.const & (np.diag(m.G) > 0.0)).any():  # partial out the constant
        c = np.flatnonzero(~m.const)
        v = np.ones(m.const.size)
        v[c] = np.diag(np.linalg.inv(_scaled(m.C[np.ix_(c, c)])[0]))
    else:
        Gs, d = _scaled(m.G)
        v = np.diag(np.linalg.inv(Gs)) / d**2 * np.diag(m.C)
    return [
        MISSINGVALUE if c else (float(vj), float(1.0 / vj))
        for vj, c in zip(v, m.const, strict=True)
    ]


def constant_check(X) -> bool:
    """Whether any column of ``X`` is constant.

    Parameters
    ----------
    X : array_like or torch.Tensor, shape (n, k)
        Regressors.

    Returns
    -------
    bool
    """
    X = _mat(X)
    return bool((X.amin(0) == X.amax(0)).any())
