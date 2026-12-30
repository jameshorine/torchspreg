r"""Simulate spatial data: counterparts of :mod:`spreg.dgp` on any device.

The functions keep ``spreg.dgp``'s names, arguments and defaults. They return
torch tensors, accept NumPy arrays or tensors, and run the ``n``-length work on
the device of the weights operator (or of the input tensors). Inverses
:math:`(I - \rho W)^{-1}` are applied with :func:`torchspreg.resolvent` and the
MESS transform :math:`e^{-\alpha W}` with a scaled Taylor series, so nothing of
size ``n x n`` is ever formed.

Differences from ``spreg.dgp``:

* Random draws come from a seeded CPU generator and are then moved to the
  device, so every device gets the same data. A ``torch.Generator`` or an
  integer seed gives draws with spreg's distributions (same moments) but not
  its random stream. A ``numpy.random.Generator`` reproduces spreg's stream
  exactly (with ``reps=None``).
* :func:`make_error` takes ``reps`` and returns an ``(n, reps)`` batch; every
  ``dgp_*`` function accepts such batches and treats columns as replications.
* ``imethod="power_exp"`` maps to the Neumann series and ``"true_inv"`` to a
  sparse LU (``spreg`` forms a dense inverse); any :func:`~torchspreg.resolvent`
  method name is accepted too.
* Invalid input raises ``ValueError`` instead of printing and returning ``None``.

As in ``spreg``, :func:`make_bin` and :func:`dgp_probit` threshold at the sample
mean (per replication), not at 0.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from ._config import resolve_device_dtype, to_device
from .operators import RasterWeights, WeightsOperator, as_operator
from .solve import resolvent

__all__ = [
    "make_error",
    "make_x",
    "make_wx",
    "make_xb",
    "make_wxg",
    "dgp_errproc",
    "dgp_ols",
    "dgp_slx",
    "dgp_sperror",
    "dgp_slxerror",
    "dgp_lag",
    "dgp_spdurbin",
    "dgp_lagerr",
    "dgp_gns",
    "dgp_mess",
    "dgp_probit",
    "make_bin",
    "make_heterror",
    "make_vmult",
]

_ERRORS = ("normal", "laplace", "cauchy", "lognormal")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _generator(rng):
    if isinstance(rng, torch.Generator) and rng.device.type != "cpu":
        raise ValueError("draws are made on the CPU: pass a CPU torch.Generator")
    if isinstance(rng, (np.random.Generator, torch.Generator)):
        return rng
    if rng is None:
        return torch.default_generator
    if isinstance(rng, (int, np.integer)):
        return torch.Generator().manual_seed(int(rng))
    raise TypeError(
        "rng must be a torch.Generator, a numpy.random.Generator, an int seed "
        f"or None, got {type(rng).__name__}"
    )


def _draw(rng, method, size, loc=0.0, scale=1.0) -> torch.Tensor:
    """Draw on the CPU in float64. ``uniform`` is on ``[0, scale)``."""
    if isinstance(rng, np.random.Generator):
        out = {
            "normal": lambda: rng.normal(loc=loc, scale=scale, size=size),
            "laplace": lambda: rng.laplace(loc=loc, scale=scale, size=size),
            "cauchy": lambda: rng.standard_cauchy(size=size),
            "lognormal": lambda: rng.lognormal(mean=loc, sigma=scale, size=size),
            "uniform": lambda: rng.uniform(low=0, high=scale, size=size),
        }[method]()
        return torch.from_numpy(np.asarray(out, dtype=np.float64))
    e = torch.empty(size, dtype=torch.float64)
    if method == "normal":
        return e.normal_(loc, scale, generator=rng)
    if method == "laplace":  # difference of two standard exponentials
        e2 = torch.empty_like(e).exponential_(generator=rng)
        return loc + scale * (e.exponential_(generator=rng) - e2)
    if method == "cauchy":
        return e.cauchy_(generator=rng)
    if method == "lognormal":
        return e.log_normal_(loc, scale, generator=rng)
    return e.uniform_(0.0, scale, generator=rng)


def _col(a, device, dtype) -> torch.Tensor:
    t = a if isinstance(a, torch.Tensor) else torch.as_tensor(np.asarray(a, float))
    t = to_device(t, device, dtype)
    return t[:, None] if t.ndim == 1 else t


def _cols(*arrays, device=None, dtype=None) -> list[torch.Tensor]:
    """Columns on a common device and dtype, by default those of the first tensor."""
    t0 = next((a for a in arrays if isinstance(a, torch.Tensor)), None)
    if device is None and t0 is not None:
        device = t0.device
    if dtype is None and t0 is not None and t0.is_floating_point():
        dtype = t0.dtype
    device, dtype = resolve_device_dtype(device, dtype)
    cols = [_col(a, device, dtype) for a in arrays]
    if len({c.shape[0] for c in cols}) > 1:
        raise ValueError(f"dimension mismatch: {[tuple(c.shape) for c in cols]}")
    return cols


def _prepare(w, *arrays, device=None, dtype=None):
    """Weights operator and input columns on the same device and dtype."""
    if isinstance(w, WeightsOperator):
        op = as_operator(w, device=device, dtype=dtype)
        cols = _cols(*arrays, device=op.device, dtype=op.dtype)
    else:
        cols = _cols(*arrays, device=device, dtype=dtype)
        op = as_operator(w, device=cols[0].device, dtype=cols[0].dtype)
    if op.n != cols[0].shape[0]:
        raise ValueError(
            f"incompatible weights dimensions: W is {op.n} x {op.n}, "
            f"data have {cols[0].shape[0]} rows"
        )
    return op, cols


def _inv(op, rho, B, imethod):
    # resolvent maps spreg's "power_exp" to "neumann" and "true_inv" to "direct"
    return resolvent(op, rho, B, method=imethod)


def _errproc(op, u, lam, model, imethod):
    if model == "sar":
        return _inv(op, lam, u, imethod)
    if model == "ma":
        return u + lam * op.matmat(u)
    raise ValueError(f"model must be 'sar' or 'ma', got {model!r}")


def _growth(op: WeightsOperator) -> float:
    r"""A ``g`` with :math:`\|W^k\|_\infty \le g^k` for every ``k >= 6``.

    ``max(d_3, d_4)``, :math:`d_p = \| |W|^p \|_\infty^{1/p}` (Al-Mohy & Higham
    2011): 1 for non-negative row-standardized weights, and close to the
    spectral radius where a few units have very many neighbours and
    :math:`\|W\|_\infty` is far above it.
    """
    if isinstance(op, RasterWeights):
        return 1.0
    if "_growth" not in op.__dict__:
        try:
            W = abs(op.to_scipy())
        except NotImplementedError:
            if op.row_standardized:  # only products: taken as non-negative
                return 1.0
            raise
        v, norms = np.ones(op.n), []
        for _ in range(4):
            v = W @ v
            norms.append(float(v.max(initial=0.0)))
        g = max(norms[2] ** (1 / 3), norms[3] ** (1 / 4))
        op.__dict__["_growth"] = g or 1.0  # W^3 = 0: any g is a bound
    return op.__dict__["_growth"]


def _taylor_order(h: float, dtype: torch.dtype) -> int:
    r"""Terms after which :math:`e^h h^{m+1}/(m+1)! \le \epsilon / 2`.

    At least 5, so that the terms left out are those :func:`_growth` bounds.
    """
    tol = float(torch.finfo(dtype).eps) / 2
    m, bound = 0, math.exp(h) * h
    while bound > tol:
        m += 1
        bound *= h / (m + 1)
    return max(m, 5)


def _expm_action(
    op: WeightsOperator, t: float | torch.Tensor, B: torch.Tensor
) -> torch.Tensor:
    r"""Return :math:`e^{tW} B` with only products by ``W``.

    The step is split into ``s`` pieces with :math:`|t|\,g / s \le 1` (``g`` from
    :func:`_growth`),
    each a Taylor polynomial truncated at the a priori bound
    :math:`e^h h^{m+1}/(m+1)! \le \epsilon` (Al-Mohy & Higham 2011).
    Differentiable in ``B`` and, for a scalar tensor on ``op``'s device, ``t``.
    """
    diff = isinstance(t, torch.Tensor)
    size = abs(float(t.detach() if diff else t)) * _growth(op)
    s = max(1, math.ceil(size))
    m = _taylor_order(size / s, op.dtype)
    if diff:  # the j-th derivative of the polynomial is j terms shorter
        m += 2
    for _ in range(s):
        term = out = B
        for k in range(1, m + 1):
            term = op.matmat(term) * (t / (s * k))
            out = out + term
        B = out
    return B


def _binary(y: torch.Tensor) -> torch.Tensor:
    return (y > y.mean(dim=0, keepdim=True)).to(torch.int64)


# ---------------------------------------------------------------------------
# random draws
# ---------------------------------------------------------------------------


def make_error(
    rng, n, mu=0, varu=1, method="normal", *, reps=None, device=None, dtype=None
):
    """Draw a vector (or a batch) of random errors.

    Parameters
    ----------
    rng : torch.Generator, numpy.random.Generator, int or None
        Random source. A ``torch.Generator`` must be on the CPU; an int seeds a
        new CPU ``torch.Generator``; ``None`` uses torch's global generator; a
        NumPy generator reproduces spreg's stream.
    n : int
        Number of observations.
    mu : float
        Mean (normal, laplace) or log-scale mean (lognormal).
    varu : float
        Variance (normal, laplace) or log-scale variance (lognormal).
    method : {"normal", "laplace", "cauchy", "lognormal"}
        Distribution. ``"cauchy"`` is standard and ignores ``mu`` and ``varu``.
    reps : int, optional
        Number of replications. ``None`` returns one column.
    device, dtype
        Device and dtype of the result. Draws are made on the CPU in float64.

    Returns
    -------
    torch.Tensor
        Shape ``(n, 1)``, or ``(n, reps)``.

    Examples
    --------
    >>> from torchspreg.dgp import make_error
    >>> make_error(12345, 1000, reps=3).shape
    torch.Size([1000, 3])
    """
    if method not in _ERRORS:
        raise ValueError(f"method must be one of {_ERRORS}, got {method!r}")
    device, dtype = resolve_device_dtype(device, dtype)
    scale = math.sqrt(varu / 2.0 if method == "laplace" else varu)
    size = (n,) if reps is None else (n, reps)
    u = _draw(_generator(rng), method, size, mu, scale)
    return to_device(u.reshape(n, -1), device, dtype)


def make_x(
    rng, n, mu=(0,), varu=(1,), cor=0, method="uniform", *, device=None, dtype=None
):
    """Draw an ``n x k`` matrix of explanatory variables (no constant).

    Parameters
    ----------
    rng : torch.Generator, numpy.random.Generator, int or None
        Random source, as in :func:`make_error`.
    n : int
        Number of observations.
    mu : sequence of float
        Means, one per column. Ignored by ``"uniform"``, whose lower bound is 0.
    varu : sequence of float
        Variances, one per column. ``"uniform"`` draws on
        ``[0, sqrt(12 varu))``.
    cor : float
        Correlation, for ``"bivnormal"`` only.
    method : {"uniform", "normal", "bivnormal"}
        Independent uniform or normal columns, or two correlated normals.
    device, dtype
        Device and dtype of the result.

    Returns
    -------
    torch.Tensor
        Shape ``(n, k)`` with ``k = len(mu)``.
    """
    k = len(mu)
    if k != len(varu):
        raise ValueError("mu and varu must have the same length")
    if method not in ("uniform", "normal", "bivnormal"):
        raise ValueError(f"unsupported method {method!r}")
    device, dtype = resolve_device_dtype(device, dtype)
    rng = _generator(rng)
    if method == "bivnormal":
        if k != 2:
            raise ValueError("bivnormal requires k = 2")
        cov = cor * math.sqrt(varu[0] * varu[1])
        if isinstance(rng, np.random.Generator):
            mcov = [[varu[0], cov], [cov, varu[1]]]
            x = torch.from_numpy(rng.multivariate_normal(mean=mu, cov=mcov, size=n))
        else:
            z = _draw(rng, "normal", (n, 2))
            s0, s1 = math.sqrt(varu[0]), math.sqrt(varu[1])
            x0 = mu[0] + s0 * z[:, 0]
            x1 = mu[1] + s1 * (cor * z[:, 0] + math.sqrt(1.0 - cor * cor) * z[:, 1])
            x = torch.stack([x0, x1], dim=1)
    else:
        cols = [
            _draw(rng, "uniform", n, scale=math.sqrt(12.0 * v))
            if method == "uniform"
            else _draw(rng, "normal", n, m, math.sqrt(v))
            for m, v in zip(mu, varu, strict=True)
        ]
        x = torch.stack(cols, dim=1)
    return to_device(x, device, dtype)


def make_vmult(
    n, method="linear", vlow=(1,), vup=(4,), rng=None, *, device=None, dtype=None
):
    """Variance multipliers for heteroskedastic errors (see :func:`make_heterror`).

    Parameters
    ----------
    n : int
        Number of observations.
    method : {"linear", "group", "uniform"}
        ``"linear"`` interpolates from ``vlow[0]`` to ``vup[0]``; ``"group"``
        repeats ``vup[g]`` ``vlow[g]`` times (the group sizes must sum to
        ``n``); ``"uniform"`` draws on ``[vlow[0], vup[0])``.
    vlow, vup : sequence
        Bounds, or group sizes and group multipliers.
    rng : torch.Generator, numpy.random.Generator or int
        Random source, required for ``"uniform"``.
    device, dtype
        Device and dtype of the result.

    Returns
    -------
    torch.Tensor
        Shape ``(n, 1)``.
    """
    device, dtype = resolve_device_dtype(device, dtype)
    if method == "uniform":
        if rng is None:
            raise ValueError("method='uniform' requires rng")
        lo, hi = vlow[0], vup[0]
        v = lo + (hi - lo) * _draw(_generator(rng), "uniform", n)
    elif method == "linear":
        v = vlow[0] + (vup[0] - vlow[0]) / (n - 1) * torch.arange(n, dtype=float)
    elif method == "group":
        if len(vup) != len(vlow) or sum(vlow) != n:
            raise ValueError("group sizes vlow must sum to n and match vup")
        v = torch.repeat_interleave(
            torch.as_tensor(vup, dtype=torch.float64), torch.as_tensor(vlow)
        )
    else:
        raise ValueError(f"unsupported method {method!r}")
    return to_device(v.reshape(n, 1), device, dtype)


def make_heterror(u, v):
    """Turn homoskedastic errors into heteroskedastic ones: ``u * sqrt(v)``.

    Parameters
    ----------
    u : array-like or torch.Tensor
        Errors, shape ``(n, 1)`` or ``(n, R)``.
    v : array-like or torch.Tensor
        Variance multipliers, shape ``(n, 1)`` (see :func:`make_vmult`).

    Returns
    -------
    torch.Tensor
    """
    u, v = _cols(u, v)
    return u * v.sqrt()


# ---------------------------------------------------------------------------
# deterministic building blocks
# ---------------------------------------------------------------------------


def make_wx(x, w, o=1, *, device=None, dtype=None):
    """Spatial lags of ``x`` of orders 1 to ``o``: ``[Wx, W^2 x, ...]``.

    Parameters
    ----------
    x : array-like or torch.Tensor
        ``n x k`` matrix without a constant.
    w : Graph, W, sparse matrix or WeightsOperator
        Row-standardized spatial weights.
    o : int
        Highest order.
    device, dtype
        Device and dtype; by default those of ``w`` (an operator) or ``x``.

    Returns
    -------
    torch.Tensor
        Shape ``(n, k * o)``.
    """
    op, (x,) = _prepare(w, x, device=device, dtype=dtype)
    lags = [op.matmat(x)]
    for _ in range(1, o):
        lags.append(op.matmat(lags[-1]))
    return torch.cat(lags, dim=1)


def make_xb(x, beta):
    """Return ``[1, x] @ beta``; ``beta[0]`` is the constant.

    Parameters
    ----------
    x : array-like or torch.Tensor
        ``n x (k - 1)`` matrix without a constant.
    beta : sequence of float
        ``k`` coefficients.

    Returns
    -------
    torch.Tensor
        Shape ``(n, 1)``.

    Examples
    --------
    >>> import torch
    >>> from torchspreg.dgp import make_xb
    >>> make_xb(torch.tensor([[1.0], [2.0]], dtype=torch.float64), [1, 2])
    tensor([[3.],
            [5.]], dtype=torch.float64)
    """
    (x,) = _cols(x)
    if x.shape[1] + 1 != len(beta):
        raise ValueError(f"x has {x.shape[1]} columns but beta has {len(beta)} values")
    b = to_device(torch.as_tensor(beta, dtype=torch.float64), x.device, x.dtype)
    return b[0] + x @ b[1:, None]


def make_wxg(wx, gamma):
    """Return ``wx @ gamma`` (or ``wx * gamma`` when ``wx`` has one column).

    Parameters
    ----------
    wx : array-like or torch.Tensor
        Spatially lagged ``x`` from :func:`make_wx`.
    gamma : float or sequence of float
        Coefficients, one per column of ``wx``. With a single column, each
        value of ``gamma`` gives one output column, as in spreg.

    Returns
    -------
    torch.Tensor
    """
    (wx,) = _cols(wx)
    g = to_device(torch.as_tensor(gamma, dtype=torch.float64), wx.device, wx.dtype)
    if wx.shape[1] == 1:
        return wx * g
    if g.numel() != wx.shape[1]:
        raise ValueError(f"wx has {wx.shape[1]} columns but gamma has {g.numel()}")
    return wx @ g.reshape(-1, 1)


def make_bin(yy):
    """Binary outcome: 1 where ``yy`` exceeds its mean (per column), else 0.

    Parameters
    ----------
    yy : array-like or torch.Tensor
        Outcome, shape ``(n,)``, ``(n, 1)`` or a batch ``(n, R)``.

    Returns
    -------
    torch.Tensor
        int64, shape ``(n, 1)`` or ``(n, R)``.
    """
    (yy,) = _cols(yy)
    return _binary(yy)


# ---------------------------------------------------------------------------
# data generating processes
# ---------------------------------------------------------------------------
#
# Shared parameters of the dgp_* functions:
#   u     errors, (n, 1) or a batch (n, R) of replications
#   xb    X beta, (n, 1) (make_xb); wxg is WX gamma (make_wxg)
#   w     Graph, W, sparse matrix or WeightsOperator; the work runs on the
#         operator's device and dtype, else on those of the first tensor input


def dgp_errproc(u, w, lam=0.5, model="sar", imethod="power_exp"):
    r"""Pure spatial error process.

    SAR: :math:`(I - \lambda W)^{-1} u`. MA: :math:`u + \lambda W u`.

    Parameters
    ----------
    u : array-like or torch.Tensor
        Errors, shape ``(n, 1)`` or a batch ``(n, R)`` of replications.
    w : Graph, W, sparse matrix or WeightsOperator
        Row-standardized spatial weights. The work runs on the operator's
        device and dtype, or on those of the first tensor input.
    lam : float
        Spatial parameter.
    model : {"sar", "ma"}
        Error process.
    imethod : str
        ``"power_exp"`` (Neumann series), ``"true_inv"`` (sparse LU on the CPU)
        or any :func:`~torchspreg.resolvent` method.

    Returns
    -------
    torch.Tensor
        Shape ``(n, R)``.

    Examples
    --------
    >>> import numpy as np
    >>> from torchspreg import RasterWeights
    >>> from torchspreg.dgp import dgp_errproc, make_error
    >>> op = RasterWeights(np.ones((100, 100), bool), "queen")
    >>> dgp_errproc(make_error(0, op.n, reps=8), op, lam=0.7).shape
    torch.Size([10000, 8])
    """
    op, (u,) = _prepare(w, u)
    return _errproc(op, u, lam, model, imethod)


def dgp_ols(u, xb):
    """Non-spatial model: ``y = xb + u``.

    Parameters
    ----------
    u : array-like or torch.Tensor
        Errors, shape ``(n, 1)`` or ``(n, R)``.
    xb : array-like or torch.Tensor
        ``X beta``, shape ``(n, 1)`` (see :func:`make_xb`).

    Returns
    -------
    torch.Tensor
    """
    u, xb = _cols(u, xb)
    return xb + u


def dgp_slx(u, xb, wxg, ybin=False):
    """SLX model: ``y = xb + wxg + u``.

    Parameters
    ----------
    u, xb
        As in :func:`dgp_ols`.
    wxg : array-like or torch.Tensor
        ``WX gamma`` (see :func:`make_wxg`).
    ybin : bool
        Return a 0-1 outcome (see :func:`make_bin`).

    Returns
    -------
    torch.Tensor
    """
    u, xb, wxg = _cols(u, xb, wxg)
    y = xb + wxg + u
    return _binary(y) if ybin else y


def dgp_sperror(u, xb, w, lam=0.5, model="sar", imethod="power_exp", ybin=False):
    """Spatial error model: ``y = xb + e`` with ``e`` from :func:`dgp_errproc`.

    Parameters
    ----------
    u, xb
        As in :func:`dgp_ols`.
    w, lam, model, imethod
        As in :func:`dgp_errproc`.
    ybin : bool
        Return a 0-1 outcome (see :func:`make_bin`).

    Returns
    -------
    torch.Tensor
    """
    op, (u, xb) = _prepare(w, u, xb)
    y = xb + _errproc(op, u, lam, model, imethod)
    return _binary(y) if ybin else y


def dgp_slxerror(u, xb, wxg, w, lam=0.5, model="sar", imethod="power_exp", ybin=False):
    """SLX error model: ``y = xb + wxg + e`` with ``e`` from :func:`dgp_errproc`.

    Parameters
    ----------
    u, xb, wxg
        As in :func:`dgp_slx`.
    w, lam, model, imethod
        As in :func:`dgp_errproc`.
    ybin : bool
        Return a 0-1 outcome (see :func:`make_bin`).

    Returns
    -------
    torch.Tensor
    """
    op, (u, xb, wxg) = _prepare(w, u, xb, wxg)
    y = xb + wxg + _errproc(op, u, lam, model, imethod)
    return _binary(y) if ybin else y


def dgp_lag(u, xb, w, rho=0.5, imethod="power_exp", ybin=False):
    r"""Spatial lag model: :math:`y = (I - \rho W)^{-1} (xb + u)`.

    Parameters
    ----------
    u, xb
        As in :func:`dgp_ols`.
    w, imethod
        As in :func:`dgp_errproc`.
    rho : float
        Spatial lag parameter.
    ybin : bool
        Return a 0-1 outcome (see :func:`make_bin`).

    Returns
    -------
    torch.Tensor
    """
    op, (u, xb) = _prepare(w, u, xb)
    y = _inv(op, rho, xb + u, imethod)
    return _binary(y) if ybin else y


def dgp_spdurbin(u, xb, wxg, w, rho=0.5, imethod="power_exp", ybin=False):
    r"""Spatial Durbin model: :math:`y = (I - \rho W)^{-1} (xb + wxg + u)`.

    Parameters
    ----------
    u, xb, wxg
        As in :func:`dgp_slx`.
    w, imethod
        As in :func:`dgp_errproc`.
    rho : float
        Spatial lag parameter.
    ybin : bool
        Return a 0-1 outcome (see :func:`make_bin`).

    Returns
    -------
    torch.Tensor
    """
    op, (u, xb, wxg) = _prepare(w, u, xb, wxg)
    y = _inv(op, rho, xb + wxg + u, imethod)
    return _binary(y) if ybin else y


def dgp_lagerr(
    u, xb, w, rho=0.5, lam=0.2, model="sar", imethod="power_exp", ybin=False
):
    r"""SARAR model: :math:`y = (I - \rho W)^{-1} (xb + e)` with ``e`` from
    :func:`dgp_errproc`.

    Parameters
    ----------
    u, xb
        As in :func:`dgp_ols`.
    w, lam, model, imethod
        As in :func:`dgp_errproc`.
    rho : float
        Spatial lag parameter.
    ybin : bool
        Return a 0-1 outcome (see :func:`make_bin`).

    Returns
    -------
    torch.Tensor
    """
    op, (u, xb) = _prepare(w, u, xb)
    y = _inv(op, rho, xb + _errproc(op, u, lam, model, imethod), imethod)
    return _binary(y) if ybin else y


def dgp_gns(
    u, xb, wxg, w, rho=0.5, lam=0.2, model="sar", imethod="power_exp", ybin=False
):
    r"""General nesting model: :math:`y = (I - \rho W)^{-1} (xb + wxg + e)` with
    ``e`` from :func:`dgp_errproc`.

    Parameters
    ----------
    u, xb, wxg
        As in :func:`dgp_slx`.
    w, lam, model, imethod
        As in :func:`dgp_errproc`.
    rho : float
        Spatial lag parameter.
    ybin : bool
        Return a 0-1 outcome (see :func:`make_bin`).

    Returns
    -------
    torch.Tensor
    """
    op, (u, xb, wxg) = _prepare(w, u, xb, wxg)
    y = _inv(op, rho, xb + wxg + _errproc(op, u, lam, model, imethod), imethod)
    return _binary(y) if ybin else y


def dgp_mess(u, xb, w, rho=0.5):
    r"""MESS model (LeSage & Pace 2007): :math:`y = e^{-\alpha W} (xb + u)` with
    :math:`\alpha = \log(1 - \rho)`.

    ``spreg`` forms a dense ``expm``. Here the action of the exponential on
    ``xb + u`` is a scaled Taylor series that needs only products by ``W``
    (Al-Mohy & Higham 2011), so it runs at any ``n`` on any device.

    Parameters
    ----------
    u, xb
        As in :func:`dgp_ols`.
    w
        As in :func:`dgp_errproc`. A ``W`` that is not row-standardized is
        allowed (the size of its powers sets the number of scaling steps).
    rho : float
        Spatial parameter, ``rho < 1``.

    Returns
    -------
    torch.Tensor

    Examples
    --------
    Row sums of a row-standardized ``W`` are 1, so a constant is scaled by
    :math:`e^{-\alpha} = 1 / (1 - \rho)`:

    >>> import numpy as np
    >>> from torchspreg import RasterWeights
    >>> from torchspreg.dgp import dgp_mess
    >>> op = RasterWeights(np.ones((3, 3), bool), "rook")
    >>> dgp_mess(np.zeros(9), np.ones(9), op, rho=0.5)[:3, 0].round(decimals=12)
    tensor([2., 2., 2.], dtype=torch.float64)
    """
    if not rho < 1:
        raise ValueError(f"dgp_mess requires rho < 1, got {rho}")
    op, (u, xb) = _prepare(w, u, xb)
    return _expm_action(op, -math.log(1.0 - rho), xb + u)


def dgp_probit(u, xb):
    """Non-spatial probit outcome: 1 where ``xb + u`` exceeds its mean.

    As in spreg, the threshold is the sample mean (per column), not 0.

    Parameters
    ----------
    u, xb
        As in :func:`dgp_ols`.

    Returns
    -------
    torch.Tensor
        int64.
    """
    u, xb = _cols(u, xb)
    return _binary(xb + u)
