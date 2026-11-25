r"""Matrix-free solves with :math:`A = I - \rho W` and information-matrix traces."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import torch
from scipy.sparse.linalg import splu

from ._config import as_cpu64, to_device
from ._probes import probe_batches
from .logdet import LogDet, chebyshev_a
from .operators import WeightsOperator

__all__ = ["resolvent", "info_traces", "Traces"]

_DENSE_TRACE_MAX_N = 5000


def _n_cheb_terms(a: float, tol: float, max_terms: int) -> int:
    a = abs(a)
    if a == 0.0:
        return 1
    need = math.log(tol * (1.0 - a) / 2.0) / math.log(a)
    return int(min(max(math.ceil(need), 1), max_terms))


_METHOD_ALIASES = {"true_inv": "direct", "power_exp": "neumann"}
_DIVERGENCE_CHECK_EVERY = 10


class _LUSolve(torch.autograd.Function):
    """``A^{-1} B`` (``trans="N"``) or ``A^{-T} B`` (``trans="T"``) by a CPU
    sparse LU; the backward pass is the same solve in the other orientation, so
    it is differentiable to any order."""

    @staticmethod
    def forward(ctx, B, lu, trans):
        ctx.lu, ctx.trans = lu, trans
        return _lu_solve(lu, B, trans)

    @staticmethod
    def backward(ctx, grad):
        other = "N" if ctx.trans == "T" else "T"
        return _LUSolve.apply(grad, ctx.lu, other), None, None


def _lu_solve(lu, B: torch.Tensor, trans: str) -> torch.Tensor:
    X = lu.solve(np.ascontiguousarray(as_cpu64(B)), trans=trans)
    return to_device(torch.from_numpy(np.asarray(X)), B.device, B.dtype)


def resolvent(
    op: WeightsOperator,
    rho: float,
    B: torch.Tensor,
    method: str = "auto",
    tol: float = 1e-12,
    max_terms: int = 20000,
    transpose: bool = False,
) -> torch.Tensor:
    r"""Return :math:`(I - \rho W)^{-1} B` without forming the inverse.

    With ``transpose=True`` it returns :math:`(I - \rho W')^{-1} B`, the
    matrix-free counterpart of ``spreg.utils.inverse_prod(w, B, rho,
    post_multiply=True)`` (which returns its transpose,
    :math:`B' (I - \rho W)^{-1}`).

    Parameters
    ----------
    op : WeightsOperator
        Spatial weights.
    rho : float
        Spatial parameter, ``|rho| < 1``.
    B : torch.Tensor
        Right-hand side of shape ``(n,)`` or ``(n, p)`` on ``op.device``.
    method : {"auto", "cheb", "neumann", "direct", "true_inv", "power_exp"}
        ``"cheb"`` uses the Chebyshev series
        :math:`(1-\rho^2)^{-1/2}[I + 2\sum_j a^j T_j(W)]` (needs a real spectrum
        in [-1, 1]); it converges like conjugate gradients, at rate
        :math:`a = \rho / (1 + \sqrt{1-\rho^2})`. ``"neumann"`` uses
        :math:`\sum_k \rho^k W^k` (rate :math:`|\rho|`, any row-standardized
        ``W``). ``"direct"`` uses a sparse LU on the CPU. ``"auto"`` picks
        ``"cheb"`` when possible, else ``"neumann"``. ``"true_inv"`` and
        ``"power_exp"`` are the ``spreg`` names of ``"direct"`` and
        ``"neumann"``; no dense inverse is ever formed.
    tol : float
        Relative truncation tolerance for the series methods. It is floored at
        the machine epsilon of ``op.dtype``.
    max_terms : int
        Maximum number of series terms.
    transpose : bool
        Solve with :math:`I - \rho W'` instead. ``W'`` has the spectrum of
        ``W`` (and is similar to the same symmetric matrix when ``W`` is
        symmetrizable), so every method applies unchanged with
        :meth:`WeightsOperator.rmatmat` in place of
        :meth:`WeightsOperator.matmat`.

    Returns
    -------
    torch.Tensor
        Same shape, device and dtype as ``B``. Differentiable with respect to
        ``B`` for every method.

    Raises
    ------
    ValueError
        If ``|rho| >= 1``, ``method`` is unknown, or the ``"neumann"`` series
        diverges (its increment grows, as in ``spreg.utils.power_expansion``).
        The increment is measured in the norm that a row-standardized ``W``
        contracts (max-abs, or the 1-norm when ``transpose=True``) every
        10 terms.
    """
    rho = float(rho)
    if not abs(rho) < 1.0:
        raise ValueError(f"resolvent requires |rho| < 1, got {rho}")
    method = _METHOD_ALIASES.get(method, method)
    if method == "auto":
        method = "cheb" if op.symmetrizable and op.row_standardized else "neumann"
    tol = max(tol, float(torch.finfo(op.dtype).eps))
    apply_w = op.rmatmat if transpose else op.matmat

    if method == "direct":
        A = sp.csc_array(sp.eye_array(op.n, format="csc") - rho * op.to_scipy())
        return _LUSolve.apply(B, splu(A), "T" if transpose else "N")

    if method == "cheb":
        a = chebyshev_a(rho)
        terms = _n_cheb_terms(a, tol, max_terms)
        out = B.clone()
        if terms >= 1:
            T_prev, T_cur = B, apply_w(B)
            aj = a
            out = out + (2.0 * aj) * T_cur
            for _ in range(2, terms + 1):
                T_prev, T_cur = T_cur, 2.0 * apply_w(T_cur) - T_prev
                aj *= a
                out = out + (2.0 * aj) * T_cur
        return out / math.sqrt(1.0 - rho * rho)

    if method == "neumann":
        if rho == 0.0:
            return B.clone()
        need = math.log(tol * (1.0 - abs(rho))) / math.log(abs(rho))
        terms = int(min(max(math.ceil(need), 1), max_terms))

        def size(T):
            T = T.detach().abs()
            return T.sum(0) if transpose else T.amax(0)

        out = B.clone()
        term = B
        last = size(B)
        for k in range(1, terms + 1):
            term = rho * apply_w(term)
            out = out + term
            if k % _DIVERGENCE_CHECK_EVERY == 0:
                cur = size(term)
                if bool((cur > last).any()):
                    raise ValueError(
                        "the power expansion does not converge: its increment "
                        "grows; check that W is row-standardized and |rho| < 1"
                    )
                last = cur
        return out

    raise ValueError(f"unknown resolvent method {method!r}")


@dataclass
class Traces:
    r"""Traces of :math:`M = W A^{-1}` used by the ML information matrix.

    Attributes
    ----------
    t1, t2, t3 : float
        :math:`\mathrm{tr}(M)`, :math:`\mathrm{tr}(M^2)`, :math:`\mathrm{tr}(M'M)`.
    t3_se : float
        Monte Carlo standard error of ``t3`` (0 when exact).
    how : str
        ``"dense"`` or ``"stochastic"``.
    """

    t1: float
    t2: float
    t3: float
    t3_se: float
    how: str


def info_traces(
    op: WeightsOperator,
    rho: float,
    logdet: LogDet | None = None,
    how: str = "auto",
    probes: int = 32,
    probe_batch: int = 16,
    seed: int = 1,
    tr3: str = "exact",
) -> Traces:
    r"""Compute :math:`\mathrm{tr}(M)`, :math:`\mathrm{tr}(M^2)` and
    :math:`\mathrm{tr}(M'M)` for :math:`M = W (I - \rho W)^{-1}`.

    Parameters
    ----------
    op : WeightsOperator
        Spatial weights.
    rho : float
        Spatial parameter.
    logdet : LogDet, optional
        If differentiable, ``t1`` and ``t2`` come from its derivatives in rho
        (stochastic mode only).
    how : {"auto", "dense", "stochastic"}
        ``"dense"`` forms ``M`` explicitly (exact; ``O(n^3)``, CPU).
        ``"stochastic"`` uses Hutchinson estimates with matrix-free solves.
        ``"auto"`` is dense for ``n <= 5000``.
    probes, probe_batch, seed
        Hutchinson settings for the stochastic mode.
    tr3 : {"exact", "symmetrized"}
        ``"symmetrized"`` sets ``t3 = t2``, which is what ``spreg`` computes for
        ``method="ord"`` with a symmetric neighbour pattern (it replaces ``W``
        by its symmetric similar matrix). Use ``"exact"`` otherwise.

    Returns
    -------
    Traces
    """
    rho = float(rho)
    if how == "auto":
        how = "dense" if op.n <= _DENSE_TRACE_MAX_N else "stochastic"

    if how == "dense":
        W = op.to_scipy().toarray()
        A = np.eye(op.n) - rho * W
        M = np.linalg.solve(A.T, W.T).T  # W A^{-1}
        t1 = float(np.trace(M))
        t2 = float(np.sum(M * M.T))
        t3 = float(np.sum(M * M))
        t3_se = 0.0
    elif how == "stochastic":
        if logdet is not None and logdet.differentiable:
            t1, t2 = logdet.traces(rho)
            need_t12 = False
        else:
            need_t12 = True
        s1 = s2 = 0.0
        t3_vals = []
        count = 0
        for Z, exact in probe_batches(
            op.n, probes, probe_batch, seed, op.device, op.dtype
        ):
            MZ = op.matmat(resolvent(op, rho, Z))
            t3_vals.append(as_cpu64((MZ * MZ).sum(0)))
            if need_t12:
                s1 += float(as_cpu64((Z * MZ).sum()))
                MMZ = op.matmat(resolvent(op, rho, MZ))
                s2 += float(as_cpu64((Z * MMZ).sum()))
            count += Z.shape[1]
            exact_probes = exact
        vals = np.concatenate(t3_vals)
        if exact_probes:
            t3, t3_se = float(vals.sum()), 0.0
            if need_t12:
                t1, t2 = s1, s2
        else:
            t3 = float(vals.mean())
            t3_se = float(vals.std(ddof=1) / math.sqrt(vals.size)) if count > 1 else 0.0
            if need_t12:
                t1, t2 = s1 / count, s2 / count
    else:
        raise ValueError(f"how must be 'auto', 'dense' or 'stochastic', got {how!r}")

    if tr3 == "symmetrized":
        t3, t3_se = t2, 0.0
    elif tr3 != "exact":
        raise ValueError("tr3 must be 'exact' or 'symmetrized'")
    return Traces(t1=t1, t2=t2, t3=t3, t3_se=t3_se, how=how)
