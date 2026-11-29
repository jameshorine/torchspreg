"""Spatial weights as linear operators on torch tensors.

A :class:`WeightsOperator` applies ``W`` (and ``W.T``) to dense ``(n, p)``
tensors on any device, and carries the spectral facts the matrix-free
estimators need (row standardization, a real spectrum, eigenvalue multiplicities
at +1, -1 and 0, and the exact value of ``tr(W @ W)``).

Two implementations are provided:

* :class:`SparseWeights` wraps any sparse matrix (libpysal ``Graph`` or ``W``,
  SciPy sparse, NumPy dense). It uses CSR on CPU and CUDA and COO on Apple MPS,
  which has no CSR kernels.
* :class:`RasterWeights` represents row-standardized rook or queen contiguity
  on a regular grid as a shifted-slice stencil, so it never stores a matrix.
  It matches ``libpysal.graph.Graph.build_raster_contiguity(...).transform("r")``.

Every operator also carries the exact traces, diagonals and weighted quadratic
forms used by spatial tests and GM estimators (``s0``, ``s1``, ``tr(W'W)``,
``tr(W'WW)``, ``diag(W'W)``, ...), computed from the stored weights or, on a
raster, from neighbour counts, without forming ``W'W``. :class:`A1Operator` and
:class:`A2Operator` apply spreg's GM moment matrices matrix-free.
"""

from __future__ import annotations

import math
import warnings
from functools import cache
from typing import Any

import numpy as np
import scipy.sparse as sp
import torch
from scipy import ndimage
from scipy.sparse import csgraph

from ._config import moved_dtype, resolve_device_dtype, to_cpu64, to_device
from ._probes import probe_batches

__all__ = [
    "WeightsOperator",
    "SparseWeights",
    "RasterWeights",
    "as_operator",
    "A1Operator",
    "A2Operator",
]

#: spreg helpers this module reimplements: spreg name -> how torchspreg does
#: it. Collected into :data:`torchspreg._spreg_compat.REIMPLEMENTED`.
_REIMPLEMENTED: dict[str, str] = {
    "spreg.user_output.check_weights": (
        "torchspreg.operators.as_operator: any weights (Graph, W, sparse, "
        "WeightsOperator) without building a libpysal W or densifying"
    ),
    "spreg.utils.get_A1_hom, get_A2_hom": (
        "operators.A1Operator, A2Operator: applied matrix-free, exact traces"
    ),
}

_ROWSUM_ATOL = 1e-10

# Hadamard forms e'(P o Q)e, and the trace each one gives at e = 1.
_FORMS = ("w*w", "w*wt", "wtw*w", "wtw*wtw")
_TRACE_FORM = {
    "trace_wtw": "w*w",
    "trace_w2": "w*wt",
    "trace_wtww": "wtw*w",
    "frob_wtw": "wtw*wtw",
}


def _acc_dtype(device: torch.device) -> torch.dtype:
    """Accumulation dtype for weighted forms: float64 unless on MPS."""
    return torch.float32 if device.type == "mps" else torch.float64


class _MatmatFn(torch.autograd.Function):
    """``W @ X`` with backward ``W.T @ grad`` (W is a constant)."""

    @staticmethod
    def forward(ctx, X, op):
        ctx.op = op
        return op._matmat(X)

    @staticmethod
    def backward(ctx, grad):
        return ctx.op._rmatmat(grad.contiguous()), None


class _RMatmatFn(torch.autograd.Function):
    """``W.T @ X`` with backward ``W @ grad``."""

    @staticmethod
    def forward(ctx, X, op):
        ctx.op = op
        return op._rmatmat(X)

    @staticmethod
    def backward(ctx, grad):
        return ctx.op._matmat(grad.contiguous()), None


class WeightsOperator:
    """Base class for a fixed ``n x n`` spatial weights operator.

    Attributes
    ----------
    n : int
        Number of observations.
    device : torch.device
        Device where products with ``W`` are computed.
    dtype : torch.dtype
        Floating dtype of those products.
    row_standardized : bool
        Every non-isolate row sums to one.
    symmetric_pattern : bool
        ``W[i, j] != 0`` exactly when ``W[j, i] != 0``.
    symmetrizable : bool
        ``W`` is similar to a symmetric matrix through a positive diagonal
        scaling (``W = D^-1 C`` with ``C`` symmetric), so its spectrum is real.
    n_unit, n_negunit, n_isolates : int
        Multiplicities of the eigenvalues +1, -1 and 0 that are known exactly
        from the graph structure (non-isolate components, bipartite components,
        isolates). They are zero when not known.

    Notes
    -----
    The trace properties (:attr:`s0`, :attr:`s1`, :attr:`trace_wtw`,
    :attr:`trace_w2`, :attr:`trace_wtww`, :attr:`frob_wtw`) are float64 scalars
    computed once on the CPU and cached. :class:`SparseWeights` and
    :class:`RasterWeights` compute them exactly. An operator that only
    implements products falls back to Hutchinson estimates (64 Rademacher
    probes, seed 0) and records their standard errors in :attr:`estimate_se`.
    Formulas involving ``A1`` and ``A2`` assume a zero diagonal of ``W``.
    """

    n: int
    device: torch.device
    dtype: torch.dtype
    row_standardized: bool
    symmetric_pattern: bool
    symmetrizable: bool
    n_unit: int
    n_negunit: int
    n_isolates: int

    # -- products --------------------------------------------------------------
    def matmat(self, X: torch.Tensor) -> torch.Tensor:
        """Return ``W @ X`` for ``X`` of shape ``(n,)`` or ``(n, p)``.

        Differentiable with respect to ``X``.
        """
        return self._apply(_MatmatFn, X)

    def rmatmat(self, X: torch.Tensor) -> torch.Tensor:
        """Return ``W.T @ X`` for ``X`` of shape ``(n,)`` or ``(n, p)``."""
        return self._apply(_RMatmatFn, X)

    def __matmul__(self, X: torch.Tensor) -> torch.Tensor:
        return self.matmat(X)

    def _apply(self, fn, X):
        if X.shape[0] != self.n:
            raise ValueError(f"expected {self.n} rows, got {X.shape[0]}")
        vec = X.ndim == 1
        Xm = X.reshape(self.n, 1) if vec else X
        out = fn.apply(Xm.contiguous(), self)
        return out.reshape(self.n) if vec else out

    def _matmat(self, X: torch.Tensor) -> torch.Tensor:  # pragma: no cover
        raise NotImplementedError

    def _rmatmat(self, X: torch.Tensor) -> torch.Tensor:  # pragma: no cover
        raise NotImplementedError

    # -- traces, diagonals and weighted forms ----------------------------------
    @property
    def s0(self) -> float:
        """Sum of all weights, ``sum_ij w_ij`` (libpysal ``W.s0``)."""
        return self._scalar("s0")

    @property
    def trace_wtw(self) -> float:
        """``tr(W'W) = sum_ij w_ij^2`` (libpysal ``W.trcWtW``)."""
        return self._scalar("trace_wtw")

    @property
    def trace_w2(self) -> float:
        """``tr(WW) = sum_ij w_ij w_ji`` (libpysal ``W.trcW2``)."""
        return self._scalar("trace_w2")

    @property
    def s1(self) -> float:
        """``s1 = 1/2 sum_ij (w_ij + w_ji)^2 = tr(W'W) + tr(WW)``.

        Equal to libpysal ``W.s1`` and ``W.trcWtW_WW``.
        """
        return self.trace_wtw + self.trace_w2

    @property
    def trace_wtww(self) -> float:
        """``tr(W'WW)``, which also equals ``tr(W'WW')``."""
        return self._scalar("trace_wtww")

    @property
    def frob_wtw(self) -> float:
        """Squared Frobenius norm of ``W'W``, ``tr(W'WW'W)``."""
        return self._scalar("frob_wtw")

    @property
    def diag_wtw(self) -> torch.Tensor:
        """``diag(W'W)``: column sums of squared weights (libpysal ``W.diagWtW``).

        A tensor of shape ``(n,)`` on :attr:`device` in :attr:`dtype`.
        """
        dev = self.__dict__.setdefault("_dev", {})
        if "diag_wtw" not in dev:
            d = torch.from_numpy(self._diag_wtw64())
            dev["diag_wtw"] = to_device(d, self.device, self.dtype)
        return dev["diag_wtw"]

    @property
    def estimate_se(self) -> dict:
        """Standard errors of Hutchinson fallback estimates, keyed by name.

        Empty for :class:`SparseWeights` and :class:`RasterWeights`, whose values
        are exact. For a weighted form it holds the most recent call.
        """
        return self.__dict__.setdefault("_estimate_se", {})

    def hadamard_form(self, e, kind: str) -> float:
        r"""Return the weighted quadratic form :math:`e'(P \circ Q)e`.

        Parameters
        ----------
        e : array-like or torch.Tensor, shape (n,)
            Weights of the form (for example squared residuals).
        kind : {"w*w", "w*wt", "wtw*w", "wtw*wtw"}
            The Hadamard product :math:`P \circ Q`:

            * ``"w*w"``: :math:`\sum_{ij} w_{ij}^2 e_i e_j`
            * ``"w*wt"``: :math:`\sum_{ij} w_{ij} w_{ji} e_i e_j`
            * ``"wtw*w"``: :math:`\sum_{ij} (W'W)_{ij} w_{ij} e_i e_j`
            * ``"wtw*wtw"``: :math:`\sum_{ij} (W'W)_{ij}^2 e_i e_j`

            At ``e = 1`` they equal :attr:`trace_wtw`, :attr:`trace_w2`,
            :attr:`trace_wtww` and :attr:`frob_wtw`.

        Returns
        -------
        float
            Computed on :attr:`device`, accumulated in float64 (float32 on MPS).
        """
        if kind not in _FORMS:
            raise ValueError(f"kind must be one of {_FORMS}, got {kind!r}")
        e = torch.as_tensor(e).detach().reshape(-1)
        if e.numel() != self.n:
            raise ValueError(f"expected {self.n} values, got {e.numel()}")
        return float(
            self._form(to_device(e, self.device, _acc_dtype(self.device)), kind)
        )

    def estimate(
        self, kind: str, e=None, probes: int = 64, seed: int = 0, batch: int = 16
    ) -> tuple[float, float]:
        r"""Hutchinson estimate of a trace or weighted form, with its standard error.

        Uses only products with ``W`` and ``W'``:
        :math:`e'(P \circ Q)e = \operatorname{tr}(D_e P D_e Q')` is estimated by
        the mean of :math:`(D_e z)' P D_e Q' z` over Rademacher probes ``z``.

        Parameters
        ----------
        kind : str
            A :meth:`hadamard_form` kind, or one of ``"trace_wtw"``,
            ``"trace_w2"``, ``"trace_wtww"``, ``"frob_wtw"``.
        e : array-like or torch.Tensor, shape (n,), optional
            Weights of the form. ``None`` means ones (the plain trace).
        probes : int
            Number of probe vectors (at least 2).
        seed : int
            Seed of the CPU probe generator.
        batch : int
            Probes per block.

        Returns
        -------
        value, se : float
            The estimate and its standard error (sample standard deviation of
            the per-probe values over ``sqrt(probes)``).
        """
        kind = _TRACE_FORM.get(kind, kind)
        if kind not in _FORMS:
            raise ValueError(f"unknown kind {kind!r}")
        if not isinstance(probes, int) or probes < 2:
            raise ValueError("probes must be an int >= 2")
        W, Wt = self._matmat, self._rmatmat
        P, Qt = {
            "w*w": (W, Wt),
            "w*wt": (W, W),
            "wtw*w": (lambda X: Wt(W(X)), Wt),
            "wtw*wtw": (lambda X: Wt(W(X)), lambda X: Wt(W(X))),
        }[kind]
        if e is not None:
            e = torch.as_tensor(e).detach().reshape(-1, 1)
            if e.shape[0] != self.n:
                raise ValueError(f"expected {self.n} values, got {e.shape[0]}")
            e = to_device(e, self.device, self.dtype)
        vals = []
        with torch.no_grad():
            for Z, _ in probe_batches(
                self.n, probes, batch, seed, self.device, self.dtype
            ):
                QZ = Qt(Z)
                if e is not None:
                    Z, QZ = e * Z, e * QZ
                vals.append(to_cpu64((Z * P(QZ.contiguous())).sum(0)))
        v = torch.cat(vals).numpy()
        return float(v.mean()), float(v.std(ddof=1) / math.sqrt(v.size))

    # Hooks: exact subclasses override these; the defaults only use products.
    def _scalar(self, name: str) -> float:
        cache = self.__dict__.setdefault("_structure", {})
        if name not in cache:
            cache[name] = float(self._compute_scalar(name))
        return cache[name]

    def _compute_scalar(self, name: str) -> float:
        if name == "s0":
            ones = torch.ones(self.n, 1, device=self.device, dtype=self.dtype)
            with torch.no_grad():
                return float(to_cpu64(self._matmat(ones)).sum())
        value, self.estimate_se[name] = self.estimate(name)
        return value

    def _form(self, e: torch.Tensor, kind: str):
        value, self.estimate_se[kind] = self.estimate(kind, e)
        return value

    def _diag_wtw64(self) -> np.ndarray:
        """``diag(W'W)`` as float64 NumPy; Hutchinson diagonal estimate here."""
        cache = self.__dict__.setdefault("_structure", {})
        if "diag_wtw" not in cache:
            vals = []
            with torch.no_grad():
                for Z, _ in probe_batches(self.n, 64, 16, 0, self.device, self.dtype):
                    vals.append(to_cpu64(Z * self._rmatmat(self._matmat(Z))))
            v = torch.cat(vals, dim=1).numpy()
            cache["diag_wtw"] = v.mean(axis=1)
            self.estimate_se["diag_wtw"] = v.std(axis=1, ddof=1) / math.sqrt(v.shape[1])
        return cache["diag_wtw"]

    # -- regimes ---------------------------------------------------------------
    def restrict(self, labels, transform: str = "r") -> WeightsOperator:
        """Keep only the links within regimes (block-diagonal ``W``).

        See :func:`torchspreg.regimes.restrict`.

        Parameters
        ----------
        labels : array-like or torch.Tensor, shape (n,)
            Regime of each observation.
        transform : {"r", "b", "o"}
            Row-standardize, binarize or keep the kept weights.

        Returns
        -------
        WeightsOperator
            On the same device, with exact structure facts and traces.
        """
        from .regimes import restrict

        return restrict(self, labels, transform)

    # -- conversion ------------------------------------------------------------
    def to(self, device=None, dtype=None) -> WeightsOperator:  # pragma: no cover
        """Return a copy of the operator on another device or dtype."""
        raise NotImplementedError

    def to_scipy(self) -> sp.csr_array:  # pragma: no cover
        """Return ``W`` as a float64 SciPy CSR array (CPU)."""
        raise NotImplementedError

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(n={self.n}, device={self.device}, "
            f"dtype={self.dtype}, row_standardized={self.row_standardized}, "
            f"symmetrizable={self.symmetrizable})"
        )


# ---------------------------------------------------------------------------
# structure analysis
# ---------------------------------------------------------------------------
def _count_bipartite(pattern: sp.csr_array, n_isolates: int, n_components: int) -> int:
    """Number of bipartite non-isolate components, via the bipartite double cover.

    A connected component is bipartite exactly when its double cover splits into
    two components, so ``#comp(double cover) = #comp(G) + #bipartite(G)``.
    Isolates are excluded from both counts.
    """
    if pattern.shape[0] == 0:
        return 0
    dc = sp.block_array([[None, pattern], [pattern, None]], format="csr")
    n_dc, _ = csgraph.connected_components(dc, directed=False)
    return int((n_dc - 2 * n_isolates) - n_components)


def _structure_from_csr(W: sp.csr_array) -> dict[str, Any]:
    """Spectral and graph facts about a sparse weights matrix."""
    n = W.shape[0]
    deg = np.diff(W.indptr)
    isolates = deg == 0
    n_isolates = int(isolates.sum())
    rowsum = np.asarray(W.sum(axis=1)).ravel()
    row_std = bool(np.all(np.abs(rowsum[~isolates] - 1.0) <= _ROWSUM_ATOL))

    pattern = W.copy()
    pattern.data = np.ones_like(pattern.data)
    sym_pattern = (pattern != pattern.T).nnz == 0

    sym_d = None
    if sym_pattern:
        diff = W - W.T
        if diff.nnz == 0 or np.max(np.abs(diff.data)) <= 1e-12 * max(
            1.0, np.max(np.abs(W.data), initial=0.0)
        ):
            sym_d = np.ones(n)
        else:
            # Row-constant weights (e.g. row-standardized contiguity):
            # W = diag(v) B with B binary symmetric, so W_ij / v_i is symmetric.
            row_of = np.repeat(np.arange(n), deg)
            v = np.zeros(n)
            np.maximum.at(v, row_of, W.data)
            if np.allclose(W.data, v[row_of], rtol=1e-12, atol=0.0):
                sym_d = np.where(v > 0, 1.0 / np.where(v > 0, v, 1.0), 1.0)

    n_unit = n_negunit = 0
    if row_std and sym_pattern:
        ncomp, _ = csgraph.connected_components(pattern, directed=False)
        n_unit = int(ncomp - n_isolates)
        n_negunit = _count_bipartite(pattern, n_isolates, n_unit)

    trace_w2 = float(W.multiply(W.T).sum())
    return {
        "row_standardized": row_std,
        "symmetric_pattern": bool(sym_pattern),
        "symmetrizable": sym_d is not None,
        "sym_d": sym_d,
        "n_unit": n_unit,
        "n_negunit": n_negunit,
        "n_isolates": n_isolates,
        "trace_w2": trace_w2,
    }


# ---------------------------------------------------------------------------
# exact traces from stored weights
# ---------------------------------------------------------------------------
def _lookup(keys: np.ndarray, query: np.ndarray):
    """Positions of ``query`` in sorted ``keys``, and whether each was found."""
    if keys.size == 0:
        return np.zeros(query.size, dtype=np.int64), np.zeros(query.size, dtype=bool)
    pos = np.minimum(np.searchsorted(keys, query), keys.size - 1)
    return pos, keys[pos] == query


def _wtw_on_pattern(W: sp.csr_array, keys: np.ndarray, chunk: int = 1 << 22):
    """``(W'W)_ij`` at every stored ``(i, j)`` of ``W``, aligned with ``W.data``.

    ``(W'W)_ac = sum_b w_ba w_bc``: every pair of entries in a row ``b`` adds to
    one entry, which is kept when ``(a, c)`` is stored in ``W``. The work is
    ``sum_b deg_b^2`` pairs, in row blocks of about ``chunk`` pairs, and no
    product matrix is formed.
    """
    n = W.shape[0]
    deg = np.diff(W.indptr).astype(np.int64)
    cum = np.concatenate([[0], np.cumsum(deg * deg)])
    g = np.zeros(W.nnz)
    r0 = 0
    while r0 < n:
        r1 = max(int(np.searchsorted(cum, cum[r0] + chunk, side="right")) - 1, r0 + 1)
        d = deg[r0:r1]
        cnt = d * d
        start = np.repeat(W.indptr[r0:r1].astype(np.int64), cnt)
        dd = np.repeat(d, cnt)
        t = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        p, q = start + t // dd, start + t % dd
        pos, hit = _lookup(keys, W.indices[p].astype(np.int64) * n + W.indices[q])
        g += np.bincount(
            pos[hit], weights=(W.data[p] * W.data[q])[hit], minlength=W.nnz
        )
        r0 = r1
    return g


def _sparse_terms(W: sp.csr_array, kind: str, cache: dict):
    """``(row, col, coef)`` with ``e'(P o Q)e = sum coef * e[row] * e[col]``."""
    if "edges" not in cache:
        n = W.shape[0]
        row = np.repeat(np.arange(n, dtype=np.int64), np.diff(W.indptr))
        col = W.indices.astype(np.int64)
        keys = row * n + col  # sorted: canonical CSR
        pos, hit = _lookup(keys, col * n + row)
        cache["edges"] = (row, col, keys, np.where(hit, W.data[pos], 0.0))
    row, col, keys, w_t = cache["edges"]
    if kind == "w*w":
        return row, col, W.data**2
    if kind == "w*wt":
        keep = w_t != 0
        return row[keep], col[keep], (W.data * w_t)[keep]
    if kind == "wtw*w":
        return row, col, W.data * _wtw_on_pattern(W, keys)
    # one SpGEMM: the full W'W is needed for its Frobenius norm
    P = (W.T @ W).tocoo()
    return P.row.astype(np.int64), P.col.astype(np.int64), P.data**2


def _to_torch_sparse(W: sp.csr_array, device: torch.device, dtype: torch.dtype):
    if device.type == "mps":
        coo = W.tocoo()
        idx = torch.from_numpy(np.vstack([coo.row, coo.col]).astype(np.int64))
        vals = torch.from_numpy(coo.data).to(dtype)
        t = torch.sparse_coo_tensor(
            idx, vals, W.shape, check_invariants=False
        ).coalesce()
        return t.to(device)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Sparse CSR tensor support")
        t = torch.sparse_csr_tensor(
            torch.from_numpy(W.indptr.astype(np.int64)),
            torch.from_numpy(W.indices.astype(np.int64)),
            torch.from_numpy(W.data).to(dtype).contiguous(),
            W.shape,
            check_invariants=False,  # canonical SciPy CSR (sorted, no duplicates)
        )
        return t.to(device)


def _apply_structure(op: WeightsOperator, s: dict[str, Any]) -> None:
    op._structure = s
    for key in (
        "row_standardized",
        "symmetric_pattern",
        "symmetrizable",
        "n_unit",
        "n_negunit",
        "n_isolates",
    ):
        setattr(op, key, s[key])


# ---------------------------------------------------------------------------
# sparse weights
# ---------------------------------------------------------------------------
class SparseWeights(WeightsOperator):
    """Spatial weights stored as a torch sparse matrix.

    Parameters
    ----------
    W : array-like or sparse matrix
        Square ``n x n`` weights matrix (SciPy sparse or dense).
    device : str or torch.device, optional
        Device for products with ``W``. Defaults to CPU.
    dtype : torch.dtype, optional
        Floating dtype. Defaults to float64 (float32 on MPS).

    Examples
    --------
    >>> import numpy as np, scipy.sparse as sp, torch
    >>> W = sp.csr_array(np.array([[0, 1.0], [1.0, 0]]))
    >>> op = SparseWeights(W)
    >>> op.matmat(torch.tensor([1.0, 2.0], dtype=torch.float64))
    tensor([2., 1.], dtype=torch.float64)
    """

    def __init__(self, W, device=None, dtype=None, *, _structure=None):
        # copy: the clean-up below works in place, and csr_array shares the
        # caller's arrays when W is already a float64 CSR matrix (copying the
        # array, not the caller's matrix, avoids scipy's spmatrix deprecation)
        csr = sp.csr_array(W, dtype=np.float64).copy()
        csr.sum_duplicates()
        csr.eliminate_zeros()
        csr.sort_indices()
        if csr.shape[0] != csr.shape[1]:
            raise ValueError(f"weights must be square, got shape {csr.shape}")
        self._csr = csr
        self.n = csr.shape[0]
        self.device, self.dtype = resolve_device_dtype(device, dtype)
        _apply_structure(self, _structure or _structure_from_csr(csr))
        self._W = _to_torch_sparse(csr, self.device, self.dtype)
        self._Wt = _to_torch_sparse(csr.T.tocsr(), self.device, self.dtype)

    def _matmat(self, X):
        return torch.sparse.mm(self._W, X)

    def _rmatmat(self, X):
        return torch.sparse.mm(self._Wt, X)

    def to(self, device=None, dtype=None):
        device = self.device if device is None else device
        dtype = moved_dtype(self.dtype, device, dtype)
        return SparseWeights(self._csr, device, dtype, _structure=self._structure)

    def to_scipy(self):
        return self._csr.copy()

    # -- exact traces ------------------------------------------------------------
    def _terms(self, kind):
        terms = self._structure.setdefault("terms", {})
        if kind not in terms:
            terms[kind] = _sparse_terms(self._csr, kind, terms)
        return terms[kind]

    def _compute_scalar(self, name):
        if name == "s0":
            return self._csr.data.sum()
        return self._terms(_TRACE_FORM[name])[2].sum()

    def _diag_wtw64(self):
        s = self._structure
        if "diag_wtw" not in s:
            s["diag_wtw"] = np.bincount(
                self._csr.indices, weights=self._csr.data**2, minlength=self.n
            )
        return s["diag_wtw"]

    def _form(self, e, kind):
        dev = self.__dict__.setdefault("_dev", {})
        if kind not in dev:
            row, col, coef = self._terms(kind)
            dev[kind] = (
                torch.from_numpy(row).to(self.device),
                torch.from_numpy(col).to(self.device),
                to_device(torch.from_numpy(coef), self.device, e.dtype),
            )
        row, col, coef = dev[kind]
        return (coef * e[row] * e[col]).sum()


# ---------------------------------------------------------------------------
# raster weights
# ---------------------------------------------------------------------------
_ROOK = ((1, 0), (-1, 0), (0, 1), (0, -1))
_QUEEN = _ROOK + ((1, 1), (1, -1), (-1, 1), (-1, -1))


def _offsets(contiguity: str):
    return _ROOK if contiguity == "rook" else _QUEEN


def _neighbor_sum(G, contiguity: str):
    """Sum of each cell's rook or queen neighbours (zero padding, no wrap).

    Works on NumPy arrays and torch tensors of shape ``(H, W, ...)``.
    """
    out = G * 0
    for di, dj in _offsets(contiguity):
        # out[i, j] += G[i - di, j - dj]
        dst_i = slice(max(di, 0), G.shape[0] + min(di, 0))
        src_i = slice(max(-di, 0), G.shape[0] + min(-di, 0))
        dst_j = slice(max(dj, 0), G.shape[1] + min(dj, 0))
        src_j = slice(max(-dj, 0), G.shape[1] + min(-dj, 0))
        out[dst_i, dst_j] += G[src_i, src_j]
    return out


def _shift(G, di: int, dj: int):
    """``out[i, j] = G[i + di, j + dj]``, zero outside the grid (NumPy or torch)."""
    H, Wd = G.shape[:2]
    out = G * 0
    out[max(-di, 0) : H - max(di, 0), max(-dj, 0) : Wd - max(dj, 0)] = G[
        max(di, 0) : H - max(-di, 0), max(dj, 0) : Wd - max(-dj, 0)
    ]
    return out


@cache
def _wtw_offsets(contiguity: str) -> dict:
    """Diagonals of ``W'W`` on a grid: ``{delta: [o, ...]}``.

    Cells ``x`` and ``x + delta`` share the neighbour ``x + o`` for each listed
    stencil offset ``o`` (both ``o`` and ``o - delta`` are in the stencil).
    """
    S = _offsets(contiguity)
    out: dict = {}
    for o1 in S:
        for o2 in S:
            out.setdefault((o1[0] - o2[0], o1[1] - o2[1]), []).append(o1)
    return out


def _raster_form(inv, e, kind: str, contiguity: str):
    """``e'(P o Q)e`` for row-standardized raster ``W`` with ``w_xy = inv[x]``.

    ``inv`` (inverse neighbour counts) and ``e`` are grids, zero off the mask.
    ``W'W`` is visited one diagonal at a time: ``(W'W)_{x, x + delta}`` is the
    sum of ``inv^2`` over the neighbours that ``x`` and ``x + delta`` share.
    """
    if kind == "w*w":
        return (inv * inv * e * _neighbor_sum(e, contiguity)).sum()
    if kind == "w*wt":
        u = inv * e
        return (u * _neighbor_sum(u, contiguity)).sum()
    q = inv * inv
    stencil = _offsets(contiguity)
    total = 0.0
    for delta, shared in _wtw_offsets(contiguity).items():
        if kind == "wtw*w" and delta not in stencil:
            continue
        M = sum(_shift(q, *o) for o in shared)
        coef = M * inv if kind == "wtw*w" else M * M
        total = total + (coef * e * _shift(e, *delta)).sum()
    return total


def _grid_adjacency(mask: np.ndarray, contiguity: str) -> sp.csr_array:
    """Binary contiguity among the ``True`` cells of ``mask`` (C order)."""
    H, Wd = mask.shape
    ids = -np.ones(mask.shape, dtype=np.int64)
    flat = np.flatnonzero(mask)
    ids.ravel()[flat] = np.arange(flat.size)
    rows, cols = [], []
    for di, dj in _offsets(contiguity):
        a = ids[max(di, 0) : H + min(di, 0), max(dj, 0) : Wd + min(dj, 0)]
        b = ids[max(-di, 0) : H + min(-di, 0), max(-dj, 0) : Wd + min(-dj, 0)]
        keep = (a >= 0) & (b >= 0)
        rows.append(a[keep])
        cols.append(b[keep])
    rows = np.concatenate(rows)
    cols = np.concatenate(cols)
    return sp.csr_array(
        (np.ones(rows.size), (rows, cols)), shape=(flat.size, flat.size)
    )


class RasterWeights(WeightsOperator):
    """Row-standardized rook or queen contiguity on a regular grid.

    ``W @ x`` is computed with shifted-slice additions on the grid, so no
    sparse matrix is stored. Observations are the ``True`` cells of ``mask``
    in C (row-major) order, which is the order libpysal uses.

    Parameters
    ----------
    mask : array-like of bool, shape (H, W)
        Valid (non-nodata) cells.
    contiguity : {"queen", "rook"}
        Neighbour definition. Defaults to queen, as in libpysal.
    device : str or torch.device, optional
        Device for products with ``W``. Defaults to CPU.
    dtype : torch.dtype, optional
        Floating dtype. Defaults to float64 (float32 on MPS).

    Examples
    --------
    >>> import numpy as np, torch
    >>> op = RasterWeights(np.ones((2, 2), dtype=bool), contiguity="rook")
    >>> op.matmat(torch.arange(4, dtype=torch.float64))
    tensor([1.5000, 1.5000, 1.5000, 1.5000], dtype=torch.float64)
    """

    def __init__(self, mask, contiguity="queen", device=None, dtype=None):
        mask = np.asarray(mask, dtype=bool)
        if mask.ndim != 2:
            raise ValueError(f"mask must be 2-D, got {mask.ndim} dimensions")
        if contiguity not in ("rook", "queen"):
            raise ValueError("contiguity must be 'rook' or 'queen'")
        self.shape = mask.shape
        self.contiguity = contiguity
        self.mask = mask
        self.device, self.dtype = resolve_device_dtype(device, dtype)
        flat = np.flatnonzero(mask)
        self.n = int(flat.size)
        self._full = bool(mask.all())

        m64 = mask.astype(np.float64)
        counts = _neighbor_sum(m64, contiguity)
        inv_c = np.where(mask & (counts > 0), 1.0 / np.maximum(counts, 1.0), 0.0)
        self._inv_grid = inv_c
        self._structure = self._raster_structure(mask, counts, inv_c)
        _apply_structure(self, self._structure)

        self._flat = torch.from_numpy(flat).to(self.device)
        self._inv_c = (
            torch.from_numpy(inv_c.ravel()[flat]).to(self.dtype).to(self.device)
        )

    def _raster_structure(self, mask, counts, inv_c) -> dict[str, Any]:
        n_isolates = int((mask & (counts == 0)).sum())
        conn = 1 if self.contiguity == "rook" else 2
        labels, ncomp = ndimage.label(mask, ndimage.generate_binary_structure(2, conn))
        n_unit = int(ncomp - n_isolates)
        if self.contiguity == "rook":
            # grid graphs are bipartite (checkerboard colouring)
            n_negunit = n_unit
        else:
            # any 2x2 window with >= 3 valid cells holds a triangle
            m = mask.astype(np.int8)
            tri = (m[:-1, :-1] + m[1:, :-1] + m[:-1, 1:] + m[1:, 1:]) >= 3
            non_bip = set()
            if tri.any():
                for di in (0, 1):
                    for dj in (0, 1):
                        sub = labels[di : di + tri.shape[0], dj : dj + tri.shape[1]]
                        non_bip.update(np.unique(sub[tri]).tolist())
            non_bip.discard(0)
            sizes = np.bincount(labels.ravel(), minlength=ncomp + 1)
            candidates = [c for c in range(1, ncomp + 1) if sizes[c] > 1]
            candidates = [c for c in candidates if c not in non_bip]
            n_negunit = 0
            if candidates:
                sub_mask = np.isin(labels, candidates)
                A = _grid_adjacency(sub_mask, "queen")
                n_negunit = _count_bipartite(A, 0, len(candidates))
        trace_w2 = float((inv_c * _neighbor_sum(inv_c, self.contiguity))[mask].sum())
        return {
            "row_standardized": True,
            "symmetric_pattern": True,
            "symmetrizable": True,
            "sym_d": None,  # filled lazily by to_scipy-based consumers
            "n_unit": n_unit,
            "n_negunit": n_negunit,
            "n_isolates": n_isolates,
            "trace_w2": trace_w2,
        }

    @classmethod
    def from_dataarray(
        cls, da, contiguity="queen", z_value=None, device=None, dtype=None
    ):
        """Build raster weights from an ``xarray.DataArray``.

        Cells equal to the array's nodata value are dropped, using the same rule
        as ``libpysal.graph.Graph.build_raster_contiguity`` (``rio.nodata`` or the
        ``_FillValue``/``missing_value``/``fill_value``/``nodata``/``nodatavals``
        attributes). NaN cells are kept unless NaN is the declared nodata value
        (as in libpysal).

        Parameters
        ----------
        da : xarray.DataArray
            2-D raster, or 3-D with a leading band dimension and ``z_value``.
        contiguity : {"queen", "rook"}
            Neighbour definition.
        z_value : scalar, optional
            Band to use for a 3-D array (label on the first dimension).
        device, dtype
            See :class:`RasterWeights`.

        Returns
        -------
        RasterWeights
        """
        from libpysal.weights.raster import get_nodata

        if da.ndim == 3:
            if z_value is None:
                raise ValueError("3-D DataArray requires z_value")
            da = da.sel({da.dims[0]: z_value})
        if da.ndim != 2:
            raise ValueError("DataArray must be 2-D (or 3-D with z_value)")
        nodata = get_nodata(da)
        if isinstance(nodata, tuple | list):
            nodata = nodata[0] if len(nodata) else None
        values = np.asarray(da.values)
        mask = np.ones(values.shape, dtype=bool) if nodata is None else values != nodata
        op = cls(mask, contiguity=contiguity, device=device, dtype=dtype)
        op.dims = tuple(da.dims)
        return op

    # -- data layout helpers ---------------------------------------------------
    def flatten(self, grid) -> np.ndarray:
        """Return the valid cells of a ``(H, W)`` array in observation order."""
        grid = np.asarray(grid)
        if grid.shape[:2] != self.shape:
            raise ValueError(f"expected grid of shape {self.shape}")
        return grid.reshape(self.shape[0] * self.shape[1], *grid.shape[2:])[
            self._flat.cpu().numpy()
        ]

    def unflatten(self, values, fill=np.nan) -> np.ndarray:
        """Place observation-ordered values back on the ``(H, W)`` grid."""
        values = np.asarray(values)
        out = np.full(
            (self.shape[0] * self.shape[1], *values.shape[1:]), fill, dtype=float
        )
        out[self._flat.cpu().numpy()] = values
        return out.reshape(*self.shape, *values.shape[1:])

    # -- products ----------------------------------------------------------------
    def _to_grid(self, X):
        H, Wd = self.shape
        if self._full:
            return X.reshape(H, Wd, -1)
        G = X.new_zeros(H * Wd, X.shape[1])
        G[self._flat] = X
        return G.reshape(H, Wd, -1)

    def _from_grid(self, G):
        H, Wd = self.shape
        G = G.reshape(H * Wd, -1)
        return G if self._full else G[self._flat]

    def _matmat(self, X):
        S = _neighbor_sum(self._to_grid(X), self.contiguity)
        return self._inv_c[:, None] * self._from_grid(S)

    def _rmatmat(self, X):
        S = _neighbor_sum(self._to_grid(self._inv_c[:, None] * X), self.contiguity)
        return self._from_grid(S)

    def to(self, device=None, dtype=None):
        device = self.device if device is None else device
        dtype = moved_dtype(self.dtype, device, dtype)
        op = RasterWeights(self.mask, self.contiguity, device, dtype)
        if hasattr(self, "dims"):
            op.dims = self.dims
        return op

    # -- exact traces from neighbour counts ----------------------------------------
    def _compute_scalar(self, name):
        if name == "s0":
            return self.n - self.n_isolates
        e = self.mask.astype(np.float64)
        return _raster_form(self._inv_grid, e, _TRACE_FORM[name], self.contiguity)

    def _diag_wtw64(self):
        s = self._structure
        if "diag_wtw" not in s:
            q = self._inv_grid**2
            s["diag_wtw"] = _neighbor_sum(q, self.contiguity)[self.mask]
        return s["diag_wtw"]

    def _form(self, e, kind):
        dev = self.__dict__.setdefault("_dev", {})
        if "inv" not in dev:
            inv = torch.from_numpy(self._inv_grid)[..., None]
            dev["inv"] = to_device(inv, self.device, e.dtype)
        grid = self._to_grid(e[:, None])
        return _raster_form(dev["inv"], grid, kind, self.contiguity)

    def to_scipy(self):
        A = _grid_adjacency(self.mask, self.contiguity)
        deg = np.asarray(A.sum(axis=1)).ravel()
        inv = np.where(deg > 0, 1.0 / np.where(deg > 0, deg, 1.0), 0.0)
        return sp.csr_array(sp.diags_array(inv) @ A)

    def __repr__(self) -> str:
        return (
            f"RasterWeights(shape={self.shape}, n={self.n}, "
            f"contiguity={self.contiguity!r}, device={self.device}, "
            f"dtype={self.dtype})"
        )


def spreg_matmat(op: WeightsOperator, X: torch.Tensor) -> torch.Tensor:
    """``W X`` with spreg's rounding for CPU float64 sparse weights.

    For a :class:`SparseWeights` on the CPU and float64 ``X`` without gradient,
    the product goes through SciPy's CSR kernel, the call spreg makes, so the
    result is bit-identical to spreg's on every platform; ``torch.sparse.mm``
    sums in a build-dependent order (1-2 ulp apart), which iterative moment
    solvers can amplify. Every other case uses ``op.matmat``.
    """
    csr = getattr(op, "_csr", None)
    if (
        csr is not None
        and op.device.type == "cpu"
        and X.device.type == "cpu"
        and X.dtype == torch.float64
        and not (X.requires_grad and torch.is_grad_enabled())
    ):
        return torch.from_numpy(np.asarray(csr @ X.numpy()))
    return op.matmat(X)


# ---------------------------------------------------------------------------
# GM moment operators
# ---------------------------------------------------------------------------
class A1Operator:
    r"""spreg's GM moment matrix ``A1``, applied without forming ``W'W``.

    .. math::

        A_1 v = c\,\bigl(W'(W v) - d \circ v\bigr)

    with :math:`d = \operatorname{diag}(W'W)` and :math:`c = 1` for ``"het"``
    (``spreg.utils.get_A1_het``, Arraiz et al. 2010), and :math:`d = t =
    \operatorname{tr}(W'W)/n` for ``"hom"`` and ``"hom_sc"``
    (``spreg.utils.get_A1_hom``, Drukker et al. 2013), where ``"hom_sc"`` also
    scales by :math:`c = 1 / (1 + t^2)` (``scalarKP=True``).

    Parameters
    ----------
    op : WeightsOperator
        Spatial weights, with a zero diagonal.
    kind : {"het", "hom", "hom_sc"}
        Which ``A1``.

    Attributes
    ----------
    c : float
        Scale factor.
    n, device, dtype
        As for ``op``.
    """

    def __init__(self, op: WeightsOperator, kind: str = "het"):
        if kind not in ("het", "hom", "hom_sc"):
            raise ValueError("kind must be 'het', 'hom' or 'hom_sc'")
        self.op, self.kind = op, kind
        self.n, self.device, self.dtype = op.n, op.device, op.dtype
        t = op.trace_wtw / op.n
        self.c = 1.0 / (1.0 + t * t) if kind == "hom_sc" else 1.0
        self._d64 = op._diag_wtw64() if kind == "het" else np.full(op.n, t)
        self._d = (
            op.diag_wtw
            if kind == "het"
            else torch.full((op.n,), t, device=op.device, dtype=op.dtype)
        )

    def matmat(self, X: torch.Tensor) -> torch.Tensor:
        """Return ``A1 @ X`` for ``X`` of shape ``(n,)`` or ``(n, p)``.

        Differentiable with respect to ``X``.
        """
        d = self._d if X.ndim == 1 else self._d[:, None]
        return self.c * (self.op.rmatmat(self.op.matmat(X)) - d * X)

    def __matmul__(self, X: torch.Tensor) -> torch.Tensor:
        return self.matmat(X)

    @property
    def diag(self) -> torch.Tensor:
        """``diag(A1)``, shape ``(n,)`` on :attr:`device` (zero for ``"het"``)."""
        return self.c * (self.op.diag_wtw - self._d)

    @property
    def trace_sq(self) -> float:
        """``tr(A1 A1)``, the squared Frobenius norm of ``A1``."""
        d, dw = self._d64, self.op._diag_wtw64()
        return self.c**2 * (self.op.frob_wtw - float(d @ (2 * dw - d)))

    @property
    def trace_a2(self) -> float:
        """``tr(A1 A2) = c tr(W'WW)``."""
        return self.c * self.op.trace_wtww

    def psi_het(self, e) -> np.ndarray:
        r"""Heteroskedastic moment covariance :math:`\Psi` (Arraiz et al. 2010).

        Equal to ``spreg.error_sp_het.get_vc_het(W, A1, diags(e))``, from the
        Hadamard forms of :meth:`WeightsOperator.hadamard_form` (no ``A1 E A1``
        product is formed).

        Parameters
        ----------
        e : array-like or torch.Tensor, shape (n,)
            Diagonal of ``E`` (squared filtered residuals in spreg).

        Returns
        -------
        numpy.ndarray, shape (2, 2)
            float64.
        """
        op = self.op
        ff = op.hadamard_form
        e64 = to_cpu64(torch.as_tensor(e).detach().reshape(-1)).numpy()
        d, dw = self._d64, op._diag_wtw64()
        a1a1 = self.c**2 * (ff(e, "wtw*wtw") - float((d * (2 * dw - d)) @ e64**2))
        psi11 = 4.0 * a1a1
        psi12 = 4.0 * self.c * ff(e, "wtw*w")
        psi22 = 2.0 * (ff(e, "w*w") + ff(e, "w*wt"))
        return np.array([[psi11, psi12], [psi12, psi22]]) / (2.0 * op.n)


class A2Operator:
    r"""spreg's GM moment matrix :math:`A_2 = (W + W')/2` (``get_A2_hom``).

    Parameters
    ----------
    op : WeightsOperator
        Spatial weights.
    """

    def __init__(self, op: WeightsOperator):
        self.op = op
        self.n, self.device, self.dtype = op.n, op.device, op.dtype

    def matmat(self, X: torch.Tensor) -> torch.Tensor:
        """Return ``A2 @ X`` for ``X`` of shape ``(n,)`` or ``(n, p)``."""
        return 0.5 * (self.op.matmat(X) + self.op.rmatmat(X))

    def __matmul__(self, X: torch.Tensor) -> torch.Tensor:
        return self.matmat(X)

    @property
    def trace_sq(self) -> float:
        """``tr(A2 A2) = s1 / 2``."""
        return 0.5 * self.op.s1


# ---------------------------------------------------------------------------
# input normalization
# ---------------------------------------------------------------------------
def _to_csr(w) -> sp.csr_array:
    if hasattr(w, "sparse"):  # libpysal Graph or W
        return sp.csr_array(w.sparse, dtype=np.float64)
    if sp.issparse(w):
        return sp.csr_array(w, dtype=np.float64)
    if isinstance(w, torch.Tensor):
        w = w.detach().cpu()
        w = w.to_dense() if w.is_sparse or w.layout != torch.strided else w
        return sp.csr_array(w.numpy().astype(np.float64))
    arr = np.asarray(w, dtype=np.float64)
    if arr.ndim != 2:
        raise TypeError(
            "w must be a libpysal Graph or W, a SciPy sparse matrix, a 2-D array, "
            "or a WeightsOperator"
        )
    return sp.csr_array(arr)


def as_operator(w, n=None, device=None, dtype=None) -> WeightsOperator:
    """Convert spatial weights to a :class:`WeightsOperator`.

    Parameters
    ----------
    w : Graph, W, sparse matrix, array, or WeightsOperator
        Spatial weights. Graph and W are used through their ``.sparse``
        matrix, which never densifies the weights.
    n : int, optional
        Expected number of observations.
    device, dtype
        Device and dtype for products with ``W``. For an existing operator,
        ``None`` keeps its current setting.

    Returns
    -------
    WeightsOperator

    Raises
    ------
    ValueError
        If the matrix is not square, has a non-zero diagonal, has non-finite
        values, or does not match ``n``.

    Warns
    -----
    UserWarning
        If ``W`` is not row-standardized. The ML search interval for the
        spatial parameter is (-1, 1), which assumes a row-standardized ``W``.
    """
    if isinstance(w, WeightsOperator):
        op = w if device is None and dtype is None else w.to(device, dtype)
    else:
        csr = _to_csr(w)
        if csr.shape[0] != csr.shape[1]:
            raise ValueError(f"weights must be square, got shape {csr.shape}")
        if not np.all(np.isfinite(csr.data)):
            raise ValueError("weights contain non-finite values")
        if np.any(csr.diagonal() != 0):
            raise ValueError(
                "The diagonal of the weights matrix must be zero "
                "(no observation can be its own neighbour)."
            )
        op = SparseWeights(csr, device=device, dtype=dtype)
    if n is not None and op.n != n:
        raise ValueError(
            f"weights describe {op.n} observations but the data have {n} rows"
        )
    if not op.row_standardized:
        warnings.warn(
            "The weights are not row-standardized. The search interval (-1, 1) for "
            "the spatial parameter assumes a row-standardized W (e.g. "
            "graph.transform('r') or w.transform = 'r').",
            UserWarning,
            stacklevel=2,
        )
    return op
