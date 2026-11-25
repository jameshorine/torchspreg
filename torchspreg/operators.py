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
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import scipy.sparse as sp
import torch
from scipy import ndimage
from scipy.sparse import csgraph

from ._config import resolve_device_dtype

__all__ = ["WeightsOperator", "SparseWeights", "RasterWeights", "as_operator"]

_ROWSUM_ATOL = 1e-10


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
    trace_w2 : float
        Exact ``tr(W @ W) = sum_ij w_ij w_ji``.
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
    trace_w2: float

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
        "trace_w2",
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
        csr = sp.csr_array(W, dtype=np.float64)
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
        dtype = self.dtype if dtype is None else dtype
        return SparseWeights(self._csr, device, dtype, _structure=self._structure)

    def to_scipy(self):
        return self._csr.copy()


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
        dtype = self.dtype if dtype is None else dtype
        op = RasterWeights(self.mask, self.contiguity, device, dtype)
        if hasattr(self, "dims"):
            op.dims = self.dims
        return op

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
