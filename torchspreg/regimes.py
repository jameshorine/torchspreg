r"""Spatial regimes: regime-restricted weights, the implicit regime design, Chow tests.

The counterpart of :mod:`spreg.regimes` (Anselin 1990), built so that nothing of
size ``n x n`` or ``n x (k R)`` is formed.

Regime-restricted weights
    :func:`restrict` (also :meth:`WeightsOperator.restrict
    <torchspreg.WeightsOperator.restrict>`) keeps only the links between
    observations of the same regime, as one block-diagonal operator in the
    original order: masked CSR for :class:`~torchspreg.SparseWeights` and a
    label-aware stencil (:class:`RegimeRasterWeights`) for
    :class:`~torchspreg.RasterWeights`. The structure facts (row
    standardization, eigenvalue multiplicities at +1, -1 and 0, ``tr(WW)``) and
    the exact traces are recomputed for the blocks, so the Chebyshev and Monte
    Carlo log-determinants stay exact. :func:`w_regime`, :func:`w_regimes` and
    :func:`w_regimes_union` follow spreg's functions of the same names (libpysal
    ``w_subset`` and ``w_union``) and return operators.

Implicit regime design
    :class:`RegimeDesign` holds an integer regime index instead of spreg's
    sparse ``n x (k R)`` design (``Regimes_Frame``, ``regimeX_setup``,
    ``x2xsp``). Per-regime Grams ``X_r'X_r`` and ``X_r'y`` are accumulated on the
    device with ``index_add`` (:func:`segment_gram`); the ``(k R) x (k R)``
    algebra runs in float64 on the CPU. Names, ``kr``, ``kf``, ``kryd`` and ``nr``
    are spreg's. :func:`regime_ols` fits spreg's ``OLS_Regimes`` (pooled,
    group-wise heteroskedastic or separate) from those Grams.

ML models
    :class:`~torchspreg.SpatialLag` and :class:`~torchspreg.SpatialError` fit
    a pooled regime design (``design=``); :func:`separate_ml` fits one model
    per regime operator. The spreg facades are
    :class:`~torchspreg.ML_Lag_Regimes` and :class:`~torchspreg.ML_Error_Regimes`.

Tests
    :class:`Chow`, :class:`Wald`, :func:`wald_test`, :func:`buildR` and
    :func:`buildR1var` are spreg's, with spreg's ``Wald`` fixed to accept an
    array ``q``.

Examples
--------
>>> import numpy as np
>>> from torchspreg import regimes as R
>>> rng = np.random.default_rng(0)
>>> n = 200
>>> reg = rng.integers(0, 2, n)
>>> x = rng.normal(size=(n, 2))
>>> y = 1.0 + x @ [1.0, -1.0] + 0.5 * reg + rng.normal(size=n)
>>> design = R.RegimeDesign(reg, k=2, constant_regi="many", name_x=["a", "b"])
>>> design.name_x
['0_CONSTANT', '0_a', '0_b', '1_CONSTANT', '1_a', '1_b']
>>> fit = R.regime_ols(y, x, design)
>>> chow = R.Chow(fit)
>>> chow.regi.shape
(3, 2)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import scipy.sparse as sp
import torch
from scipy import ndimage
from scipy.stats import chi2

from ._config import as_cpu64, moved_dtype, resolve_device_dtype, to_device
from .operators import (
    _TRACE_FORM,
    RasterWeights,
    SparseWeights,
    WeightsOperator,
    _acc_dtype,
    _apply_structure,
    _count_bipartite,
    _offsets,
    _shift,
    _to_csr,
    _wtw_offsets,
)
from .robust import as_kernel

__all__ = [
    # weights
    "RegimeRasterWeights",
    "restrict",
    "w_regime",
    "w_regimes",
    "w_regimes_union",
    # design
    "regime_index",
    "check_reg_list",
    "check_regimes",
    "check_regi_args",
    "check_cols2regi",
    "check_const_regi",
    "set_name_x_regimes",
    "RegimeDesign",
    "SegmentGram",
    "segment_gram",
    "RegimeOLSFit",
    "regime_ols",
    "stack_multi",
    "separate_ml",
    # tests
    "Chow",
    "Wald",
    "chow_test",
    "wald_test",
    "buildR",
    "buildR1var",
]

#: spreg helpers this module reimplements: spreg name -> how torchspreg does
#: it. Collected into :data:`torchspreg._spreg_compat.REIMPLEMENTED`.
_REIMPLEMENTED: dict[str, str] = {
    "spreg.regimes.w_regimes": (
        "torchspreg.regimes.w_regimes (also w_regime, w_regimes_union): "
        "operators from a masked CSR or a label-aware raster stencil, no "
        "libpysal w_subset"
    ),
    "spreg.regimes.Regimes_Frame": (
        "torchspreg.regimes.RegimeDesign: an integer regime index and "
        "per-regime Grams instead of the n x (k R) sparse design (regimeX_setup, "
        "x2xsp)"
    ),
    "spreg.regimes.Wald": (
        "torchspreg.regimes.Wald: accepts an array q (spreg's `if not q` raises)"
    ),
    "spreg.regimes._get_weighted_var": (
        "torchspreg.regimes.regime_ols: group-wise FGLS from regime-weighted "
        "segment Grams, without rescaling y and X"
    ),
    "spreg.regimes.check_const_regi": (
        "torchspreg.regimes.check_const_regi: per-regime ranges from one "
        "scatter_reduce on the device"
    ),
    "spreg.ml_lag_regimes._work, spreg.ml_error_regimes._work_error": (
        "torchspreg.regimes.separate_ml: one SpatialLag or SpatialError per "
        "regime operator, on the device"
    ),
}

# elements per streamed row block (32 MB in float64)
_CHUNK = 1 << 22
_TRANSFORMS = ("r", "b", "o")


# ===========================================================================
# regime labels
# ===========================================================================
def _tensor(a, dtype=np.float64) -> torch.Tensor:
    """A CPU tensor from array-like data (read-only arrays are copied)."""
    arr = np.asarray(a, dtype=dtype)
    if not arr.flags.writeable:
        arr = arr.copy()
    return torch.from_numpy(arr)


def _as_array(values) -> np.ndarray:
    if isinstance(values, torch.Tensor):
        return values.detach().cpu().numpy().reshape(-1)
    return np.asarray(values).reshape(-1)


def regime_index(regimes, regimes_set=None) -> tuple[list, np.ndarray]:
    """Ordered regime tags and an integer regime index.

    The tags are sorted as in spreg's ``_get_regimes_set`` (float tags that
    are distinct as integers become ``int``).

    Parameters
    ----------
    regimes : array-like or torch.Tensor, shape (n,)
        Regime of each observation.
    regimes_set : list, optional
        Ordered tags to use instead of the sorted distinct values. Every value
        of ``regimes`` must equal one of them.

    Returns
    -------
    regimes_set : list
        Ordered regime tags.
    index : numpy.ndarray of int64, shape (n,)
        Position in ``regimes_set`` of each observation's regime.

    Examples
    --------
    >>> regime_index([2.0, 1.0, 2.0])
    ([1, 2], array([1, 0, 1]))
    """
    arr = _as_array(regimes)
    uniq, inv = np.unique(arr, return_inverse=True)
    values = uniq.tolist()
    if regimes_set is None:
        regimes_set = values
        if values and isinstance(values[0], float):
            as_int = [int(v) for v in values]
            if len(set(as_int)) == len(values):
                regimes_set = as_int
        return regimes_set, inv.astype(np.int64).reshape(-1)
    regimes_set = list(regimes_set)
    pos = {v: i for i, v in enumerate(regimes_set)}
    try:
        lut = np.array([pos[v] for v in values], dtype=np.int64)
    except KeyError as err:
        raise ValueError(f"regime {err.args[0]!r} is not in regimes_set") from None
    return regimes_set, lut[inv.reshape(-1)]


def _regime_ids(index: np.ndarray, nr: int) -> list[np.ndarray]:
    """Positions of the observations of each regime (ascending), in O(n log n)."""
    order = np.argsort(index, kind="stable")
    counts = np.bincount(index, minlength=nr)
    return np.split(order, np.cumsum(counts)[:-1])


def check_reg_list(regimes, name_regimes, n):
    """Check the regimes passed to a regression (``spreg.user_output.check_reg_list``).

    Parameters
    ----------
    regimes : list, numpy.ndarray, pandas.Series or torch.Tensor
        Regime of each observation.
    name_regimes : str or None
        Name of the regimes variable; a Series' name when ``None``.
    n : int
        Number of observations.

    Returns
    -------
    regimes : list or numpy.ndarray
        A list stays a list; other inputs become a NumPy array (spreg converts
        everything to a list, which is slow at large ``n``).
    name_regimes : str or None

    Raises
    ------
    TypeError
        If ``regimes`` is not one of the accepted types.
    ValueError
        If its length is not ``n``.
    """
    if isinstance(regimes, list):
        pass
    elif hasattr(regimes, "to_numpy") and hasattr(regimes, "name"):  # Series
        if not name_regimes:
            name_regimes = regimes.name
        regimes = regimes.to_numpy()
    elif isinstance(regimes, np.ndarray | torch.Tensor):
        regimes = _as_array(regimes)
    else:
        raise TypeError("regimes must be a list, numpy array, or pandas Series")
    if len(regimes) != n:
        raise ValueError(
            "regimes must have the same number of observations as the dependent "
            "variable"
        )
    return regimes, name_regimes


def check_regimes(reg_set, N=None, K=None):  # noqa: N803 (spreg's names)
    """Check that there are two regimes and enough observations per regime.

    ``spreg.user_output.check_regimes``.

    Parameters
    ----------
    reg_set : list
        Regime tags.
    N : int
        Number of observations.
    K : int
        Number of variables.

    Raises
    ------
    ValueError
        With spreg's messages.
    """
    if len(reg_set) < 2:
        raise ValueError(
            "At least 2 regimes are needed to run regimes methods. Please check "
            "your regimes variable."
        )
    if 1.0 * N / len(reg_set) < K + 1:
        raise ValueError(
            "There aren't enough observations for the given number of regimes and "
            "variables. Please check your regimes variable."
        )


def check_regi_args(constant_regi, cols2regi, regime_err_sep, err_flag=True):
    """Warning for regimes options a separate-regressions method ignores.

    ``spreg.user_output.check_regi_args``.

    Parameters
    ----------
    constant_regi : str
        Constant term setup.
    cols2regi : list or "all"
        Columns that vary by regime.
    regime_err_sep : bool
        Value passed by the user.
    err_flag : bool
        Expected value of ``regime_err_sep``.

    Returns
    -------
    str or None
        spreg's warning text, or ``None``.
    """
    warn = None
    if constant_regi != "many" or cols2regi != "all" or regime_err_sep != err_flag:
        warn = (
            "Only the following values are accepted for this method:\n"
            f"constant_regi='many', cols2regi='all', and regime_err_sep={err_flag}."
        )
    return warn


# ===========================================================================
# regime-restricted weights
# ===========================================================================
def _as_op(w) -> WeightsOperator:
    """A weights operator, without as_operator's row-standardization warning."""
    if isinstance(w, WeightsOperator):
        return w
    return SparseWeights(_to_csr(w))


def _codes(labels, n: int) -> np.ndarray:
    arr = _as_array(labels)
    if arr.size != n:
        raise ValueError(f"expected {n} regime labels, got {arr.size}")
    return np.unique(arr, return_inverse=True)[1].reshape(-1).astype(np.int64)


def _transform_csr(csr: sp.csr_array, transform: str) -> sp.csr_array:
    if transform == "b":
        csr.data = np.ones_like(csr.data)
    elif transform == "r":
        rowsum = np.asarray(csr.sum(axis=1)).ravel()
        inv = np.where(rowsum != 0, 1.0 / np.where(rowsum != 0, rowsum, 1.0), 0.0)
        csr.data = csr.data * np.repeat(inv, np.diff(csr.indptr))
    return csr


def _restrict_csr(
    W: sp.csr_array, codes: np.ndarray, transform: str, binary: bool = False
) -> sp.csr_array:
    """Keep the stored ``(i, j)`` with ``codes[i] == codes[j]``, then transform."""
    n = W.shape[0]
    row = np.repeat(np.arange(n), np.diff(W.indptr))
    keep = codes[row] == codes[W.indices]
    indptr = np.concatenate([[0], np.cumsum(np.bincount(row[keep], minlength=n))])
    data = np.ones(int(keep.sum())) if binary else W.data[keep]
    out = sp.csr_array((data, W.indices[keep], indptr), shape=W.shape)
    return _transform_csr(out, transform)


def _check_transform(transform) -> str:
    t = str(transform).lower()
    if t not in _TRANSFORMS:
        raise ValueError(f"transform must be one of {_TRANSFORMS}, got {transform!r}")
    return t


def _grid_codes(op: RasterWeights, labels) -> np.ndarray:
    """Labels of a raster's observations, from an ``(n,)`` vector or a grid."""
    arr = labels.detach().cpu().numpy() if isinstance(labels, torch.Tensor) else labels
    arr = np.asarray(arr)
    if arr.shape == op.shape:
        arr = arr[op.mask]
    return _codes(arr, op.n)


def restrict(w, labels, transform: str = "r") -> WeightsOperator:
    """Keep only the links within regimes: a block-diagonal weights operator.

    The result has the observations of ``w`` in the same order; ``W[i, j]`` is
    kept when ``labels[i] == labels[j]``. Observations with no neighbour in
    their own regime become isolates (zero rows).

    Parameters
    ----------
    w : WeightsOperator, Graph, W, sparse matrix or array
        Spatial weights.
    labels : array-like or torch.Tensor, shape (n,)
        Regime of each observation (any values). For a
        :class:`~torchspreg.RasterWeights`, a grid of the raster's shape also
        works.
    transform : {"r", "b", "o"}
        ``"r"`` renormalizes the kept weights of each row to sum to one,
        ``"b"`` makes them binary, ``"o"`` keeps them as they are. Raster
        weights support ``"r"`` only.

    Returns
    -------
    WeightsOperator
        :class:`~torchspreg.SparseWeights` (masked CSR on the device of ``w``)
        or, for raster weights, :class:`RegimeRasterWeights` (no CSR). Its
        structure facts and traces are those of the restricted matrix.

    Notes
    -----
    libpysal's ``w_subset`` (used by spreg's :func:`w_regime`) keeps the
    neighbour lists and drops the weight values, then applies the original
    transform. For weights with equal values in each row (contiguity, k
    nearest neighbours, row-standardized or not) ``transform="r"`` gives the
    same matrix; :func:`w_regime` and :func:`w_regimes_union` reproduce
    spreg's rule for any weights.

    Examples
    --------
    >>> import numpy as np
    >>> from torchspreg import RasterWeights
    >>> op = RasterWeights(np.ones((4, 4), dtype=bool), contiguity="rook")
    >>> labels = np.repeat([0, 1], 8)  # top and bottom halves
    >>> r = restrict(op, labels)
    >>> type(r).__name__, r.n_unit, r.n_isolates
    ('RegimeRasterWeights', 2, 0)
    """
    op = _as_op(w)
    t = _check_transform(transform)
    if isinstance(op, RasterWeights):
        if t != "r":
            raise ValueError("raster weights are row-standardized; use transform='r'")
        codes = _grid_codes(op, labels)
        if isinstance(op, RegimeRasterWeights):  # intersect with the current blocks
            pairs = np.stack([op._labels[op.mask], codes], axis=1)
            codes = np.unique(pairs, axis=0, return_inverse=True)[1].reshape(-1)
        return RegimeRasterWeights(op.mask, codes, op.contiguity, op.device, op.dtype)
    codes = _codes(labels, op.n)
    return SparseWeights(_restrict_csr(op.to_scipy(), codes, t), op.device, op.dtype)


def _spreg_transform(w, op: WeightsOperator, transform) -> str:
    """spreg's ``transform`` of a regime subset as "r" or "b".

    ``w_subset`` keeps the neighbour lists and drops the weight values, then
    ``transform=True`` applies the original transform of ``w``: the result is
    row-standardized when that transform is ``"R"`` and binary when it is
    ``"O"`` or ``"B"``. The transform of a libpysal ``W`` or ``Graph`` is read
    from the object; for other weights it is ``"R"`` when they are
    row-standardized and ``"O"`` otherwise.
    """
    if transform is True:
        if hasattr(w, "get_transform"):  # libpysal W
            tr = w.get_transform()
        elif isinstance(getattr(w, "transformation", None), str):  # Graph
            tr = w.transformation
        else:
            tr = "R" if op.row_standardized else "O"
        tr = str(tr).upper()
        if tr not in ("R", "O", "B"):
            raise ValueError(
                f"the {tr!r} transform of a regime subset is not supported; "
                "use 'R', 'B' or 'O' weights"
            )
        return "r" if tr == "R" else "b"
    if transform is False or transform is None:
        return "b"
    t = _check_transform(transform)
    if t == "o":
        raise ValueError("w_subset keeps no weight values: use transform 'r' or 'b'")
    return t


def _subset(op: WeightsOperator, ids: np.ndarray, transform: str) -> WeightsOperator:
    """The weights among the observations ``ids`` (in that order), spreg's rule."""
    if isinstance(op, RasterWeights):
        if transform != "r":
            raise ValueError("raster weights are row-standardized; use transform=True")
        if ids.size > 1 and np.any(np.diff(ids) <= 0):
            raise ValueError("raster regime ids must be strictly increasing")
        flat = op._flat.cpu().numpy()[ids]
        sub = np.zeros(op.mask.size, dtype=bool)
        sub[flat] = True
        sub = sub.reshape(op.shape)
        labels = op._labels[sub] if isinstance(op, RegimeRasterWeights) else None
        if ids.size:  # crop to the bounding box: products cost O(box), not O(H W)
            rows, cols = np.flatnonzero(sub.any(1)), np.flatnonzero(sub.any(0))
            sub = sub[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
        if labels is not None:
            return RegimeRasterWeights(sub, labels, op.contiguity, op.device, op.dtype)
        return RasterWeights(sub, op.contiguity, op.device, op.dtype)
    W = op.to_scipy()[ids][:, ids]
    W = sp.csr_array(W)
    W.sum_duplicates()
    W.data = np.ones_like(W.data)
    return SparseWeights(_transform_csr(W, transform), op.device, op.dtype)


def w_regime(w, regi_ids, regi_i, transform=True, min_n=None):
    """The weights among the observations of one regime (``spreg.regimes.w_regime``).

    Equal to libpysal's ``w_subset`` followed by the original transform.

    Parameters
    ----------
    w : WeightsOperator, Graph, W, sparse matrix or array
        Spatial weights.
    regi_ids : array-like of int
        Positions of the regime's observations (ascending for raster weights).
    regi_i : object
        The regime's tag (used in messages).
    transform : bool or {"r", "b"}
        ``True`` applies the original transform of ``w``: row standardization
        for ``"R"`` weights, binary weights for ``"O"`` and ``"B"`` ones
        (``w_subset`` drops the weight values). The transform of a libpysal
        ``W`` or ``Graph`` is read from the object; other weights count as
        ``"R"`` when row-standardized. ``False`` leaves the binary subset.
    min_n : int, optional
        Minimum number of observations.

    Returns
    -------
    w_regi_i : WeightsOperator
        ``n_r x n_r`` operator on the device of ``w``.
    warn : str or None
        spreg's island warning.

    Raises
    ------
    ValueError
        If the regime has fewer than ``min_n`` observations.
    """
    op = _as_op(w)
    return _w_regime(op, regi_ids, regi_i, _spreg_transform(w, op, transform), min_n)


def _w_regime(op, regi_ids, regi_i, transform: str, min_n):
    ids = np.asarray(regi_ids, dtype=np.int64).reshape(-1)
    sub = _subset(op, ids, transform)
    if min_n and sub.n < min_n:
        raise ValueError(
            f"There are less observations than variables in regime {regi_i}."
        )
    sub._regime_ids = ids
    warn = None
    if sub.n_isolates:
        warn = f"The regimes operation resulted in islands for regime {regi_i}."
    return sub, warn


def w_regimes(w, regimes, regimes_set, transform=True, get_ids=None, min_n=None):
    """Subset the weights by regime (``spreg.regimes.w_regimes``).

    Parameters
    ----------
    w : WeightsOperator, Graph, W, sparse matrix or array
        Spatial weights.
    regimes : array-like, shape (n,)
        Regime of each observation.
    regimes_set : list
        Ordered regime tags.
    transform : bool or {"r", "b"}
        See :func:`w_regime`.
    get_ids : bool, optional
        Also return the positions of each regime's observations.
    min_n : int, optional
        Minimum number of observations per regime.

    Returns
    -------
    w_regi_i : dict
        ``{tag: WeightsOperator}``.
    get_ids : dict or None
        ``{tag: positions}`` (int64 arrays) when requested.
    warn : str or None
        spreg's island warning (the last regime with islands).
    """
    op = _as_op(w)
    regimes_set, index = regime_index(regimes, regimes_set)
    regi_ids = dict(zip(regimes_set, _regime_ids(index, len(regimes_set)), strict=True))
    t = _spreg_transform(w, op, transform)
    w_regi_i, warn = {}, None
    for r in regimes_set:
        w_regi_i[r], warn_r = _w_regime(op, regi_ids[r], r, t, min_n)
        warn = warn_r or warn
    if get_ids:
        get_ids = regi_ids
    return w_regi_i, get_ids, warn


def w_regimes_union(w, w_regi_i, regimes_set):
    """Combine regime weights into one block-diagonal operator.

    ``spreg.regimes.w_regimes_union``: the union of the regime weights from
    :func:`w_regime` or :func:`w_regimes`, in the order of ``w``, with the
    original transform of ``w``.

    Parameters
    ----------
    w : WeightsOperator, Graph, W, sparse matrix or array
        The full weights.
    w_regi_i : dict
        ``{tag: WeightsOperator}`` from :func:`w_regimes`.
    regimes_set : list
        Ordered regime tags.

    Returns
    -------
    WeightsOperator
        ``n x n``, equal to :func:`restrict` on the binary pattern followed by
        the transform of ``w``.
    """
    op = _as_op(w)
    codes = np.full(op.n, -1, dtype=np.int64)
    for k, r in enumerate(regimes_set):
        ids = getattr(w_regi_i[r], "_regime_ids", None)
        if ids is None:
            raise ValueError("w_regi_i must come from w_regime or w_regimes")
        codes[ids] = k
    if np.any(codes < 0):
        raise ValueError("the regime weights do not cover every observation of w")
    t = _spreg_transform(w, op, True)
    if isinstance(op, RasterWeights):
        return restrict(op, codes, t)
    W = _restrict_csr(op.to_scipy(), codes, t, binary=True)
    return SparseWeights(W, op.device, op.dtype)


# ---------------------------------------------------------------------------
# label-aware raster stencil
# ---------------------------------------------------------------------------
def _same_masks(L, offsets):
    """``same_o[x]``: ``x`` is valid and ``x + o`` has its label (0 off the mask)."""
    return [(L != 0) & (_shift(L, *o) == L) for o in offsets]


def _masked_neighbor_sum(G, same, offsets):
    """``out[x] = sum_o same_o[x] G[x + o]`` (NumPy or torch, shape ``(H, W, ...)``)."""
    out = G * 0
    H, Wd = G.shape[:2]
    for (di, dj), s in zip(offsets, same, strict=True):
        dst = (slice(max(-di, 0), H - max(di, 0)), slice(max(-dj, 0), Wd - max(dj, 0)))
        src = (slice(max(di, 0), H - max(-di, 0)), slice(max(dj, 0), Wd - max(-dj, 0)))
        out[dst] += s[dst] * G[src]
    return out


def _label_form(inv, e, kind, L, same, contiguity):
    """``e'(P o Q)e`` for the label-restricted raster ``W`` (``w_xy = inv[x]``).

    As :func:`torchspreg.operators._raster_form`, with every link and every
    shared neighbour of ``W'W`` required to lie in one regime:
    ``(W'W)_{x, x + delta}`` sums ``inv^2`` over the common neighbours ``b`` with
    ``L[b] = L[x] = L[x + delta]``.
    """
    offs = _offsets(contiguity)
    if kind == "w*w":
        return (inv * inv * e * _masked_neighbor_sum(e, same, offs)).sum()
    if kind == "w*wt":
        u = inv * e
        return (u * _masked_neighbor_sum(u, same, offs)).sum()
    q = inv * inv
    total = 0.0
    for delta, shared in _wtw_offsets(contiguity).items():
        if kind == "wtw*w" and delta not in offs:
            continue
        Ld = _shift(L, *delta)
        M = 0
        for o in shared:
            Lo = _shift(L, *o)
            M = M + _shift(q, *o) * ((Lo == L) & (Lo == Ld))
        coef = M * inv if kind == "wtw*w" else M * M
        total = total + (coef * e * _shift(e, *delta)).sum()
    return total


def _label_adjacency(mask, L, contiguity) -> sp.csr_array:
    """Binary contiguity among the ``True`` cells of ``mask`` with equal labels."""
    H, Wd = mask.shape
    ids = -np.ones(mask.shape, dtype=np.int64)
    flat = np.flatnonzero(mask)
    ids.ravel()[flat] = np.arange(flat.size)
    rows, cols = [], []
    for di, dj in _offsets(contiguity):
        sa = (slice(max(di, 0), H + min(di, 0)), slice(max(dj, 0), Wd + min(dj, 0)))
        sb = (slice(max(-di, 0), H + min(-di, 0)), slice(max(-dj, 0), Wd + min(-dj, 0)))
        a, b = ids[sa], ids[sb]
        keep = (a >= 0) & (b >= 0) & (L[sa] == L[sb])
        rows.append(a[keep])
        cols.append(b[keep])
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    return sp.csr_array(
        (np.ones(rows.size), (rows, cols)), shape=(flat.size, flat.size)
    )


class RegimeRasterWeights(RasterWeights):
    """Row-standardized raster contiguity restricted to links within regimes.

    A label-aware stencil: ``W @ x`` adds a neighbour's value only when it has
    the cell's label, so no sparse matrix is stored. Usually built by
    :func:`restrict` from a :class:`~torchspreg.RasterWeights`.

    Parameters
    ----------
    mask : array-like of bool, shape (H, W)
        Valid cells.
    labels : array-like, shape (n,) or (H, W)
        Regime of each valid cell (observation order, or a grid).
    contiguity : {"queen", "rook"}
        Neighbour definition.
    device : str or torch.device, optional
        Device for products with ``W``. Defaults to CPU.
    dtype : torch.dtype, optional
        Floating dtype. Defaults to float64 (float32 on MPS).

    Notes
    -----
    Cells whose neighbours all lie in other regimes are isolates. The
    eigenvalue multiplicities come from the connected components of each
    regime (``scipy.ndimage.label`` inside each regime's bounding box); a queen
    component is non-bipartite when it holds three cells of one 2 x 2 window,
    and the remaining components are checked on their bipartite double cover.
    """

    def __init__(self, mask, labels, contiguity="queen", device=None, dtype=None):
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
        lab = (
            labels.detach().cpu().numpy()
            if isinstance(labels, torch.Tensor)
            else labels
        )
        lab = np.asarray(lab)
        if lab.shape == mask.shape:
            lab = lab[mask]
        codes = _codes(lab, self.n)
        L = np.zeros(mask.shape, dtype=np.int64)
        L[mask] = codes + 1
        self._labels = L

        offs = _offsets(contiguity)
        self._same = _same_masks(L, offs)
        counts = _masked_neighbor_sum(mask.astype(np.float64), self._same, offs)
        inv_c = np.where(mask & (counts > 0), 1.0 / np.maximum(counts, 1.0), 0.0)
        self._inv_grid = inv_c
        self._structure = self._label_structure(counts, inv_c)
        _apply_structure(self, self._structure)

        self._flat = torch.from_numpy(flat).to(self.device)
        self._inv_c = to_device(
            torch.from_numpy(inv_c.ravel()[flat]), self.device, self.dtype
        )
        self._same_t = [
            torch.from_numpy(s[..., None]).to(self.device) for s in self._same
        ]

    @property
    def labels(self) -> np.ndarray:
        """Regime code (0, 1, ...) of each observation, shape ``(n,)``."""
        return self._labels[self.mask] - 1

    def _components(self):
        """Component id of every cell (0 off the mask) and their number."""
        L = self._labels
        struct = ndimage.generate_binary_structure(
            2, 1 if self.contiguity == "rook" else 2
        )
        comp = np.zeros(L.shape, dtype=np.int64)
        ncomp = 0
        for lab, box in enumerate(ndimage.find_objects(L), start=1):
            if box is None:
                continue
            inside = L[box] == lab
            sub, nc = ndimage.label(inside, struct)
            comp[box][inside] = sub[inside] + ncomp
            ncomp += nc
        return comp, ncomp

    def _label_structure(self, counts, inv_c) -> dict[str, Any]:
        mask, L = self.mask, self._labels
        n_isolates = int((mask & (counts == 0)).sum())
        comp, ncomp = self._components()
        n_unit = int(ncomp - n_isolates)
        if self.contiguity == "rook":
            n_negunit = n_unit  # subgraphs of a grid are bipartite
        else:
            a, b = L[:-1, :-1], L[1:, :-1]
            c, d = L[:-1, 1:], L[1:, 1:]
            ca, cb = comp[:-1, :-1], comp[1:, :-1]
            non_bip = set()
            for t, cc in (
                ((a == b) & (a == c), ca),
                ((a == b) & (a == d), ca),
                ((a == c) & (a == d), ca),
                ((b == c) & (b == d), cb),
            ):
                non_bip.update(np.unique(cc[t & (cc > 0)]).tolist())
            sizes = np.bincount(comp.ravel(), minlength=ncomp + 1)
            candidates = [
                k for k in range(1, ncomp + 1) if sizes[k] > 1 and k not in non_bip
            ]
            n_negunit = 0
            if candidates:
                sub_mask = np.isin(comp, candidates)
                A = _label_adjacency(sub_mask, L, "queen")
                n_negunit = _count_bipartite(A, 0, len(candidates))
        offs = _offsets(self.contiguity)
        trace_w2 = float(
            (inv_c * _masked_neighbor_sum(inv_c, self._same, offs))[mask].sum()
        )
        return {
            "row_standardized": True,
            "symmetric_pattern": True,
            "symmetrizable": True,
            "sym_d": None,
            "n_unit": n_unit,
            "n_negunit": int(n_negunit),
            "n_isolates": n_isolates,
            "trace_w2": trace_w2,
        }

    # -- products ----------------------------------------------------------------
    def _matmat(self, X):
        offs = _offsets(self.contiguity)
        S = _masked_neighbor_sum(self._to_grid(X), self._same_t, offs)
        return self._inv_c[:, None] * self._from_grid(S)

    def _rmatmat(self, X):
        offs = _offsets(self.contiguity)
        G = self._to_grid(self._inv_c[:, None] * X)
        return self._from_grid(_masked_neighbor_sum(G, self._same_t, offs))

    def to(self, device=None, dtype=None):
        device = self.device if device is None else device
        dtype = moved_dtype(self.dtype, device, dtype)
        op = RegimeRasterWeights(self.mask, self.labels, self.contiguity, device, dtype)
        if hasattr(self, "dims"):
            op.dims = self.dims
        return op

    # -- exact traces ------------------------------------------------------------
    def _compute_scalar(self, name):
        if name == "s0":
            return self.n - self.n_isolates
        e = self.mask.astype(np.float64)
        return _label_form(
            self._inv_grid,
            e,
            _TRACE_FORM[name],
            self._labels,
            self._same,
            self.contiguity,
        )

    def _diag_wtw64(self):
        s = self._structure
        if "diag_wtw" not in s:
            q = self._inv_grid**2
            offs = _offsets(self.contiguity)
            s["diag_wtw"] = _masked_neighbor_sum(q, self._same, offs)[self.mask]
        return s["diag_wtw"]

    def _form(self, e, kind):
        dev = self.__dict__.setdefault("_dev", {})
        if "inv" not in dev:
            inv = torch.from_numpy(self._inv_grid)[..., None]
            dev["inv"] = to_device(inv, self.device, e.dtype)
            dev["L"] = torch.from_numpy(self._labels[..., None]).to(self.device)
        grid = self._to_grid(e[:, None])
        return _label_form(
            dev["inv"], grid, kind, dev["L"], self._same_t, self.contiguity
        )

    def to_scipy(self):
        A = _label_adjacency(self.mask, self._labels, self.contiguity)
        return _transform_csr(sp.csr_array(A), "r")

    def __repr__(self) -> str:
        return (
            f"RegimeRasterWeights(shape={self.shape}, n={self.n}, "
            f"regimes={int(self._labels.max())}, contiguity={self.contiguity!r}, "
            f"device={self.device}, dtype={self.dtype})"
        )


# ===========================================================================
# the implicit regime design
# ===========================================================================
def check_cols2regi(constant_regi, cols2regi, x, yend=None, add_cons=True):
    """Expand ``cols2regi`` to one flag per column (``spreg.regimes.check_cols2regi``).

    Parameters
    ----------
    constant_regi : {"one", "many"}
        Constant term setup (used when ``add_cons``).
    cols2regi : list of bool or "all"
        Whether each column of ``x`` (then ``yend``) varies by regime.
    x : array-like, shape (n, k)
        Exogenous variables (without the constant).
    yend : array-like, shape (n, k_yend), optional
        Endogenous variables.
    add_cons : bool
        Put the constant's flag first.

    Returns
    -------
    list of bool

    Raises
    ------
    ValueError
        If ``cols2regi`` does not have one flag per variable.
    """
    if add_cons:
        is_cons = 1
        regi_cons = (
            [constant_regi == "many"] if constant_regi in ("many", "one") else []
        )
    else:
        is_cons = 0
        regi_cons = []
    tot_k = x.shape[1] + (yend.shape[1] if yend is not None else 0)
    if isinstance(cols2regi, str) and cols2regi == "all":
        cols2regi = regi_cons + [True] * tot_k
    else:
        cols2regi = regi_cons + list(cols2regi)
    if len(cols2regi) - is_cons != tot_k:
        raise ValueError(
            "The lenght of list 'cols2regi' must be equal to the amount of variables "
            "(exogenous + endogenous) when not using cols2regi=='all'."
        )
    return cols2regi


def set_name_x_regimes(
    name_x, constant_regi, cols2regi, regimes_set, xtype, rlist=False
):
    """Names and types of the coefficients of a regimes design.

    ``spreg.regimes.set_name_x_regimes``, without modifying ``name_x``.

    Parameters
    ----------
    name_x : list of str or None
        Variable names, without the constant.
    constant_regi : {False, None, "one", "many"}
        Constant term setup.
    cols2regi : list of bool
        One flag per column, the constant's first.
    regimes_set : list
        Ordered regime tags.
    xtype : list of str
        Type of each column (``"o"``, ``"x"`` or ``"yend"``).
    rlist : bool
        Also return the regime tag of each coefficient.

    Returns
    -------
    name_x_regi, xtype_regi : list of str
        In coefficient order: the regime columns regime by regime
        (``"{tag}_{name}"``), then the global ones (``"_Global_{name}"``).
    r_list : list of str
        Only with ``rlist``.
    """
    k = len(cols2regi) - (1 if constant_regi else 0)
    name_x = list(name_x) if name_x else ["var_" + str(i + 1) for i in range(k)]
    if constant_regi:
        name_x.insert(0, "CONSTANT")
    c2r = np.asarray(cols2regi, dtype=bool)
    vars_regi = [nm for nm, f in zip(name_x, c2r, strict=True) if f]
    vars_glob = [nm for nm, f in zip(name_x, c2r, strict=True) if not f]
    xtype_regi = [t for t, f in zip(xtype, c2r, strict=True) if f]
    xtype_glob = [t for t, f in zip(xtype, c2r, strict=True) if not f]
    names, types, r_list = [], [], []
    for r in regimes_set:
        names.extend(f"{r}_{v}" for v in vars_regi)
        types.extend(xtype_regi)
        r_list.extend([str(r)] * len(vars_regi))
    names.extend(f"_Global_{v}" for v in vars_glob)
    types.extend(xtype_glob)
    r_list.extend(["_Global"] * len(vars_glob))
    if rlist:
        return names, types, r_list
    return names, types


def _segment_reduce(x: torch.Tensor, index: torch.Tensor, nr: int, how: str):
    out = x.new_zeros(nr, x.shape[1])
    idx = index[:, None].expand_as(x)
    return out.scatter_reduce(0, idx, x, reduce=how, include_self=False)


def check_const_regi(x, name_x, index, regimes_set):
    """Drop variables that are constant within a regime; prepend the constant.

    ``spreg.regimes.check_const_regi`` for separate (``"multi"``) regressions.
    The per-regime minimum and maximum come from one ``scatter_reduce`` on the
    device of ``x``.

    Parameters
    ----------
    x : array-like or torch.Tensor, shape (n, k)
        Variables without the constant.
    name_x : list of str
        Their names.
    index : array-like of int, shape (n,)
        Regime index (positions in ``regimes_set``), see :func:`regime_index`.
    regimes_set : list
        Ordered regime tags.

    Returns
    -------
    x_constant : numpy.ndarray or torch.Tensor, shape (n, 1 + k_kept)
        Same type as ``x``.
    name_x : list of str
        ``["CONSTANT", ...kept names]``.
    warn : str or None
        spreg's warning naming the removed variables.
    """
    is_t = isinstance(x, torch.Tensor)
    X = x if is_t else _tensor(x)
    idx = _index_tensor(index, X.device).reshape(-1)
    nr = len(regimes_set)
    with torch.no_grad():
        ptp = _segment_reduce(X, idx, nr, "amax") - _segment_reduce(X, idx, nr, "amin")
        drop = (ptp == 0).any(0).cpu().numpy()
    const = {name_x[i] for i in np.flatnonzero(drop)}
    keep_x = [nm for nm in name_x if nm not in const]
    keep_cols = np.flatnonzero(~drop)
    rem_x = list(set(name_x) - set(keep_x))
    warn = None
    if rem_x:
        warn = (
            "Variable(s) "
            + str(rem_x)
            + " removed for being constant for at least one of the regimes."
        )
    if is_t:
        kept = X[:, torch.as_tensor(keep_cols, device=X.device)]
        out = torch.cat([kept.new_ones(len(X), 1), kept], dim=1)
    else:
        xa = np.asarray(x, dtype=np.float64)
        out = np.hstack([np.ones((xa.shape[0], 1)), xa[:, keep_cols]])
    return out, ["CONSTANT", *keep_x], warn


@dataclass(frozen=True)
class SegmentGram:
    """Per-regime cross products, float64 on the CPU.

    Attributes
    ----------
    xtx : numpy.ndarray, shape (nr, p, p)
        ``X_r'X_r``.
    xty : numpy.ndarray, shape (nr, p), or None
        ``X_r'y``.
    yty : numpy.ndarray, shape (nr,), or None
        ``y_r'y_r``.
    counts : numpy.ndarray of int64, shape (nr,)
        Observations per regime.
    """

    xtx: np.ndarray
    xty: np.ndarray | None
    yty: np.ndarray | None
    counts: np.ndarray


def _index_tensor(index, device) -> torch.Tensor:
    if isinstance(index, torch.Tensor):
        return index.to(device=device, dtype=torch.long)
    return _tensor(index, np.int64).to(device)


def segment_gram(X, index, nr: int | None = None, y=None) -> SegmentGram:
    """Per-regime Grams ``X_r'X_r`` (and ``X_r'y``) with ``index_add`` on the device.

    Row blocks of the products of the upper-triangle column pairs are
    scattered into ``(nr, p (p + 1) / 2)`` accumulators on the device of ``X``
    (float64, float32 on MPS) and each block's sums are added in float64 on the
    CPU. Memory is ``O(n p)`` plus one block; no ``n x p^2`` or ``n x (p R)``
    array is formed.

    Parameters
    ----------
    X : array-like or torch.Tensor, shape (n, p)
        Columns of the design (the constant included).
    index : array-like or torch.Tensor of int, shape (n,)
        Regime of each row, ``0 <= index < nr``.
    nr : int, optional
        Number of regimes; ``index.max() + 1`` when omitted.
    y : array-like or torch.Tensor, shape (n,) or (n, 1), optional
        Dependent variable.

    Returns
    -------
    SegmentGram

    Examples
    --------
    >>> import numpy as np
    >>> X = np.array([[1.0, 2.0], [1.0, 3.0], [1.0, 5.0]])
    >>> g = segment_gram(X, [0, 0, 1], y=[1.0, 2.0, 3.0])
    >>> g.xtx[0]
    array([[ 2.,  5.],
           [ 5., 13.]])
    >>> g.xty[1], g.counts
    (array([ 3., 15.]), array([2, 1]))
    """
    A = X if isinstance(X, torch.Tensor) else _tensor(X)
    A = A.detach()
    A = A.reshape(-1, 1) if A.ndim == 1 else A
    n, p = A.shape
    if y is not None:
        yt = y if isinstance(y, torch.Tensor) else _tensor(y)
        yt = yt.detach().reshape(-1, 1)
        if yt.shape[0] != n:
            raise ValueError(f"y has {yt.shape[0]} rows, X has {n}")
        A = torch.cat([A, to_device(yt, A.device, A.dtype)], dim=1)
    idx = _index_tensor(index, A.device).reshape(-1)
    if idx.numel() != n:
        raise ValueError(f"index has {idx.numel()} entries, X has {n} rows")
    lo, hi = (int(idx.min()), int(idx.max())) if n else (0, -1)
    if nr is None:
        nr = hi + 1
    if lo < 0 or hi >= nr:
        raise ValueError(f"index must lie in [0, {nr})")
    counts = torch.bincount(idx.cpu(), minlength=nr).numpy().astype(np.int64)
    q = A.shape[1]
    iu = torch.triu_indices(q, q)
    ia, ib = iu[0].to(A.device), iu[1].to(A.device)
    acc = _acc_dtype(A.device)
    S = np.zeros((nr, iu.shape[1]))
    step = max(1, _CHUNK // iu.shape[1])
    with torch.no_grad():
        for s in range(0, n, step):
            B = A[s : s + step].to(acc)
            out = torch.zeros(nr, iu.shape[1], device=A.device, dtype=acc)
            out.index_add_(0, idx[s : s + step], B[:, ia] * B[:, ib])
            S += as_cpu64(out)
    G = np.zeros((nr, q, q))
    G[:, iu[0].numpy(), iu[1].numpy()] = S
    G[:, iu[1].numpy(), iu[0].numpy()] = S
    if y is None:
        return SegmentGram(G, None, None, counts)
    return SegmentGram(
        G[:, :p, :p].copy(), G[:, :p, p].copy(), G[:, p, p].copy(), counts
    )


class RegimeDesign:
    r"""The regimes design without the sparse ``n x (k R)`` matrix.

    spreg's ``Regimes_Frame`` (and ``regimeX_setup``, ``x2xsp``) for the
    exogenous variables and, optionally, the endogenous ones: the columns
    ``Z = [1, x, yend]`` stay ``n x p`` and the regime interaction is an integer
    index. Coefficients are ordered as spreg orders them: the regime columns of
    ``[1, x]`` regime by regime, its global columns, then the same for ``yend``.

    Parameters
    ----------
    regimes : array-like or torch.Tensor, shape (n,)
        Regime of each observation.
    k : int
        Number of exogenous variables, without the constant.
    constant_regi : {"many", "one", False, None}
        A constant per regime (``"many"``), one global constant (``"one"``), or
        none.
    cols2regi : list of bool or "all"
        Whether each variable of ``x`` then ``yend`` varies by regime (``k +
        k_yend`` flags, as from :func:`check_cols2regi` with
        ``add_cons=False``).
    name_x : list of str, optional
        Names of the ``k`` exogenous variables (``var_1``, ... by default).
    k_yend : int
        Number of endogenous variables.
    name_yend : list of str, optional
        Their names.
    regimes_set : list, optional
        Ordered regime tags (sorted distinct values by default).

    Attributes
    ----------
    regimes_set : list
    index : numpy.ndarray of int64, shape (n,)
        Position of each observation's regime in ``regimes_set``.
    n, nr, p : int
        Observations, regimes and columns of ``Z``.
    counts : numpy.ndarray, shape (nr,)
        Observations per regime.
    kr, kf, kryd : int
        spreg's numbers of regime, global and regime endogenous variables.
    K : int
        Number of coefficients, ``kr * nr + kf``.
    var_names : list of str
        Names of the ``k`` exogenous variables.
    name_x, name_yend : list of str
        spreg's coefficient names for the two blocks.
    x_types, yend_types : list of str
        Variable types (``"o"``, ``"x"``, ``"yend"``) per coefficient.
    x_rlist, yend_rlist : list of str
        Regime tag (or ``"_Global"``) per coefficient.
    cols : numpy.ndarray of int64, shape (K, 2)
        Column of ``Z`` and regime (``-1`` when global) of each coefficient.
    """

    def __init__(
        self,
        regimes,
        k: int,
        constant_regi="many",
        cols2regi="all",
        name_x=None,
        *,
        k_yend: int = 0,
        name_yend=None,
        regimes_set=None,
    ):
        if constant_regi not in (False, None, "one", "many"):
            raise ValueError(
                f"Invalid argument ({constant_regi}) passed for 'constant_regi'. "
                "Please specify a valid term."
            )
        self.regimes_set, self.index = regime_index(regimes, regimes_set)
        self.n = int(self.index.size)
        self.nr = len(self.regimes_set)
        self.counts = np.bincount(self.index, minlength=self.nr)
        self.constant_regi = constant_regi
        self.cols2regi = cols2regi
        total = k + k_yend
        if isinstance(cols2regi, str) and cols2regi == "all":
            c2r = [True] * total
        else:
            c2r = [bool(c) for c in cols2regi]
            if len(c2r) != total:
                raise ValueError(
                    f"cols2regi has {len(c2r)} flags for {total} variables "
                    "(exogenous + endogenous)"
                )
        const = bool(constant_regi)
        cx = ([constant_regi == "many"] if const else []) + c2r[:k]
        cy = c2r[k:]
        self.k, self.k_yend = k, k_yend
        self.var_names = list(name_x) if name_x else [f"var_{i + 1}" for i in range(k)]
        self.p = len(cx) + len(cy)
        self._const = const
        self.name_x, self.x_types, self.x_rlist = set_name_x_regimes(
            name_x,
            constant_regi,
            cx,
            self.regimes_set,
            (["o"] if const else []) + ["x"] * k,
            rlist=True,
        )
        if k_yend:
            self.name_yend, self.yend_types, self.yend_rlist = set_name_x_regimes(
                name_yend, None, cy, self.regimes_set, ["yend"] * k_yend, rlist=True
            )
        else:
            self.name_yend, self.yend_types, self.yend_rlist = [], [], []
        self.kryd = int(sum(cy))
        self.kr = int(sum(cx)) + self.kryd
        self.kf = len(cx) + len(cy) - self.kr
        self.K = self.kr * self.nr + self.kf
        cols = []
        for flags, off in ((cx, 0), (cy, len(cx))):
            regi = [off + j for j, f in enumerate(flags) if f]
            glob = [off + j for j, f in enumerate(flags) if not f]
            cols += [(j, r) for r in range(self.nr) for j in regi]
            cols += [(j, -1) for j in glob]
        self.cols = np.array(cols, dtype=np.int64).reshape(-1, 2)
        self._idx_dev: dict = {}

    # -- names ---------------------------------------------------------------
    @property
    def names(self) -> list[str]:
        """All coefficient names, ``name_x + name_yend``."""
        return self.name_x + self.name_yend

    @property
    def var_types(self) -> list[str]:
        """Variable type of every coefficient."""
        return self.x_types + self.yend_types

    @property
    def rlist(self) -> list[str]:
        """Regime tag (or ``"_Global"``) of every coefficient."""
        return self.x_rlist + self.yend_rlist

    # -- data ----------------------------------------------------------------
    def _index(self, device) -> torch.Tensor:
        key = str(device)
        if key not in self._idx_dev:
            self._idx_dev[key] = torch.from_numpy(self.index).to(device)
        return self._idx_dev[key]

    def columns(self, x, yend=None, device=None, dtype=None) -> torch.Tensor:
        """``Z = [1, x, yend]`` as an ``(n, p)`` tensor (no regime expansion).

        Parameters
        ----------
        x : array-like or torch.Tensor, shape (n, k)
            Exogenous variables without the constant.
        yend : array-like or torch.Tensor, shape (n, k_yend), optional
            Endogenous variables.
        device, dtype
            Target (see :func:`torchspreg._config.resolve_device_dtype`);
            ``None`` keeps a tensor's device and dtype.

        Returns
        -------
        torch.Tensor
        """

        def as_t(a):
            t = a.detach() if isinstance(a, torch.Tensor) else _tensor(a)
            t = t.reshape(-1, 1) if t.ndim == 1 else t
            if not t.is_floating_point():
                t = t.to(torch.float64)
            if device is not None or dtype is not None:
                dev = t.device if device is None else device
                dt = (
                    dtype
                    if dtype is not None
                    else (t.dtype if device is None else None)
                )
                t = to_device(t, *resolve_device_dtype(dev, dt))
            return t

        parts = [as_t(x)]
        if parts[0].shape != (self.n, self.k):
            raise ValueError(f"x must have shape ({self.n}, {self.k})")
        if self.k_yend:
            if yend is None:
                raise ValueError("this design has endogenous variables: pass yend")
            parts.append(as_t(yend).to(parts[0]))
        if self._const:
            parts.insert(0, parts[0].new_ones(self.n, 1))
        return torch.cat(parts, dim=1)

    def segment_gram(self, Z, y=None) -> SegmentGram:
        """:func:`segment_gram` of ``Z`` by this design's regimes."""
        dev = Z.device if isinstance(Z, torch.Tensor) else torch.device("cpu")
        return segment_gram(Z, self._index(dev), self.nr, y)

    # -- assembly of the implicit design ----------------------------------------
    def _blocks(self):
        """For each regime: coefficient positions and their columns of ``Z``."""
        j, r = self.cols[:, 0], self.cols[:, 1]
        glob = np.flatnonzero(r < 0)
        for k in range(self.nr):
            pos = np.concatenate([np.flatnonzero(r == k), glob])
            yield k, pos, j[pos]

    def gram(self, seg: SegmentGram, weights=None) -> np.ndarray:
        """``X'X`` of the expanded design, ``(K, K)``, from the regime Grams.

        Parameters
        ----------
        seg : SegmentGram
            Per-regime Grams of ``Z``.
        weights : array-like, shape (nr,), optional
            Scale of each regime's Gram (``X' D X`` with ``D`` constant within
            regimes).

        Returns
        -------
        numpy.ndarray
            float64.
        """
        wts = np.ones(self.nr) if weights is None else np.asarray(weights, float)
        G = np.zeros((self.K, self.K))
        for k, pos, j in self._blocks():
            G[np.ix_(pos, pos)] += wts[k] * seg.xtx[k][np.ix_(j, j)]
        return G

    def cross(self, seg: SegmentGram, weights=None) -> np.ndarray:
        """``X'y`` of the expanded design, ``(K,)``; ``weights`` as in :meth:`gram`."""
        wts = np.ones(self.nr) if weights is None else np.asarray(weights, float)
        f = np.zeros(self.K)
        for k, pos, j in self._blocks():
            f[pos] += wts[k] * seg.xty[k][j]
        return f

    def expanded_gram(self, seg: SegmentGram, layout) -> np.ndarray:
        """Gram of a column block layout, assembled from regime Grams.

        Parameters
        ----------
        seg : SegmentGram
            Per-regime Grams of ``A = [Z, ...]`` (``seg.xtx`` only).
        layout : list of tuple
            Output blocks in order: ``("x", c)`` expands the ``p`` columns of
            ``A`` from ``c`` by this design (``K`` columns), ``("g", c, m)``
            keeps ``m`` columns from ``c`` as they are.

        Returns
        -------
        numpy.ndarray
            float64, square, of side the total block width.

        Examples
        --------
        The Gram of ``[X, y]`` for the expanded ``X``:

        >>> import numpy as np
        >>> d = RegimeDesign([0, 0, 1], k=0, constant_regi="many")
        >>> seg = d.segment_gram(np.array([[1.0, 2.0], [1.0, 3.0], [1.0, 5.0]]))
        >>> d.expanded_gram(seg, [("x", 0), ("g", 1, 1)])
        array([[ 2.,  0.,  5.],
               [ 0.,  1.,  5.],
               [ 5.,  5., 38.]])
        """
        width = sum(self.K if b[0] == "x" else b[2] for b in layout)
        G = np.zeros((width, width))
        for k, pos, j in self._blocks():
            P, J, off = [], [], 0
            for b in layout:
                if b[0] == "x":
                    P.append(off + pos)
                    J.append(b[1] + j)
                    off += self.K
                else:
                    P.append(off + np.arange(b[2]))
                    J.append(b[1] + np.arange(b[2]))
                    off += b[2]
            P, J = np.concatenate(P), np.concatenate(J)
            G[np.ix_(P, P)] += seg.xtx[k][np.ix_(J, J)]
        return G

    def expand_dense(self, Z: torch.Tensor) -> torch.Tensor:
        """The ``n x K`` design as a dense tensor on the device of ``Z``.

        Column ``c`` is ``Z[:, j]`` masked to its regime (global columns are
        not masked). For models that need ``W X_r`` (memory ``O(n K)``).
        """
        idx = self._index(Z.device)
        j = torch.as_tensor(self.cols[:, 0], device=Z.device)
        r = torch.as_tensor(self.cols[:, 1], device=Z.device)
        keep = (idx[:, None] == r[None, :]) | (r[None, :] < 0)
        return Z[:, j] * keep.to(Z.dtype)

    def coef_matrix(self, betas) -> np.ndarray:
        """Coefficients by regime and column of ``Z``, shape ``(nr, p)``."""
        b = np.asarray(betas, dtype=np.float64).reshape(-1)[: self.K]
        C = np.zeros((self.nr, self.p))
        j, r = self.cols[:, 0], self.cols[:, 1]
        reg = r >= 0
        C[r[reg], j[reg]] = b[reg]
        C[:, j[~reg]] = b[~reg]
        return C

    def predict(self, Z: torch.Tensor, betas) -> torch.Tensor:
        """``X b`` of the expanded design as a gather: ``sum_j Z_ij C[r_i, j]``.

        Parameters
        ----------
        Z : torch.Tensor, shape (n, p)
            From :meth:`columns`.
        betas : array-like, shape (K,) or (K, 1)

        Returns
        -------
        torch.Tensor, shape (n,)
            On the device of ``Z``.
        """
        C = to_device(torch.from_numpy(self.coef_matrix(betas)), Z.device, Z.dtype)
        idx = self._index(Z.device)
        out = Z.new_empty(self.n)
        step = max(1, _CHUNK // max(self.p, 1))
        for s in range(0, self.n, step):
            out[s : s + step] = (Z[s : s + step] * C[idx[s : s + step]]).sum(1)
        return out

    def expand(self, Z) -> sp.csr_array:
        """The explicit ``n x K`` sparse design (spreg's ``regimeX_setup``).

        ``n p`` stored values, as many as ``Z``. The fits never form it; the
        :class:`~torchspreg.OLS_Regimes` diagnostics use it on the CPU.
        """
        return _expand(Z, self.index, self.cols)


def _expand(Z, index: np.ndarray, cols: np.ndarray) -> sp.csr_array:
    """Sparse ``n x m`` matrix with column ``c`` equal to ``Z[:, cols[c, 0]]`` on
    the rows of regime ``cols[c, 1]`` (every row when it is ``-1``), else 0."""
    Zn = as_cpu64(Z) if isinstance(Z, torch.Tensor) else np.asarray(Z, float)
    n = index.size
    j, r = cols[:, 0], cols[:, 1]
    ids = _regime_ids(index, int(max(index.max(initial=-1), r.max(initial=-1)) + 1))
    rows, cc, vals = [], [], []
    for c in range(len(cols)):
        sel = np.arange(n) if r[c] < 0 else ids[r[c]]
        rows.append(sel)
        cc.append(np.full(sel.size, c))
        vals.append(Zn[sel, j[c]])
    if not rows:
        return sp.csr_array((n, 0))
    return sp.csr_array(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cc))),
        shape=(n, len(cols)),
    )


# ===========================================================================
# least squares with regimes
# ===========================================================================
@dataclass
class RegimeOLSFit:
    """Least squares with regimes (``spreg.OLS_Regimes`` without diagnostics).

    Attributes
    ----------
    betas : numpy.ndarray, shape (K, 1)
        Coefficients in spreg's order.
    vm : numpy.ndarray, shape (K, K)
        Their covariance (block diagonal for separate fits).
    u, predy : numpy.ndarray, shape (n, 1)
        Residuals and predicted values.
    sig2 : float or numpy.ndarray
        Error variance as spreg reports it (one per regime for separate fits).
    utu : float
        Sum of squared residuals.
    n, k : int
        Observations and coefficients.
    kr, kf, kryd, nr : int
        spreg's regime counts (inputs of :class:`Chow`).
    design : RegimeDesign
        The fitted design; for separate fits, without the variables that
        :func:`check_const_regi` removed.
    method : {"pooled", "groupwise", "separate"}
        One regression; one with group-wise heteroskedasticity (FGLS with a
        variance per regime); or one regression per regime.
    multi : dict
        For separate fits, ``{tag: per-regime fit}`` with ``betas``, ``vm``,
        ``u``, ``predy``, ``sig2``, ``n``, ``k`` and ``name_x``.
    warn : str or None
        spreg's warning for removed variables.
    xtx, xtxi : numpy.ndarray or None
        ``X'X`` of the (unweighted) regime design and its inverse; ``None`` for
        separate fits.
    robust : {None, "white", "hac"}
        Covariance estimator of ``vm``.
    utu_ols : float or None
        Group-wise fits: ``u'u`` of the first-stage OLS.
    seg : SegmentGram
        Per-regime Grams of ``[Z, y]``.
    """

    betas: np.ndarray
    vm: np.ndarray
    u: np.ndarray
    predy: np.ndarray
    sig2: Any
    utu: float
    n: int
    k: int
    kr: int
    kf: int
    kryd: int
    nr: int
    design: RegimeDesign
    method: str
    multi: dict = field(default_factory=dict)
    warn: str | None = None
    xtx: np.ndarray | None = None
    xtxi: np.ndarray | None = None
    robust: str | None = None
    utu_ols: float | None = None
    seg: SegmentGram | None = None


@dataclass
class _RegimeFit:
    betas: np.ndarray
    vm: np.ndarray
    u: np.ndarray
    predy: np.ndarray
    sig2: float
    n: int
    k: int
    name_x: list


def _residuals(design: RegimeDesign, Z, yt, betas):
    """``predy``, ``u`` (float64 NumPy), per-regime ``u'u``, ``u`` on the device."""
    idx = design._index(Z.device)
    with torch.no_grad():
        predy_t = design.predict(Z, betas)
        u_t = yt - predy_t
        u2 = u_t.to(_acc_dtype(Z.device))[:, None] ** 2
        utu_r = torch.zeros(design.nr, 1, device=Z.device, dtype=u2.dtype)
        utu_r = as_cpu64(utu_r.index_add_(0, idx, u2)).ravel()
    predy, u = as_cpu64(predy_t).reshape(-1, 1), as_cpu64(u_t).reshape(-1, 1)
    return predy, u, utu_r, u_t


def _robust_label(robust, gwk) -> str | None:
    """spreg's rule: any ``robust`` is robust; ``gwk`` makes it HAC."""
    if robust is None:
        return None
    return "white" if gwk is None else "hac"


def _psi_pooled(design: RegimeDesign, Z, u_t, gwk) -> np.ndarray:
    """``(X o u)' K (X o u)`` of the regime design (``K = I`` without ``gwk``).

    White: per-regime Grams of ``Z o u`` on the device. HAC: the ``n p``
    stored values of ``X o u`` times the sparse kernel on the CPU.
    """
    with torch.no_grad():
        Zu = Z * u_t[:, None]
        if gwk is None:
            return design.gram(design.segment_gram(Zu))
    K = as_kernel(gwk, design.n).to_scipy()
    Xu = design.expand(Zu)
    return np.asarray((Xu.T @ (K @ Xu)).toarray())


def regime_ols(
    y,
    x,
    design: RegimeDesign,
    *,
    regime_err_sep=False,
    robust=None,
    gwk=None,
    sig2n_k=True,
    device=None,
    dtype=None,
) -> RegimeOLSFit:
    """Least squares with regime-varying coefficients from segment Grams.

    The per-regime Grams are accumulated on the device; the coefficients come
    from ``(K, K)`` (pooled) or ``nr`` batched ``(p, p)`` (separate) solves in
    float64 on the CPU. The estimates are spreg's ``OLS_Regimes`` (no SLX).

    Parameters
    ----------
    y : array-like or torch.Tensor, shape (n,) or (n, 1)
        Dependent variable.
    x : array-like or torch.Tensor, shape (n, k)
        Exogenous variables without the constant.
    design : RegimeDesign
        Without endogenous variables.
    regime_err_sep : bool
        As spreg: with ``constant_regi="many"`` and every variable by regime,
        one regression per regime (variables constant within a regime are
        removed, :func:`check_const_regi`); otherwise, without ``robust``,
        group-wise heteroskedastic FGLS. ``False`` fits one pooled regression.
    robust : {None, "white", "hac", "ogmm"}
        As spreg: any value gives White standard errors, HAC when ``gwk`` is
        given (pooled fits; separate fits use White). ``"hac"`` turns
        ``regime_err_sep`` off.
    gwk : kernel weights, optional
        Anything :func:`~torchspreg.robust.as_kernel` accepts.
    sig2n_k : bool
        Error variance with ``n - k`` (``True``) or ``n`` degrees of freedom;
        White's ``Psi`` is scaled by ``n / (n - k)`` with ``True``.
    device, dtype
        Where the n-length work runs (default: the device and dtype of ``x``
        for a tensor, else CPU float64).

    Returns
    -------
    RegimeOLSFit
    """
    return _regime_ols(
        y, x, design, regime_err_sep, robust, gwk, sig2n_k, device, dtype
    )[0]


def _regime_ols(y, x, design, regime_err_sep, robust, gwk, sig2n_k, device, dtype):
    """:func:`regime_ols`, also returning ``Z`` and ``u`` on the device."""
    if design.k_yend:
        raise ValueError("regime_ols has no endogenous variables")
    robust = robust.lower() if robust else None
    if robust not in (None, "white", "hac", "ogmm"):
        raise ValueError("robust must be None, 'white', 'hac' or 'ogmm'")
    if robust == "hac":
        if gwk is None:
            raise ValueError("HAC requires kernel weights gwk")
        regime_err_sep = False
    separate = bool(
        regime_err_sep and design.constant_regi == "many" and design.kf == 0
    )
    warn = None
    if separate:
        Xc, names, warn = check_const_regi(
            x, design.var_names, design.index, design.regimes_set
        )
        if len(names) - 1 < design.k:
            x = Xc[:, 1:]
            design = RegimeDesign(
                np.asarray(design.regimes_set, dtype=object)[design.index],
                k=len(names) - 1,
                constant_regi="many",
                name_x=names[1:],
                regimes_set=design.regimes_set,
            )
    Z = design.columns(x, device=device, dtype=dtype)
    yt = y if isinstance(y, torch.Tensor) else _tensor(y)
    yt = to_device(yt.detach().reshape(-1), Z.device, Z.dtype)
    seg = design.segment_gram(Z, yt)
    counts = seg.counts
    label = _robust_label(robust, gwk)
    common = dict(
        n=design.n,
        k=design.K,
        kr=design.kr,
        kf=design.kf,
        kryd=design.kryd,
        nr=design.nr,
        design=design,
        warn=warn,
        seg=seg,
    )
    if separate:
        fit, u_t = _separate_ols(design, Z, yt, seg, sig2n_k, robust, common)
        return fit, Z, u_t
    G = design.gram(seg)
    Gi = np.linalg.inv(G)
    betas = np.linalg.solve(G, design.cross(seg)).reshape(-1, 1)
    predy, u, utu_r, u_t = _residuals(design, Z, yt, betas)
    utu = float(utu_r.sum())
    dof = design.n - design.K if sig2n_k else design.n
    common.update(xtx=G, xtxi=Gi)
    if not regime_err_sep or robust is not None:
        sig2 = utu / dof
        if label is None:
            vm = sig2 * Gi
        else:
            psi = _psi_pooled(design, Z, u_t, gwk if label == "hac" else None)
            if label == "white" and sig2n_k:
                psi = psi * (design.n / (design.n - design.K))
            vm = Gi @ psi @ Gi
        fit = RegimeOLSFit(
            betas=betas,
            vm=vm,
            u=u,
            predy=predy,
            sig2=sig2,
            utu=utu,
            method="pooled",
            robust=label,
            **common,
        )
        return fit, Z, u_t
    # spreg's _get_weighted_var: y and X scaled by 1 / sigma_r, then OLS
    sig_r = utu_r / (counts - design.K if sig2n_k else counts)
    G2 = design.gram(seg, 1.0 / sig_r)
    betas = np.linalg.solve(G2, design.cross(seg, 1.0 / sig_r)).reshape(-1, 1)
    utu_ols = utu
    predy, u, utu_r, u_t = _residuals(design, Z, yt, betas)
    utu = float(utu_r.sum())
    sig2_w = float((utu_r / sig_r).sum()) / dof
    fit = RegimeOLSFit(
        betas=betas,
        vm=sig2_w * np.linalg.inv(G2),
        u=u,
        predy=predy,
        sig2=utu / design.n,  # spreg's RegressionProps_basic
        utu=utu,
        method="groupwise",
        utu_ols=utu_ols,
        **common,
    )
    return fit, Z, u_t


def _separate_ols(design, Z, yt, seg, sig2n_k, robust, common):
    """One regression per regime from the regime Grams (batched solves)."""
    b = np.linalg.solve(seg.xtx, seg.xty[..., None])[..., 0]
    betas = b.reshape(-1, 1)
    predy, u, utu_r, u_t = _residuals(design, Z, yt, betas)
    p = design.p
    sig2 = utu_r / (seg.counts - p if sig2n_k else seg.counts)
    xtxi = np.linalg.inv(seg.xtx)
    if robust is None:
        V = sig2[:, None, None] * xtxi
    else:  # White per regime (spreg's BaseOLS on each regime)
        with torch.no_grad():
            psi = design.segment_gram(Z * u_t[:, None]).xtx
        if sig2n_k:
            psi = psi * (seg.counts / (seg.counts - p))[:, None, None]
        V = xtxi @ psi @ xtxi
    vm = np.zeros((design.K, design.K))
    multi = {}
    ids = _regime_ids(design.index, design.nr)
    base = ["CONSTANT", *design.var_names]
    for k, r in enumerate(design.regimes_set):
        blk = slice(k * p, (k + 1) * p)
        vm[blk, blk] = V[k]
        multi[r] = _RegimeFit(
            betas=b[k].reshape(-1, 1),
            vm=V[k].copy(),
            u=u[ids[k]],
            predy=predy[ids[k]],
            sig2=np.float64(sig2[k]),
            n=int(seg.counts[k]),
            k=p,
            name_x=[f"{r}_{v}" for v in base],
        )
    fit = RegimeOLSFit(
        betas=betas,
        vm=vm,
        u=u,
        predy=predy,
        sig2=sig2,
        utu=float(utu_r.sum()),
        method="separate",
        multi=multi,
        robust=None if robust is None else "white",
        **common,
    )
    return fit, u_t


def stack_multi(multi: dict, regimes_set, index, n: int | None = None) -> dict:
    """Stack separate regime results the way spreg's ``*_Regimes_Multi`` do.

    Parameters
    ----------
    multi : dict
        ``{tag: result}``, each with ``betas`` (``(k_b, 1)``), ``vm``
        (``(k_v, k_v)``, ``k_v <= k_b``: spreg leaves a spatial error parameter
        out of ``vm``), and optionally ``u`` and ``predy`` (``(n_r, 1)``).
    regimes_set : list
        Ordered regime tags.
    index : array-like of int, shape (n,)
        Regime index (see :func:`regime_index`).
    n : int, optional
        Number of observations (``len(index)``).

    Returns
    -------
    dict
        ``betas`` ``(nr k_b, 1)``, ``vm`` ``(nr k_v, nr k_v)`` block diagonal,
        and ``u``, ``predy`` ``(n, 1)`` in the original order when present.
    """
    index = np.asarray(index, dtype=np.int64)
    n = index.size if n is None else n
    nr = len(regimes_set)
    first = multi[regimes_set[0]]
    kb, kv = len(first.betas), first.vm.shape[0]
    out = {
        "betas": np.zeros((nr * kb, 1)),
        "vm": np.zeros((nr * kv, nr * kv)),
    }
    ids = _regime_ids(index, nr)
    for key in ("u", "predy"):
        if getattr(first, key, None) is not None:
            out[key] = np.zeros((n, 1))
    for k, r in enumerate(regimes_set):
        res = multi[r]
        out["betas"][k * kb : (k + 1) * kb] = np.asarray(res.betas).reshape(-1, 1)
        out["vm"][k * kv : (k + 1) * kv, k * kv : (k + 1) * kv] = res.vm
        for key in ("u", "predy"):
            if key in out:
                out[key][ids[k]] = np.asarray(getattr(res, key)).reshape(-1, 1)
    return out


def separate_ml(
    model: str,
    w_regi_i: dict,
    regi_ids: dict,
    y,
    X,
    *,
    method: str = "auto",
    tr3: str = "exact",
    **kw,
) -> dict:
    """One ML spatial fit per regime, each on its own weights.

    The fits of spreg's ``ML_Lag_Regimes`` / ``ML_Error_Regimes`` with
    ``regime_lag_sep`` / ``regime_err_sep``: every regime has its own
    coefficients, spatial parameter and log-determinant (exact per block, or
    Chebyshev / Monte Carlo on the regime operator). Data are sliced on the
    device of each operator.

    Parameters
    ----------
    model : {"lag", "error"}
    w_regi_i : dict
        ``{tag: WeightsOperator}``, e.g. from :func:`w_regimes`.
    regi_ids : dict
        ``{tag: positions}`` of each regime's observations.
    y : array-like or torch.Tensor, shape (n,) or (n, 1)
    X : array-like or torch.Tensor, shape (n, k)
        Regressors, the constant included.
    method : str
        Log-determinant method (:func:`torchspreg.make_logdet`).
    tr3 : {"exact", "symmetrized", "spreg"}
        See :func:`torchspreg.info_traces`; ``"spreg"`` symmetrizes for
        ``method="ord"`` when a regime's neighbour pattern is symmetric, as
        spreg does.
    **kw
        Passed to :class:`~torchspreg.SpatialLag` or
        :class:`~torchspreg.SpatialError` (``epsilon``, ``vm_traces``,
        ``order``, ``probes``, ...).

    Returns
    -------
    dict
        ``{tag: (estimator, MLFit)}`` in the order of ``w_regi_i``.
    """
    from .models import SpatialError, SpatialLag

    cls = {"lag": SpatialLag, "error": SpatialError}[model]
    out = {}
    for r, op in w_regi_i.items():
        ids = torch.as_tensor(np.asarray(regi_ids[r], dtype=np.int64))
        y_r = _take(y, ids, op)
        X_r = _take(X, ids, op)
        t = tr3
        if tr3 == "spreg":
            t = "symmetrized" if method == "ord" and op.symmetric_pattern else "exact"
        est = cls(op, method=method, tr3=t, **kw)
        out[r] = (est, est.fit(y_r, X_r))
    return out


def _take(a, ids: torch.Tensor, op: WeightsOperator) -> torch.Tensor:
    """Rows ``ids`` of ``a`` as a tensor on the device and dtype of ``op``."""
    t = a.detach() if isinstance(a, torch.Tensor) else _tensor(a)
    t = t.reshape(-1, 1) if t.ndim == 1 else t
    return to_device(t[ids.to(t.device)], op.device, op.dtype)


# ===========================================================================
# Wald and Chow tests
# ===========================================================================
def wald_test(betas, r, q, vm):
    """Chi-squared Wald statistic for ``R b = q`` (Greene 2003, eq. 17-24).

    ``spreg.regimes.wald_test``.

    Parameters
    ----------
    betas : array-like, shape (k, 1)
        Coefficients.
    r : array-like, shape (m, k)
        Restrictions.
    q : array-like, shape (m, 1)
        Their constants.
    vm : array-like, shape (k, k)
        Covariance of ``betas``.

    Returns
    -------
    w : float
        Wald statistic.
    pvalue : float
        Upper tail of the chi-squared distribution with ``m`` degrees of
        freedom.
    """
    betas = np.asarray(betas, dtype=np.float64).reshape(-1, 1)
    r = np.atleast_2d(np.asarray(r, dtype=np.float64))
    q = np.asarray(q, dtype=np.float64).reshape(-1, 1)
    rbq = r @ betas - q
    w = (rbq.T @ np.linalg.solve(r @ vm @ r.T, rbq))[0][0]
    return w, chi2.sf(w, r.shape[0])


def buildR1var(vari, kr, kf, kryd, nr):  # noqa: N802 (spreg's name)
    """Restrictions that one regime variable is equal across regimes.

    ``spreg.regimes.buildR1var``: ``nr - 1`` rows, ``kr * nr + kf`` columns.

    Parameters
    ----------
    vari : int
        Position of the variable among the ``kr`` regime variables.
    kr, kf, kryd, nr : int
        Regime variables, global variables, regime endogenous variables and
        regimes.

    Returns
    -------
    numpy.ndarray of int
    """
    ncols = kr * nr
    nrows = nr - 1
    r = np.zeros((nrows, ncols), dtype=int)
    krexog = kr - kryd
    if vari < krexog:
        kr_j, cbeg = krexog, vari
    else:
        kr_j, cbeg = kryd, krexog * (nr - 1) + vari
    r[:, cbeg] = 1
    for j in range(nrows):
        r[j, kr_j + cbeg + j * kr_j] = -1
    return np.hstack((r, np.zeros((nrows, kf), dtype=int)))


def buildR(kr, kf, nr):  # noqa: N802 (spreg's name)
    """Restrictions that every regime variable is equal across regimes.

    ``spreg.regimes.buildR``.

    Parameters
    ----------
    kr, kf, nr : int
        Regime variables, global variables and regimes.

    Returns
    -------
    numpy.ndarray of int, shape (kr (nr - 1), kr nr + kf)
    """
    return np.vstack([buildR1var(v, kr, kf, 0, nr) for v in range(kr)])


def chow_test(kr, kf, kryd, nr, betas, vm):
    """Joint and per-variable Chow tests (``spreg.regimes._chow_run``).

    When ``betas`` has more rows than ``vm`` (spreg leaves the spatial error
    parameter out of ``vm``), the extra coefficients are dropped: trailing
    global ones when ``kf > 0``, else the last coefficient of each regime
    block of ``kr + 1``.

    Parameters
    ----------
    kr, kf, kryd, nr : int
        See :func:`buildR1var`.
    betas : array-like, shape (K, 1)
    vm : array-like, shape (K', K')

    Returns
    -------
    joint : tuple of float
        Wald statistic and p-value that all regime variables are stable.
    regi : numpy.ndarray, shape (kr, 2)
        Statistic and p-value for each regime variable.

    Notes
    -----
    Kept as spreg computes it, including a spreg defect: :func:`buildR1var`
    assumes every global coefficient comes last. With regime endogenous
    variables (``kryd > 0``) and a global exogenous one (e.g.
    ``constant_regi="one"``), the endogenous restrictions hit the wrong
    columns, so those per-variable and joint statistics are not valid tests.
    """
    betas = np.asarray(betas, dtype=np.float64).reshape(-1, 1)
    vm = np.asarray(vm, dtype=np.float64)
    if betas.shape[0] != vm.shape[0]:
        if kf > 0:
            kf = kf - (betas.shape[0] - vm.shape[0])
            betas = betas[: vm.shape[0]]
        else:
            keep = [i * (kr + 1) + j for i in range(nr) for j in range(kr)]
            betas = betas[keep]
    regi = np.zeros((kr, 2))
    rows = []
    for vari in range(kr):
        r_vari = buildR1var(vari, kr, kf, kryd, nr)
        rows.append(r_vari)
        regi[vari] = wald_test(betas, r_vari, np.zeros((r_vari.shape[0], 1)), vm)
    r_global = np.vstack(rows)
    joint = wald_test(betas, r_global, np.zeros((r_global.shape[0], 1)), vm)
    return joint, regi


class Chow:
    """Chow test of coefficient stability across regimes (``spreg.regimes.Chow``).

    A Wald test with the restrictions that each regime variable (and all of
    them jointly) is equal across regimes. ``(kr R) x (kr R)`` algebra in
    float64 on the CPU.

    Parameters
    ----------
    reg : object
        With ``kr``, ``kf``, ``kryd``, ``nr``, ``betas`` and ``vm`` (a spreg
        regimes regression, :class:`RegimeOLSFit`, ...).

    Attributes
    ----------
    joint : tuple of float
        Statistic and p-value of the global test.
    regi : numpy.ndarray, shape (kr, 2)
        Statistic and p-value per regime variable.
    """

    def __init__(self, reg):
        self.joint, self.regi = chow_test(
            reg.kr, reg.kf, reg.kryd, reg.nr, reg.betas, reg.vm
        )


class Wald:
    """Chi-squared Wald test of ``R b = q`` (``spreg.regimes.Wald``).

    Unlike spreg's (``if not q``), an array ``q`` is accepted.

    Parameters
    ----------
    reg : object
        With ``betas`` and ``vm``.
    r : array-like, shape (m, k)
        Restrictions.
    q : array-like, shape (m, 1), optional
        Constants; zeros by default.

    Attributes
    ----------
    w : float
        Wald statistic.
    pvalue : float
        Its chi-squared p-value with ``m`` degrees of freedom.
    """

    def __init__(self, reg, r, q=None):
        r = np.atleast_2d(np.asarray(r))
        if q is None:
            q = np.zeros((r.shape[0], 1))
        self.w, self.pvalue = wald_test(reg.betas, r, q, reg.vm)
