r"""Utilities for SUR and 3SLS estimation (``spreg.sur_utils``).

The dictionary helpers (:func:`sur_dictxy`, :func:`sur_dictZ`,
:func:`sur_mat2dict`, :func:`sur_dict2mat`, :func:`sur_corr`, :func:`sur_est`,
:func:`sur_resids`, :func:`sur_predict`, :func:`filter_dict`, :func:`check_k`)
have spreg's signatures and results. :func:`sur_crossprod` forms every
:math:`Z_r'Z_s` and :math:`Z_r'y_s` from one streamed Gram matrix of the
distinct columns ``[Z_1, ..., Z_G, y_1, ..., y_G]`` on the device, instead of
``G^2`` separate products.

The estimators in :mod:`torchspreg.sur` work on the private :class:`_Stack`:
the distinct data columns of all equations as one ``n x p`` tensor on the
device, with its (per-regime) Gram matrices in float64 on the CPU. A design
matrix is a selection or linear combination of those columns, held as a
``(n_regimes, p, k)`` coefficient array, so every cross product, residual
covariance and first-stage projection of SUR and 3SLS is ``p x p`` algebra.
Regimes are implicit: the regime design :math:`X^{(R)}` of spreg (one copy of
the columns per regime, zero outside it) is never formed on the device; its
cross products are sums of the Gram matrices of the rows of each regime.
"""

from __future__ import annotations

import numpy as np
import numpy.linalg as la
import pandas as pd
import scipy.sparse as sp
import torch

from ._config import as_cpu64, resolve_device_dtype, to_device
from .ols import _colsum, _cross

__all__ = [
    "check_k",
    "filter_dict",
    "sur_corr",
    "sur_crossprod",
    "sur_dict2mat",
    "sur_dictxy",
    "sur_dictZ",
    "sur_est",
    "sur_mat2dict",
    "sur_predict",
    "sur_resids",
]

# elements per streamed row block (32 MB in float64)
_CHUNK = 1 << 22
_CONST = "Constant"


# ---------------------------------------------------------------------------
# data set to dictionaries


def _column(db, name) -> np.ndarray:
    """One variable of a DataFrame or a libpysal data object, as a 1-D array."""
    try:
        col = db[name]
    except (KeyError, TypeError, IndexError, AttributeError):
        col = db.by_col(name)
    return np.asarray(col)


def _columns(db, names) -> np.ndarray:
    """``(n, len(names))`` float64 array of the variables ``names``."""
    return np.column_stack([_column(db, nm) for nm in names]).astype(np.float64)


def _ids(ids) -> list:
    return [ids] if isinstance(ids, str) else list(ids)


def _panel(db, space_id, time_id):
    """Map a long (plm) panel to ``(space position, sorted times, time index)``.

    The spatial units keep their order of first appearance, as in spreg.
    """
    if not time_id:
        raise ValueError("Error: time id must be specified")
    if not space_id:
        raise ValueError("Error: space id must be specified")
    ss = _column(db, _ids(space_id)[0])
    tt = _column(db, _ids(time_id)[0])
    skeys = pd.unique(ss)
    times = sorted(set(tt.tolist()))
    spos = pd.Index(skeys).get_indexer(ss)
    tpos = pd.Index(times).get_indexer(tt)
    n = len(skeys)
    seen = np.zeros((len(times), n), dtype=bool)
    seen[tpos, spos] = True
    if not seen.all() or len(ss) != n * len(times):
        raise ValueError(
            "the panel must be balanced: one observation per spatial unit and period"
        )
    return spos, times, tpos, n


def _unstack(values, spos, tpos, n, n_t) -> dict:
    """Split long rows into one ``(n, k)`` block per period (rows by space)."""
    out = {}
    for r in range(n_t):
        rows = tpos == r
        block = np.empty((n, values.shape[1]))
        block[spos[rows]] = values[rows]
        out[r] = block
    return out


def sur_dictxy(db, y_vars, x_vars, space_id=None, time_id=None):
    """Stack ``X`` and ``y`` and the variable names as dictionaries by equation.

    Parameters
    ----------
    db : pandas.DataFrame or libpysal data object
        Data set (``db[name]`` or ``db.by_col(name)``).
    y_vars : list of str
        One dependent variable per equation (spreg format), or a single name
        for a long panel (splm format, with ``space_id`` and ``time_id``).
    x_vars : list of list of str
        Explanatory variables per equation (one list in the splm format).
    space_id, time_id : str or list of str, optional
        Spatial unit and period variables of the splm format.

    Returns
    -------
    bigy, bigX, bigy_vars, bigX_vars : dict
        ``bigy[r]`` of shape (n, 1), ``bigX[r]`` with a leading constant
        (named ``Constant_<r+1>``, or ``Constant_<period>`` in the splm
        format), and the names by equation.

    Raises
    ------
    ValueError
        If the variable lists do not match, or the splm panel lacks ids or is
        unbalanced.

    Notes
    -----
    spreg's splm branch uses ``dict.has_key`` (Python 2) and cannot run; this
    one returns what it was written to return.
    """
    if len(y_vars) > 1:  # spreg format
        n_eq = len(y_vars)
        if len(x_vars) != n_eq:
            raise ValueError("Error: mismatch variable lists")
        y = _columns(db, y_vars)
        n = y.shape[0]
        bigy = {r: y[:, r : r + 1].copy() for r in range(n_eq)}
        bigy_vars = {r: y_vars[r] for r in range(n_eq)}
        bigX, bigX_vars = {}, {}
        for r in range(n_eq):
            bigX[r] = np.hstack((np.ones((n, 1)), _columns(db, x_vars[r])))
            bigX_vars[r] = [f"{_CONST}_{r + 1}", *x_vars[r]]
        return bigy, bigX, bigy_vars, bigX_vars
    if len(y_vars) == 1:  # splm format
        spos, times, tpos, n = _panel(db, space_id, time_id)
        y = _columns(db, y_vars)
        x = _columns(db, x_vars[0])
        xc = np.hstack((np.ones((x.shape[0], 1)), x))
        tstr = [str(t) for t in times]
        bigy = _unstack(y, spos, tpos, n, len(times))
        bigX = _unstack(xc, spos, tpos, n, len(times))
        names = [_CONST, *x_vars[0]]
        bigy_vars = {r: f"{y_vars[0]}_{t}" for r, t in enumerate(tstr)}
        bigX_vars = {r: [f"{v}_{t}" for v in names] for r, t in enumerate(tstr)}
        return bigy, bigX, bigy_vars, bigX_vars
    raise ValueError("y_vars must name at least one variable")


def sur_dictZ(db, z_vars, form="spreg", const=False, space_id=None, time_id=None):  # noqa: N802
    """Stack variables (endogenous or instruments) as dictionaries by equation.

    Parameters
    ----------
    db : pandas.DataFrame or libpysal data object
        Data set.
    z_vars : list of list of str
        Variables per equation (one list in the plm format).
    form : {"spreg", "plm"}
        Cross-sectional format, or a long panel with ``space_id`` and
        ``time_id``.
    const : bool
        Prepend a constant (``Constant_<r+1>``, or ``Constant_<period>``).
    space_id, time_id : str or list of str, optional
        Spatial unit and period variables of the plm format.

    Returns
    -------
    bigZ, bigZ_names : dict
        Arrays and names by equation.

    Raises
    ------
    KeyError
        For an unknown ``form`` (as spreg).
    """
    if form == "spreg":
        bigZ, bigZ_names = {}, {}
        for r, names in enumerate(z_vars):
            z = _columns(db, names)
            names = list(names)
            if const:
                z = np.hstack((np.ones((z.shape[0], 1)), z))
                names.insert(0, f"{_CONST}_{r + 1}")
            bigZ[r], bigZ_names[r] = z, names
        return bigZ, bigZ_names
    if form == "plm":
        spos, times, tpos, n = _panel(db, space_id, time_id)
        z = _columns(db, z_vars[0])
        names = list(z_vars[0])
        if const:
            z = np.hstack((np.ones((z.shape[0], 1)), z))
            names.insert(0, _CONST)
        tstr = [str(int(t)) for t in times]
        bigZ = _unstack(z, spos, tpos, n, len(times))
        return bigZ, {r: [f"{v}_{t}" for v in names] for r, t in enumerate(tstr)}
    raise KeyError(
        "Invalid format used for data set. form must be either "
        f" 'spreg' or 'plm', and {form} was provided."
    )


# ---------------------------------------------------------------------------
# dictionaries and matrices


def sur_mat2dict(mat, ndim):
    """Split the rows of a matrix into a dictionary by equation.

    Parameters
    ----------
    mat : ndarray
        Vector or matrix to split by rows.
    ndim : ndarray, shape (n_eq, 1)
        Number of rows for each equation.

    Returns
    -------
    dict
        ``{r: mat[rows of equation r]}``.
    """
    ends = np.cumsum(np.asarray(ndim).ravel())
    starts = np.concatenate([[0], ends[:-1]])
    return {r: mat[s:e, :] for r, (s, e) in enumerate(zip(starts, ends, strict=True))}


def sur_dict2mat(dicts):
    """Stack the arrays of a dictionary (keys ``0 .. n-1``) vertically."""
    return np.vstack([dicts[t] for t in range(len(dicts))])


def sur_corr(sig):
    """Correlation matrix of the cross-equation covariance ``sig``."""
    s = np.sqrt(sig.diagonal()).reshape(-1, 1)
    return sig / (s @ s.T)


def check_k(bigK):  # noqa: N803
    """True when every equation has the same number of variables.

    Parameters
    ----------
    bigK : ndarray, shape (n_eq, 1)
        Number of variables by equation.
    """
    kk = np.asarray(bigK).flatten()
    return bool(np.all(kk == kk[0]))


def sur_resids(bigy, bigX, beta):
    """``(n, n_eq)`` residuals ``y_r - X_r b_r`` (dense or sparse ``X_r``)."""
    return np.hstack([bigy[r] - bigX[r] @ beta[r] for r in range(len(bigy))])


def sur_predict(bigy, bigX, beta):
    """``(n, n_eq)`` predicted values ``X_r b_r``."""
    return np.hstack([np.asarray(bigX[r] @ beta[r]) for r in range(len(bigy))])


def filter_dict(lam, bigZ, bigZlag):  # noqa: N803
    """Spatially filtered variables ``Z_r - lam_r W Z_r`` by equation.

    Parameters
    ----------
    lam : ndarray, shape (n_eq, 1)
        Spatial autoregressive parameters.
    bigZ, bigZlag : dict
        Variables and their spatial lags by equation.
    """
    n_eq = lam.shape[0]
    if not (len(bigZ) == n_eq and len(bigZlag) == n_eq):
        raise ValueError("Error: incompatible dimensions")
    return {r: bigZ[r] - lam[r][0] * bigZlag[r] for r in range(n_eq)}


def _sur_est(bigXX, bigXy, sig, bigK):  # noqa: N803
    """spreg's FGLS step for a given cross-equation covariance ``sig``."""
    n_eq = sig.shape[0]
    sigi = la.inv(sig)
    xsigx = np.vstack(
        [np.hstack([bigXX[(r, t)] * sigi[r, t] for t in range(n_eq)]) for r in range(n_eq)]
    )
    xsigy = np.vstack(
        [sum(sigi[r, t] * bigXy[(r, t)] for t in range(n_eq)) for r in range(n_eq)]
    )
    varb = la.inv(xsigx)
    return sur_mat2dict(varb @ xsigy, bigK), varb


def sur_est(bigXX, bigXy, bigE, bigK):  # noqa: N803
    """FGLS coefficients for SUR and 3SLS given residuals (spreg's ``sur_est``).

    Parameters
    ----------
    bigXX, bigXy : dict
        Cross products :math:`X_r'X_t` and :math:`X_r'y_t` keyed by ``(r, t)``
        (:func:`sur_crossprod`).
    bigE : ndarray, shape (n, n_eq)
        Residuals that give :math:`\\Sigma = E'E / n`.
    bigK : ndarray, shape (n_eq, 1)
        Number of variables by equation.

    Returns
    -------
    bSUR : dict
        Coefficients by equation.
    varb : ndarray
        :math:`[X'(\\Sigma^{-1} \\otimes I)X]^{-1}`.
    sig : ndarray, shape (n_eq, n_eq)
        :math:`\\Sigma`.
    """
    sig = bigE.T @ bigE / bigE.shape[0]
    bSUR, varb = _sur_est(bigXX, bigXy, sig, bigK)
    return bSUR, varb, sig


def sur_crossprod(bigZ, bigy, *, device=None, dtype=None):  # noqa: N803
    """Every :math:`Z_r'Z_s` and :math:`Z_r'y_s` from one Gram matrix.

    Parameters
    ----------
    bigZ : dict
        Explanatory variables by equation (arrays, tensors or SciPy sparse).
    bigy : dict
        Dependent variable by equation.
    device, dtype
        Device and floating dtype of the streamed Gram matrix (CPU float64 by
        default; float32 on MPS).

    Returns
    -------
    bigZZ, bigZy : dict
        Keyed by ``(r, s)``; float64 arrays.

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> bigZ = {r: rng.normal(size=(50, 2)) for r in range(2)}
    >>> bigy = {r: rng.normal(size=(50, 1)) for r in range(2)}
    >>> ZZ, Zy = sur_crossprod(bigZ, bigy)
    >>> bool(np.allclose(ZZ[(0, 1)], bigZ[0].T @ bigZ[1]))
    True
    """
    device, dtype = resolve_device_dtype(device, dtype)
    n_eq = len(bigy)
    st = _Stack(device, dtype)
    iz = [st.add(bigZ[r]) for r in range(n_eq)]
    iy = [st.add(bigy[r]) for r in range(n_eq)]
    st.finish()
    tz = [st.design([i]) for i in iz]
    ty = [st.design([i]) for i in iy]
    bigZZ = {(r, s): st.cross(tz[r], tz[s]) for r in range(n_eq) for s in range(n_eq)}
    bigZy = {(r, s): st.cross(tz[r], ty[s]) for r in range(n_eq) for s in range(n_eq)}
    return bigZZ, bigZy


# ---------------------------------------------------------------------------
# the streamed stack behind SUR and 3SLS


def _rows(n: int, p: int):
    step = max(1, _CHUNK // max(p, 1))
    return [slice(i, min(i + step, n)) for i in range(0, n, step)]


def _as_2d(a, name: str):
    """A 2-D float64 array, a SciPy sparse matrix densified, or a 2-D tensor."""
    if isinstance(a, torch.Tensor):
        t = a.detach()
        return t.reshape(-1, 1) if t.ndim == 1 else t
    if sp.issparse(a):
        a = a.toarray()
    arr = np.asarray(a, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 1-D or 2-D")
    return arr


def _to_tensor(a, device, dtype) -> torch.Tensor:
    if not isinstance(a, torch.Tensor):
        if not a.flags.writeable:
            a = a.copy()
        a = torch.from_numpy(a)
    return to_device(a, device, dtype)


def _moments(block, n: int, p: int):
    """``(G, C, mean)`` of the ``n x p`` matrix ``block(rows)``, streamed.

    Each row block is shifted by the mean of the first block (a column that is
    constant there by its value) before its products are formed on the device;
    the sums are accumulated in float64 on the CPU (in sub-blocks in float32),
    so float32 stays accurate. ``G`` is the uncentred Gram matrix, ``C`` the
    centred one, so that ``G = C + n mean mean'``.
    """
    S, s = np.zeros((p, p)), np.zeros(p)
    shift = None
    for r in _rows(n, p):
        B = block(r)
        if shift is None:
            const = B.amin(0) == B.amax(0)
            shift = torch.where(const, B[0], B.mean(0))
        D = B - shift
        S += _cross(D, D)
        s += _colsum(D)
    mean = as_cpu64(shift) + s / n
    C = S - np.outer(s, s) / n
    C = 0.5 * (C + C.T)
    return C + n * np.outer(mean, mean), C, mean


class _Stack:
    """Distinct data columns of a system of equations, on the device.

    Columns are registered with :meth:`add`; :meth:`finish` concatenates them
    into ``A`` (``n x p``) and accumulates the Gram matrix of each regime's
    rows. A design is a coefficient array ``T`` of shape ``(nr, p, k)``: in
    regime ``j`` the design's rows are ``A[rows_j] @ T[j]``.

    Parameters
    ----------
    device, dtype
        Device and floating dtype of ``A``.
    regimes : ndarray of int, shape (n,), optional
        Regime index (``0 .. nr - 1``) of each observation.
    nr : int
        Number of regimes (1 without regimes).
    """

    def __init__(self, device, dtype, regimes=None, nr: int = 1):
        self.device, self.dtype = device, dtype
        self.parts: list = []
        self.p = 0
        self.nr = nr
        self.regimes = regimes

    def add(self, a, name: str = "data") -> np.ndarray:
        """Register the columns of ``a``; return their indices in ``A``."""
        a = _as_2d(a, name)
        if self.parts and a.shape[0] != self.parts[0].shape[0]:
            raise ValueError(
                f"{name} has {a.shape[0]} rows; expected {self.parts[0].shape[0]}"
            )
        self.parts.append(a)
        idx = np.arange(self.p, self.p + a.shape[1])
        self.p += a.shape[1]
        return idx

    def finish(self) -> None:
        """Form ``A`` on the device and the per-regime moments."""
        dev, dt = self.device, self.dtype
        with torch.no_grad():
            self.A = A = torch.cat([_to_tensor(a, dev, dt) for a in self.parts], dim=1)
            self.parts = []
            self.n = n = A.shape[0]
            if self.regimes is None:
                self.rows = [None]
                self.reg_t = None
                stats = [_moments(lambda r: A[r], n, self.p)]
            else:
                reg = torch.as_tensor(np.asarray(self.regimes, dtype=np.int64))
                self.reg_t = reg.to(dev)
                self.rows = [
                    torch.nonzero(reg == j).flatten().to(dev) for j in range(self.nr)
                ]
                stats = [
                    _moments(lambda r, ix=ix: A.index_select(0, ix[r]), ix.numel(), self.p)
                    for ix in self.rows
                ]
            if not all(np.isfinite(np.diag(g)).all() for g, _, _ in stats):
                raise ValueError("the data contain non-finite values")
            self.G = np.stack([g for g, _, _ in stats])
            self.C = np.stack([c for _, c, _ in stats])
            self.mean = np.stack([m for _, _, m in stats])
            self.count = np.array(
                [n] if self.regimes is None else [ix.numel() for ix in self.rows],
                dtype=np.float64,
            )
            self.shift = self.mean[0] if self.nr == 1 else self.mean.mean(0)

    def design(self, parts, regimized: bool = False) -> np.ndarray:
        """Selection ``T`` of the columns ``parts`` (list of index arrays).

        With ``regimized``, every column is repeated per regime and zero
        outside it, ordered as spreg's ``sphstack`` of the regime designs of
        the parts: ``[part1 r1, part1 r2, ..., part2 r1, ...]``.
        """
        nr = self.nr
        k = sum(len(ix) for ix in parts)
        if not regimized or nr == 1:
            T = np.zeros((nr, self.p, k))
            cols = np.concatenate(parts)
            T[:, cols, np.arange(k)] = 1.0
            return T
        T = np.zeros((nr, self.p, k * nr))
        col = 0
        for ix in parts:
            for j in range(nr):
                T[j, ix, np.arange(col, col + len(ix))] = 1.0
                col += len(ix)
        return T

    def cross(self, Ta: np.ndarray, Tb: np.ndarray) -> np.ndarray:
        """:math:`Z_a'Z_b = \\sum_j T_a[j]' G_j T_b[j]`."""
        return np.einsum("jpa,jpq,jqb->ab", Ta, self.G, Tb)

    def rcross(self, Ca: np.ndarray, Cb: np.ndarray) -> np.ndarray:
        """Cross products of residual-type combinations (centred moments).

        :math:`\\sum_j C_a[j]' C_j C_b[j] + n_j \\bar a_j' \\bar b_j`, with
        the means :math:`\\bar a_j = m_j' C_a[j]`; the centred form keeps
        :math:`E'E` free of the cancellation in :math:`y'y - b'X'y`.
        """
        centred = np.einsum("jpa,jpq,jqb->ab", Ca, self.C, Cb)
        ma = np.einsum("jp,jpa->ja", self.mean, Ca)
        mb = np.einsum("jp,jpb->jb", self.mean, Cb)
        return centred + np.einsum("j,ja,jb->ab", self.count, ma, mb)

    def apply(self, coef: np.ndarray) -> torch.Tensor:
        """``A[i] @ coef[regime(i)]`` for every row, shape ``(n, q)``, on the device.

        The rows are shifted by ``shift`` (the column means) before the product
        and ``shift @ coef`` is added in float64, which keeps float32 residuals
        accurate when the columns have large means.
        """
        nr, _, q = coef.shape
        dev, dt = self.device, self.dtype
        delta = np.einsum("p,jpq->jq", self.shift, coef)
        shift = to_device(torch.from_numpy(self.shift), dev, dt)
        cat = to_device(torch.from_numpy(np.concatenate(list(coef), axis=1)), dev, dt)
        delta_t = to_device(torch.from_numpy(delta), dev, dt)
        out = torch.empty((self.n, q), device=dev, dtype=dt)
        with torch.no_grad():
            for r in _rows(self.n, self.p + nr * q):
                prod = (self.A[r] - shift) @ cat
                if nr == 1:
                    out[r] = prod + delta_t[0]
                else:
                    reg = self.reg_t[r]
                    ar = torch.arange(prod.shape[0], device=dev)
                    out[r] = prod.view(-1, nr, q)[ar, reg] + delta_t[reg]
        return out

    def cross_with(self, T: np.ndarray, B: torch.Tensor) -> np.ndarray:
        """:math:`Z'B` for a design ``T`` and an ``n x q`` device tensor ``B``."""
        q = B.shape[1]
        p = self.p
        with torch.no_grad():
            if self.reg_t is None:
                blocks = [lambda r: torch.cat([self.A[r], B[r]], dim=1)]
                counts = [self.n]
            else:
                blocks = [
                    lambda r, ix=ix: torch.cat(
                        [self.A.index_select(0, ix[r]), B.index_select(0, ix[r])], dim=1
                    )
                    for ix in self.rows
                ]
                counts = [ix.numel() for ix in self.rows]
            out = np.zeros((T.shape[2], q))
            for j, (block, nj) in enumerate(zip(blocks, counts, strict=True)):
                G = _moments(block, nj, p + q)[0]
                out += T[j].T @ G[:p, p:]
        return out

    def column(self, ix) -> torch.Tensor:
        """Columns ``ix`` of ``A`` (a view on the device)."""
        return self.A[:, int(ix[0]) : int(ix[-1]) + 1]


def regime_index(regimes, regimes_set) -> np.ndarray:
    """Position of each observation's regime in ``regimes_set``."""
    lookup = {r: j for j, r in enumerate(regimes_set)}
    return np.fromiter((lookup[r] for r in regimes), dtype=np.int64, count=len(regimes))


def regime_csr(x, reg: np.ndarray, nr: int) -> sp.csr_array:
    """spreg's regime design of ``x`` (``regimes.x2xsp``) as a CSR array.

    Columns ``[x_1 r_1, ..., x_k r_1, x_1 r_2, ...]``; one stored entry per
    element of ``x``, so ``O(n k)`` memory.
    """
    x = np.asarray(x, dtype=np.float64)
    n, k = x.shape
    indices = (reg[:, None] * k + np.arange(k)).ravel()
    indptr = np.arange(n + 1) * k
    return sp.csr_array((x.ravel(), indices, indptr), shape=(n, k * nr))
