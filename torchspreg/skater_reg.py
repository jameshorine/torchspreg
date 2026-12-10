r"""Endogenous spatial regimes (``spreg.skater_reg``).

SKATER with a regression objective (Anselin & Amaral 2024): the minimum
spanning tree of ``W``, weighted by attribute dissimilarities, is cut one edge
at a time where the sum of squared residuals (SSR) of the regressions in the
resulting regions falls most.

====================================  ==========================================
spreg                                 torchspreg
====================================  ==========================================
dense ``n x n`` dissimilarities       on the ``W`` edges only (``O(nnz)``)
MST (``scipy.sparse.csgraph``)        the same, on the CPU
one regression per candidate cut      every cut of a tree at once: prefix sums of
                                      ``z z'`` over its DFS order (device), SSR
                                      from batched ``k x k`` solves (float64)
copy of the MST per candidate         one pass over the tree that was cut
====================================  ==========================================

A cut of tree edge ``(v, parent(v))`` splits off the subtree of ``v``, a
contiguous range of the depth-first order, so its cross products are a
difference of two prefix sums; the rest of the tree is the complement. Each
step re-scores only the two new trees.
"""

from __future__ import annotations

import copy
import itertools
import time
import warnings
from collections import namedtuple

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import torch
from libpysal import weights as lps_weights
from scipy.optimize import OptimizeWarning
from scipy.sparse import csgraph as cg

from . import _spreg_compat as C  # noqa: N812
from . import regimes as R  # noqa: N812
from ._attrdoc import attributes
from ._config import as_cpu64, resolve_device_dtype
from .ols_regimes import OLS_Regimes
from .operators import SparseWeights, WeightsOperator, _to_csr, spreg_matmat
from .twosls_regimes import TSLS_Regimes
from .twosls_sp_regimes import GM_Lag_Regimes

__all__ = [
    "GM_Lag_Endog_Regimes",
    "OLS_Endog_Regimes",
    "Skater_reg",
    "TSLS_Endog_Regimes",
    "deletion",
    "optim_k",
]

#: spreg helpers this module reimplements: spreg name -> how torchspreg does
#: it. Collected into :data:`torchspreg._spreg_compat.REIMPLEMENTED`.
_REIMPLEMENTED: dict[str, str] = {
    "spreg.skater_reg.Skater_reg.fit (Skater_reg)": (
        "skater_reg.Skater_reg.fit: dissimilarities on the W edges (spreg: "
        "dense n x n euclidean_distances), the MST with scipy.sparse.csgraph, "
        "every cut of a tree scored from prefix sums of z z' over its DFS order; "
        "W is not mutated (spreg sets W.transform = 'b')"
    ),
    "spreg.skater_reg.Skater_reg.score_spreg, score_stats, find_cut (Skater_reg)": (
        "skater_reg._RegScorer: OLS and 2SLS SSR from per-group Grams and "
        "residuals, batched k x k solves for the candidate cuts; statsmodels "
        "is not needed for model_family='statsmodels'"
    ),
    "spreg.utils.optim_k (Skater_reg)": (
        "skater_reg.optim_k: Mojena's rule two, spreg's arithmetic"
    ),
    "spreg.utils.set_endog (GM_Lag_Endog_Regimes)": (
        "skater_reg.Skater_reg._scorer: W y and W x by operators.spreg_matmat"
    ),
}

deletion = namedtuple("deletion", ("in_node", "out_node", "score"))

_KINDS = {
    "OLS": "ols",
    "BaseOLS": "ols",
    "TSLS": "tsls",
    "BaseTSLS": "tsls",
    "GM_Lag": "lag",
    "BaseGM_Lag": "lag",
}
_CHUNK = 1 << 20  # edges per dissimilarity block
_BATCH = 1 << 18  # candidate cuts per batched solve


# ---------------------------------------------------------------------------
# weights and the spanning forest
# ---------------------------------------------------------------------------
def _pattern(W) -> sp.csr_array:
    """Binary CSR pattern of ``W`` without its diagonal (spreg's ``"b"``)."""
    csr = W.to_scipy() if isinstance(W, WeightsOperator) else _to_csr(W)
    coo = sp.coo_array(csr)
    off = coo.row != coo.col
    out = sp.csr_array(
        (np.ones(int(off.sum())), (coo.row[off], coo.col[off])), shape=csr.shape
    )
    out.sum_duplicates()
    out.data[:] = 1.0
    out.sort_indices()
    # scipy < 1.17's minimum_spanning_tree takes int32 indices only (a raster's
    # to_scipy() has int64)
    if max(out.shape[0], out.nnz) < np.iinfo(np.int32).max:
        out.indices = out.indices.astype(np.int32, copy=False)
        out.indptr = out.indptr.astype(np.int32, copy=False)
    return out


def euclidean(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Euclidean distance between paired rows of ``a`` and ``b``."""
    return np.sqrt(((a - b) ** 2).sum(axis=1))


def _edge_graph(pattern: sp.csr_array, data, metric, spreg_compat) -> sp.csr_array:
    """Dissimilarity on each edge of ``pattern``; zeros kept as ``tiny``."""
    out = pattern.copy()
    if data is not None:
        rows = np.repeat(np.arange(pattern.shape[0]), np.diff(pattern.indptr))
        cols = pattern.indices
        d = np.empty(rows.size)
        for s in range(0, rows.size, _CHUNK):
            e = min(s + _CHUNK, rows.size)
            d[s:e] = np.asarray(metric(data[rows[s:e]], data[cols[s:e]])).ravel()
        out.data = d
    if spreg_compat:  # spreg drops zero dissimilarities, disconnecting the graph
        out.eliminate_zeros()
    else:
        out.data[out.data == 0] = np.finfo(np.float64).tiny
    return out


class _Tree:
    """One tree of the forest: nodes in DFS preorder, local parents, sizes."""

    __slots__ = ("best", "epos", "order", "par", "score", "size", "uid")
    _ids = itertools.count()

    def __init__(self, order, par, size, epos):
        self.order, self.par, self.size, self.epos = order, par, size, epos
        self.uid = next(_Tree._ids)
        self.score = None
        self.best = None  # (new score, local position) or False

    def split(self, i: int) -> tuple[_Tree, _Tree]:
        """Cut the edge above local position ``i``: (subtree, rest)."""
        s = int(self.size[i])
        a = _Tree(
            self.order[i : i + s],
            self.par[i : i + s] - i,
            self.size[i : i + s].copy(),
            self.epos[i : i + s].copy(),
        )
        a.par[0], a.epos[0] = -1, -1
        keep = np.r_[0:i, i + s : self.order.size]
        size = self.size[keep].copy()
        pos = np.arange(i)
        size[:i][pos + self.size[:i] > i] -= s  # ancestors of the subtree
        par = self.par[keep].copy()
        par[par >= i] -= s
        return a, _Tree(self.order[keep], par, size, self.epos[keep].copy())


def _forest(n: int, er: np.ndarray, ec: np.ndarray) -> list[_Tree]:
    """Trees of the forest with edges ``(er, ec)``, rooted at their first node."""
    sym = sp.csr_array((np.ones(er.size), (er, ec)), shape=(n, n))
    sym = sym + sym.T
    _, labels = cg.connected_components(sym, directed=False)
    roots = np.unique(labels, return_index=True)[1]
    # one DFS from a virtual root linked to every tree's root
    r2 = np.r_[er, np.full(roots.size, n)]
    c2 = np.r_[ec, roots]
    g = sp.csr_array((np.ones(r2.size), (r2, c2)), shape=(n + 1, n + 1))
    order, pred = cg.depth_first_order(g, n, directed=False, return_predecessors=True)
    order = order[1:].astype(np.int64)
    pred = pred.astype(np.int64)
    pred[pred == n] = -1
    pos = np.empty(n, dtype=np.int64)
    pos[order] = np.arange(n)
    size = [1] * n  # subtree sizes, children before parents
    plist = pred.tolist()
    for v in order[::-1].tolist():
        p = plist[v]
        if p >= 0:
            size[p] += size[v]
    size = np.asarray(size, dtype=np.int64)[order]
    pnode = pred[order]
    par = np.where(pnode >= 0, pos[np.maximum(pnode, 0)], -1)
    # MST edge (by position in MSF.nonzero()) between each node and its parent
    keys = np.minimum(er, ec).astype(np.int64) * n + np.maximum(er, ec)
    srt = np.argsort(keys)
    q = np.minimum(order, pnode) * n + np.maximum(order, pnode)
    epos = np.where(
        pnode >= 0, srt[np.searchsorted(keys[srt], np.where(pnode >= 0, q, 0))], -1
    )
    starts = np.flatnonzero(par < 0)
    bounds = np.r_[starts, n]
    return [
        _Tree(
            order[s:e], np.where(par[s:e] >= 0, par[s:e] - s, -1), size[s:e], epos[s:e]
        )
        for s, e in zip(bounds[:-1], bounds[1:], strict=True)
    ]


# ---------------------------------------------------------------------------
# scores
# ---------------------------------------------------------------------------
def _psd_solve(G: np.ndarray, g: np.ndarray) -> np.ndarray:
    """``G^-1 g`` for a small PSD ``G`` (least squares when singular)."""
    try:
        return sla.cho_solve(sla.cho_factor(G), g)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(G, g, rcond=None)[0]


def _psd_inv(A: torch.Tensor) -> torch.Tensor:
    """Batched inverse of PSD matrices, pseudo-inverse where singular."""
    L, info = torch.linalg.cholesky_ex(A)
    out = torch.cholesky_inverse(L)
    bad = info != 0
    if bad.any():
        out[bad] = torch.linalg.pinv(A[bad], hermitian=True, rtol=1e-12)
    return out


def _wx(op: WeightsOperator, X: np.ndarray) -> np.ndarray:
    """``W X`` as float64 NumPy (SciPy's kernel for CPU float64 weights)."""
    t = torch.from_numpy(np.ascontiguousarray(X))
    if op.device.type != "cpu" or op.dtype != torch.float64:
        t = t.to(op.dtype).to(op.device)
    return as_cpu64(spreg_matmat(op, t))


class _RegScorer:
    """SSR of OLS or 2SLS (with a constant) on groups of observations.

    Columns ``[x, yend, q, y]`` are standardized once; SSR is invariant to
    that, up to the factor ``sd(y)^2``.
    """

    lag = False

    def __init__(self, kind, y, x, yend, q, device, dtype):
        self.kind = kind
        y = np.asarray(y, dtype=np.float64).reshape(-1, 1)
        n = y.shape[0]
        x, yend, q = (
            np.zeros((n, 0)) if a is None else np.asarray(a, np.float64).reshape(n, -1)
            for a in (x, yend, q)
        )
        if kind == "ols":
            yend, q = np.zeros((n, 0)), np.zeros((n, 0))
        self.kx, self.ke, self.kq = x.shape[1], yend.shape[1], q.shape[1]
        V = np.hstack([x, yend, q, y])
        mean = V.mean(axis=0)
        sd = V.std(axis=0)
        sd[sd == 0] = 1.0
        self.sy2 = float(sd[-1]) ** 2
        self.r = V.shape[1]
        self.device, self.dtype = device, dtype
        self.V = torch.from_numpy((V - mean) / sd).to(dtype).to(device)
        self.iu = torch.triu_indices(self.r, self.r)
        kx, ke, kq = self.kx, self.ke, self.kq
        self.Z = list(range(kx + ke))
        self.H = list(range(kx)) + list(range(kx + ke, kx + ke + kq))

    # -- exact SSR of one group ---------------------------------------------------
    def exact(self, nodes: np.ndarray) -> float:
        """SSR of the regression on ``nodes``: Grams, then residuals."""
        idx = torch.from_numpy(np.asarray(nodes, dtype=np.int64)).to(self.device)
        V = self.V[idx]
        X1 = torch.cat([torch.ones_like(V[:, :1]), V[:, :-1]], dim=1)
        G = as_cpu64(X1.T @ X1)
        g = as_cpu64(X1.T @ V[:, -1:])
        if self.kind == "ols":
            b = _psd_solve(G, g)
            cols = list(range(1 + self.kx))
        else:
            Z = [0, *[1 + j for j in self.Z]]
            H = [0, *[1 + j for j in self.H]]
            PHZ = _psd_solve(G[np.ix_(H, H)], G[np.ix_(H, Z)])
            PHy = _psd_solve(G[np.ix_(H, H)], g[H])
            b = _psd_solve(G[np.ix_(H, Z)].T @ PHZ, G[np.ix_(H, Z)].T @ PHy)
            cols = Z
        bt = torch.from_numpy(b).to(self.dtype).to(self.device)
        u = V[:, -1:] - X1[:, cols] @ bt
        return float(as_cpu64((u * u).sum())) * self.sy2

    # -- every cut of one tree ------------------------------------------------------
    def cuts(self, tree: _Tree, cand: np.ndarray) -> np.ndarray:
        """``SSR(subtree) + SSR(rest)`` for the cuts above local positions ``cand``."""
        m = tree.order.size
        idx = torch.from_numpy(tree.order).to(self.device)
        V = self.V[idx]
        contrib = torch.cat([V, V[:, self.iu[0]] * V[:, self.iu[1]]], dim=1)
        cbar = contrib.mean(dim=0)
        P = torch.zeros(m + 1, contrib.shape[1], dtype=self.dtype, device=self.device)
        P[1:] = torch.cumsum(contrib - cbar, dim=0)
        cbar64 = as_cpu64(cbar)
        out = np.empty(cand.size)
        for s in range(0, cand.size, _BATCH):
            c = cand[s : s + _BATCH]
            na = tree.size[c]
            a0 = torch.from_numpy(c).to(self.device)
            a1 = torch.from_numpy(c + na).to(self.device)
            Sa = as_cpu64(P[a1] - P[a0]) + na[:, None] * cbar64
            Sb = as_cpu64((P[m] - P[a1]) + (P[a0] - P[0])) + (m - na)[:, None] * cbar64
            out[s : s + c.size] = self._gram_ssr(Sa, na) + self._gram_ssr(Sb, m - na)
        return out

    def _gram_ssr(self, S: np.ndarray, cnt: np.ndarray) -> np.ndarray:
        """SSR from sums ``[sum z, upper(sum z z')]`` of each group."""
        r = self.r
        S = torch.from_numpy(S)
        s1 = S[:, :r]
        M = torch.zeros(S.shape[0], r, r, dtype=torch.float64)
        M[:, self.iu[0], self.iu[1]] = S[:, r:]
        M = M + M.triu(1).transpose(1, 2)
        cnt_t = torch.from_numpy(np.asarray(cnt, dtype=np.float64))
        Cm = M - s1[:, :, None] * s1[:, None, :] / cnt_t[:, None, None]
        y = r - 1
        if self.kind == "ols":
            k = self.kx
            Cxx, Cxy, Cyy = Cm[:, :k, :k], Cm[:, :k, y], Cm[:, y, y]
            if k == 0:
                ssr = Cyy
            else:
                ssr = Cyy - torch.einsum("bi,bij,bj->b", Cxy, _psd_inv(Cxx), Cxy)
        else:
            Z, H = self.Z, self.H
            HH = Cm[:, H][:, :, H]
            HZ = Cm[:, H][:, :, Z]
            Hy = Cm[:, H, y]
            P = _psd_inv(HH)
            Mz = HZ.transpose(1, 2) @ P @ HZ
            g = (HZ.transpose(1, 2) @ P @ Hy[:, :, None])[..., 0]
            b = (_psd_inv(Mz) @ g[:, :, None])[..., 0]
            ZZ = Cm[:, Z][:, :, Z]
            ssr = (
                Cm[:, y, y]
                - 2 * (b * Cm[:, Z, y]).sum(-1)
                + torch.einsum("bi,bij,bj->b", b, ZZ, b)
            )
        return ssr.clamp_min(0).numpy() * self.sy2


class _CenterScorer:
    """spreg's attribute score without regression: ``reduction`` of distances
    to the ``center`` of each region (one pass per candidate cut)."""

    lag = False

    def __init__(self, data, metric, reduction, center):
        self.data = np.asarray(data)
        self.metric, self.reduction, self.center = metric, reduction, center

    def exact(self, nodes) -> float:
        X = self.data[np.asarray(nodes)]
        c = np.asarray(self.center(X, axis=0)).reshape(1, -1)
        return self.reduction(self.metric(X, np.broadcast_to(c, X.shape)))

    def cuts(self, tree: _Tree, cand: np.ndarray) -> np.ndarray:
        out = np.empty(cand.size)
        for j, i in enumerate(cand.tolist()):
            s = int(tree.size[i])
            a = tree.order[i : i + s]
            b = np.r_[tree.order[:i], tree.order[i + s :]]
            out[j] = np.asarray(self.reduction([self.exact(a), self.exact(b)])).item()
        return out


# ---------------------------------------------------------------------------
# Skater_reg
# ---------------------------------------------------------------------------
class Skater_reg:  # noqa: N801 (spreg's name)
    """Spatially constrained clustering with a regression objective.

    SKATER (Assuncao et al. 2006) on the minimum spanning tree of ``W``, with
    the SSR of a regression per region as the objective (Anselin & Amaral
    2024; ``spreg.skater_reg.Skater_reg``).

    Parameters
    ----------
    dissimilarity : callable, optional
        ``f(a, b)`` returning the dissimilarity of paired rows of two
        ``(m, p)`` arrays. Defaults to the Euclidean distance. spreg calls its
        metric on all ``n x n`` pairs; here it runs on the ``W`` edges only.
    affinity : callable, optional
        Paired affinity in ``(0, 1]``, used as ``-log(affinity)``; overrides
        ``dissimilarity``.
    reduction : callable
        Combines distances to the center within a region, and region scores
        (only without ``data_reg``).
    center : callable
        Center of a region, ``center(X, axis=0)`` (only without ``data_reg``).

    Attributes
    ----------
    current_labels_ : ndarray of int32, shape (n,)
        Region of each observation. Only after :meth:`fit`.
    minimum_spanning_forest_ : scipy.sparse.csr_array
        The forest after the cuts. Only after :meth:`fit`.
    _trace : list of (labels, deletion)
        With ``trace``: the labels and ``deletion(in_node, out_node, score)``
        after each cut, after spreg's initial ``([], deletion(nan, nan, inf))``.

    Notes
    -----
    Differences from spreg (``spreg_compat=True`` in :meth:`fit` reproduces
    them):

    * spreg sets the caller's ``W.transform`` to ``"b"``; here ``W`` is only
      read. Through that, spreg's lag model (``data_reg["w"]`` the same
      object as ``W``) uses binary weights; here the weights as given.
    * spreg's lag model instruments with ``W x[:, 1:]``, dropping the first
      regressor; here ``W x``.
    * Edges with zero dissimilarity (duplicate attributes) stay in the graph;
      spreg drops them, which can split it into islands.
    * With islands, spreg keeps the SSR of the last cut's two regions only:
      cuts in other trees are ranked by their new SSR alone (so it keeps
      cutting the last-cut tree), and the reported score is partial. Here
      every cut maximizes the fall of the total SSR, which is the score.
    * When no cut meets the quorum, the labels are kept; spreg sets them to
      ``None``.

    The scoring covers spreg's ``OLS``, ``TSLS`` and ``GM_Lag`` (by class
    name, spreg's or torchspreg's, or as a string) and statsmodels' ``OLS``
    (``model_family="statsmodels"``, without importing statsmodels). Other
    keys of ``data_reg`` do not change the residuals and are ignored.

    Examples
    --------
    >>> import geopandas as gpd, libpysal, numpy as np
    >>> from libpysal.graph import Graph
    >>> from torchspreg import Skater_reg
    >>> gdf = gpd.read_file(libpysal.examples.get_path("columbus.shp"))
    >>> w = Graph.build_contiguity(gdf, rook=False)
    >>> y, x = gdf[["HOVAL"]].to_numpy(), gdf[["INC", "CRIME"]].to_numpy()
    >>> x_std = (x - x.mean(axis=0)) / x.std(axis=0)
    >>> res = Skater_reg().fit(3, w, x_std, {"reg": "OLS", "y": y, "x": x},
    ...                        quorum=10)
    >>> np.bincount(res.current_labels_).tolist()
    [29, 10, 10]
    """

    def __init__(
        self, dissimilarity=None, affinity=None, reduction=np.sum, center=np.mean
    ):
        if affinity is not None:

            def metric(a, b):
                return -np.log(affinity(a, b))

        else:
            metric = euclidean if dissimilarity is None else dissimilarity
        self.metric = metric
        self.reduction = reduction
        self.center = center

    def __repr__(self) -> str:
        return (
            f"Skater_reg_object(metric = {self.metric}, reduction = "
            f"{self.reduction}, center = {self.center})"
        )

    # -- setup ---------------------------------------------------------------------
    def _scorer(self, data, data_reg, model_family, W, spreg_compat, device, dtype):
        if model_family not in ("spreg", "statsmodels"):
            raise ValueError("Model family must be either spreg or statsmodels.")
        if data_reg is None:
            return _CenterScorer(data, self.metric, self.reduction, self.center)
        reg = data_reg["reg"]
        name = reg if isinstance(reg, str) else getattr(reg, "__name__", "")
        kind = _KINDS.get(name)
        if model_family == "statsmodels" and kind != "ols":
            kind = None
        if kind is None:
            raise NotImplementedError(
                f"data_reg['reg'] = {name!r} is not supported; use OLS, TSLS or "
                "GM_Lag (spreg) or OLS (statsmodels)."
            )
        if "slx_lags" in data_reg:
            raise NotImplementedError("slx_lags in data_reg is not supported.")
        dev, dt = resolve_device_dtype(device, dtype)
        y, x = data_reg["y"], data_reg["x"]
        yend, q = data_reg.get("yend"), data_reg.get("q")
        if kind == "lag":
            w = data_reg["w"]
            op = SparseWeights(_pattern(w)) if spreg_compat and w is W else R._as_op(w)
            xl = np.asarray(x, dtype=np.float64)
            if spreg_compat:
                xl = xl[:, 1:]
            lags = _wx(op, np.hstack([np.asarray(y, np.float64).reshape(-1, 1), xl]))
            yend, q = lags[:, :1], lags[:, 1:]
        scorer = _RegScorer("ols" if kind == "ols" else "tsls", y, x, yend, q, dev, dt)
        scorer.lag = kind == "lag"
        return scorer

    def _best(self, tree: _Tree, scorer, quorum):
        """Cache the best cut of ``tree``: (new score, local position)."""
        if tree.best is not None:
            return tree.best
        m = tree.order.size
        cand = np.arange(1, m)
        na = tree.size[1:]
        cand = cand[(na >= quorum) & (m - na >= quorum)]
        if cand.size == 0:
            tree.best = False
            return False
        new = scorer.cuts(tree, cand)
        new = np.where(np.isfinite(new), new, np.inf)
        j = np.lexsort((tree.epos[cand], new))[0]  # ties: spreg's edge order
        tree.best = (float(new[j]), int(cand[j])) if np.isfinite(new[j]) else False
        return tree.best

    # -- fit ---------------------------------------------------------------------
    def fit(
        self,
        n_clusters,
        W,
        data=None,
        data_reg=None,
        quorum=-np.inf,
        trace=True,
        islands="increase",
        verbose=False,  # noqa: ARG002 (spreg's)
        model_family="spreg",
        spreg_compat=False,
        device=None,
        dtype=None,
    ):
        """Cut the minimum spanning tree into ``n_clusters`` regions.

        Parameters
        ----------
        n_clusters : int
            Number of regions.
        W : Graph, W, sparse matrix or WeightsOperator
            Contiguity; its non-zero pattern is used (spreg's binary ``W``).
            Not modified.
        data : array, shape (n, p), optional
            Attributes for the dissimilarities (spreg: standardized ``x``).
            Without it every edge weighs one.
        data_reg : dict, optional
            ``{"reg": OLS | TSLS | GM_Lag, "y": (n, 1), "x": (n, k) without
            the constant}``, plus ``"yend"`` and ``"q"`` for TSLS and ``"w"``
            for GM_Lag. Without it, regions are scored on ``data`` with
            ``reduction`` and ``center``.
        quorum : int
            Minimum region size.
        trace : bool
            Keep the labels and score after each cut in ``_trace``.
        islands : {"increase", "ignore"}
            Disconnected parts add to ``n_clusters``, or count towards it.
        verbose : bool or int
            Ignored.
        model_family : {"spreg", "statsmodels"}
            Family of ``data_reg["reg"]``.
        spreg_compat : bool
            Reproduce spreg's defects (see the class Notes).
        device : str or torch.device, optional
            Device of the prefix sums. Defaults to the CPU.
        dtype : torch.dtype, optional
            Floating dtype (float64 by default; float32 on MPS).

        Returns
        -------
        Skater_reg
            ``self``.
        """
        start = time.time()
        if trace:
            self._trace = []
        pattern = _pattern(W)
        n = pattern.shape[0]
        if data is None:
            dmat = None
            data = np.ones((n, 1))
        else:
            data = np.asarray(data, dtype=np.float64)
            dmat = data
        if data.shape[0] <= n_clusters * quorum:
            raise ValueError(
                "The number of observations is less than the number of clusters "
                "times the quorum."
            )
        scorer = self._scorer(
            data, data_reg, model_family, W, spreg_compat, device, dtype
        )
        msf = cg.minimum_spanning_tree(
            _edge_graph(pattern, dmat, self.metric, spreg_compat)
        )
        coo = sp.coo_array(msf)  # storage order: spreg's MSF.nonzero()
        er, ec, wts = coo.row, coo.col, coo.data
        trees = _forest(n, er.astype(np.int64), ec.astype(np.int64))
        n_trees = len(trees)
        alive = np.ones(er.size, dtype=bool)
        labels = cg.connected_components(msf, directed=False)[1]
        if n_trees > 1:
            ignoring = int(str(islands).lower() == "ignore")
            msg = [
                f"Increasing `n_clusters` from {n_clusters} to "
                f"{n_clusters + n_trees} in order to account for islands.",
                f"Counting islands towards the remaining {n_clusters - n_trees} "
                "clusters.",
            ][ignoring]
            warnings.warn(
                f"By default, the graph is disconnected! {msg}",
                OptimizeWarning,
                stacklevel=2,
            )
            if not ignoring:
                n_clusters += n_trees
            if (np.array([t.order.size for t in trees]) < quorum).any():
                raise ValueError(
                    "Islands must be larger than the quorum. If not, drop the small "
                    "islands and solve for clusters in the remaining field."
                )
        if trace:
            self._trace.append(([], deletion(np.nan, np.nan, np.inf)))
        # tree scores: spreg's trees_scores; complete unless reproducing spreg
        ts = None
        if not spreg_compat or scorer.lag:
            for t in trees:
                t.score = scorer.exact(t.order)
            ts = {t.uid: t.score for t in trees}
        prev = np.inf
        while n_trees < n_clusters:
            choice = None
            for t in trees:
                best = self._best(t, scorer, quorum)
                if best is False:
                    continue
                new, i = best
                d = ts[t.uid] - new if ts is not None and t.uid in ts else -new
                key = (d, -int(t.epos[i]))
                if choice is None or key > choice[0]:
                    choice = (key, t, i)
            if choice is None:
                warnings.warn(
                    f"MSF contains no valid moves after finding {n_trees} subtrees. "
                    "Decrease the size of your quorum to find the remaining "
                    f"{n_clusters - n_trees} subtrees.",
                    OptimizeWarning,
                    stacklevel=2,
                )
                if spreg_compat:
                    labels = None
                    if trace:
                        self._trace.append((None, deletion(None, None, np.inf)))
                break
            _, t, i = choice
            e = int(t.epos[i])
            a, b = t.split(i)
            a.score, b.score = scorer.exact(a.order), scorer.exact(b.order)
            new = a.score + b.score
            if ts is not None and t.uid in ts:
                score = sum(ts.values()) - (ts[t.uid] - new)
            else:
                score = new
            if ts is not None and len(ts) == len(trees):
                ts = {k: v for k, v in ts.items() if k != t.uid}
            else:
                ts = {}
            ts[a.uid], ts[b.uid] = a.score, b.score
            trees = [u for u in trees if u is not t] + [a, b]
            n_trees += 1
            if score > prev:
                raise ValueError(
                    "The score increased with the number of clusters. Please check "
                    f"your data.\nquorum: {quorum}; n_clusters: {n_clusters}"
                )
            prev = score
            alive[e] = False
            msf = sp.csr_array((wts[alive], (er[alive], ec[alive])), shape=(n, n))
            labels = cg.connected_components(msf, directed=False)[1]
            if trace:
                self._trace.append((labels, deletion(er[e], ec[e], np.float64(score))))
        self.current_labels_ = labels
        self.minimum_spanning_forest_ = msf
        self._elapsed_time = time.time() - start
        return self

    # -- scoring a labelling ---------------------------------------------------------
    def score_spreg(
        self,
        data=None,
        data_reg=None,
        all_labels=None,
        quorum=-np.inf,
        current_labels=None,
        current_tree=None,
        *,
        model_family="spreg",
        spreg_compat=False,
        device=None,
        dtype=None,
    ):
        """Score a labelling (spreg's ``score_spreg``).

        Parameters
        ----------
        data, data_reg
            As in :meth:`fit`.
        all_labels : array, shape (n,), optional
            Region of each observation; defaults to ``current_labels_``.
        quorum : int
            Minimum region size; a smaller region scores ``inf``.
        current_labels : array, shape (n,), optional
            Labels before the cut; with ``current_tree``, only the regions
            inside that tree are scored.
        current_tree : int, optional
            Label (in ``current_labels``) of the tree that was cut.
        model_family, spreg_compat, device, dtype
            As in :meth:`fit`.

        Returns
        -------
        score : float
            Summed SSR (``reduction`` of the region scores without
            ``data_reg``), or ``inf`` below the quorum.
        trees_scores : dict or None
            Score of each region; empty for GM_Lag, whose score covers all
            regions (as spreg); ``None`` below the quorum.
        """
        if all_labels is None:
            if not hasattr(self, "current_labels_"):
                raise ValueError(
                    "Labels not provided and MSF_Prune object has not been fit to "
                    "data yet."
                )
            all_labels = self.current_labels_
        all_labels = np.asarray(all_labels)
        labels = all_labels
        if current_tree is not None:
            labels = all_labels[np.asarray(current_labels) == current_tree]
        if (np.unique(labels, return_counts=True)[1] < quorum).any():
            return np.inf, None
        if data is None:
            data = np.ones((all_labels.size, 1))
        scorer = self._scorer(
            np.asarray(data), data_reg, model_family, None, spreg_compat, device, dtype
        )
        if scorer.lag:
            total = sum(
                scorer.exact(np.flatnonzero(all_labels == g))
                for g in np.unique(all_labels)
            )
            return np.float64(total), {}
        scores = {
            g: scorer.exact(np.flatnonzero(all_labels == g)) for g in np.unique(labels)
        }
        if data_reg is None:
            return np.asarray(self.reduction(list(scores.values()))).item(), scores
        return np.float64(sum(scores.values())), scores

    def score_stats(self, *args, **kwargs):
        """:meth:`score_spreg` for statsmodels' OLS (spreg's ``score_stats``)."""
        kwargs["model_family"] = "statsmodels"
        return self.score_spreg(*args, **kwargs)


def optim_k(trace, window_size=None):
    """Number of regimes by Mojena's (1977) rule two (``spreg.utils.optim_k``).

    The first cut whose SSR falls below the moving average of the previous
    ``window_size`` values, less their trend and 2.75 standard deviations.

    Parameters
    ----------
    trace : list of float
        SSR for 2, 3, ... regimes (``Skater_reg._trace`` scores).
    window_size : int, optional
        Moving-window length; defaults to ``len(trace) // 4`` (all of it when
        that is below 2).

    Returns
    -------
    int
        The number of regimes, as spreg counts it.

    Examples
    --------
    >>> from torchspreg import optim_k
    >>> optim_k([100.0, 90, 85, 40, 38, 37, 36.5, 36, 35.8, 35.5, 35.3, 35.2])
    7
    """
    N = len(trace)  # noqa: N806 (spreg's name)
    if not window_size:
        window_size = N // 4  # Mojena suggests 70% to 90%
        if window_size < 2:
            window_size = N
    std_dev = [np.std(trace[i : i + window_size]) for i in range(N - window_size + 1)]
    ma = np.convolve(trace, np.ones(window_size) / window_size, mode="valid")
    threshold = [True]
    i = 0
    while threshold[-1] and i < (N - window_size):
        tail = trace[window_size - 1 : i + window_size]
        b = (6 / (window_size * (window_size * window_size - 1))) * (
            (2 * np.sum(np.arange(1, i + 2) * tail))
            - ((window_size + 1) * np.sum(tail))
        )
        slope = (window_size - 1) * b / 2
        threshold.append(trace[i + window_size] < ma[i] - b - slope - 2.75 * std_dev[i])
        i += 1
    return i + window_size


# ---------------------------------------------------------------------------
# regression models with endogenous regimes
# ---------------------------------------------------------------------------
_NOT_COMPATIBLE = (
    "The combination of the values of `N` and `quorum` is not compatible with "
    "regimes estimation."
)
_NOT_ROW_STD = "The weights are not row-standardized"


def _standardize(a: np.ndarray) -> np.ndarray:
    return (a - np.mean(a, axis=0)) / np.std(a, axis=0)


def _binary_w(w):
    """spreg's weights after ``Skater_reg.fit``: binary (``transform = "b"``)."""
    if isinstance(w, lps_weights.W):
        wb = copy.deepcopy(w)
        wb.transform = "b"
        return wb
    return _pattern(w)


def _endog_regimes(
    self, n, n_clusters, quorum, w, data, data_reg, spreg_compat, device, dtype
):
    """spreg's Skater_reg step: clusters, score, SSR and _trace on ``self``."""
    if w is None:
        raise ValueError("A weights matrix w must be provided for this model.")
    if isinstance(w, WeightsOperator) and device is None and dtype is None:
        device, dtype = w.device, w.dtype
    kw = dict(quorum=quorum, trace=True, spreg_compat=spreg_compat)
    kw.update(device=device, dtype=dtype)
    sk = Skater_reg()
    if not n_clusters:
        n_opt = n * 0.70 // quorum
        if n_opt < 2:
            raise ValueError(_NOT_COMPATIBLE)
        sk.fit(n_opt, w, data, data_reg, **kw)
        k = optim_k([e[1][2] for e in sk._trace[1:]])
        self.clusters = sk._trace[k - 1][0]
        self.score = sk._trace[k - 1][1][2]
    else:
        sk.fit(n_clusters, w, data, data_reg, **kw)
        self.clusters = sk.current_labels_
        self.score = sk._trace[-1][1][2]
    self._trace = sk._trace
    self.SSR = [e[1][2] for e in self._trace[1:]]
    return _binary_w(w) if spreg_compat else w


_ENDOG_PARAMS = """    n_clusters : int, optional
        Number of regimes. ``None`` chooses it with :func:`optim_k` among up
        to ``0.7 n / quorum``.
    quorum : int
        Minimum regime size; negative means ``max(10 (k + 1), 30)``.
    trace : bool
        Ignored: the trace is always kept (spreg fails without it)."""

_ENDOG_ATTRS = """    clusters : ndarray of int32, shape (n,)
        Regime of each observation (the ``regimes`` of the model).
    score : float
        SSR of the chosen regimes.
    SSR : list of float
        SSR after each cut (2, 3, ... regimes).
    _trace : list
        :class:`Skater_reg`'s trace."""

_ENDOG_NOTES = """    ``spreg_compat=True`` reproduces spreg: binary weights in the
    final model (spreg's ``Skater_reg.fit`` sets ``w.transform = "b"`` on the
    caller's object) and the defects listed in :class:`Skater_reg`; it is
    also passed on to the regimes model."""


class OLS_Endog_Regimes(OLS_Regimes):  # noqa: N801 (spreg's name)
    """OLS with endogenous regimes (``spreg.OLS_Endog_Regimes``).

        Regimes from :class:`Skater_reg` on the standardized ``x`` with the OLS
        SSR as objective, then :class:`~torchspreg.OLS_Regimes` with spreg's
        forced options (``constant_regi="many"``, ``cols2regi="all"``,
        ``regime_err_sep=True``; other values only warn).

        Parameters
        ----------
        y : array or pandas object, shape (n, 1)
            Dependent variable.
        x : array or pandas object, shape (n, k)
            Independent variables, without the constant.
        w : Graph, W, sparse matrix or WeightsOperator
            Contiguity for the tree and the regimes model.
    %(params)s
        name_y, name_x : str or list, optional
            Names for the summary.
        constant_regi, cols2regi, regime_err_sep
            Ignored, with spreg's warning unless spreg's forced values.
        spreg_compat : bool
            Reproduce spreg (see Notes).
        device : str or torch.device, optional
            Device of the prefix sums and the model.
        dtype : torch.dtype, optional
            Floating dtype (float64 by default; float32 on MPS).
        **kwargs
            Passed to :class:`~torchspreg.OLS_Regimes`.

        Attributes
        ----------
    %(attrs)s

        Notes
        -----
    %(notes)s

        Examples
        --------
        >>> import geopandas as gpd, libpysal, numpy as np, torchspreg
        >>> from libpysal.graph import Graph
        >>> gdf = gpd.read_file(libpysal.examples.get_path("columbus.shp"))
        >>> w = Graph.build_contiguity(gdf, rook=False).transform("r")
        >>> reg = torchspreg.OLS_Endog_Regimes(
        ...     gdf[["CRIME"]], gdf[["INC", "HOVAL"]], w, n_clusters=3, quorum=10
        ... )
        >>> np.bincount(reg.clusters).tolist(), round(float(reg.score), 2)
        ([25, 10, 14], 4736.41)
    """

    def __init__(
        self,
        y,
        x,
        w,
        n_clusters=None,
        quorum=-1,
        trace=True,  # noqa: ARG002 (spreg's; always kept)
        name_y=None,
        name_x=None,
        constant_regi="many",
        cols2regi="all",
        regime_err_sep=True,
        spreg_compat=False,
        device=None,
        dtype=None,
        **kwargs,
    ):
        n = C.USER.check_arrays(y, x)
        y, name_y = C.USER.check_y(y, n, name_y)
        x_constant, name_x, warn = C.USER.check_constant(x, name_x, just_rem=True)
        C.set_warn(self, warn)
        C.set_warn(self, R.check_regi_args(constant_regi, cols2regi, regime_err_sep))
        x_constant = np.asarray(x_constant, dtype=np.float64)
        if quorum < 0:
            quorum = np.max([(x_constant.shape[1] + 1) * 10, 30])
        data_reg = {"reg": "OLS", "y": y, "x": x_constant}
        w_fit = _endog_regimes(
            self, n, n_clusters, quorum, w, _standardize(x_constant), data_reg,
            spreg_compat, device, dtype,
        )  # fmt: skip
        with warnings.catch_warnings():
            if spreg_compat:
                warnings.filterwarnings("ignore", _NOT_ROW_STD)
            OLS_Regimes.__init__(
                self, y, x_constant, regimes=self.clusters, w=w_fit,
                name_regimes="Skater_reg", name_y=name_y, name_x=name_x,
                constant_regi="many", cols2regi="all", regime_err_sep=True,
                spreg_compat=spreg_compat, device=device, dtype=dtype, **kwargs,
            )  # fmt: skip


class TSLS_Endog_Regimes(TSLS_Regimes):  # noqa: N801 (spreg's name)
    """2SLS with endogenous regimes (``spreg.TSLS_Endog_Regimes``).

        Regimes from :class:`Skater_reg` on the standardized ``[x, yend]`` with
        the 2SLS SSR as objective, then :class:`~torchspreg.TSLS_Regimes` with
        spreg's forced options (``constant_regi="many"``, ``cols2regi="all"``,
        ``regime_err_sep=True``; other values only warn).

        Parameters
        ----------
        y : array or pandas object, shape (n, 1)
            Dependent variable.
        x : array or pandas object, shape (n, k)
            Exogenous variables, without the constant.
        yend : array or pandas object, shape (n, ke)
            Endogenous variables.
        q : array or pandas object, shape (n, kq)
            External instruments.
        w : Graph, W, sparse matrix or WeightsOperator
            Contiguity for the tree and the regimes model.
    %(params)s
        name_y, name_x, name_yend, name_q : str or list, optional
            Names for the summary.
        constant_regi, cols2regi, regime_err_sep
            Ignored, with spreg's warning unless spreg's forced values.
        spreg_compat : bool
            Reproduce spreg (see Notes).
        device : str or torch.device, optional
            Device of the prefix sums and the model.
        dtype : torch.dtype, optional
            Floating dtype (float64 by default; float32 on MPS).
        **kwargs
            Passed to :class:`~torchspreg.TSLS_Regimes`.

        Attributes
        ----------
    %(attrs)s

        Notes
        -----
    %(notes)s

        Examples
        --------
        >>> import geopandas as gpd, libpysal, numpy as np, torchspreg
        >>> from libpysal.graph import Graph
        >>> gdf = gpd.read_file(libpysal.examples.get_path("columbus.shp"))
        >>> w = Graph.build_contiguity(gdf, rook=False).transform("r")
        >>> reg = torchspreg.TSLS_Endog_Regimes(
        ...     gdf[["CRIME"]], gdf[["INC"]], gdf[["HOVAL"]], gdf[["DISCBD"]], w,
        ...     n_clusters=2, quorum=10,
        ... )
        >>> reg.name_x_r
        ['CONSTANT', 'INC', 'HOVAL']
    """

    def __init__(
        self,
        y,
        x,
        yend,
        q,
        w=None,
        n_clusters=None,
        quorum=-1,
        trace=True,  # noqa: ARG002 (spreg's; always kept)
        name_y=None,
        name_x=None,
        name_yend=None,
        name_q=None,
        constant_regi="many",
        cols2regi="all",
        regime_err_sep=True,
        spreg_compat=False,
        device=None,
        dtype=None,
        **kwargs,
    ):
        n = C.USER.check_arrays(y, x)
        y, name_y = C.USER.check_y(y, n, name_y)
        yend, q, name_yend, name_q = C.USER.check_endog([yend, q], [name_yend, name_q])
        x_constant, name_x, warn = C.USER.check_constant(x, name_x, just_rem=True)
        C.set_warn(self, warn)
        C.set_warn(self, R.check_regi_args(constant_regi, cols2regi, regime_err_sep))
        x_constant = np.asarray(x_constant, dtype=np.float64)
        yend_a = np.asarray(yend, dtype=np.float64)
        if quorum < 0:
            quorum = np.max([(x_constant.shape[1] + 1) * 10, 30])
        data_reg = {
            "reg": "TSLS",
            "y": y,
            "x": x_constant,
            "yend": yend_a,
            "q": np.asarray(q, dtype=np.float64),
        }
        data = _standardize(np.hstack((x_constant, yend_a)))
        w_fit = _endog_regimes(
            self, n, n_clusters, quorum, w, data, data_reg, spreg_compat, device,
            dtype,
        )  # fmt: skip
        with warnings.catch_warnings():
            if spreg_compat:
                warnings.filterwarnings("ignore", _NOT_ROW_STD)
            TSLS_Regimes.__init__(
                self, y, x_constant, yend, q, regimes=self.clusters, w=w_fit,
                name_y=name_y, name_x=name_x, name_yend=name_yend, name_q=name_q,
                name_regimes="Skater_reg", constant_regi="many", cols2regi="all",
                regime_err_sep=True, spreg_compat=spreg_compat, device=device,
                dtype=dtype, **kwargs,
            )  # fmt: skip


class GM_Lag_Endog_Regimes(GM_Lag_Regimes):  # noqa: N801 (spreg's name)
    """Spatial lag (S2SLS) with endogenous regimes (``spreg.GM_Lag_Endog_Regimes``).

        Regimes from :class:`Skater_reg` on the standardized ``x`` with the SSR
        of the 2SLS lag model (instruments ``W x``) as objective, then
        :class:`~torchspreg.GM_Lag_Regimes` with spreg's forced options
        (``constant_regi="many"``, ``cols2regi="all"``, ``regime_err_sep=False``;
        other values only warn).

        Parameters
        ----------
        y : array or pandas object, shape (n, 1)
            Dependent variable.
        x : array or pandas object, shape (n, k)
            Independent variables, without the constant.
        w : Graph, W, sparse matrix or WeightsOperator
            Spatial weights: the tree's contiguity and the lag's ``W``.
    %(params)s
        name_y, name_x : str or list, optional
            Names for the summary.
        constant_regi, cols2regi, regime_err_sep
            Ignored, with spreg's warning unless spreg's forced values.
        spreg_compat : bool
            Reproduce spreg (see Notes).
        device : str or torch.device, optional
            Device of the prefix sums and the model.
        dtype : torch.dtype, optional
            Floating dtype (float64 by default; float32 on MPS).
        **kwargs
            Passed to :class:`~torchspreg.GM_Lag_Regimes`.

        Attributes
        ----------
    %(attrs)s

        Notes
        -----
    %(notes)s
        In spreg the lag in the regime search and in the model uses binary
        weights, and the search instruments with ``W x[:, 1:]``.

        Examples
        --------
        >>> import geopandas as gpd, libpysal, numpy as np, torchspreg
        >>> from libpysal.graph import Graph
        >>> gdf = gpd.read_file(libpysal.examples.get_path("columbus.shp"))
        >>> w = Graph.build_contiguity(gdf, rook=False).transform("r")
        >>> reg = torchspreg.GM_Lag_Endog_Regimes(
        ...     gdf[["CRIME"]], gdf[["INC", "HOVAL"]], w, n_clusters=2, quorum=10,
        ...     spat_impacts=None,
        ... )
        >>> int(reg.clusters.max()) + 1
        2
    """

    def __init__(
        self,
        y,
        x,
        w,
        n_clusters=None,
        quorum=-1,
        trace=True,  # noqa: ARG002 (spreg's; always kept)
        name_y=None,
        name_x=None,
        constant_regi="many",
        cols2regi="all",
        regime_err_sep=False,
        spreg_compat=False,
        device=None,
        dtype=None,
        **kwargs,
    ):
        n = C.USER.check_arrays(y, x)
        y, name_y = C.USER.check_y(y, n, name_y)
        x_constant, name_x, warn = C.USER.check_constant(x, name_x, just_rem=True)
        C.set_warn(self, warn)
        C.set_warn(
            self,
            R.check_regi_args(constant_regi, cols2regi, regime_err_sep, err_flag=False),
        )
        x_constant = np.asarray(x_constant, dtype=np.float64)
        if quorum < 0:  # spreg counts the columns of x as given
            quorum = np.max([(np.shape(x)[1] + 1) * 10, 30])
        data_reg = {"reg": "GM_Lag", "y": y, "x": x_constant, "w": w}
        w_fit = _endog_regimes(
            self, n, n_clusters, quorum, w, _standardize(x_constant), data_reg,
            spreg_compat, device, dtype,
        )  # fmt: skip
        with warnings.catch_warnings():
            if spreg_compat:
                warnings.filterwarnings("ignore", _NOT_ROW_STD)
            GM_Lag_Regimes.__init__(
                self, y, x, regimes=self.clusters, w=w_fit, name_y=name_y,
                name_x=name_x, name_regimes="Skater_reg", constant_regi="many",
                cols2regi="all", regime_err_sep=False, spreg_compat=spreg_compat,
                device=device, dtype=dtype, **kwargs,
            )  # fmt: skip


for _cls in (OLS_Endog_Regimes, TSLS_Endog_Regimes, GM_Lag_Endog_Regimes):
    _cls.__doc__ = _cls.__doc__ % {
        "params": _ENDOG_PARAMS,
        "attrs": _ENDOG_ATTRS,
        "notes": _ENDOG_NOTES,
    }

# The docstrings are templates, so complete their Attributes after filling them.
attributes(
    (
        "betas chow cols2regi constant_regi device dtype hac_var kf kr kryd mean_y "
        "multi n name_ds name_gwk name_regimes name_w name_x name_x_r name_y nr output "
        "output_chow predy regime_err_sep regimes regimes_set sig2n slx_lags std_y "
        "summary torch_fit u utu vm y"
    ),
    warning="warning",
)(OLS_Endog_Regimes)
attributes(
    (
        "betas chow cols2regi constant_regi device dtype hac_var k kf kr kryd mean_y "
        "multi n name_ds name_gwk name_h name_q name_regimes name_w name_x name_x_r "
        "name_y name_yend name_z nr output output_chow predy regime_err_sep regimes "
        "regimes_set sig2n sig2n_k std_y summary torch_fit u utu vm y"
    ),
)(TSLS_Endog_Regimes)
attributes(
    (
        "ak_test betas chow cols2regi constant_regi device dtype e_pred h hth hthi htz "
        "k kf kr kryd kstar mean_y n name_ds name_gwk name_h name_q name_regimes "
        "name_w name_x name_x_r name_y name_yend name_z nr other_top output "
        "output_chow pfora1a2 pr2 pr2_e predy predy_e q regime_err_sep regime_lag_sep "
        "regimes regimes_set rho robust sig2 sig2n sig2n_k slx_lags std_err std_y "
        "summary title torch_fit u utu varb vm x y yend z z_stat zthhthi"
    ),
)(GM_Lag_Endog_Regimes)
