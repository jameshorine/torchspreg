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
from scipy.optimize import OptimizeWarning
from scipy.sparse import csgraph as cg

from . import _spreg_compat as C  # noqa: N812
from . import regimes as R  # noqa: N812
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
        _Tree(order[s:e], np.where(par[s:e] >= 0, par[s:e] - s, -1), size[s:e], epos[s:e])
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


class _RegScorer:
    """SSR of OLS or 2SLS (with a constant) on groups of observations.

    Columns ``[x, yend, q, y]`` are standardized once; SSR is invariant to
    that, up to the factor ``sd(y)^2``.
    """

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
        Region of each observation.
    minimum_spanning_forest_ : scipy.sparse.csr_array
        The forest after the cuts.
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
    * With islands, spreg's first cut compares only the two new regions'
      SSR across trees and reports that as the score; here every cut
      maximizes the fall of the total SSR, which is the score.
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
    [32, 7, 10]
    """

    def __init__(self, dissimilarity=None, affinity=None, reduction=np.sum, center=np.mean):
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
            same = w is W
            op = SparseWeights(_pattern(w)) if spreg_compat and same else R._as_op(w)
            xa = np.asarray(x, dtype=np.float64)
            xl = xa[:, 1:] if spreg_compat else xa
            lags = spreg_matmat(
                op, torch.from_numpy(np.hstack([np.asarray(y, np.float64), xl]))
            )
            lags = as_cpu64(lags) if isinstance(lags, torch.Tensor) else lags
            yend, q = lags[:, :1], lags[:, 1:]
        return _RegScorer("ols" if kind == "ols" else "tsls", y, x, yend, q, dev, dt)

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
        msf = cg.minimum_spanning_tree(_edge_graph(pattern, dmat, self.metric, spreg_compat))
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
        lag_like = isinstance(scorer, _RegScorer) and _KINDS.get(
            data_reg["reg"]
            if isinstance(data_reg["reg"], str)
            else data_reg["reg"].__name__
        ) == "lag"
        ts = None
        if not spreg_compat or lag_like:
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
                if ts is not None and t.uid in ts:
                    d = ts[t.uid] - new
                else:
                    d = -new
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
