"""Endogenous spatial regimes: Skater_reg and the *_Endog_Regimes models (issue #44)."""

import copy
import functools
import time
import warnings

import geopandas as gpd
import libpysal
import numpy as np
import pytest
import scipy.sparse as sp
import spreg
from _parity import assert_summary_close
from _utils import ACCEL, DEVICES, device_dtype
from libpysal.cg import voronoi_frames
from libpysal.graph import Graph
from scipy.optimize import OptimizeWarning
from scipy.spatial import Delaunay

import torchspreg
from torchspreg import (
    GM_Lag_Endog_Regimes,
    OLS_Endog_Regimes,
    RasterWeights,
    Skater_reg,
    TSLS_Endog_Regimes,
    optim_k,
)
from torchspreg.skater_reg import _forest

RTOL = 1e-8  # the issue's tolerance on the SSR trace
# spreg warns about islands from its own frame
pytestmark = pytest.mark.filterwarnings("ignore::scipy.optimize.OptimizeWarning:spreg")

DATA = {
    "columbus": ("CRIME", ["INC", "HOVAL"], "DISCBD"),
    "baltim": ("PRICE", ["NROOM", "AGE", "SQFT"], "LOTSZ"),
}


@functools.cache
def _load(name):
    """y, x, an extra instrument and queen contiguity (Voronoi cells for baltim)."""
    yv, xv, qv = DATA[name]
    gdf = gpd.read_file(libpysal.examples.get_path(f"{name}.shp"))
    geoms = gdf.geometry
    if name == "baltim":  # points: queen contiguity of their Voronoi cells
        geoms = voronoi_frames(
            geoms, clip="bounding_box", return_input=False, as_gdf=False
        )
    w = Graph.build_contiguity(geoms, rook=False).to_W()
    y = gdf[[yv]].to_numpy(float, copy=True)
    x = gdf[xv].to_numpy(float, copy=True)
    return y, x, gdf[[qv]].to_numpy(float, copy=True), w


def _w(name):
    """A fresh copy: spreg sets the caller's transform to 'b'."""
    return copy.deepcopy(_load(name)[3])


def _std(a):
    return (a - a.mean(axis=0)) / a.std(axis=0)


def _data_reg(name, kind, spreg_reg=False):
    y, x, q, _ = _load(name)
    regs = {"OLS": spreg.BaseOLS, "TSLS": spreg.BaseTSLS, "GM_Lag": spreg.BaseGM_Lag}
    reg = regs[kind] if spreg_reg else kind
    if kind == "TSLS":
        return {"reg": reg, "y": y, "x": x[:, :-1], "yend": x[:, -1:], "q": q}
    return {"reg": reg, "y": y, "x": x}


def _quiet(f, *args, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return f(*args, **kw)


def _assert_trace(ref, ours, rtol=RTOL):
    assert len(ref) == len(ours)
    for (lr, dr), (lo, do) in zip(ref[1:], ours[1:], strict=True):
        np.testing.assert_array_equal(lo, lr)
        assert lo.dtype == lr.dtype
        assert {int(dr.in_node), int(dr.out_node)} == {
            int(do.in_node),
            int(do.out_node),
        }
        np.testing.assert_allclose(do.score, dr.score, rtol=rtol)


# ---------------------------------------------------------------------------
# Skater_reg against spreg
# ---------------------------------------------------------------------------
CASES = [  # (data, kind, n_clusters, quorum)
    ("columbus", "OLS", 4, 8),
    ("columbus", "TSLS", 6, 6),
    ("columbus", "GM_Lag", 6, 6),
    ("baltim", "OLS", 6, 10),
    ("baltim", "TSLS", 3, 20),
    ("baltim", "GM_Lag", 6, 10),
]


@pytest.mark.parametrize(("name", "kind", "k", "quorum"), CASES)
def test_skater_matches_spreg(name, kind, k, quorum):
    y, x, _, _ = _load(name)
    dr = _data_reg(name, kind, spreg_reg=True)
    w_ref = _w(name)
    if kind == "GM_Lag":
        dr["w"] = w_ref
    ref = _quiet(spreg.Skater_reg().fit, k, w_ref, _std(x), dr, quorum=quorum)
    w = _w(name)
    ours_dr = _data_reg(name, kind)
    if kind == "GM_Lag":
        ours_dr["w"] = w
    ours = Skater_reg().fit(k, w, _std(x), ours_dr, quorum=quorum, spreg_compat=True)
    _assert_trace(ref._trace, ours._trace)
    np.testing.assert_array_equal(ours.current_labels_, ref.current_labels_)
    assert w.transform == "O"  # not mutated (spreg's is now "B")
    if kind != "GM_Lag":  # only the lag model differs without spreg_compat
        default = Skater_reg().fit(k, w, _std(x), _data_reg(name, kind), quorum=quorum)
        _assert_trace(ref._trace, default._trace)


def test_skater_spreg_classes_and_strings_agree():
    y, x, _, w = _load("columbus")
    a = Skater_reg().fit(3, w, _std(x), _data_reg("columbus", "OLS"), quorum=10)
    b = Skater_reg().fit(
        3, w, _std(x), _data_reg("columbus", "OLS", spreg_reg=True), quorum=10
    )
    np.testing.assert_array_equal(a.current_labels_, b.current_labels_)


def test_skater_center_score_matches_spreg():
    """Without data_reg: distances to the region means (spreg's _data_reg_none)."""
    _, x, _, _ = _load("columbus")
    ref = _quiet(spreg.Skater_reg().fit, 4, _w("columbus"), _std(x), quorum=5)
    ours = Skater_reg().fit(4, _w("columbus"), _std(x), quorum=5)
    _assert_trace(ref._trace, ours._trace, rtol=1e-12)


def test_skater_islands_match_spreg():
    """Two islands: spreg's first-cut bookkeeping (spreg_compat) and the total SSR."""
    y, x, _, _ = _load("columbus")
    csr = sp.csr_array(_load("columbus")[3].sparse)
    cx = gpd.read_file(libpysal.examples.get_path("columbus.shp"))["X"].to_numpy()
    east = cx > np.median(cx)  # cut every link between the halves: 25 + 24
    coo = csr.tocoo()
    keep = east[coo.row] == east[coo.col]
    A = sp.csr_array((coo.data[keep], (coo.row[keep], coo.col[keep])), shape=csr.shape)
    n_comp = sp.csgraph.connected_components(A, directed=False)[0]
    w = libpysal.weights.WSP(A).to_W(silence_warnings=True)
    dr = _data_reg("columbus", "OLS", spreg_reg=True)
    ref = _quiet(spreg.Skater_reg().fit, 2, copy.deepcopy(w), _std(x), dr, quorum=4)
    with pytest.warns(OptimizeWarning, match="disconnected"):
        ours = Skater_reg().fit(
            2, w, _std(x), _data_reg("columbus", "OLS"), quorum=4, spreg_compat=True
        )
    _assert_trace(ref._trace, ours._trace)
    with pytest.warns(OptimizeWarning, match="disconnected"):
        fixed = Skater_reg().fit(2, w, _std(x), _data_reg("columbus", "OLS"), quorum=4)
    assert n_comp == 2 and fixed.current_labels_.max() + 1 == 4
    for labels, d in fixed._trace[1:]:  # the score is the total SSR
        total, _ = Skater_reg().score_spreg(
            data_reg=_data_reg("columbus", "OLS"), all_labels=labels
        )
        np.testing.assert_allclose(d.score, total, rtol=1e-12)


# ---------------------------------------------------------------------------
# the prefix-sum scores against brute force
# ---------------------------------------------------------------------------
def _ssr(y, X, H=None):
    X = np.hstack([np.ones((len(y), 1)), X])
    if H is not None:
        H = np.hstack([np.ones((len(y), 1)), H])
        X_fit = H @ np.linalg.lstsq(H, X, rcond=None)[0]
        b = np.linalg.lstsq(X_fit, y, rcond=None)[0]
    else:
        b = np.linalg.lstsq(X, y, rcond=None)[0]
    u = y - X @ b
    return float((u * u).sum())


@pytest.mark.parametrize("kind", ["OLS", "TSLS", "GM_Lag"])
def test_first_cut_is_the_brute_force_minimum(kind):
    """Every MST edge cut by explicit regressions; the lag uses W x (all of x)."""
    y, x, q, w = _load("baltim")
    w = copy.deepcopy(w)
    w.transform = "r"
    dr = _data_reg("baltim", kind)
    if kind == "GM_Lag":
        dr["w"] = w
    res = Skater_reg().fit(2, w, _std(x), dr, quorum=20)
    msf = res.minimum_spanning_forest_.tocoo()
    er = np.r_[msf.row, res._trace[1][1].in_node]
    ec = np.r_[msf.col, res._trace[1][1].out_node]
    W = w.sparse
    if kind == "OLS":
        Z = dict(X=x)
    elif kind == "TSLS":
        Z = dict(X=np.hstack([x[:, :-1], x[:, -1:]]), H=np.hstack([x[:, :-1], q]))
    else:
        Z = dict(X=np.hstack([x, W @ y]), H=np.hstack([x, W @ x]))
    best = (np.inf, None)
    for j in range(er.size):
        keep = np.arange(er.size) != j
        g = sp.csr_array((np.ones(keep.sum()), (er[keep], ec[keep])), shape=W.shape)
        labels = sp.csgraph.connected_components(g, directed=False)[1]
        if np.bincount(labels).min() < 20:
            continue
        s = sum(
            _ssr(y[labels == r], *(Z[k][labels == r] for k in ("X", "H") if k in Z))
            for r in (0, 1)
        )
        best = min(best, (s, tuple(labels)))
    np.testing.assert_allclose(res._trace[1][1].score, best[0], rtol=1e-10)
    np.testing.assert_array_equal(res.current_labels_, np.array(best[1]))


def test_forest_preorder_and_sizes():
    rng = np.random.default_rng(1)
    pts = rng.random((300, 2))
    tri = Delaunay(pts).simplices
    i = np.r_[tri[:, 0], tri[:, 1], tri[:, 2]]
    j = np.r_[tri[:, 1], tri[:, 2], tri[:, 0]]
    g = sp.csr_array((rng.random(i.size) + 0.1, (i, j)), shape=(300, 300))
    msf = sp.csgraph.minimum_spanning_tree(g + g.T).tocoo()
    keep = np.arange(msf.row.size) != 7  # two trees
    trees = _forest(300, msf.row[keep].astype(np.int64), msf.col[keep].astype(np.int64))
    assert len(trees) == 2 and sum(t.order.size for t in trees) == 300
    for t in trees:
        pos = np.arange(t.order.size)[1:]
        p = t.par[1:]
        assert (p < pos).all() and (pos < p + t.size[p]).all()
        assert t.size[0] == t.order.size
        if t.order.size < 3:
            continue
        a, b = t.split(int(np.argmax(t.size[1:] < t.order.size // 2)) + 1)
        for u in (a, b):
            assert u.size[0] == u.order.size
            q = u.par[1:]
            assert (q < np.arange(u.order.size)[1:]).all()


# ---------------------------------------------------------------------------
# corrected defects
# ---------------------------------------------------------------------------
def test_zero_dissimilarities_keep_edges():
    """A path 0-1-2-3 where nodes 0 and 1 share their attributes."""
    path = sp.csr_array(np.eye(4, k=1) + np.eye(4, k=-1))
    data = np.array([[0.0], [0.0], [1.0], [3.0]])
    with pytest.warns(OptimizeWarning, match="disconnected"):
        compat = Skater_reg().fit(
            2, path, data, quorum=1, islands="ignore", spreg_compat=True
        )
    np.testing.assert_array_equal(compat.current_labels_, [0, 1, 1, 1])
    kept = Skater_reg().fit(2, path, data, quorum=1)
    np.testing.assert_array_equal(kept.current_labels_, [0, 0, 0, 1])


def test_no_valid_cut_keeps_labels():
    y, x, _, w = _load("columbus")
    dr = _data_reg("columbus", "OLS")
    with pytest.warns(OptimizeWarning, match="no valid moves"):
        res = Skater_reg().fit(3, w, _std(x), dr, quorum=16)
    assert res.current_labels_.max() == 1 and len(res._trace) == 2
    with pytest.warns(OptimizeWarning, match="no valid moves"):
        res = Skater_reg().fit(3, w, _std(x), dr, quorum=16, spreg_compat=True)
    assert res.current_labels_ is None and res._trace[-1][0] is None


def test_errors_and_options():
    y, x, _, w = _load("columbus")
    with pytest.raises(ValueError, match="number of clusters times the quorum"):
        Skater_reg().fit(5, w, x, _data_reg("columbus", "OLS"), quorum=10)
    with pytest.raises(ValueError, match="Model family"):
        Skater_reg().fit(2, w, x, _data_reg("columbus", "OLS"), model_family="x")
    with pytest.raises(NotImplementedError, match="not supported"):
        Skater_reg().fit(2, w, x, {"reg": spreg.ML_Lag, "y": y, "x": x})
    with pytest.raises(NotImplementedError, match="not supported"):
        Skater_reg().fit(
            2, w, x, _data_reg("columbus", "TSLS"), model_family="statsmodels"
        )
    sm = Skater_reg().fit(3, w, _std(x), _data_reg("columbus", "OLS"), quorum=10,
                          model_family="statsmodels")  # fmt: skip
    ols = Skater_reg().fit(3, w, _std(x), _data_reg("columbus", "OLS"), quorum=10)
    np.testing.assert_array_equal(sm.current_labels_, ols.current_labels_)
    score, trees = sm.score_stats(data_reg=_data_reg("columbus", "OLS"))
    np.testing.assert_allclose(score, ols._trace[-1][1].score, rtol=1e-12)
    assert sorted(trees) == [0, 1, 2]
    assert sm.score_spreg(data_reg=_data_reg("columbus", "OLS"), quorum=30) == (
        np.inf,
        None,
    )
    with pytest.raises(ValueError, match="not been fit"):
        Skater_reg().score_spreg(data_reg=_data_reg("columbus", "OLS"))
    # affinity: -log(affinity) as the dissimilarity
    aff = Skater_reg(affinity=lambda a, b: np.exp(-np.abs(a - b).sum(axis=1)))
    l1 = Skater_reg(dissimilarity=lambda a, b: np.abs(a - b).sum(axis=1))
    a = aff.fit(3, w, _std(x), _data_reg("columbus", "OLS"), quorum=10)
    b = l1.fit(3, w, _std(x), _data_reg("columbus", "OLS"), quorum=10)
    np.testing.assert_array_equal(a.current_labels_, b.current_labels_)
    assert "Skater_reg_object" in repr(aff)


@pytest.mark.parametrize("seed", range(5))
def test_optim_k_matches_spreg(seed):
    rng = np.random.default_rng(seed)
    trace = list(np.sort(rng.gamma(2.0, 10.0, size=4 + 3 * seed))[::-1])
    assert optim_k(trace) == spreg.optim_k(trace)
    assert optim_k(trace, 3) == spreg.optim_k(trace, 3)


# ---------------------------------------------------------------------------
# the regression models
# ---------------------------------------------------------------------------
def _assert_model(ref, ours, rtol=1e-7):
    np.testing.assert_array_equal(ours.clusters, ref.clusters)
    np.testing.assert_allclose(ours.SSR, ref.SSR, rtol=RTOL)
    np.testing.assert_allclose(ours.score, ref.score, rtol=RTOL)
    _assert_trace(ref._trace, ours._trace)
    for attr in ("betas", "u", "predy", "vm"):
        np.testing.assert_allclose(
            getattr(ours, attr), getattr(ref, attr), rtol=rtol, atol=1e-10, err_msg=attr
        )
    assert ours.name_x == ref.name_x
    assert ours.name_regimes == ref.name_regimes
    assert_summary_close(ref.summary, ours.summary)


@pytest.mark.parametrize("name", ["columbus", "baltim"])
@pytest.mark.parametrize("n_clusters", [3, None])
def test_ols_endog_regimes(name, n_clusters):
    y, x, _, _ = _load(name)
    quorum = 8 if name == "columbus" else 15
    ref = _quiet(spreg.OLS_Endog_Regimes, y, x, _w(name), n_clusters=n_clusters,
                 quorum=quorum, name_y="y")  # fmt: skip
    w = _w(name)
    ours = OLS_Endog_Regimes(y, x, w, n_clusters=n_clusters, quorum=quorum, name_y="y")
    _assert_model(ref, ours)
    assert w.transform == "O"


@pytest.mark.parametrize(
    ("name", "n_clusters", "quorum"),
    [("columbus", 3, 8), ("columbus", None, 6), ("baltim", 4, 12)],
)
def test_tsls_endog_regimes(name, n_clusters, quorum):
    y, x, q, _ = _load(name)
    args = (y, x[:, :-1], x[:, -1:], q)
    kw = dict(n_clusters=n_clusters, quorum=quorum)
    ref = _quiet(spreg.TSLS_Endog_Regimes, *args, w=_w(name), **kw)
    w = _w(name)
    w.transform = "r"  # the tree uses the pattern only; spreg's model never uses w
    ours = TSLS_Endog_Regimes(*args, w=w, **kw)
    _assert_model(ref, ours)


@pytest.mark.parametrize("name", ["columbus", "baltim"])
@pytest.mark.parametrize("n_clusters", [3, None])
def test_gm_lag_endog_regimes(name, n_clusters):
    y, x, _, _ = _load(name)
    quorum = 8 if name == "columbus" else 20
    kw = dict(n_clusters=n_clusters, quorum=quorum, spat_impacts=None)
    ref = _quiet(spreg.GM_Lag_Endog_Regimes, y, x, _w(name), **kw)
    ours = GM_Lag_Endog_Regimes(y, x, _w(name), spreg_compat=True, **kw)
    _assert_model(ref, ours, rtol=1e-6)
    # without spreg_compat: the weights as given (here W is not row-standardized)
    w = _w(name)
    # build libpysal's CSR first: pytest.warns re-emits the other warnings it
    # catches (scipy 2.0's csr_matrix deprecation) outside the module filters
    _quiet(getattr, w, "sparse")
    with pytest.warns(UserWarning, match="row-standardized"):
        fixed = GM_Lag_Endog_Regimes(y, x, w, **kw)
    assert w.transform == "O"
    assert fixed.SSR != ours.SSR


def test_endog_warnings_and_errors():
    y, x, q, w = _load("columbus")
    ours = OLS_Endog_Regimes(y, x, w, n_clusters=2, quorum=10, constant_regi="one")
    assert "Only the following values are accepted" in ours.warning
    with pytest.raises(ValueError, match="not compatible with regimes"):
        OLS_Endog_Regimes(y, x, w)  # 49 * 0.7 // 30 < 2
    with pytest.raises(ValueError, match="must be provided"):
        TSLS_Endog_Regimes(y, x[:, :1], x[:, 1:], q, n_clusters=2)


def test_endog_accepts_graph_and_operator():
    y, x, _, w = _load("columbus")
    ref = OLS_Endog_Regimes(y, x, w, n_clusters=3, quorum=10)
    g = Graph.build_contiguity(
        gpd.read_file(libpysal.examples.get_path("columbus.shp")), rook=False
    ).transform("r")
    for ww in (g, torchspreg.SparseWeights(g.sparse)):
        other = OLS_Endog_Regimes(y, x, ww, n_clusters=3, quorum=10)
        np.testing.assert_array_equal(other.clusters, ref.clusters)
        np.testing.assert_allclose(other.betas, ref.betas, rtol=1e-12)


def test_raster_operator_int64_indices():
    """A raster's int64 CSR goes to scipy < 1.17's int32-only MST."""
    side = 12
    op = RasterWeights(np.ones((side, side), dtype=bool), contiguity="rook")
    rows, cols = np.indices((side, side))
    coords = np.c_[rows.ravel(), cols.ravel()] / side
    res = Skater_reg().fit(2, op, coords, quorum=30)
    assert np.bincount(res.current_labels_).min() >= 30


@pytest.mark.parametrize("device", ACCEL)
def test_skater_on_accelerator(device):
    y, x, _, w = _load("baltim")
    dr = _data_reg("baltim", "OLS")
    cpu = Skater_reg().fit(5, w, _std(x), dr, quorum=15)
    acc = Skater_reg().fit(
        5, w, _std(x), dr, quorum=15, device=device, dtype=device_dtype(device)
    )
    np.testing.assert_array_equal(acc.current_labels_, cpu.current_labels_)
    s_cpu = [d.score for _, d in cpu._trace[1:]]
    s_acc = [d.score for _, d in acc._trace[1:]]
    np.testing.assert_allclose(s_acc, s_cpu, rtol=1e-4)


# ---------------------------------------------------------------------------
# scale
# ---------------------------------------------------------------------------
def _regime_dgp(n, labels, rng):
    x = rng.normal(size=(n, 2))
    b = np.array(
        [[1.0, 2.0, -1.0], [3.0, -1.0, 1.0], [-2.0, 0.5, 2.0], [0.0, -2.0, -2.0]]
    )
    bb = b[labels]
    y = bb[:, 0] + (bb[:, 1:] * x).sum(axis=1) + 0.5 * rng.normal(size=n)
    return y[:, None], x


def _agreement(a, b):
    """Share of observations whose regime matches under the best label map."""
    k = int(max(a.max(), b.max())) + 1
    table = np.zeros((k, k), dtype=np.int64)
    np.add.at(table, (a, b), 1)
    return table.max(axis=1).sum() / a.size


@functools.cache
def _polygons():
    """n = 10^5 Delaunay neighbours (queen contiguity of Voronoi polygons)."""
    rng = np.random.default_rng(0)
    n = 100_000
    pts = rng.random((n, 2))
    tri = Delaunay(pts).simplices
    i = np.r_[tri[:, 0], tri[:, 1], tri[:, 2]]
    j = np.r_[tri[:, 1], tri[:, 2], tri[:, 0]]
    A = sp.csr_array((np.ones(i.size), (i, j)), shape=(n, n))
    A = ((A + A.T) > 0).astype(np.float64)
    truth = (pts[:, 0] > 0.5) * 2 + (pts[:, 1] > 0.5)
    y, x = _regime_dgp(n, truth, rng)
    return A, pts, truth, y, x, 1_000


@functools.cache
def _raster():
    """n = 10^6 cells, 1000 x 1000 rook."""
    rng = np.random.default_rng(0)
    side = 1000
    op = RasterWeights(np.ones((side, side), dtype=bool), contiguity="rook")
    rows, cols = np.indices((side, side))
    truth = ((rows >= side // 2) * 2 + (cols >= side // 2)).ravel()
    coords = np.c_[rows.ravel(), cols.ravel()] / side
    y, x = _regime_dgp(op.n, truth, rng)
    return op, coords, truth, y, x, 10_000


@functools.cache
def _scale_fit(case, device):
    w, data, truth, y, x, quorum = {"polygons": _polygons, "raster": _raster}[case]()
    t0 = time.perf_counter()
    res = Skater_reg().fit(
        4, w, data, {"reg": "OLS", "y": y, "x": x}, quorum=quorum,
        device=device, dtype=device_dtype(device),
    )  # fmt: skip
    return res, time.perf_counter() - t0


@pytest.mark.slow
@pytest.mark.parametrize("case", ["polygons", "raster"])
@pytest.mark.parametrize("device", DEVICES)
def test_scale(case, device):
    """Four regimes; cuts follow the MST of the coordinates, so recovery is
    partial. Accelerators match the CPU run."""
    _, _, truth, y, x, _ = {"polygons": _polygons, "raster": _raster}[case]()
    res, seconds = _scale_fit(case, device)
    assert seconds < 120
    assert _agreement(truth, res.current_labels_) > 0.85
    scores = np.array([d.score for _, d in res._trace[1:]])
    assert (np.diff(scores) < 0).all()
    exact = Skater_reg().score_spreg(
        data_reg={"reg": "OLS", "y": y, "x": x}, all_labels=res.current_labels_
    )[0]
    np.testing.assert_allclose(
        scores[-1], exact, rtol=1e-4 if device != "cpu" else 1e-10
    )
    if device != "cpu":
        cpu, _ = _scale_fit(case, "cpu")
        assert _agreement(cpu.current_labels_, res.current_labels_) > 0.999
        cpu_scores = [d.score for _, d in cpu._trace[1:]]
        np.testing.assert_allclose(scores, cpu_scores, rtol=1e-4)
