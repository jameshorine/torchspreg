"""Observation-level impacts without the dense inverse (issue #22)."""

import warnings

import libpysal
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import spreg
import torch
from _parity import assert_close
from _utils import ACCEL
from libpysal.weights import Kernel
from libpysal.weights.util import get_points_array
from scipy.spatial import KDTree
from spreg.sputils import i_multipliers as ref_i_multipliers

from torchspreg import RasterWeights, SparseWeights, as_operator, resolvent
from torchspreg.impacts import (
    _distance_pattern,
    _graph_colouring,
    _inverse_diag,
    _raster_colouring,
    i_multipliers,
)

COLS = ["Direct", "EofNbrs", "EonNbrs"]


def _ref(*a, **kw):
    with warnings.catch_warnings():  # spreg's stray deprecations
        warnings.simplefilter("ignore")
        return ref_i_multipliers(*a, **kw)


def _assert_parity(ours, ref, rtol=1e-8):
    pd.testing.assert_frame_equal(ours, ref, check_exact=False, rtol=rtol, atol=0)
    for c in COLS:
        assert_close(ref[c].to_numpy(), ours[c].to_numpy(), rtol, 1e-12, c)


@pytest.fixture(scope="module")
def columbus_data():
    import geopandas as gpd
    from libpysal.graph import Graph

    gdf = gpd.read_file(libpysal.examples.get_path("columbus.shp"))
    y = np.array(gdf[["HOVAL"]], dtype=float)
    x = np.array(gdf[["INC", "CRIME"]], dtype=float)
    g = Graph.build_contiguity(gdf, rook=False).transform("r")
    w = g.to_W()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rho = float(np.ravel(spreg.ML_Lag(y, x, w, method="full").rho)[0])
    pts = get_points_array(gdf.geometry)
    kernel = Kernel(pts, k=5, function="triangular", fixed=False)
    dist, idx = KDTree(pts).query(pts, k=7)
    rows = np.repeat(np.arange(len(pts)), 6)
    frac = dist[:, 1:].ravel() / dist.max()  # distance fractions, as NSLX
    dmat = sp.csr_matrix((frac, (rows, idx[:, 1:].ravel())), shape=(len(pts),) * 2)
    return {"gdf": gdf, "g": g, "w": w, "rho": rho, "kernel": kernel, "dmat": dmat}


# -- spreg parity on columbus (rho from ML_Lag), exact path ---------------------------
def test_rho_from_ml_lag(columbus_data):
    assert columbus_data["rho"] == pytest.approx(0.17485, abs=1e-4)


@pytest.mark.parametrize("kind", ["W", "graph", "csr", "operator", "array"])
def test_lag_parity(columbus_data, kind):
    w, rho = columbus_data["w"], columbus_data["rho"]
    ours_w = {
        "W": w,
        "graph": columbus_data["g"],
        "csr": w.sparse,
        "operator": as_operator(w),
        "array": w.full()[0],
    }[kind]
    ref = _ref(w, rho, "lag")
    ours = i_multipliers(ours_w, rho, "lag")
    assert ours.attrs["diag"] == "exact"
    _assert_parity(ours, ref)
    # the row sums are 1/(1 - rho) for a row-standardized W
    total = ours["Direct"] + ours["EofNbrs"]
    np.testing.assert_allclose(total, 1.0 / (1.0 - rho), rtol=1e-10)


def test_lag_graph_input_parity(columbus_data):
    g, rho = columbus_data["g"], columbus_data["rho"]
    _assert_parity(i_multipliers(g, rho), _ref(g, rho, "lag"))


@pytest.mark.parametrize("solver", ["cheb", "neumann", "direct"])
def test_lag_solvers(columbus_data, solver):
    w, rho = columbus_data["w"], columbus_data["rho"]
    _assert_parity(i_multipliers(w, rho, solver=solver), _ref(w, rho, "lag"))


@pytest.mark.parametrize("rho", [0.9, -0.6])
@pytest.mark.parametrize("data", ["columbus", "baltim"])
def test_lag_parity_other_rho(request, columbus_data, data, rho):
    w = columbus_data["w"] if data == "columbus" else request.getfixturevalue(data)["w"]
    _assert_parity(i_multipliers(w, rho), _ref(w, rho, "lag"))


@pytest.mark.parametrize("kind", ["W", "operator"])
def test_slx_parity(columbus_data, kind):
    w = columbus_data["w"]
    ours_w = w if kind == "W" else as_operator(w)
    _assert_parity(i_multipliers(ours_w, 0.7, "slx"), _ref(w, 0.7, "slx"))


def test_kernel_parity(columbus_data):
    k = columbus_data["kernel"]
    ref = _ref(k, 0.0, "kernel")
    assert (ref["Direct"] > 0).all()
    _assert_parity(i_multipliers(k, 0.0, "kernel"), ref)
    _assert_parity(i_multipliers(k.sparse, 0.0, "kernel"), ref)


@pytest.mark.parametrize(("model", "coef"), [("power", 1.5), ("exponential", 2.0)])
def test_nonlinear_slx_parity(columbus_data, model, coef):
    d = columbus_data["dmat"]
    before = d.data.copy()
    ref = _ref(d, coef, model)
    _assert_parity(i_multipliers(d, coef, model), ref)
    _assert_parity(i_multipliers(sp.csr_array(d), coef, model), ref)
    _assert_parity(i_multipliers(d.toarray(), coef, model), ref)  # spreg: sparse only
    np.testing.assert_array_equal(d.data, before)  # the input is not modified


def test_explicit_zeros_kept(columbus_data):
    """spreg transforms every stored entry: exp(-a * 0) = 1 for a stored zero."""
    d = columbus_data["dmat"].copy()
    d.data[:5] = 0.0
    assert d.nnz == columbus_data["dmat"].nnz
    _assert_parity(i_multipliers(d, 2.0, "exponential"), _ref(d, 2.0, "exponential"))


def test_id_handling(columbus_data):
    w, rho, gdf = columbus_data["w"], columbus_data["rho"], columbus_data["gdf"]
    ids = gdf[["POLYID"]]
    _assert_parity(i_multipliers(w, rho, id=ids), _ref(w, rho, "lag", id=ids))
    arr = gdf["POLYID"].to_numpy()
    _assert_parity(i_multipliers(w, rho, id=arr), _ref(w, rho, "lag", id=arr))
    shifted = gdf[["POLYID"]].set_index(gdf.index + 100)
    out = i_multipliers(w, rho, id=shifted)  # aligned by position, index kept
    assert list(out.index) == list(shifted.index) and not out.isna().any().any()
    s = i_multipliers(w, rho, id=gdf["POLYID"])
    assert list(s.columns) == ["POLYID", *COLS]
    unnamed = i_multipliers(w, rho, id=pd.Series(np.arange(49) * 2))
    assert list(unnamed.columns) == ["ID", *COLS]
    with pytest.raises(ValueError, match="id has 3 rows"):
        i_multipliers(w, rho, id=np.arange(3))


def test_errors(columbus_data):
    w = columbus_data["w"]
    with pytest.raises(ValueError, match="model must be"):
        i_multipliers(w, 0.5, "sar")
    with pytest.raises(ValueError, match="diag must be"):
        i_multipliers(w, 0.5, diag="dense")
    with pytest.raises(ValueError, match="distance"):
        i_multipliers(w, 0.5, diag="probing", distance=0)
    with pytest.raises(ValueError, match=r"\|coef\| < 1"):
        i_multipliers(w, 1.0)
    with pytest.raises(ValueError, match="square"):
        i_multipliers(sp.csr_array(np.ones((3, 4))), 1.0, "power")

    class ProductsOnly(SparseWeights):
        def to_scipy(self):
            raise NotImplementedError

    op = ProductsOnly(w.sparse)
    with pytest.raises(ValueError, match="to_scipy"):
        i_multipliers(op, 0.5, diag="probing")
    st = i_multipliers(op, 0.5, diag="stochastic", probes=8)
    assert st.attrs["diag"] == "stochastic" and (st["SE Direct"] > 0).all()


def test_model_case_and_slx_ignores_coef(columbus_data):
    w = columbus_data["w"]
    a = i_multipliers(w, 0.3, "SLX")
    b = i_multipliers(w, 0.9, "slx")
    pd.testing.assert_frame_equal(a, b)
    assert a.attrs["diag"] == "none" and (a["Direct"] == 0).all()


# -- probing ----------------------------------------------------------------------
def _poly(op, rho, degree):
    """``sum_{p <= degree} rho^p W^p`` as a linear map."""

    def apply(Z):
        out, term = Z.clone(), Z
        for _ in range(degree):
            term = rho * op.matmat(term)
            out = out + term
        return out

    return apply


def _dense_poly(op, rho, degree):
    W = op.to_scipy().toarray()
    M, T = np.eye(op.n), np.eye(op.n)
    for _ in range(degree):
        T = rho * W @ T
        M = M + T
    return M


@pytest.fixture(scope="module")
def holes():
    return np.random.default_rng(3).random((13, 17)) > 0.15


@pytest.mark.parametrize("contiguity", ["rook", "queen"])
@pytest.mark.parametrize("distance", [1, 2, 3])
def test_probing_exact_on_raster(holes, contiguity, distance):
    """Probing at distance d is exact for every power of W up to d."""
    op = RasterWeights(holes, contiguity)
    colour = _raster_colouring(op, distance)
    assert colour.max() + 1 == (distance + 1) ** 2
    for degree in range(distance + 1):
        est, se = _inverse_diag(
            op, _poly(op, 0.6, degree), "probing", distance=distance, probe_batch=4
        )
        exact = np.diag(_dense_poly(op, 0.6, degree))
        np.testing.assert_allclose(est, exact, rtol=1e-13, atol=1e-14)
        assert not se.any()
    # one power further, it is not exact (the test is not vacuous)
    est, _ = _inverse_diag(
        op, _poly(op, 0.6, distance + 1), "probing", distance=distance
    )
    assert np.abs(est - np.diag(_dense_poly(op, 0.6, distance + 1))).max() > 1e-6


@pytest.mark.parametrize("contiguity", ["rook", "queen"])
@pytest.mark.parametrize("rho", [0.5, -0.7])
def test_probing_error_bound_on_raster(holes, contiguity, rho):
    op = RasterWeights(holes, contiguity)
    exact = i_multipliers(op, rho, diag="exact")
    ref = _ref(op.to_scipy().toarray(), rho, "lag")
    _assert_parity(exact, ref)
    for d in (1, 2, 4):
        probe = i_multipliers(op, rho, diag="probing", distance=d)
        assert probe.attrs["distance"] == d
        err = np.abs(probe["Direct"] - exact["Direct"]).max()
        assert err <= probe.attrs["direct_bound"]
        np.testing.assert_allclose(  # the sums do not depend on the diagonal
            probe["Direct"] + probe["EofNbrs"],
            exact["Direct"] + exact["EofNbrs"],
            rtol=1e-12,
        )
    tight = i_multipliers(op, rho, diag="probing", distance=12)
    np.testing.assert_allclose(tight["Direct"], exact["Direct"], atol=1e-4)


@pytest.mark.parametrize("distance", [1, 2, 3])
def test_greedy_colouring_on_graph(columbus_data, distance):
    op = as_operator(columbus_data["w"])
    P = _distance_pattern(op.to_scipy(), distance)
    colour = _graph_colouring(P, seed=0)
    r, c = P.nonzero()
    assert (colour[r] != colour[c]).all() and (colour >= 0).all()
    assert colour.max() + 1 <= P.sum(axis=1).max() + 1  # greedy bound
    for degree in range(distance + 1):
        est, _ = _inverse_diag(op, _poly(op, 0.4, degree), "probing", distance=distance)
        exact = np.diag(_dense_poly(op, 0.4, degree))
        np.testing.assert_allclose(est, exact, rtol=1e-13, atol=1e-14)


def test_probing_on_sparse_graph(columbus_data):
    w, rho = columbus_data["w"], columbus_data["rho"]
    exact = _ref(w, rho, "lag")
    probe = i_multipliers(w, rho, diag="probing", distance=3)
    err = np.abs(probe["Direct"] - exact["Direct"]).max()
    assert err <= probe.attrs["direct_bound"] and err < 5e-3


# -- stochastic diagonal at n = 10^4 ----------------------------------------------
def test_stochastic_diagonal_n1e4():
    op = RasterWeights(np.ones((100, 100), bool), "queen")
    rho = 0.6
    out = i_multipliers(op, rho, diag="stochastic", probes=64, seed=4)
    assert out.attrs["diag"] == "stochastic" and op.n == 10_000
    se = out["SE Direct"].to_numpy()
    assert (se > 0).all()
    # exact diagonal at 500 random observations, by unit-vector solves
    idx = np.random.default_rng(0).choice(op.n, 500, replace=False)
    E = torch.zeros(op.n, idx.size, dtype=torch.float64)
    E[idx, np.arange(idx.size)] = 1.0
    exact = resolvent(op, rho, E)[idx, np.arange(idx.size)].numpy()
    z = (out["Direct"].to_numpy()[idx] - exact) / se[idx]
    assert np.abs(z).max() < 4.0
    assert 0.6 < np.mean(z**2) < 1.6  # the SEs are calibrated
    # the sums are exact regardless of the diagonal
    np.testing.assert_allclose(
        out["Direct"] + out["EofNbrs"], 1.0 / (1.0 - rho), rtol=1e-10
    )
    assert (out["Direct"] + out["EonNbrs"]).sum() == pytest.approx(
        op.n / (1.0 - rho), rel=1e-10
    )


@pytest.mark.parametrize("kind", ["raster", "graph"])
def test_coloured_stochastic_probes(holes, columbus_data, kind):
    """Rademacher probes split over a distance-2 colouring: still unbiased,
    with a much smaller standard error than plain probes."""
    rho = 0.6
    op = RasterWeights(holes, "queen") if kind == "raster" else columbus_data["w"]
    exact = i_multipliers(op, rho, diag="exact")["Direct"].to_numpy()
    plain = i_multipliers(op, rho, diag="stochastic", probes=32, seed=2)
    split = i_multipliers(op, rho, diag="stochastic", distance=2, probes=32, seed=2)
    assert "distance" not in plain.attrs and split.attrs["distance"] == 2
    se = split["SE Direct"].to_numpy()
    assert se.mean() < 0.25 * plain["SE Direct"].mean()
    err = split["Direct"].to_numpy() - exact
    alone = se == 0  # the only observation of its colour: exact
    np.testing.assert_allclose(err[alone], 0.0, atol=1e-12)
    z = err[~alone] / se[~alone]
    assert np.abs(z).max() < 5.0 and 0.5 < np.mean(z**2) < 2.0


def test_auto_picks_probing_at_large_n():
    op = RasterWeights(np.ones((80, 80), bool), "rook")
    out = i_multipliers(op, 0.4)
    assert out.attrs["diag"] == "probing" and out.attrs["distance"] == 4


# -- devices and scale ---------------------------------------------------------------
@pytest.mark.parametrize("device", ACCEL)
def test_accelerator_matches_cpu(holes, device):
    cpu = RasterWeights(holes, "queen")
    acc = RasterWeights(holes, "queen", device=device, dtype=torch.float32)
    for diag in ("exact", "probing"):
        a = i_multipliers(cpu, 0.6, diag=diag)
        b = i_multipliers(acc, 0.6, diag=diag)
        for c in COLS:
            np.testing.assert_allclose(b[c], a[c], rtol=1e-4, atol=1e-5)


_CENTRE = {}


def _small_centre(rho):
    """Probing and exact diagonal at the centre of a 101 x 101 queen raster."""
    if rho not in _CENTRE:
        op = RasterWeights(np.ones((101, 101), bool), "queen")
        i = 50 * 101 + 50
        probe = i_multipliers(op, rho, diag="probing")["Direct"].to_numpy()[i]
        e = torch.zeros(op.n, 1, dtype=torch.float64)
        e[i] = 1.0
        _CENTRE[rho] = probe, float(resolvent(op, rho, e)[i, 0])
    return _CENTRE[rho]


@pytest.mark.slow
@pytest.mark.parametrize("device", ["cpu", *ACCEL])
def test_scale_raster_1e6(device):
    dtype = torch.float64 if device == "cpu" else torch.float32
    rho = 0.6
    op = RasterWeights(np.ones((1000, 1000), bool), "queen", device, dtype)
    out = i_multipliers(op, rho)
    assert out.attrs["diag"] == "probing" and len(out) == 1_000_000
    rtol = 1e-10 if device == "cpu" else 1e-4
    np.testing.assert_allclose(
        out["Direct"] + out["EofNbrs"], 1.0 / (1.0 - rho), rtol=rtol
    )
    tot_on = (out["Direct"] + out["EonNbrs"]).mean()
    assert tot_on == pytest.approx(1.0 / (1.0 - rho), rel=rtol)
    # far from the edges, the entries are those of the infinite lattice
    probe, exact = _small_centre(rho)
    centre = out["Direct"].to_numpy()[500 * 1000 + 500]
    assert centre == pytest.approx(probe, rel=rtol)
    assert abs(centre - exact) <= out.attrs["direct_bound"]


def test_no_bound_for_negative_weights(columbus_data):
    """The probing bound assumes W >= 0; a signed row-standardized W gets none."""
    W = sp.csr_array(columbus_data["w"].sparse, dtype=float, copy=True)
    W.data[0] -= 0.75  # row 0 still sums to one
    W.data[1] += 0.75
    assert W.data.min() < 0 and as_operator(W).row_standardized
    out = i_multipliers(W, 0.4, diag="probing", distance=2)
    assert "direct_bound" not in out.attrs
    assert (
        "direct_bound" in i_multipliers(columbus_data["w"], 0.4, diag="probing").attrs
    )


def test_colouring_on_knn_graph():
    """Valid distance-2 colouring of a directed k-nearest-neighbour graph."""
    pts = np.random.default_rng(5).random((3000, 2))
    _, idx = KDTree(pts).query(pts, k=7)
    n = len(pts)
    W = sp.csr_array(
        (np.full(6 * n, 1 / 6), (np.repeat(np.arange(n), 6), idx[:, 1:].ravel())),
        shape=(n, n),
    )
    P = _distance_pattern(W, 2)
    colour = _graph_colouring(P, seed=3)
    r, c = P.nonzero()
    assert (colour[r] != colour[c]).all() and (colour >= 0).all()
    assert colour.max() + 1 <= P.sum(axis=1).max() + 1
    assert np.array_equal(colour, _graph_colouring(P, seed=3))  # deterministic
