"""Data layer of the benchmark engine (#273): small n, seconds in all."""

import hashlib
import importlib
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from torchspreg import RasterWeights, SpatialLag

from .. import data
from ..data import Scenario, build_geometry, make_dataset, probe_seeds

BENCHMARKS = Path(data.__file__).resolve().parents[1]
BASE = Scenario("lag", n=1000, k=2, rho=0.7)
WEIGHTS = ["rook", "queen", "knn"]


@pytest.fixture(scope="module")
def geometries():
    return {w: build_geometry(1000, w, "holes", 0) for w in WEIGHTS}


# -- mask ------------------------------------------------------------------
@pytest.mark.parametrize("base", range(5))
@pytest.mark.parametrize(("n", "tol"), [(1000, 0.02), (10_000, 0.005)])
def test_mask_share_and_size(n, tol, base):
    m = data.make_mask(n, "holes", base)
    assert abs((1 - m.mean()) - data.NODATA) < tol
    assert abs(m.sum() / n - 1) < 1.5 * tol


def test_mask_is_one_landscape_at_every_n():
    """The holes of the coarse raster are the holes of the fine one."""
    coarse, fine = (data.make_mask(n, "holes", 0) for n in (1000, 10_000))
    side = coarse.shape[0]
    at = ((np.arange(side) + 0.5) / side * fine.shape[0]).astype(int)
    agree = (coarse == fine[np.ix_(at, at)]).mean()
    other = (coarse == data.make_mask(1000, "holes", 1)).mean()
    assert agree > 0.92  # they differ by the speckle and the holes' edges
    assert other < 0.8


def test_full_mask_has_the_scaling_sides():
    sides = [data.raster_side(10**p, "full") for p in range(3, 9)]
    assert sides == [32, 100, 316, 1000, 3162, 10_000]
    assert data.make_mask(1000, "full", 0).all()


# -- weights ---------------------------------------------------------------
def test_every_w_uses_the_same_raster(geometries):
    masks = [g.mask for g in geometries.values()]
    assert all(np.array_equal(masks[0], m) for m in masks[1:])
    assert len({g.n for g in geometries.values()}) == 1


@pytest.mark.parametrize("w", WEIGHTS)
def test_geometry_is_reproducible_and_row_standardized(geometries, w):
    W = geometries[w].op.to_scipy()
    again = build_geometry(1000, w, "holes", 0).op.to_scipy()
    assert (again != W).nnz == 0
    sums = np.asarray(W.sum(axis=1)).ravel()
    np.testing.assert_allclose(sums[sums > 0], 1.0, rtol=1e-12)


def test_knn_has_six_neighbours_and_no_real_spectrum(geometries):
    op = geometries["knn"].op
    W = op.to_scipy()
    assert (np.diff(W.indptr) == data.KNN_K).all()
    assert (W != W.T).nnz > 0
    with pytest.raises(ValueError, match="real"):
        SpatialLag(op, method="cheb")


def test_knn_neighbours_are_the_nearest(geometries):
    """Links reach the nearest cells: at most the jitter beyond the 6th."""
    g = geometries["knn"]
    at = np.argwhere(g.mask).astype(float)
    d = np.linalg.norm(at[:, None] - at[None], axis=2)
    np.fill_diagonal(d, np.inf)
    sixth = np.sort(d, axis=1)[:, data.KNN_K - 1]
    W = g.op.to_scipy()
    farthest = np.array(
        [d[i, W.indices[a:b]].max() for i, (a, b) in enumerate(_rows(W))]
    )
    # each end moves by at most 0.25 sqrt(2), so a distance by twice that,
    # and the comparison of two distances by twice again
    assert (farthest <= sixth + 4 * data.KNN_JITTER * np.sqrt(2)).all()


def _rows(W):
    return zip(W.indptr[:-1], W.indptr[1:], strict=True)


@pytest.mark.parametrize("w", WEIGHTS)
def test_graph_is_the_same_w(geometries, w):
    G, W = geometries[w].graph().sparse, geometries[w].op.to_scipy()
    assert abs(G - W).max() < 1e-15


def test_isolated_cells_are_kept():
    mask = np.ones((20, 20), dtype=bool)
    mask[0, 1] = mask[1, 0] = mask[1, 1] = False  # cell (0, 0) is alone
    op = RasterWeights(mask, contiguity="queen")
    g = data.Geometry(400, "queen", "holes", 0, mask, op)
    s = Scenario("lag", n=400, k=2, rho=0.5, w="queen")
    d = make_dataset(s, 0, 0, g)
    assert g.record["n_isolates"] == 1
    assert len(d.y) == g.n == g.graph().n == 397
    assert np.isfinite(d.X).all()


# -- datasets --------------------------------------------------------------
@pytest.mark.parametrize("w", WEIGHTS)
@pytest.mark.parametrize("rho", [-0.5, 0.95])
@pytest.mark.parametrize("model", ["lag", "error"])
def test_y_solves_the_model(geometries, model, rho, w):
    """The filtered residual is e: the draw that follows the regressors'."""
    s = replace(BASE, model=model, rho=rho, w=w)
    d = make_dataset(s, 0, 3, geometries[w])
    W, n, xb = geometries[w].op.to_scipy(), len(d.y), d.X @ d.beta
    y = d.y.ravel()
    u = y if model == "lag" else y - xb  # what the filter I - rho W acts on
    e = u - rho * (W @ u) - (xb if model == "lag" else 0)
    rng = data.data_rng(s, 0, 3)
    rng.standard_normal(2 * n)  # the two regressors
    np.testing.assert_allclose(e, rng.standard_normal(n), atol=1e-8)


@pytest.mark.parametrize("rho", [-data.KNN_RHO_MAX, data.KNN_RHO_MAX])
def test_knn_is_accurate_up_to_its_rho_limit(geometries, rho):
    g = geometries["knn"]
    d = make_dataset(replace(BASE, w="knn", rho=rho, x="iid"), 0, 0, g)
    y, xb = d.y.ravel(), d.X @ d.beta
    e = y - rho * (g.op.to_scipy() @ y) - xb
    rng = data.data_rng(d.scenario, 0, 0)
    rng.standard_normal(2 * g.n)
    np.testing.assert_allclose(e, rng.standard_normal(g.n), atol=1e-7)


@pytest.mark.parametrize("w", ["rook", "knn"])
def test_blocks_of_regressors_do_not_change_them(monkeypatch, geometries, w):
    s = replace(BASE, w=w, k=20)
    blocks = make_dataset(s, 0, 0, geometries[w]).X
    monkeypatch.setattr(data, "X_BLOCK", 20)
    whole = make_dataset(s, 0, 0, geometries[w]).X
    np.testing.assert_allclose(blocks, whole, rtol=0, atol=1e-12)


@pytest.mark.parametrize("w", WEIGHTS)
def test_regressors(geometries, w):
    """Smooth ones are standardized and spatially smooth; iid ones are not."""
    W = geometries[w].op.to_scipy()
    moran = {}
    for kind in ("smooth", "iid"):
        X = make_dataset(replace(BASE, w=w, x=kind, k=8), 0, 0, geometries[w]).X
        assert X.shape == (geometries[w].n, 9)
        assert (X[:, 0] == 1).all()
        z = X[:, 1:] - X[:, 1:].mean(0)
        moran[kind] = (z * (W @ z)).sum(0) / (z**2).sum(0)
        if kind == "smooth":
            np.testing.assert_allclose(X[:, 1:].mean(0), 0, atol=1e-12)
            np.testing.assert_allclose(X[:, 1:].std(0), 1, rtol=1e-12)
    assert moran["smooth"].min() > 0.4
    assert np.abs(moran["iid"]).max() < 0.15


def test_same_seed_same_hash_in_another_process():
    """Run to run, and with another number of threads.

    The second size is large enough for torch to split its work over threads.
    """
    code = (
        "import json, sys, torch; torch.set_num_threads(int(sys.argv[1]))\n"
        "from benchmarks.engine.data import Scenario, make_dataset\n"
        "print(json.dumps([make_dataset(Scenario('lag', n, k, 0.7, w), 5, 1).hash"
        " for w in ('rook', 'queen', 'knn') for n, k in ((1000, 2), (10_000, 32))]))"
    )
    runs = [
        json.loads(
            subprocess.run(
                [sys.executable, "-W", "ignore", "-c", code, threads],
                capture_output=True,
                text=True,
                check=True,
                cwd=BENCHMARKS.parent,
            ).stdout
        )
        for threads in ("1", "4")
    ]
    here = [
        make_dataset(replace(BASE, w=w, n=n, k=k), 5, 1).hash
        for w in WEIGHTS
        for n, k in ((1000, 2), (10_000, 32))
    ]
    assert runs[0] == runs[1] == here
    assert len(set(here)) == 6


def test_hash_covers_every_part(geometries):
    """Changing any one part of a dataset changes its hash."""
    g = geometries["knn"]
    d = make_dataset(replace(BASE, w="knn"), 0, 0, g)
    y, X, mask, W = d.y.copy(), d.X.copy(), g.mask.copy(), g.op.to_scipy().copy()
    y[5] += 1e-9
    X[5, 1] += 1e-9
    mask[0, 0] ^= True
    free = set(range(g.n)) - set(W.indices[:6]) - {0}
    W.indices[0] = min(free)  # cell 0 gets another neighbour
    link = SimpleNamespace(to_scipy=lambda: W)
    hashes = [
        data._hash(g, d.y, d.X),
        data._hash(g, y, d.X),
        data._hash(g, d.y, X),
        data._hash(replace(g, mask=mask), d.y, d.X),
        data._hash(replace(g, op=link), d.y, d.X),
        data._hash(replace(g, w="rook"), d.y, d.X),
        data._hash(replace(g, w="queen"), d.y, d.X),
    ]
    assert hashes[0] == d.hash
    assert len(set(hashes)) == len(hashes)


def test_replications_redraw_the_data_only(geometries):
    g = geometries["rook"]
    a, b = (make_dataset(BASE, 0, r, g) for r in (0, 1))
    assert a.hash != b.hash
    assert abs(np.corrcoef(a.X[:, 1], b.X[:, 1])[0, 1]) < 0.3
    # not tied to the order of the calls or to the geometry's reuse
    assert make_dataset(BASE, 0, 0).hash == a.hash


def test_scenarios_and_bases_have_their_own_data(geometries):
    """No shared draws between scenarios, nor between neighbouring seeds."""
    others = [replace(BASE, rho=0.3), replace(BASE, model="error"), replace(BASE, k=8)]
    x = [make_dataset(s, 0, 0, geometries["rook"]).X[:, 1] for s in (BASE, *others)]
    assert np.abs(np.corrcoef(x) - np.eye(4)).max() < 0.3
    full = replace(BASE, mask="full", x="iid")
    draws = {make_dataset(full, b, r).X[0, 1] for b in range(4) for r in range(4)}
    assert len(draws) == 16


@pytest.mark.parametrize("side", [32, 100])
@pytest.mark.parametrize("model", ["lag", "error"])
def test_reproduces_the_scaling_data(monkeypatch, model, side):
    """Full rook raster, iid X, k = 2, default_rng(0): scaling.py's data."""
    monkeypatch.syspath_prepend(str(BENCHMARKS))
    raster_scale = importlib.import_module("raster_scale")
    X, y, W = raster_scale.simulate(side, 0.7, model, seed=0)
    s = Scenario(model, n=side**2, k=2, rho=0.7, mask="full", x="iid")
    g = build_geometry(s.n, "rook", "full", 0)
    d = data.simulate(s, g, np.random.default_rng(0))
    np.testing.assert_array_equal(d.X, X)
    np.testing.assert_array_equal(d.y, y)
    assert (g.op.to_scipy() != W).nnz == 0


# -- seeds -----------------------------------------------------------------
def test_probe_seeds():
    seeds = [probe_seeds(BASE, 0, r) for r in range(50)]
    flat = [v for s in seeds for v in s.values()]
    assert len(set(flat)) == 100  # neither shared by replications nor by streams
    assert all(0 <= v < 2**31 for v in flat)
    assert probe_seeds(BASE, 0, 7) == seeds[7]
    assert probe_seeds(replace(BASE, rho=0.3), 0, 7) != seeds[7]
    for v in seeds[0].values():
        torch.Generator().manual_seed(v)


def _drawn(base):
    """What each stream of a base seed draws, without floating-point results."""
    knn = build_geometry(1000, "knn", "holes", base)
    links = knn.op.to_scipy().sorted_indices().indices.astype("<i8")
    return {
        "probes": tuple(probe_seeds(BASE, base, 0).values()),
        "data": int(data.data_rng(BASE, base, 0).integers(2**31)),
        "mask": hashlib.sha256(np.packbits(knn.mask).tobytes()).hexdigest()[:16],
        "links": hashlib.sha256(links.tobytes()).hexdigest()[:16],
    }


@pytest.mark.parametrize("base", [0, 5])
def test_seeds_are_pinned(base):
    """The draws of a seed are part of every stored result: do not change them."""
    assert _drawn(base) == PINNED[base]


def test_keys_are_pinned():
    assert BASE.key == (
        '{"k":2,"mask":"holes","model":"lag","n":1000,"rho":0.7,"w":"rook","x":"smooth"}'
    )
    assert Scenario("lag", 1000.0, 2, 0.7).key == BASE.key
    assert replace(BASE, rho=-0.0).key == replace(BASE, rho=0).key


def test_every_stream_uses_the_base_seed(monkeypatch):
    """Speckle and jitter too, which the holes would otherwise hide."""
    holes = data._holes(0)
    monkeypatch.setattr(data, "_holes", lambda _: holes)
    speckle = [data.make_mask(1000, "holes", b) for b in (0, 1)]
    assert (speckle[0] != speckle[1]).any()
    links = [build_geometry(1000, "knn", "full", b).op.to_scipy() for b in (0, 1)]
    assert (links[0] != links[1]).nnz > 0


PINNED = {
    0: {
        "probes": (1143820245, 1773547138),
        "data": 728903149,
        "mask": "6e5c5950042432dd",
        "links": "668f66cb065be2ff",
    },
    5: {
        "probes": (906510179, 1195810473),
        "data": 318687637,
        "mask": "9188b3c240630427",
        "links": "fdabf632c092a300",
    },
}


# -- sets of true coefficients ---------------------------------------------
SMALL = {"beta_set": "small", "beta_true": (1.0, 0.5, -0.25)}


@pytest.mark.parametrize("x", ["smooth", "iid"])
@pytest.mark.parametrize("model", ["lag", "error"])
def test_sets_share_their_draws(geometries, model, x):
    """Only X beta differs: the regressors, errors and probes are the same."""
    plain = replace(BASE, model=model, x=x)
    named = replace(plain, **SMALL)
    other = replace(plain, beta_set="large", beta_true=(3, 9, -9))
    g = geometries["rook"]
    W = g.op.to_scipy()
    found = []
    for s in (plain, named, other):
        d = make_dataset(s, 0, 1, g)
        y, xb = d.y.ravel(), d.X @ s.beta
        left = y - s.rho * (W @ y)
        e = left - xb if model == "lag" else left - xb + s.rho * (W @ xb)
        found.append((d, e))
        assert d.var_xb == pytest.approx(np.var(xb), rel=1e-12)
    (a, e), *rest = found
    for d, e_too in rest:
        np.testing.assert_array_equal(d.X, a.X)
        np.testing.assert_allclose(e_too, e, atol=1e-9)
        assert d.hash != a.hash
        assert probe_seeds(d.scenario, 0, 1) == probe_seeds(plain, 0, 1)


def test_a_set_with_the_usual_values_gives_the_same_data(geometries):
    named = replace(BASE, beta_set="usual", beta_true=(1, 2, -1))
    a, b = (make_dataset(s, 0, 0, geometries["rook"]) for s in (BASE, named))
    assert (a.hash, a.var_xb) == (b.hash, b.var_xb)


def test_a_set_is_named_in_the_key_without_its_values():
    named = replace(BASE, **SMALL)
    assert '"beta_set":"small"' in named.key
    assert "beta_true" not in named.key
    assert named.seed_key == BASE.seed_key == BASE.key


def test_a_saved_dataset_keeps_its_variance(tmp_path, geometries):
    named = replace(BASE, **SMALL)
    a = make_dataset(named, 0, 0, geometries["rook"])
    data.save_dataset(a, tmp_path / "d")
    b = data.load_dataset(tmp_path / "d", named, 0)
    assert (a.var_xb, a.hash, a.beta.tolist()) == (b.var_xb, b.hash, b.beta.tolist())


@pytest.mark.parametrize("w", ["rook", "knn"])
@pytest.mark.parametrize(("mask", "k"), [("holes", 2), ("full", 8)])
def test_the_size_of_a_saved_dataset(tmp_path, w, mask, k):
    """The room on the disk is checked before the data are simulated."""
    s = Scenario("lag", n=10_000, k=k, rho=0.5, w=w, mask=mask, x="iid")
    data.save_dataset(make_dataset(s, 0, 0), tmp_path / "d")
    size = sum(f.stat().st_size for f in (tmp_path / "d").iterdir())
    assert data.dataset_bytes(s) == pytest.approx(size, rel=0.01)


# -- validation ------------------------------------------------------------
@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"model": "durbin"}, "model"),
        ({"w": "bishop"}, "w must"),
        ({"mask": "tutorial"}, "mask"),
        ({"x": "rough"}, "x must"),
        ({"rho": 1.0}, "rho"),
        ({"rho": float("nan")}, "rho"),
        ({"rho": 0.9995, "w": "knn"}, "kNN"),
        ({"n": 10}, "n must"),
        ({"n": 1000.5}, "n must"),
        ({"k": 0}, "k must"),
        ({"beta_set": "a"}, "belong together"),
        ({"beta_set": "a", "beta_true": (1, 2)}, "3 finite numbers"),
        ({"beta_set": "a", "beta_true": (1, 2, float("inf"))}, "3 finite"),
    ],
)
def test_bad_settings_are_rejected(change, match):
    with pytest.raises(ValueError, match=match):
        replace(BASE, **change)


def test_a_mismatched_geometry_is_rejected(geometries):
    with pytest.raises(ValueError, match="another n, W or mask"):
        make_dataset(replace(BASE, w="queen"), 0, 0, geometries["rook"])
    with pytest.raises(ValueError, match="base seed"):
        make_dataset(BASE, 1, 0, geometries["rook"])
