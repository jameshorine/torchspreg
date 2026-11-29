"""Exact trace kernels, weighted forms and GM moment operators (issue #3)."""

import warnings

import geopandas as gpd
import libpysal
import numpy as np
import pytest
import scipy.sparse as sp
import torch
from _utils import ACCEL
from libpysal.graph import Graph
from spreg.error_sp_het import get_vc_het
from spreg.utils import get_A1_het, get_A1_hom, get_A2_hom

from torchspreg import operators
from torchspreg.operators import (
    A1Operator,
    A2Operator,
    RasterWeights,
    SparseWeights,
    WeightsOperator,
)

RTOL = 1e-12
KINDS = ("w*w", "w*wt", "wtw*w", "wtw*wtw")
SCALARS = ("s0", "s1", "trace_wtw", "trace_w2", "trace_wtww", "frob_wtw")


def _quiet_W(build):
    with warnings.catch_warnings():  # islands / disconnected components
        warnings.simplefilter("ignore")
        return build()


def _shp_graph(name, **kw):
    gdf = gpd.read_file(libpysal.examples.get_path(name))
    if "k" in kw:
        return Graph.build_knn(gdf, **kw)
    return Graph.build_contiguity(gdf, **kw)


def _libpysal_w(case, transform):
    if case == "columbus_queen":
        w = _quiet_W(lambda: _shp_graph("columbus.shp", rook=False).to_W())
    elif case == "columbus_rook":
        w = _quiet_W(lambda: _shp_graph("columbus.shp", rook=True).to_W())
    elif case == "baltim_q":
        path = libpysal.examples.get_path("baltim_q.gal")
        w = _quiet_W(lambda: libpysal.io.open(path).read())
    elif case == "baltim_knn4":
        w = _quiet_W(lambda: _shp_graph("baltim.shp", k=4).to_W())
    else:  # NCOVR is downloaded on demand by libpysal; skip when absent
        try:
            path = libpysal.examples.get_path("NAT.shp")
        except Exception:
            path = None
        if path is None:
            pytest.skip("NCOVR example not installed")
        gdf = gpd.read_file(path)
        w = _quiet_W(lambda: Graph.build_contiguity(gdf, rook=False).to_W())
    _quiet_W(lambda: setattr(w, "transform", transform))
    return w


@pytest.mark.parametrize("transform", ["r", "b"])
@pytest.mark.parametrize(
    "case", ["columbus_queen", "columbus_rook", "baltim_q", "baltim_knn4", "ncovr"]
)
def test_matches_libpysal(case, transform):
    w = _libpysal_w(case, transform)
    op = SparseWeights(w.sparse)
    W = sp.csr_array(w.sparse)
    WtW = W.T @ W
    targets = {
        "s0": w.s0,
        "s1": w.s1,
        "trace_w2": w.trcW2,
        "trace_wtw": w.trcWtW,
        "trace_wtww": (WtW * W.T).sum(),
        "frob_wtw": (WtW.data**2).sum(),
    }
    for key, ref in targets.items():
        np.testing.assert_allclose(getattr(op, key), ref, rtol=RTOL, err_msg=key)
    np.testing.assert_allclose(op.s1, w.trcWtW_WW, rtol=RTOL)
    np.testing.assert_allclose(op.diag_wtw.numpy(), w.diagWtW, rtol=RTOL)
    # the forms reduce to the traces at e = 1
    ones = np.ones(op.n)
    for key, kind in operators._TRACE_FORM.items():
        np.testing.assert_allclose(
            op.hadamard_form(ones, kind), targets[key], rtol=RTOL
        )


# ---------------------------------------------------------------------------
# GM operators and weighted forms against dense formulas
# ---------------------------------------------------------------------------
@pytest.fixture
def col(columbus):
    W = sp.csr_array(columbus["w"].sparse)
    rng = np.random.default_rng(0)
    return {
        "op": SparseWeights(W),
        "W": W,
        "D": W.toarray(),
        "V": rng.standard_normal((W.shape[0], 3)),
        "e": rng.random(W.shape[0]),
    }


def test_weighted_forms_dense(col):
    D, e, op = col["D"], col["e"], col["op"]
    WtW = D.T @ D
    dense = {
        "w*w": e @ (D * D) @ e,
        "w*wt": e @ (D * D.T) @ e,
        "wtw*w": e @ (WtW * D) @ e,
        "wtw*wtw": e @ (WtW * WtW) @ e,
    }
    for kind, ref in dense.items():
        np.testing.assert_allclose(op.hadamard_form(e, kind), ref, rtol=RTOL)
    # tensors are accepted too
    np.testing.assert_allclose(
        op.hadamard_form(torch.from_numpy(e), "w*w"), dense["w*w"], rtol=RTOL
    )


@pytest.mark.parametrize(
    "kind, ref",
    [
        ("het", get_A1_het),
        ("hom", lambda s: get_A1_hom(s)),
        ("hom_sc", lambda s: get_A1_hom(s, scalarKP=True)),
    ],
)
def test_a1_matches_spreg(col, kind, ref):
    op, W, V, e = col["op"], col["W"], col["V"], col["e"]
    A1 = sp.csr_array(ref(sp.csr_matrix(W)))
    a1 = A1Operator(op, kind)
    np.testing.assert_allclose(
        a1.matmat(torch.from_numpy(V)).numpy(), A1 @ V, rtol=RTOL, atol=1e-14
    )
    np.testing.assert_allclose(
        (a1 @ torch.from_numpy(V[:, 0])).numpy(), A1 @ V[:, 0], rtol=RTOL, atol=1e-14
    )
    Ad = A1.toarray()
    A2d = get_A2_hom(sp.csr_matrix(W)).toarray()
    np.testing.assert_allclose(a1.diag.numpy(), np.diag(Ad), rtol=RTOL, atol=1e-14)
    np.testing.assert_allclose(a1.trace_sq, np.trace(Ad @ Ad), rtol=RTOL)
    np.testing.assert_allclose(a1.trace_a2, np.trace(Ad @ A2d), rtol=RTOL)
    psi = get_vc_het(sp.csr_matrix(W), sp.csr_matrix(A1), sp.diags_array(e))
    np.testing.assert_allclose(a1.psi_het(e), psi, rtol=RTOL)


def test_a2_matches_spreg(col):
    op, W, V = col["op"], col["W"], col["V"]
    A2 = get_A2_hom(sp.csr_matrix(W))
    a2 = A2Operator(op)
    np.testing.assert_allclose(
        a2.matmat(torch.from_numpy(V)).numpy(), A2 @ V, rtol=RTOL, atol=1e-14
    )
    A2d = A2.toarray()
    np.testing.assert_allclose(a2.trace_sq, np.trace(A2d @ A2d), rtol=RTOL)


def test_a1_autograd(col):
    a1 = A1Operator(col["op"], "hom")
    x = torch.randn(a1.n, 2, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(a1.matmat, (x,))


# ---------------------------------------------------------------------------
# raster closed forms
# ---------------------------------------------------------------------------
def _holes(shape, seed=0, frac=0.15):
    mask = np.random.default_rng(seed).random(shape) > frac
    mask[10:14, 20:30] = False  # a block hole
    return mask


@pytest.mark.parametrize("contiguity", ["rook", "queen"])
def test_raster_matches_sparse(contiguity):
    r = RasterWeights(_holes((50, 50)), contiguity=contiguity)
    s = SparseWeights(r.to_scipy())
    for key in SCALARS:
        np.testing.assert_allclose(
            getattr(r, key), getattr(s, key), rtol=RTOL, atol=1e-12, err_msg=key
        )
    np.testing.assert_allclose(r.diag_wtw.numpy(), s.diag_wtw.numpy(), rtol=RTOL)
    e = np.random.default_rng(1).random(r.n)
    for kind in KINDS:
        np.testing.assert_allclose(
            r.hadamard_form(e, kind), s.hadamard_form(e, kind), rtol=RTOL, atol=1e-12
        )
    V = torch.from_numpy(np.random.default_rng(2).standard_normal((r.n, 2)))
    for kind in ("het", "hom_sc"):
        np.testing.assert_allclose(
            A1Operator(r, kind).matmat(V).numpy(),
            A1Operator(s, kind).matmat(V).numpy(),
            rtol=RTOL,
            atol=1e-14,
        )
        np.testing.assert_allclose(
            A1Operator(r, kind).psi_het(e), A1Operator(s, kind).psi_het(e), rtol=RTOL
        )


@pytest.mark.parametrize("holes", [False, True])
@pytest.mark.parametrize("contiguity", ["rook", "queen"])
def test_raster_without_csr(monkeypatch, contiguity, holes):
    # 10^6 cells: benchmarks/scale/test_operators.py
    shape = (100, 100)
    mask = _holes(shape, seed=3) if holes else np.ones(shape, dtype=bool)
    r = RasterWeights(mask, contiguity=contiguity)
    assert r.n > 8_000
    # any CSR construction (or SciPy at all) from here on fails
    monkeypatch.setattr(operators, "sp", None)
    monkeypatch.setattr(RasterWeights, "to_scipy", None)
    vals = {key: getattr(r, key) for key in SCALARS}
    assert vals["s0"] == r.n - r.n_isolates
    np.testing.assert_allclose(vals["s1"], vals["trace_wtw"] + vals["trace_w2"])
    np.testing.assert_allclose(float(r.diag_wtw.sum()), vals["trace_wtw"], rtol=RTOL)
    if contiguity == "rook":
        assert vals["trace_wtww"] == 0.0  # bipartite: odd traces vanish
    ones = torch.ones(r.n, dtype=torch.float64)
    for key, kind in operators._TRACE_FORM.items():
        np.testing.assert_allclose(r.hadamard_form(ones, kind), vals[key], rtol=RTOL)
    a1 = A1Operator(r, "het")
    assert np.isfinite(a1.trace_sq) and np.isfinite(a1.psi_het(ones)).all()


# ---------------------------------------------------------------------------
# Hutchinson estimates and fallbacks
# ---------------------------------------------------------------------------
class _ProductsOnly(WeightsOperator):
    """An operator with no stored values: only products with W and W'."""

    def __init__(self, W):
        self._W = SparseWeights(W)
        self.n, self.device, self.dtype = self._W.n, self._W.device, self._W.dtype

    def _matmat(self, X):
        return self._W._matmat(X)

    def _rmatmat(self, X):
        return self._W._rmatmat(X)


@pytest.mark.parametrize("dataset", ["columbus", "baltim"])
def test_hutchinson_within_4_se(dataset, request):
    W = sp.csr_array(request.getfixturevalue(dataset)["w"].sparse)
    op = SparseWeights(W)
    e = np.random.default_rng(4).random(op.n)
    for kind in KINDS:
        for weights in (None, e):
            est, se = op.estimate(kind, weights, probes=64, seed=0)
            exact = op.hadamard_form(np.ones(op.n) if weights is None else e, kind)
            assert se > 0 and abs(est - exact) <= 4 * se, (kind, est, exact, se)
    est, se = op.estimate("trace_wtww")
    assert abs(est - op.trace_wtww) <= 4 * se


def test_fallback_for_products_only(columbus):
    W = sp.csr_array(columbus["w"].sparse)
    exact, approx = SparseWeights(W), _ProductsOnly(W)
    assert exact.estimate_se == {}
    np.testing.assert_allclose(approx.s0, exact.s0, rtol=RTOL)  # one product
    for key in operators._TRACE_FORM:
        val, se = getattr(approx, key), approx.estimate_se[key]
        assert abs(val - getattr(exact, key)) <= 4 * se, key
    d, d_se = approx.diag_wtw.numpy(), approx.estimate_se["diag_wtw"]
    assert np.mean(np.abs(d - exact.diag_wtw.numpy()) <= 4 * d_se + 1e-15) > 0.95
    e = np.random.default_rng(5).random(W.shape[0])
    val = approx.hadamard_form(e, "wtw*wtw")
    assert (
        abs(val - exact.hadamard_form(e, "wtw*wtw"))
        <= 4 * approx.estimate_se["wtw*wtw"]
    )


# ---------------------------------------------------------------------------
# devices, caching and errors
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("device", ACCEL)
def test_forms_on_accelerator(device, columbus):
    W = sp.csr_array(columbus["w"].sparse)
    ref = SparseWeights(W)
    e = np.random.default_rng(6).random(W.shape[0])
    for op in (
        SparseWeights(W, device=device, dtype=torch.float32),
        RasterWeights(_holes((30, 40)), device=device, dtype=torch.float32),
    ):
        cpu = ref if isinstance(op, SparseWeights) else RasterWeights(op.mask)
        ee = e if op.n == ref.n else np.random.default_rng(7).random(op.n)
        for kind in KINDS:
            np.testing.assert_allclose(
                op.hadamard_form(torch.from_numpy(ee).float().to(device), kind),
                cpu.hadamard_form(ee, kind),
                rtol=1e-5,
            )
        assert op.diag_wtw.device.type == device
        np.testing.assert_allclose(op.trace_wtww, cpu.trace_wtww, rtol=RTOL)
        out = A1Operator(op, "het").matmat(torch.ones(op.n, device=device))
        assert out.device.type == device


def test_to_shares_cached_scalars(col):
    op = col["op"]
    frob = op.frob_wtw
    op32 = op.to(dtype=torch.float32)
    assert "frob_wtw" in op32._structure and op32.frob_wtw == frob
    assert op32.diag_wtw.dtype == torch.float32


def test_errors(col):
    op = col["op"]
    with pytest.raises(ValueError, match="kind"):
        op.hadamard_form(col["e"], "w*w*w")
    with pytest.raises(ValueError, match="values"):
        op.hadamard_form(col["e"][:-1], "w*w")
    with pytest.raises(ValueError, match="unknown"):
        op.estimate("trace_ww")
    with pytest.raises(ValueError, match="probes"):
        op.estimate("w*w", probes=1)
    with pytest.raises(ValueError, match="values"):
        op.estimate("w*w", col["e"][:-1])
    with pytest.raises(ValueError, match="kind"):
        A1Operator(op, "iv")


def test_empty_and_isolates():
    # isolated rows and columns, a one-way link, and no reciprocal pair
    W = sp.csr_array(np.array([[0, 1.0, 0, 0], [0, 0, 0, 0], [0.5, 0, 0, 0], [0] * 4]))
    op = SparseWeights(W)
    D = W.toarray()
    assert op.trace_w2 == 0.0
    np.testing.assert_allclose(op.trace_wtww, np.trace(D.T @ D @ D), atol=1e-15)
    np.testing.assert_allclose(op.frob_wtw, ((D.T @ D) ** 2).sum(), rtol=RTOL)
    empty = SparseWeights(sp.csr_array((3, 3)))
    assert [getattr(empty, key) for key in SCALARS] == [0.0] * len(SCALARS)


def test_wtw_on_pattern_in_small_chunks(baltim):
    W = sp.csr_array(baltim["w"].sparse)
    n = W.shape[0]
    row = np.repeat(np.arange(n), np.diff(W.indptr))
    ref = (W.T @ W).toarray()[row, W.indices]
    for chunk in (1, 7, 1 << 22):  # chunks smaller than a row's pairs included
        g = operators._wtw_on_pattern(W, row * n + W.indices, chunk=chunk)
        np.testing.assert_allclose(g, ref, rtol=RTOL)
