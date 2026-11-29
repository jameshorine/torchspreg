import warnings

import numpy as np
import pytest
import scipy.sparse as sp
import torch
from _utils import ACCEL, DEVICES, device_dtype

from torchspreg import RasterWeights, SparseWeights, as_operator
from torchspreg.operators import _grid_adjacency


def _row_std(A):
    A = sp.csr_array(A, dtype=float)
    d = np.asarray(A.sum(axis=1)).ravel()
    inv = np.where(d > 0, 1 / np.where(d > 0, d, 1), 0)
    return sp.csr_array(sp.diags_array(inv) @ A)


def _rand_w(n=60, seed=0, density=0.08):
    # built with numpy: sp.random_array's rng= keyword needs scipy >= 1.15
    rng = np.random.default_rng(seed)
    A = rng.random((n, n)) * (rng.random((n, n)) < density)
    np.fill_diagonal(A, 0)
    return _row_std(A)


@pytest.mark.parametrize("device", DEVICES)
def test_sparse_matmat_rmatmat(device):
    W = _rand_w()
    dtype = device_dtype(device)
    op = SparseWeights(W, device=device, dtype=dtype)
    X = np.random.default_rng(1).standard_normal((W.shape[0], 3))
    Xt = torch.from_numpy(X).to(device, dtype)
    tol = 1e-12 if dtype == torch.float64 else 1e-5
    np.testing.assert_allclose(op.matmat(Xt).cpu().double().numpy(), W @ X, atol=tol)
    np.testing.assert_allclose(op.rmatmat(Xt).cpu().double().numpy(), W.T @ X, atol=tol)
    # vectors keep their shape
    v = op.matmat(Xt[:, 0])
    assert v.shape == (W.shape[0],)


def test_matmat_autograd():
    W = _rand_w()
    op = SparseWeights(W)
    x = torch.randn(W.shape[0], dtype=torch.float64, requires_grad=True)
    c = torch.randn(W.shape[0], dtype=torch.float64)
    (c * op.matmat(x)).sum().backward()
    np.testing.assert_allclose(x.grad.numpy(), W.T @ c.numpy(), atol=1e-12)
    assert torch.autograd.gradcheck(
        lambda z: op.matmat(z),
        (torch.randn(W.shape[0], 2, dtype=torch.float64, requires_grad=True),),
    )


def test_structure_path_and_bipartite():
    # path 0-1-2 (bipartite) + triangle 3-4-5 + isolate 6
    A = sp.lil_array((7, 7))
    for i, j in [(0, 1), (1, 2), (3, 4), (4, 5), (3, 5)]:
        A[i, j] = A[j, i] = 1
    op = SparseWeights(_row_std(A))
    assert op.row_standardized and op.symmetric_pattern and op.symmetrizable
    assert (op.n_unit, op.n_negunit, op.n_isolates) == (2, 1, 1)
    # eigenvalue multiplicities agree with the dense spectrum
    ev = np.linalg.eigvals(_row_std(A).toarray())
    assert np.isclose(ev, 1).sum() == 2
    assert np.isclose(ev, -1).sum() == 1
    W = _row_std(A).toarray()
    assert np.isclose(op.trace_w2, np.trace(W @ W))


def test_structure_knn_not_symmetrizable(baltim):
    op = as_operator(baltim["w"])
    assert op.row_standardized
    assert not op.symmetric_pattern
    assert not op.symmetrizable


def test_inverse_distance_symmetric_is_symmetrizable():
    rng = np.random.default_rng(3)
    pts = rng.random((30, 2))
    D = np.linalg.norm(pts[:, None] - pts[None], axis=-1)
    C = np.where(D > 0, 1 / np.where(D > 0, D, 1), 0)
    op = SparseWeights(C)
    assert op.symmetrizable and not op.row_standardized


def _w_with_explicit_zero():
    from libpysal.weights import W

    with warnings.catch_warnings():  # islands, libpysal's own deprecations
        warnings.simplefilter("ignore")
        return W({0: [1, 2], 1: [0], 2: [0]}, {0: [1.0, 0.0], 1: [1.0], 2: [1.0]})


@pytest.mark.parametrize("build", [SparseWeights, as_operator])
def test_callers_sparse_matrix_unchanged(build):
    """Regression: the clean-up (eliminate_zeros, ...) used to run in place."""
    w = _w_with_explicit_zero()
    S = w.sparse
    before = (S.nnz, S.data.copy(), S.indices.copy(), S.indptr.copy())
    assert before[0] == 4 and 0.0 in before[1]  # the explicit zero is stored
    op = build(S)
    assert op.to_scipy().nnz == 3
    after = (S.nnz, S.data, S.indices, S.indptr)
    assert after[0] == before[0]
    for a, b in zip(after[1:], before[1:], strict=True):
        np.testing.assert_array_equal(a, b)
    assert w.sparse.nnz == 4  # libpysal's cached matrix too


def test_as_operator_keeps_w_sparse():
    w = _w_with_explicit_zero()
    as_operator(w)  # through w.sparse
    assert w.sparse.nnz == 4 and 0.0 in w.sparse.data


class TestAsOperator:
    def test_from_w_and_graph_agree(self, columbus):
        a = as_operator(columbus["w"]).to_scipy()
        b = as_operator(columbus["graph"]).to_scipy()
        assert abs(a - b).max() < 1e-14

    def test_rejects_nonzero_diagonal(self):
        with pytest.raises(ValueError, match="diagonal"):
            as_operator(np.eye(3))

    def test_rejects_non_square(self):
        with pytest.raises(ValueError, match="square"):
            as_operator(np.zeros((3, 4)))

    def test_rejects_nonfinite(self):
        W = np.array([[0, np.nan], [1.0, 0]])
        with pytest.raises(ValueError, match="non-finite"):
            as_operator(W)

    def test_n_mismatch(self, columbus):
        with pytest.raises(ValueError, match="observations"):
            as_operator(columbus["w"], n=10)

    def test_warns_not_row_standardized(self):
        A = np.array([[0, 1.0], [1.0, 0]]) * 2
        with pytest.warns(UserWarning, match="row-standardized"):
            as_operator(A)

    def test_passthrough_and_move(self, columbus):
        op = as_operator(columbus["w"])
        assert as_operator(op) is op
        op32 = as_operator(op, dtype=torch.float32)
        assert op32.dtype == torch.float32

    def test_bad_type(self):
        with pytest.raises(TypeError):
            as_operator(np.zeros(3))


# ---------------------------------------------------------------------------
# raster
# ---------------------------------------------------------------------------
def _mask(shape=(9, 11), seed=0, holes=0.2):
    rng = np.random.default_rng(seed)
    return rng.random(shape) > holes


@pytest.mark.parametrize("contiguity", ["rook", "queen"])
def test_raster_matches_sparse(contiguity):
    mask = _mask()
    mask[0, :] = False
    mask[4, 4] = True
    op = RasterWeights(mask, contiguity=contiguity)
    W = op.to_scipy()
    X = np.random.default_rng(2).standard_normal((op.n, 2))
    Xt = torch.from_numpy(X)
    np.testing.assert_allclose(op.matmat(Xt).numpy(), W @ X, atol=1e-13)
    np.testing.assert_allclose(op.rmatmat(Xt).numpy(), W.T @ X, atol=1e-13)
    ref = SparseWeights(W)
    for key in ("n_unit", "n_negunit", "n_isolates"):
        assert getattr(op, key) == getattr(ref, key), key
    assert np.isclose(op.trace_w2, ref.trace_w2)


def test_raster_isolates_and_full_grid():
    mask = np.zeros((5, 5), dtype=bool)
    mask[0, 0] = mask[4, 4] = True  # two isolates
    mask[2, 1:4] = True  # a row of three
    op = RasterWeights(mask, contiguity="queen")
    assert op.n_isolates == 2
    assert op.n_unit == 1 and op.n_negunit == 1  # a path is bipartite
    out = op.matmat(torch.ones(op.n, dtype=torch.float64))
    assert out[0] == 0 and out[-1] == 0
    full = RasterWeights(np.ones((4, 6), dtype=bool), contiguity="rook")
    np.testing.assert_allclose(
        full.matmat(torch.ones(24, dtype=torch.float64)).numpy(), np.ones(24)
    )


def test_raster_queen_bipartite_diagonal_chain():
    mask = np.eye(5, dtype=bool)  # diagonal chain: a path, no triangle
    op = RasterWeights(mask, contiguity="queen")
    assert (op.n_unit, op.n_negunit) == (1, 1)
    ev = np.linalg.eigvals(op.to_scipy().toarray())
    assert np.isclose(ev, -1).sum() == 1


def test_raster_flatten_roundtrip():
    mask = _mask((6, 7), seed=4)
    op = RasterWeights(mask)
    grid = np.arange(42.0).reshape(6, 7)
    v = op.flatten(grid)
    np.testing.assert_array_equal(v, grid[mask])
    back = op.unflatten(v)
    np.testing.assert_array_equal(back[mask], grid[mask])
    assert np.isnan(back[~mask]).all()
    with pytest.raises(ValueError):
        op.flatten(np.zeros((3, 3)))


def test_raster_bad_args():
    with pytest.raises(ValueError):
        RasterWeights(np.ones(5, dtype=bool))
    with pytest.raises(ValueError):
        RasterWeights(np.ones((3, 3), dtype=bool), contiguity="bishop")


def test_grid_adjacency_counts():
    A = _grid_adjacency(np.ones((3, 3), dtype=bool), "queen")
    assert A.sum() == 2 * (2 * 3 * 2 + 2 * 2 * 2)  # 12 rook + 8 diagonal edges


@pytest.mark.parametrize("rook", [True, False])
@pytest.mark.parametrize("descending_y", [True, False])
def test_raster_matches_libpysal_graph(rook, descending_y):
    xr = pytest.importorskip("xarray")
    pytest.importorskip("numba")
    from libpysal.graph import Graph

    rng = np.random.default_rng(5)
    H, Wd = 8, 10
    data = rng.standard_normal((H, Wd))
    nodata = -9999.0
    data[rng.random((H, Wd)) < 0.2] = nodata
    data[3, 3] = nodata
    ys = np.arange(H, dtype=float)[::-1] if descending_y else np.arange(H, dtype=float)
    da = xr.DataArray(
        data,
        dims=("y", "x"),
        coords={"y": ys, "x": np.arange(Wd, dtype=float)},
        attrs={"nodata": nodata},
    )
    g = Graph.build_raster_contiguity(da, rook=rook).transform("r")
    op = RasterWeights.from_dataarray(da, contiguity="rook" if rook else "queen")
    assert op.n == g.n

    # map both orderings onto (y, x) labels
    ours = op.flatten(np.stack(np.meshgrid(ys, da.x.values, indexing="ij"), -1))
    our_labels = [tuple(r) for r in ours]
    pos = {lab: i for i, lab in enumerate(our_labels)}
    perm = np.array([pos[tuple(float(v) for v in lab)] for lab in g.unique_ids])
    Wg = sp.csr_array(g.sparse)
    Wo = op.to_scipy()[perm][:, perm]
    assert abs(Wg - Wo).max() < 1e-14

    # observation order is C order over the array, as in libpysal's to_series
    v = op.flatten(data)
    np.testing.assert_array_equal(
        v, da.to_series()[da.to_series() != nodata].to_numpy()
    )


@pytest.mark.parametrize("device", ACCEL)
def test_raster_on_accelerator(device):
    mask = _mask((30, 40), seed=6)
    op = RasterWeights(mask, contiguity="queen", device=device, dtype=torch.float32)
    W = op.to_scipy()
    X = np.random.default_rng(0).standard_normal((op.n, 3))
    out = op.matmat(torch.from_numpy(X).float().to(device)).cpu().double().numpy()
    np.testing.assert_allclose(out, W @ X, atol=1e-5)


def test_moved_dtype():
    # #116: a float64 operator moved to MPS takes the device default (float32)
    from torchspreg._config import moved_dtype

    f32, f64 = torch.float32, torch.float64
    assert moved_dtype(f64, "mps", None) is None
    assert moved_dtype(f64, torch.device("mps"), f32) is f32
    assert moved_dtype(f64, "mps", f64) is f64  # explicit: still rejected later
    assert moved_dtype(f64, "cpu", None) is f64
    assert moved_dtype(f32, "cuda", None) is f32
    assert moved_dtype(f64, None, None) is f64


@pytest.mark.parametrize("device", ACCEL)
def test_float64_operator_to_accelerator(device):
    from torchspreg import KernelWeights, SpatialLag

    mask = _mask((12, 15), seed=3)
    W = _rand_w()
    ops = [RasterWeights(mask, "rook"), SparseWeights(W)]
    ops.append(KernelWeights(sp.csr_array(W), dtype=torch.float64))
    expected = device_dtype(device)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for op in ops:
            moved = op.to(device)
            assert moved.device.type == device and moved.dtype == expected
        fit = SpatialLag(ops[0], device=device, method="cheb")
    assert fit.op.dtype == expected
    if device == "mps":
        with pytest.raises(TypeError, match="float64"):
            ops[0].to(device, torch.float64)
