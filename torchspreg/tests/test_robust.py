import copy
import functools
from types import SimpleNamespace

import geopandas as gpd
import libpysal
import numpy as np
import pytest
import scipy.sparse as sp
import spreg
import torch
from _utils import ACCEL, DEVICES, device_dtype
from libpysal.graph import Graph
from libpysal.weights import Kernel
from libpysal.weights.util import get_points_array

from torchspreg.operators import as_operator
from torchspreg.robust import (
    KernelWeights,
    as_kernel,
    check_robust,
    hac_multi,
    robust_psi0,
    robust_vm,
)

# dataset: (shapefile, y, x, yend, q), as in spreg's tests
SPECS = {
    "columbus": ("columbus.shp", "HOVAL", ["INC"], ["CRIME"], ["DISCBD"]),
    "baltim": ("baltim.shp", "PRICE", ["NROOM", "AGE"], ["SQFT"], ["LOTSZ"]),
}


@functools.cache
def _data(name):
    shp, y, x, yend, q = SPECS[name]
    gdf = gpd.read_file(libpysal.examples.get_path(shp))
    col = lambda c: gdf[c].to_numpy(dtype=float)  # noqa: E731
    # centroids, as Kernel.from_shapefile / from_dataframe use
    pts = get_points_array(gdf.geometry)
    gwk = Kernel(pts, k=5, function="triangular", fixed=False)
    if name == "columbus":
        g = Graph.build_contiguity(gdf, rook=False)
    else:
        g = Graph.build_knn(gdf, k=4)
    w = g.transform("r").to_W()
    return SimpleNamespace(
        y=col([y]), x=col(x), yend=col(yend), q=col(q), w=w, gwk=gwk, pts=pts, gdf=gdf
    )


def _fit(model, d, **kw):
    if model == "OLS":
        return spreg.OLS(d.y, np.hstack([d.x, d.yend]), nonspat_diag=False, **kw)
    if model == "TSLS":
        return spreg.TSLS(d.y, d.x, d.yend, d.q, **kw)
    return spreg.GM_Lag(d.y, np.hstack([d.x, d.yend]), w=d.w, **kw)


# ---------------------------------------------------------------------------
# parity with spreg
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["columbus", "baltim"])
@pytest.mark.parametrize("model", ["OLS", "TSLS", "GM_Lag"])
@pytest.mark.parametrize("robust", ["white", "hac"])
def test_vm_matches_spreg(name, model, robust):
    d = _data(name)
    hac = robust == "hac"
    ref = _fit(model, d, robust=robust, gwk=d.gwk if hac else None)
    plain = _fit(model, d)
    sig2n_k = model == "OLS"  # spreg's defaults
    for gwk in (d.gwk, KernelWeights(d.gwk)) if hac else (None,):
        vm = robust_vm(plain, gwk=gwk, sig2n_k=sig2n_k)
        np.testing.assert_allclose(vm, ref.vm, rtol=1e-8, atol=0)


@pytest.mark.parametrize("model", ["OLS", "GM_Lag"])
def test_graph_kernel_matches_spreg(model):
    d = _data("columbus")
    g = Graph.build_kernel(
        d.gdf.centroid, kernel="triangular", k=5, bandwidth="adaptive"
    ).assign_self_weight(1)
    K = check_robust("HAC", g, n=49)
    ref = _fit(model, d, robust="hac", gwk=d.gwk)
    vm = robust_vm(_fit(model, d), gwk=K)
    np.testing.assert_allclose(vm, ref.vm, rtol=1e-8, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("robust", ["white", "hac"])
def test_vm_on_device(device, robust):
    d = _data("baltim")
    plain = _fit("TSLS", d)
    dtype = device_dtype(device)
    gwk = KernelWeights(d.gwk, device=device, dtype=dtype) if robust == "hac" else None
    reg = SimpleNamespace(
        h=torch.from_numpy(plain.h).to(dtype).to(device),
        u=torch.from_numpy(plain.u).to(dtype).to(device),
        varb=torch.from_numpy(plain.varb),
        zthhthi=plain.zthhthi,
    )
    vm = robust_vm(reg, gwk=gwk)
    ref = robust_vm(plain, gwk=d.gwk if robust == "hac" else None)
    assert vm.dtype == np.float64 and vm.shape == ref.shape
    rtol = 1e-12 if dtype == torch.float64 else 1e-4
    np.testing.assert_allclose(vm, ref, rtol=rtol, atol=0)


def test_white_sig2n_k_and_psi0():
    d = _data("columbus")
    plain = _fit("OLS", d)
    xu = plain.x * plain.u
    np.testing.assert_allclose(robust_psi0(plain.x, plain.u), xu.T @ xu, rtol=1e-13)
    K = d.gwk.sparse
    np.testing.assert_allclose(
        robust_psi0(plain.x, plain.u.ravel(), d.gwk), xu.T @ (K @ xu), rtol=1e-13
    )
    a, b = robust_vm(plain), robust_vm(plain, sig2n_k=True)
    np.testing.assert_allclose(b, a * plain.n / (plain.n - plain.k), rtol=1e-14)
    # HAC ignores sig2n_k, as spreg
    np.testing.assert_array_equal(
        robust_vm(plain, d.gwk), robust_vm(plain, d.gwk, sig2n_k=True)
    )


def test_hac_multi_matches_spreg():
    d = _data("columbus")
    x = np.hstack([np.ones((49, 1)), d.x, d.yend])
    regime = np.arange(49) % 2
    u = np.zeros((49, 1))
    multi = {}
    for r in (0, 1):
        m = spreg.OLS(d.y[regime == r], x[regime == r, 1:], nonspat_diag=False)
        u[regime == r] = m.u
        multi[r] = SimpleNamespace(xtxi=m.xtxi)
    kr = x.shape[1]
    reg = SimpleNamespace(
        hac_var=x, u=u, multi=multi, kr=kr, vm=np.zeros((2 * kr, 2 * kr)), name_gwk="K"
    )
    ref = copy.deepcopy(reg)
    spreg.robust.hac_multi(ref, d.gwk, constant=True)
    hac_multi(reg, KernelWeights(d.gwk), constant=True)
    np.testing.assert_allclose(reg.vm, ref.vm, rtol=1e-12, atol=0)
    assert reg.multi[1].robust == "hac" and reg.multi[1].name_gwk == "K"
    # without a constant, one is added (spreg's own path breaks on this)
    reg2 = SimpleNamespace(**{**vars(copy.deepcopy(ref)), "hac_var": x[:, 1:]})
    hac_multi(reg2, d.gwk)
    np.testing.assert_allclose(reg2.vm, ref.vm, rtol=1e-12, atol=0)


# ---------------------------------------------------------------------------
# kernel weights
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["columbus", "baltim"])
@pytest.mark.parametrize(
    "function", ["triangular", "uniform", "quadratic", "quartic", "gaussian"]
)
@pytest.mark.parametrize("fixed", [True, False])
def test_kernel_from_coordinates_matches_libpysal(name, function, fixed):
    d = _data(name)
    for kw in ({}, {"diagonal": True}, {"bandwidth": 2.0 * np.median(d.pts.std(0))}):
        kern = Kernel(d.pts, k=5, function=function, fixed=fixed, **kw)
        K = KernelWeights.from_coordinates(
            d.pts, k=5, function=function, fixed=fixed, **kw
        )
        ours, ref = K.to_scipy(), sp.csr_array(kern.sparse)
        # same sparsity pattern, then entrywise relative agreement
        assert abs((ours != 0).astype(int) - (ref != 0).astype(int)).nnz == 0
        r = ref.tocoo()
        np.testing.assert_allclose(ours[r.row, r.col], r.data, rtol=1e-12, atol=0)
        np.testing.assert_allclose(K.bandwidth, kern.bandwidth.ravel(), rtol=1e-12)


def test_kernel_from_dataframe_and_gaussian_normalize():
    d = _data("baltim")
    ref = Kernel.from_dataframe(d.gdf, k=5, function="gaussian", normalize=False)
    K = KernelWeights.from_coordinates(d.gdf, k=5, function="gaussian", normalize=False)
    np.testing.assert_allclose(K.to_scipy().toarray(), ref.sparse.toarray(), rtol=1e-12)
    assert K.unit_diagonal and K.function == "gaussian"
    K2 = KernelWeights.from_coordinates(d.pts, k=5, function="gaussian")
    assert not K2.unit_diagonal  # 1/sqrt(2 pi) on the diagonal
    with pytest.raises(ValueError, match="diagonal"):
        check_robust("hac", K2)


def test_kernel_validation_and_conversion():
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        KernelWeights(np.array([[1.0, -0.1], [0.0, 1.0]]))
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        KernelWeights(np.array([[1.0, 1.5], [0.0, 1.0]]))
    with pytest.raises(ValueError, match="square"):
        KernelWeights(np.ones((2, 3)))
    with pytest.raises(ValueError, match="non-finite"):
        KernelWeights(np.array([[1.0, np.nan], [0.0, 1.0]]))
    K = KernelWeights.from_coordinates(_data("columbus").pts, k=5, fixed=False)
    assert as_kernel(K) is K and as_kernel(K, device="cpu") is K
    K32 = as_kernel(K, dtype=torch.float32)
    assert isinstance(K32, KernelWeights) and K32.dtype == torch.float32
    assert K32.function == "triangular" and K32.bandwidth is K.bandwidth
    with pytest.raises(ValueError, match="observations"):
        as_kernel(K, n=50)
    assert K.unit_diagonal and "KernelWeights(n=49" in repr(K)
    with pytest.raises(ValueError, match="between 1 and n - 1"):
        KernelWeights.from_coordinates(np.zeros((3, 2)), k=3)
    # kernel weights are not spatial weights: as_operator rejects them
    with pytest.raises(ValueError, match="diagonal"):
        as_operator(K)
    # the caller's matrix is never altered (explicit zeros, unsorted indices)
    A = sp.csr_array(
        (np.array([1.0, 0.0, 0.5, 1.0]), np.array([0, 1, 0, 1]), np.array([0, 2, 4]))
    )
    A.has_sorted_indices = False
    before = (A.indptr.copy(), A.indices.copy(), A.data.copy())
    np.testing.assert_array_equal(KernelWeights(A).to_scipy().toarray(), A.toarray())
    for x, y in zip(before, (A.indptr, A.indices, A.data), strict=True):
        np.testing.assert_array_equal(x, y)


def test_check_robust():
    d = _data("columbus")
    assert check_robust(None, d.gwk) is None
    assert check_robust("White", None) is None
    assert check_robust("ogmm", d.gwk) is None
    assert isinstance(check_robust("hac", d.gwk), KernelWeights)
    with pytest.raises(ValueError, match="robust must be"):
        check_robust("newey", None)
    with pytest.raises(ValueError, match="requires kernel"):
        check_robust("hac", None)
    g = Graph.build_kernel(d.gdf.centroid, kernel="triangular", k=5)
    with pytest.raises(ValueError, match="assign_self_weight"):
        check_robust("hac", g)


# ---------------------------------------------------------------------------
# scale
# ---------------------------------------------------------------------------
@pytest.mark.slow
@pytest.mark.parametrize("device", ["cpu", *ACCEL])
def test_hac_scale(device):
    n, k = 10**6, 20
    rng = np.random.default_rng(0)
    K = KernelWeights.from_coordinates(rng.random((n, 2)), k=k, fixed=False)
    assert K.to_scipy().nnz == n * (k + 1)
    X = np.hstack([np.ones((n, 1)), rng.normal(size=(n, 2))])
    u = rng.normal(size=(n, 1))
    xu = X * u
    ref = xu.T @ (K.to_scipy() @ xu)
    dtype = device_dtype(device)
    Kd = K.to(device, dtype)
    Xd = torch.from_numpy(X).to(dtype).to(device)
    ud = torch.from_numpy(u).to(dtype).to(device)
    psi0 = robust_psi0(Xd, ud, Kd)
    tol = 1e-10 if dtype == torch.float64 else 1e-3
    np.testing.assert_allclose(psi0, ref, rtol=tol, atol=tol * np.abs(ref).max())
