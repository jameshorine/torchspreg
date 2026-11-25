"""Matrix-free LM tests (issue #4) and Moran's I of residuals (issue #5)."""

import time
import warnings
from functools import cache

import geopandas as gpd
import libpysal
import numpy as np
import pytest
import scipy.sparse as sp
import spreg
import torch
from _utils import ACCEL
from libpysal.graph import Graph

from torchspreg import WeightsOperator, dgp
from torchspreg.diagnostics_sp import (
    LM_TESTS,
    LMtests,
    MoranRes,
    SpatialDiagCache,
    lm_tests,
    moran_i,
    moran_res,
)
from torchspreg.operators import RasterWeights, SparseWeights

CLASSIC = ["lme", "lml", "rlme", "rlml", "sarma"]
MORAN = ["I", "eI", "vI", "zI", "p_norm"]
SPREG_OLS_ATTR = {
    "lme": "lm_error",
    "lml": "lm_lag",
    "rlme": "rlm_error",
    "rlml": "rlm_lag",
    "sarma": "lm_sarma",
    "lmwx": "lm_wx",
    "lmspdurbin": "lm_spdurbin",
    "rlmwx": "rlm_wx",
    "rlmdurlag": "rlm_durlag",
    "lmslxerr": "lm_slxerr",
}


def _quiet(f):
    with warnings.catch_warnings():  # islands, disconnected components
        warnings.simplefilter("ignore")
        return f()


def _ols(*args, **kw):
    return _quiet(lambda: spreg.OLS(*args, **kw))


@cache
def _data(case):
    """``(y, X, libpysal W)`` for one of the issue's example regressions."""
    if case.startswith("columbus"):
        gdf = gpd.read_file(libpysal.examples.get_path("columbus.shp"))
        yname, xnames = "CRIME", ["INC", "HOVAL"]
        w = _quiet(lambda: Graph.build_contiguity(gdf, rook=case.endswith("rook")))
        w = _quiet(w.to_W)
    elif case == "baltim":
        gdf = gpd.read_file(libpysal.examples.get_path("baltim.shp"))
        yname, xnames = "PRICE", ["NROOM", "AGE", "SQFT"]
        path = libpysal.examples.get_path("baltim_q.gal")
        w = _quiet(lambda: libpysal.io.open(path).read())
    else:
        try:
            path = libpysal.examples.get_path("NAT.shp")
        except Exception:
            path = None
        if path is None:
            pytest.skip("NCOVR example not installed")
        gdf = gpd.read_file(path)
        yname, xnames = "HR90", ["RD90", "PS90", "UE90"]
        w = _quiet(lambda: Graph.build_contiguity(gdf, rook=False).to_W())
    y = gdf[[yname]].to_numpy(float)
    X = gdf[xnames].to_numpy(float)
    return y, X, w


def _spreg_fit(case, transform):
    y, X, w = _data(case)
    _quiet(lambda: setattr(w, "transform", transform))
    return _ols(y, X), w


CASES = ["columbus_queen", "columbus_rook", "baltim", "ncovr"]


@pytest.mark.parametrize("transform", ["r", "b"])
@pytest.mark.parametrize("case", CASES)
def test_parity_with_spreg(case, transform):
    ols, w = _spreg_fit(case, transform)
    ref = spreg.LMtests(ols, w)
    op = SparseWeights(w.sparse)
    got = LMtests(ols, op)
    for name in LM_TESTS:
        (s, p), (s_ref, p_ref) = getattr(got, name), getattr(ref, name)
        np.testing.assert_allclose(s, s_ref, rtol=1e-8, err_msg=name)
        np.testing.assert_allclose(p, p_ref, rtol=0, atol=1e-12, err_msg=name)
    ref = spreg.MoranRes(ols, w, z=True)
    got = MoranRes(ols, op, z=True)
    for name in MORAN:
        np.testing.assert_allclose(
            getattr(got, name), getattr(ref, name), rtol=1e-8, err_msg=name
        )
    # the functional API, and a libpysal W in place of the operator
    res = lm_tests(ols.u, ols.y, ols.x, op)
    via_w = LMtests(ols, w)
    np.testing.assert_allclose(
        [res[t] for t in LM_TESTS], [getattr(via_w, t) for t in LM_TESTS], rtol=1e-12
    )


def test_ols_spat_diag_wiring():
    y, X, w = _data("columbus_queen")
    _quiet(lambda: setattr(w, "transform", "r"))
    ols = _ols(y, X, w=w, spat_diag=True, moran=True)
    cache = SpatialDiagCache(ols.u, ols.x, w, ols.y)
    lm = LMtests(ols, w, cache=cache)
    for name, attr in SPREG_OLS_ATTR.items():
        np.testing.assert_allclose(getattr(lm, name), getattr(ols, attr), rtol=1e-8)
    mr = MoranRes(ols, w, z=True, cache=cache)
    np.testing.assert_allclose((mr.I, mr.zI, mr.p_norm), ols.moran_res, rtol=1e-8)
    assert moran_i(ols.u, w) == pytest.approx(mr.I, rel=1e-12)
    # SLX: the five classic tests on the augmented X
    slx = _ols(y, X, w=w, spat_diag=True, slx_lags=1)
    lm = LMtests(slx, w, tests=CLASSIC)
    for name in CLASSIC:
        np.testing.assert_allclose(
            getattr(lm, name), getattr(slx, SPREG_OLS_ATTR[name]), rtol=1e-8
        )
    assert not hasattr(lm, "lmwx")


@pytest.mark.parametrize("case", ["columbus_queen", "columbus_rook", "baltim"])
def test_koley_bera_identities(case):
    ols, w = _spreg_fit(case, "r")
    r = lm_tests(ols.u, ols.y, ols.x, w)
    np.testing.assert_allclose(
        r["lmspdurbin"][0], r["lme"][0] + r["lmwx"][0], rtol=1e-10
    )
    np.testing.assert_allclose(r["rlmdurlag"][0], r["lme"][0], rtol=1e-10)
    if case == "columbus_queen":
        assert r["lmspdurbin"][0] == pytest.approx(11.5670, abs=5e-5)
        assert r["lme"][0] == pytest.approx(5.2062, abs=5e-5)
        assert r["lmwx"][0] == pytest.approx(6.3608, abs=5e-5)


def _dense_moments(u, X, W, k):
    n = W.shape[0]
    M = np.eye(n) - X @ np.linalg.solve(X.T @ X, X.T)
    MW = M @ W
    s0 = W.sum()
    trmw = np.trace(MW)
    eI = n * trmw / (s0 * (n - k))
    q = np.trace(MW @ M @ W.T) + np.trace(MW @ MW) + trmw**2
    vI = (n / s0) ** 2 * q / ((n - k) * (n - k + 2)) - eI**2
    return eI, vI


def test_moran_variance_dense_formula():
    ols, w = _spreg_fit("columbus_queen", "r")
    W = w.sparse.toarray()
    eI, vI = _dense_moments(ols.u, ols.x, W, ols.k)
    res = moran_res(ols.u, ols.x, w)
    np.testing.assert_allclose(res["vI"], vI, rtol=1e-10)
    np.testing.assert_allclose(res["eI"], eI, rtol=1e-10)


def test_moran_keep_diag():
    """Kernel-like weights with self-weights: keep_diag uses the full tr(MW)."""
    ols, w = _spreg_fit("columbus_queen", "r")
    W = w.sparse.toarray() + 0.5 * np.eye(ols.n)
    W /= W.sum(1, keepdims=True)
    eI, vI = _dense_moments(ols.u, ols.x, W, ols.k)
    op = SparseWeights(sp.csr_array(W))
    res = moran_res(ols.u, ols.x, op, keep_diag=True)
    np.testing.assert_allclose([res["eI"], res["vI"]], [eI, vI], rtol=1e-10)
    # the default reproduces spreg, which drops tr(W)
    ref = spreg.MoranRes(ols, _WShim(W), z=True)
    res = moran_res(ols.u, ols.x, op)
    np.testing.assert_allclose([res["eI"], res["vI"]], [ref.eI, ref.vI], rtol=1e-10)


class _WShim:
    """The attributes of a libpysal W that spreg's MoranRes reads."""

    def __init__(self, W):
        with warnings.catch_warnings():  # libpysal's W.sparse is a csr_matrix
            warnings.simplefilter("ignore", DeprecationWarning)
            self.sparse = sp.csr_matrix(W)
        self.n = W.shape[0]
        self.s0 = W.sum()
        self.s1 = 0.5 * ((W + W.T) ** 2).sum()


class _ProductsOnly(WeightsOperator):
    """An operator with products only (Hutchinson fallback for tr(W))."""

    def __init__(self, W):
        self._W = torch.from_numpy(W)
        self.n = W.shape[0]
        self.device, self.dtype = torch.device("cpu"), torch.float64

    def _matmat(self, X):
        return self._W @ X

    def _rmatmat(self, X):
        return self._W.T @ X


def test_raster_and_generic_operators():
    rng = np.random.default_rng(1)
    mask = rng.random((15, 18)) > 0.1
    op = RasterWeights(mask, "queen")
    n = op.n
    X = np.column_stack([np.ones(n), rng.standard_normal((n, 2))])
    y = X @ [1.0, 0.5, -1.0] + rng.standard_normal(n)
    u = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    sw = SparseWeights(op.to_scipy())
    a, b = lm_tests(u, y, X, op), lm_tests(u, y, X, sw)
    np.testing.assert_allclose(
        [a[t] for t in LM_TESTS], [b[t] for t in LM_TESTS], rtol=1e-10, atol=1e-14
    )
    m1, m2 = moran_res(u, X, op, keep_diag=True), moran_res(u, X, sw)
    np.testing.assert_allclose(list(m1.values()), list(m2.values()), rtol=1e-10)
    # products-only operator: tr(W) = 0 is estimated from Rademacher probes
    gen = _ProductsOnly(op.to_scipy().toarray())
    m3 = moran_res(torch.from_numpy(u), torch.from_numpy(X), gen, keep_diag=True)
    assert m3["I"] == pytest.approx(m2["I"], rel=1e-12)
    np.testing.assert_allclose(m3["eI"], m2["eI"], atol=0.05 * abs(m2["eI"]) + 2e-3)
    # explicit lagged columns; a single requested test
    r = lm_tests(u, y, X, op, tests="lmwx", x_lag=[1])
    assert list(r) == ["lmwx"]
    full = lm_tests(u, y, X, op, tests="lmwx", x_lag=[False, True, True])
    assert full["lmwx"] == pytest.approx(a["lmwx"], rel=1e-12)


def test_errors():
    ols, w = _spreg_fit("columbus_queen", "r")
    with pytest.raises(ValueError, match="unknown tests"):
        lm_tests(ols.u, ols.y, ols.x, w, tests=["lmx"])
    with pytest.raises(ValueError, match="need y"):
        SpatialDiagCache(ols.u, ols.x, w).lm_tests()
    with pytest.raises(ValueError, match="lagged column"):
        lm_tests(ols.u, ols.y, ols.x, w, x_lag=[])
    with pytest.raises(ValueError, match="rows"):
        moran_res(ols.u[:-1], ols.x[:-1], w)
    # classic tests need no lagged column
    assert set(lm_tests(ols.u, ols.y, ols.x, w, CLASSIC, x_lag=[])) == set(CLASSIC)


def _sar_data(side, device, dtype, seed=0):
    """SAR-error data on a rook raster, with OLS residuals."""
    op = RasterWeights(np.ones((side, side), bool), "rook", device, dtype)
    x = dgp.make_x(seed, op.n, mu=[0, 0], varu=[1, 1], method="normal", dtype=dtype)
    x = x.to(device)
    xb = dgp.make_xb(x, [1.0, 2.0, -1.0])
    e = dgp.make_error(seed + 1, op.n, device=device, dtype=dtype)
    y = dgp.dgp_sperror(e, xb, op, lam=0.3)
    X = torch.cat([torch.ones_like(y), x], dim=1)
    X64, y64 = X.cpu().double(), y.cpu().double()
    b = torch.linalg.lstsq(X64, y64).solution
    u = (y64 - X64 @ b).to(dtype).to(device)
    return op, u, y, X


@pytest.mark.parametrize("device", ACCEL)
def test_float32_accelerator(device):
    op64, u, y, X = _sar_data(200, "cpu", torch.float64)
    op32 = op64.to(device, torch.float32)
    cast = lambda t: t.to(torch.float32).to(device)  # noqa: E731
    a = lm_tests(u, y, X, op64)
    b = lm_tests(cast(u), cast(y), cast(X), op32)
    for t in LM_TESTS:
        np.testing.assert_allclose(b[t][0], a[t][0], rtol=1e-4, atol=1e-4, err_msg=t)
    m64, m32 = moran_res(u, X, op64), moran_res(cast(u), cast(X), op32)
    for k in MORAN[:-1]:
        np.testing.assert_allclose(m32[k], m64[k], rtol=1e-4, err_msg=k)


def _smooth_data(side):
    """Trend and slow-wave covariates on a rook raster: W X is nearly X."""
    op = RasterWeights(np.ones((side, side), bool), "rook")
    i, j = np.meshgrid(np.arange(side), np.arange(side), indexing="ij")
    rng = np.random.default_rng(0)
    X = np.column_stack(
        [np.ones(op.n), i.ravel() / side, np.sin(j.ravel() / 30.0), rng.random(op.n)]
    )
    y = X @ [1.0, 2.0, -1.0, 0.5] + rng.standard_normal(op.n)
    u = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    return op, u, y, X


@pytest.mark.parametrize("device", ["cpu", *ACCEL])
def test_smooth_covariates(device):
    """V'MV by projection: no cancellation when W X is close to span(X)."""
    op, u, y, X = _smooth_data(300)
    V = op.to_scipy() @ X[:, 1:]
    MV = V - X @ np.linalg.lstsq(X, V, rcond=None)[0]
    u = u - X @ np.linalg.lstsq(X, u, rcond=None)[0]
    g = MV.T @ u
    ref = g @ np.linalg.solve(MV.T @ MV, g) / (u @ u / op.n)
    a = lm_tests(u, y, X, op)
    np.testing.assert_allclose(a["lmwx"][0], ref, rtol=1e-9)
    # float32: rounding the inputs alone moves these statistics by ~1e-4
    b = lm_tests(u, y, X, op.to(device, torch.float32))
    for t in LM_TESTS:
        np.testing.assert_allclose(b[t][0], a[t][0], rtol=2e-3, err_msg=t)


@pytest.mark.slow
@pytest.mark.parametrize("device", ["cpu", *ACCEL])
def test_scale_raster(device):
    """n = 10^6 rook raster; float32 on an accelerator agrees with float64."""
    op, u, y, X = _sar_data(1000, "cpu", torch.float64)
    ref = SpatialDiagCache(u, X, op, y)
    lm64, mr64 = ref.lm_tests(), ref.moran()
    assert op.n == 10**6 and lm64["lme"][0] > 1000  # lambda = 0.3
    assert mr64["zI"] > 30 and mr64["vI"] > 0
    if device == "cpu":
        return
    cast = lambda t: t.to(torch.float32).to(device)  # noqa: E731
    t0 = time.perf_counter()
    cache = SpatialDiagCache(cast(u), cast(X), op.to(device, torch.float32), cast(y))
    lm, mr = cache.lm_tests(), cache.moran()
    assert time.perf_counter() - t0 < 60
    for t in LM_TESTS:
        np.testing.assert_allclose(lm[t][0], lm64[t][0], rtol=1e-4, err_msg=t)
    for k in MORAN[:-1]:
        np.testing.assert_allclose(mr[k], mr64[k], rtol=1e-4, err_msg=k)
