"""Two-stage least squares (#14), the Durbin-Wu-Hausman test and the
Anselin-Kelejian test for IV residuals (#9)."""

import time
import warnings
from functools import cache

import geopandas as gpd
import libpysal
import numpy as np
import pytest
import spreg
import torch
from _parity import assert_attribute_parity, assert_close, assert_spreg_parity
from _utils import ACCEL, device_dtype
from libpysal.graph import Graph

from torchspreg import RasterWeights, dgp
from torchspreg import diagnostics as D  # noqa: N812
from torchspreg._facade import SpregFacade
from torchspreg.diagnostics_sp import AKtest, SpatialDiagCache, ak_test, akTest
from torchspreg.twosls import TSLS, BaseTSLS, TSLSFit, tsls_fit

#: the issue's tolerance for betas, vm, u, pfora1a2, dwh (and the AK test)
TIGHT = (1e-8, 1e-10)
TOL = {
    "betas": TIGHT,
    "vm": TIGHT,
    "u": TIGHT,
    "predy": TIGHT,
    "varb": TIGHT,
    "dwh": TIGHT,
    "ak_test": TIGHT,
    "std_err": TIGHT,
    "sig2": TIGHT,
}
INSTRUMENTS = {"discbd": ["DISCBD"], "discbd_plumb": ["DISCBD", "PLUMB"]}


def _quiet(f):
    with warnings.catch_warnings():  # spreg / libpysal deprecations
        warnings.simplefilter("ignore")
        return f()


@cache
def _columbus():
    gdf = gpd.read_file(libpysal.examples.get_path("columbus.shp"))
    g = Graph.build_contiguity(gdf, rook=False).transform("r")
    return gdf, g, _quiet(g.to_W)


def _data(insts="discbd", x=("INC",), yend=("HOVAL",)):
    gdf, g, w = _columbus()
    insts = INSTRUMENTS[insts] if isinstance(insts, str) else list(insts)
    cols = lambda names: gdf[list(names)].to_numpy(float)  # noqa: E731
    return {
        "y": cols(["CRIME"]),
        "x": cols(x),
        "yend": cols(yend),
        "q": cols(insts),
        "graph": g,
        "w": w,
        "gdf": gdf,
        "names": dict(
            name_y="CRIME",
            name_x=list(x),
            name_yend=list(yend),
            name_q=insts,
            name_ds="columbus",
            name_w="columbus_queen",
        ),
    }


def _pair(d, kwargs=None, w_key="graph", tol=None, **kw):
    """Full parity of TSLS with spreg; spreg gets the libpysal W."""
    args = (d["y"], d["x"], d["yend"], d["q"], d["w"])
    our_args = (*args[:4], d[w_key])
    return assert_spreg_parity(
        spreg.TSLS,
        TSLS,
        args,
        {**d["names"], **(kwargs or {})},
        our_args=our_args,
        tol=TOL | (tol or {}),
        **kw,
    )


def _check_pfora1a2(ref, ours):
    assert_close(ref.pfora1a2, ours.pfora1a2, *TIGHT, "pfora1a2")


# ---------------------------------------------------------------------------
# TSLS: full spreg parity
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("w_key", ["graph", "w"])
@pytest.mark.parametrize("insts", sorted(INSTRUMENTS))
def test_tsls_parity(insts, w_key):
    d = _data(insts)
    ref, ours = _pair(d, dict(spat_diag=True, vm=True), w_key=w_key)
    _check_pfora1a2(ref, ours)
    assert isinstance(ours, SpregFacade) and type(ours).__name__ == "TSLS"
    assert isinstance(ours.torch_fit, TSLSFit)
    assert ours.dwh[0] > 0 and "Anselin-Kelejian Test" in ours.summary


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(robust="white"),
        dict(robust="ogmm"),  # White for TSLS, as in spreg
        dict(sig2n_k=True),
        dict(sig2n_k=True, robust="white"),
        dict(nonspat_diag=False, spat_diag=False),
        dict(slx_lags=1),
        dict(slx_lags=2, robust="white"),
    ],
    ids=lambda kw: "-".join(f"{k}={v}" for k, v in kw.items()),
)
def test_tsls_options_parity(kwargs):
    d = _data("discbd_plumb")
    kw = dict(spat_diag=True) | kwargs
    # W X is a torch sparse product: equal to scipy's to rounding only
    tol = dict.fromkeys(("x", "z", "h"), (1e-12, 1e-14))
    ref, ours = _pair(d, kw, tol=tol)
    _check_pfora1a2(ref, ours)


def test_tsls_slx_vars_and_two_endogenous():
    d = _data(["DISCBD", "PLUMB", "EW"], x=("INC", "OPEN"), yend=("HOVAL", "NSA"))
    tol = dict.fromkeys(("x", "z", "h"), (1e-12, 1e-14))
    ref, ours = _pair(d, dict(slx_lags=1, slx_vars=[True, False]), tol=tol)
    assert ours.name_x == ["CONSTANT", "INC", "OPEN", "W_INC"]
    assert ours.kstar == 2 and len(ours.dwh) == 2
    with pytest.raises(ValueError, match="slx_vars"):
        TSLS(d["y"], d["x"], d["yend"], d["q"], d["graph"], slx_lags=1, slx_vars=[True])


def test_tsls_without_weights_and_pandas_inputs():
    d = _data()
    gdf = d["gdf"].assign(ONE=1.0)
    args = (gdf["CRIME"], gdf[["INC", "ONE"]], gdf[["HOVAL"]], gdf[["DISCBD"]])
    ref, ours = assert_spreg_parity(spreg.TSLS, TSLS, args, tol=TOL)
    assert ours.name_w is None and "removed for being constant" in ours.warning
    assert not hasattr(ours, "ak_test") and ours.name_q == ["DISCBD"]


def _kernel(gdf):
    return _quiet(
        lambda: libpysal.weights.Kernel.from_dataframe(
            gdf, k=5, function="triangular", fixed=False
        )
    )


def test_tsls_hac_parity():
    d = _data("discbd_plumb")
    gwk = _kernel(d["gdf"])
    kw = dict(robust="hac", gwk=gwk, name_gwk="kernel", spat_diag=True)
    ref, ours = _pair(d, kw)
    assert "not available for HAC" in ours.warning and not hasattr(ours, "ak_test")
    # spreg uses gwk whenever robust is set: "white" with a kernel is HAC
    ref, ours = _pair(d, dict(robust="white", gwk=gwk))
    x = np.hstack([np.ones((len(d["y"]), 1)), d["x"]])
    hac = BaseTSLS(d["y"], x, d["yend"], d["q"], robust="hac", gwk=gwk)
    np.testing.assert_allclose(ours.vm, hac.vm, rtol=1e-12)


# ---------------------------------------------------------------------------
# BaseTSLS
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("robust", [None, "white"])
@pytest.mark.parametrize("use_h", [False, True])
def test_base_tsls_parity(use_h, robust):
    d = _data("discbd_plumb")
    n = d["y"].shape[0]
    x = np.hstack([np.ones((n, 1)), d["x"]])
    kw = dict(robust=robust)
    if use_h:
        kw["h"] = np.hstack([x, d["q"], d["q"][:, :1] ** 2])
    else:
        kw["q"] = d["q"]
    ref = spreg.twosls.BaseTSLS(d["y"], x, d["yend"], **kw)
    ours = BaseTSLS(d["y"], x, d["yend"], **kw)
    assert_attribute_parity(ref, ours, TOL)
    _check_pfora1a2(ref, ours)
    # tensors in, tensors kept for z and h, NumPy results
    t = lambda a: torch.tensor(a)  # noqa: E731
    kw_t = {k: t(v) if isinstance(v, np.ndarray) else v for k, v in kw.items()}
    tens = BaseTSLS(t(d["y"]), t(x), t(d["yend"]), **kw_t)
    assert isinstance(tens.z, torch.Tensor) and isinstance(tens.u, np.ndarray)
    np.testing.assert_allclose(tens.betas, ref.betas, rtol=1e-10)
    np.testing.assert_allclose(tens.vm, ref.vm, rtol=1e-10)
    for attr in ("mean_y", "std_y"):  # spreg's np.mean / np.std fail on tensors
        assert getattr(tens, attr) == pytest.approx(getattr(ref, attr), rel=1e-12)


@pytest.mark.parametrize("device", ["cpu", *ACCEL])
def test_base_tsls_mixed_inputs(device):
    """NumPy and tensor inputs together: z and h follow the tensor's device."""
    d = _data()
    x = np.hstack([np.ones((49, 1)), d["x"]])
    dtype = device_dtype(device)
    t = lambda a: torch.tensor(a, dtype=dtype, device=device)  # noqa: E731
    ref = spreg.twosls.BaseTSLS(d["y"], x, d["yend"], q=d["q"])
    reg = BaseTSLS(t(d["y"]), x, t(d["yend"]), q=d["q"])
    assert reg.z.device.type == device and reg.z.dtype == dtype
    assert isinstance(reg.h, np.ndarray) and reg.device.type == device
    rtol = 1e-10 if dtype == torch.float64 else 1e-4
    np.testing.assert_allclose(reg.betas, ref.betas, rtol=rtol)
    assert reg.mean_y == pytest.approx(ref.mean_y, rel=rtol)


def test_base_tsls_errors():
    d = _data()
    x = np.hstack([np.ones((49, 1)), d["x"]])
    with pytest.raises(ValueError, match="together"):
        BaseTSLS(d["y"], x, d["yend"], q=d["q"], h=x)
    with pytest.raises(ValueError, match="either"):
        BaseTSLS(d["y"], x, d["yend"])
    with pytest.raises(ValueError, match="exactly one"):
        tsls_fit(d["y"], x, d["yend"])
    with pytest.raises(np.linalg.LinAlgError, match="H'H singular"):
        BaseTSLS(d["y"], x, d["yend"], q=x[:, 1:])
    with pytest.raises(np.linalg.LinAlgError, match="Z'H"):
        BaseTSLS(d["y"], x, np.zeros((49, 1)), q=d["q"])
    with pytest.raises(ValueError, match="At least 2 regimes"):  # TSLS_Regimes
        TSLS(d["y"], d["x"], d["yend"], d["q"], regimes=[0] * 49)
    with pytest.raises(ValueError, match="weights matrix"):
        TSLS(d["y"], d["x"], d["yend"], d["q"], spat_diag=True)


# ---------------------------------------------------------------------------
# Durbin-Wu-Hausman
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("insts", "yend"),
    [
        ("discbd", ("HOVAL",)),
        ("discbd_plumb", ("HOVAL",)),
        (["DISCBD", "PLUMB", "EW"], ("HOVAL", "NSA")),
    ],
)
def test_dwh_from_gram(insts, yend):
    d = _data(insts, yend=yend)
    ref = spreg.TSLS(d["y"], d["x"], d["yend"], d["q"])
    gram = D.gram(np.hstack([ref.z, ref.h]), ref.y)
    got = D.dwh(gram, ref.k, ref.kstar, ref.n)
    np.testing.assert_allclose(got, ref.dwh, rtol=1e-8)
    with pytest.raises(ValueError, match="kstar"):
        D.dwh(gram, ref.k, 0, ref.n)


# ---------------------------------------------------------------------------
# Anselin-Kelejian
# ---------------------------------------------------------------------------
@cache
def _gm_lag():
    gdf, g, w = _columbus()
    y, x = gdf[["HOVAL"]].to_numpy(float), gdf[["INC", "CRIME"]].to_numpy(float)
    return _quiet(lambda: spreg.GM_Lag(y, x, w=w)), g, w


def _iv(model):
    if model == "gm_lag":
        return _gm_lag()
    d = _data()
    return spreg.TSLS(d["y"], d["x"], d["yend"], d["q"]), d["graph"], d["w"]


@pytest.mark.parametrize("case", ["nosp", "gen"])
@pytest.mark.parametrize("model", ["tsls", "gm_lag"])
def test_ak_parity(model, case):
    iv, g, w = _iv(model)
    ref = _quiet(lambda: spreg.AKtest(iv, w, case=case))
    for weights in (g, w):
        got = AKtest(iv, weights, case=case)
        for attr in ("mi", "ak", "p"):
            a, b = getattr(ref, attr), getattr(got, attr)
            assert type(b) is type(a), attr
            np.testing.assert_allclose(b, a, rtol=1e-8, err_msg=attr)
    if case == "gen":
        cache_ = SpatialDiagCache(iv.u, iv.z, g)
        assert akTest(iv, g, cache_) == pytest.approx((ref.mi, ref.ak, ref.p), rel=1e-8)
        res = ak_test(iv.u, iv.z, iv.varb, g, case="gen")
        assert res == pytest.approx({"mi": ref.mi, "ak": ref.ak, "p": ref.p}, rel=1e-8)


def test_ak_summary_uses_general_case():
    d = _data()
    reg = TSLS(d["y"], d["x"], d["yend"], d["q"], d["graph"], spat_diag=True)
    nosp = AKtest(reg, d["graph"])  # spreg's default case
    gen = AKtest(reg, d["graph"], case="gen")
    assert reg.ak_test[0] == pytest.approx(gen.ak, rel=1e-12)
    assert round(float(gen.ak), 3) == 1.096 and round(float(nosp.ak), 3) == 3.751


def test_ak_invalid_case():
    iv, g, _ = _iv("tsls")
    with pytest.raises(ValueError, match="case must be"):
        AKtest(iv, g, case="lag")
    with pytest.raises(ValueError, match="case must be"):
        ak_test(iv.u, iv.z, iv.varb, g, case="general")
    with pytest.raises(ValueError, match="needs varb"):
        SpatialDiagCache(iv.u, iv.z, g).ak(None, "gen")


# ---------------------------------------------------------------------------
# devices and scale
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("device", ACCEL)
def test_float32_accelerator(device):
    d = _data("discbd_plumb")
    args = (d["y"], d["x"], d["yend"], d["q"], d["graph"])
    kw = dict(spat_diag=True, robust="white")
    ref = TSLS(*args, **kw)
    ours = TSLS(*args, **kw, device=device, dtype=torch.float32)
    assert ours.device.type == device and ours.dtype == torch.float32
    for attr in ("betas", "vm", "u", "dwh", "ak_test", "pfora1a2"):
        a, b = np.asarray(getattr(ref, attr)), np.asarray(getattr(ours, attr))
        scale = np.abs(a).max()
        np.testing.assert_allclose(b, a, rtol=1e-4, atol=1e-5 * scale, err_msg=attr)


def _iv_data(n, kx, kstar, kq, seed=0):
    """Instruments Q, endogenous E correlated with the error through V."""
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g, dtype=torch.float32)  # noqa: E731
    X, Q, V = r(n, kx), r(n, kq), r(n, kstar)
    X[:, 0] = 1.0
    E = Q[:, :kstar] + 0.5 * Q[:, kstar : 2 * kstar] + V
    bx = torch.linspace(1.0, -1.0, kx)
    be = torch.linspace(0.5, -0.5, kstar)
    y = X @ bx[:, None] + E @ be[:, None] + V.sum(1, keepdim=True) + r(n, 1)
    return (y, X, E, Q), np.concatenate([bx.numpy(), be.numpy()])


@pytest.mark.slow
@pytest.mark.parametrize("device", ["cpu", *ACCEL])
def test_scale(device):
    """n = 10^7, k + l = 20: one streamed Gram, no n x n and no host copies of Z."""
    n = 10**7
    data, truth = _iv_data(n, kx=6, kstar=2, kq=6)  # k = 8, l = 12
    dtype = device_dtype(device)
    # no wall-clock bound: shared CI runners vary too much (273 s on macOS)
    reg = BaseTSLS(
        *[a.to(dtype).to(device) for a in data[:3]], q=data[3].to(dtype).to(device)
    )
    assert reg.k + reg.h.shape[1] == 20 and reg.u.shape == (n, 1)
    assert reg.z.device.type == device and reg.device.type == device
    np.testing.assert_allclose(reg.betas.ravel(), truth, atol=5e-3)
    assert reg.torch_fit.dwh()[0] > 1e4  # E is endogenous
    if device != "cpu":
        ref = BaseTSLS(*[a.double() for a in data[:3]], q=data[3].double())
        np.testing.assert_allclose(reg.betas, ref.betas, rtol=1e-4, atol=1e-6)
        vmax = np.abs(ref.vm).max()
        np.testing.assert_allclose(reg.vm, ref.vm, rtol=1e-4, atol=1e-4 * vmax)
        np.testing.assert_allclose(reg.torch_fit.dwh(), ref.torch_fit.dwh(), rtol=1e-4)


def _s2sls_raster(side, device, dtype, seed=0):
    """Spatial 2SLS residuals of a SARAR process on a rook raster."""
    op = RasterWeights(np.ones((side, side), bool), "rook")
    x = dgp.make_x(seed, op.n, mu=[0, 0], varu=[1, 1], method="normal")
    e = dgp.make_error(seed + 1, op.n)
    y = dgp.dgp_lagerr(e, dgp.make_xb(x, [1.0, 2.0, -1.0]), op, rho=0.4, lam=0.3)
    wx = op.matmat(x)
    q = torch.cat([wx, op.matmat(wx)], dim=1)
    X = torch.cat([torch.ones_like(y), x], dim=1)
    cast = lambda t: t.to(dtype).to(device)  # noqa: E731
    reg = BaseTSLS(cast(y), cast(X), cast(op.matmat(y)), q=cast(q))
    return op.to(device, dtype), reg


def _ak_scipy(u, z, varb, W):
    """spreg's akTest formula with SciPy sparse products (float64)."""
    n, s0 = W.shape[0], W.sum()
    wu = W @ u
    T = ((W.T + W) @ W).diagonal().sum()
    utu = (u.T @ u).item()
    mi = n * (u.T @ wu).item() / (s0 * utu)
    etwz = u.T @ (W @ z)
    a = (etwz @ varb @ etwz.T).item()
    phi2 = (T + 4.0 / (utu / n) * a) / ((s0 / n) ** 2 * n)
    return mi, n * mi**2 / phi2


@pytest.mark.slow
@pytest.mark.parametrize("device", ["cpu", *ACCEL])
def test_ak_scale_raster(device):
    """S2SLS residuals at n = 10^6 on a raster."""
    op, reg = _s2sls_raster(1000, "cpu", torch.float64)
    ref = ak_test(reg.u, reg.z, reg.varb, op)
    assert op.n == 10**6 and ref["ak"] > 100 and ref["p"] < 1e-12  # lambda = 0.3
    if device == "cpu":
        z = reg.z.numpy()
        mi, ak = _ak_scipy(reg.u, z, reg.varb, op.to_scipy())
        np.testing.assert_allclose([ref["mi"], ref["ak"]], [mi, ak], rtol=1e-8)
        return
    op32, reg32 = _s2sls_raster(1000, device, torch.float32)
    t0 = time.perf_counter()
    got = ak_test(
        torch.from_numpy(reg32.u).float().to(device), reg32.z, reg32.varb, op32
    )
    assert time.perf_counter() - t0 < 60
    for key in ("mi", "ak"):
        np.testing.assert_allclose(got[key], ref[key], rtol=1e-3, err_msg=key)
