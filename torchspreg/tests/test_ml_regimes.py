"""ML lag and error models with regimes: parity with spreg and the large-n path."""

import contextlib
import io

import geopandas as gpd
import libpysal
import numpy as np
import pytest
import spreg
import torch
from _parity import assert_attribute_parity, assert_spreg_parity
from _utils import ACCEL, device_dtype
from libpysal.graph import Graph

import torchspreg
from torchspreg import RasterWeights, SpatialError, SpatialLag
from torchspreg import regimes as R  # noqa: N812

# compared separately: objects, a list vs an array, libpysal W vs operator
SKIP = ("x", "regimes", "chow", "multi")
SUB_SKIP = ("w", "x")


@pytest.fixture(scope="module")
def data():
    out = {}
    gdf = gpd.read_file(libpysal.examples.get_path("columbus.shp"))
    w = Graph.build_contiguity(gdf, rook=False).transform("r").to_W()
    w.transform = "r"  # spreg's regime subsets follow the transform of w
    out["columbus"] = dict(
        y=gdf[["HOVAL"]].to_numpy(float),
        x=gdf[["INC", "CRIME"]].to_numpy(float),
        regimes=gdf["NSA"].to_numpy(),
        w=w,
        names=dict(name_y="HOVAL", name_x=["INC", "CRIME"], name_regimes="NSA"),
    )
    gdf = gpd.read_file(libpysal.examples.get_path("baltim.shp"))
    # integer coordinates: 8 points tie for their 4th neighbour, and Linux and
    # Windows CI break the ties differently from Apple silicon (a different w,
    # logL -538.3142 vs -537.8462 for CITCOU = 1); parity holds for either
    w = Graph.build_knn(gdf, k=4).transform("r").to_W()
    w.transform = "r"
    out["baltim"] = dict(
        y=gdf[["PRICE"]].to_numpy(float),
        x=gdf[["NROOM", "AGE", "SQFT"]].to_numpy(float),
        regimes=gdf["CITCOU"].to_numpy(),
        w=w,
        names=dict(
            name_y="PRICE", name_x=["NROOM", "AGE", "SQFT"], name_regimes="CITCOU"
        ),
    )
    return out


def _quiet(f, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*a, **k)


def _check(ref, ours, tol=None, chow_rtol=1e-6):
    # atol: a Chow statistic near 0 (lambda equal across regimes) moves with
    # the 1e-7 search tolerance on lambda
    tol_c = dict(rtol=chow_rtol, atol=1e-6)
    np.testing.assert_allclose(ours.chow.joint, ref.chow.joint, **tol_c)
    np.testing.assert_allclose(ours.chow.regi, ref.chow.regi, **tol_c)
    assert list(np.asarray(ours.regimes)) == list(ref.regimes)
    if hasattr(ref, "multi"):
        assert list(ours.multi) == list(ref.multi)
        for r in ref.multi:
            sub, our_sub = ref.multi[r], ours.multi[r]
            assert_attribute_parity(sub, our_sub, tol, (*SUB_SKIP, "sp_multipliers"))
            _check_multipliers(sub, our_sub)
    else:
        x = ref.x.toarray() if hasattr(ref.x, "toarray") else ref.x
        np.testing.assert_allclose(ours.x.toarray(), x)
    _check_multipliers(ref, ours)


def _check_multipliers(ref, ours):
    """spreg mixes float and numpy scalars here: compare values only."""
    if not hasattr(ref, "sp_multipliers"):
        return
    assert ours.sp_multipliers.keys() == ref.sp_multipliers.keys()
    for m, a in ref.sp_multipliers.items():
        np.testing.assert_allclose(ours.sp_multipliers[m], a, rtol=1e-6)


def _skip(sep):
    # separate fits: spreg's top level has no k, so sig2n_k fails
    return (*SKIP, "sp_multipliers", *(("sig2n_k",) if sep else ()))


def _iter_tol(rtol):
    """Iterative tolerance (spatial parameter found by xatol = 1e-7).

    Error fits have flat likelihoods in lambda, so the two bounded searches
    can end up to 2e-7 apart: betas differ by up to 3e-6 relative (columbus
    separate) and 1.2e-6 (baltim pooled 'ord'), within 1e-6 standard errors.
    """
    return dict.fromkeys(("betas", "vm", "vm1", "std_err"), (rtol, 1e-10))


MODELS = {
    "lag": (spreg.ML_Lag_Regimes, torchspreg.ML_Lag_Regimes, "regime_lag_sep"),
    "error": (spreg.ML_Error_Regimes, torchspreg.ML_Error_Regimes, "regime_err_sep"),
}
CASES = [
    (d, model, sep, method)
    for d in ("columbus", "baltim")
    for model in ("lag", "error")
    for sep in (False, True)
    for method in ("full", "ord", "lu")
    # columbus NSA leaves an island in regime 1: spreg's 'ord' divides by zero
    if not (d == "columbus" and sep and method == "ord")
]


@pytest.mark.parametrize(("dname", "model", "sep", "method"), CASES)
def test_parity(data, dname, model, sep, method):
    d = data[dname]
    ref_cls, our_cls, sep_kw = MODELS[model]
    kw = dict(w=d["w"], method=method, **d["names"], **{sep_kw: sep})
    tol = _iter_tol(1e-5) if model == "error" else None
    ref, ours = assert_spreg_parity(
        lambda *a, **k: _quiet(ref_cls, *a, **k),
        our_cls,
        (d["y"], d["x"], d["regimes"]),
        kw,
        skip=_skip(sep),
        tol=tol,
    )
    _check(ref, ours, tol, chow_rtol=1e-5 if model == "error" else 1e-6)


@pytest.mark.parametrize("model", ["lag", "error"])
@pytest.mark.parametrize("sep", [False, True])
def test_parity_slx(data, model, sep):
    d = data["columbus"]
    ref_cls, our_cls, sep_kw = MODELS[model]
    kw = dict(w=d["w"], slx_lags=1, **d["names"], **{sep_kw: sep})
    if model == "lag":
        kw["spat_impacts"] = "all"
    tol = _iter_tol(1e-4) if model == "error" else None
    ref, ours = assert_spreg_parity(
        lambda *a, **k: _quiet(ref_cls, *a, **k),
        our_cls,
        (d["y"], d["x"], d["regimes"]),
        kw,
        skip=_skip(sep),
        tol=tol,
        summary_rel=1e-4,
    )
    _check(ref, ours, tol, chow_rtol=1e-4 if model == "error" else 1e-6)
    if model == "lag" and not sep:
        np.testing.assert_allclose(ours.cfh_test, ref.cfh_test, rtol=1e-6)


@pytest.mark.parametrize("model", ["lag", "error"])
def test_parity_partial_regimes(data, model):
    """A global constant and a global variable."""
    d = data["baltim"]
    ref_cls, our_cls, _ = MODELS[model]
    kw = dict(w=d["w"], constant_regi="one", cols2regi=[True, False, True])
    ref, ours = assert_spreg_parity(
        lambda *a, **k: _quiet(ref_cls, *a, **k),
        our_cls,
        (d["y"], d["x"], d["regimes"]),
        {**kw, **d["names"]},
        skip=_skip(False),
    )
    _check(ref, ours)
    assert ours.kf == 3 and ours.kr == 2


def test_dispatch(data):
    d = data["columbus"]
    args = (d["y"], d["x"], d["w"])
    lag = torchspreg.ML_Lag(*args, regimes=d["regimes"], regime_lag_sep=True)
    assert type(lag) is torchspreg.ML_Lag_Regimes and len(lag.multi) == 2
    err = torchspreg.ML_Error(*args, regimes=d["regimes"])
    ref = torchspreg.ML_Error_Regimes(d["y"], d["x"], d["regimes"], d["w"])
    assert type(err) is torchspreg.ML_Error_Regimes
    np.testing.assert_allclose(err.betas, ref.betas, rtol=1e-12)


def test_separate_needs_all_regimes(data):
    d = data["columbus"]
    with pytest.raises(ValueError, match="All variables must vary"):
        torchspreg.ML_Lag_Regimes(
            d["y"], d["x"], d["regimes"], d["w"], cols2regi=[True, False],
            regime_lag_sep=True,
        )  # fmt: skip
    with pytest.raises(ValueError, match="All coefficients must vary"):
        torchspreg.ML_Error_Regimes(
            d["y"], d["x"], d["regimes"], d["w"], constant_regi="one",
            regime_err_sep=True,
        )  # fmt: skip


def test_implicit_design_matches_explicit(data):
    """Lag and both error filters against the explicit n x K design."""
    d = data["baltim"]
    design = R.RegimeDesign(d["regimes"], k=3, constant_regi="many")
    Z = design.columns(d["x"])
    Xe = design.expand_dense(Z)
    np.testing.assert_array_equal(Xe.numpy(), design.expand(Z).toarray())
    lag = SpatialLag(d["w"], method="ord")
    a, b = lag.fit(d["y"], Z, design=design), lag.fit(d["y"], Xe)
    np.testing.assert_allclose(a.betas, b.betas, rtol=1e-9)
    np.testing.assert_allclose(a.vm, b.vm, rtol=1e-8)
    err = SpatialError(d["w"], method="ord")
    a, b = err.fit(d["y"], Z, design=design, wx="lag"), err.fit(d["y"], Xe)
    np.testing.assert_allclose(a.betas, b.betas, rtol=1e-9)
    split = err.fit(d["y"], Z, design=design, wx="split")
    assert abs(split.spatial - a.spatial) > 1e-3  # (WX)_r is not W X_r
    with pytest.raises(ValueError, match="wx must be"):
        err.fit(d["y"], Z, design=design, wx="full")
    with pytest.raises(ValueError, match="columns Z"):
        lag.fit(d["y"], Xe, design=design)


def test_spreg_compat_false(data):
    d = data["columbus"]
    args = (d["y"], d["x"], d["regimes"], d["w"])
    exact = torchspreg.ML_Error_Regimes(*args, spreg_compat=False)
    design = R.RegimeDesign(d["regimes"], k=2)
    ref = SpatialError(d["w"], method="full").fit(
        d["y"], design.expand_dense(design.columns(d["x"]))
    )
    np.testing.assert_allclose(exact.betas, ref.betas, rtol=1e-9)


def _raster_sar(side, rho, device="cpu"):
    rng = np.random.default_rng(0)
    mask = np.ones((side, side), dtype=bool)
    op = RasterWeights(mask, device=device, dtype=device_dtype(device))
    rows, cols = np.indices((side, side))
    regimes = ((rows >= side // 2) * 2 + (cols >= side // 2)).ravel()
    x = rng.normal(size=(op.n, 2))
    b = np.array([[1.0, 2.0, -1.0], [0.5, 1.0, 0.0], [2.0, -1.0, 1.0], [0.0, 0.5, 0.5]])
    xb = b[regimes, 0] + (x * b[regimes, 1:]).sum(1) + rng.normal(size=op.n)
    rho_i = np.asarray(rho)[regimes]
    blocks = R.restrict(op.to("cpu", torch.float64), regimes)
    y = xb.copy()
    for _ in range(80):  # y = (I - D W_r)^-1 X b by fixed point
        y = xb + rho_i * blocks.matmat(torch.from_numpy(y[:, None])).numpy().ravel()
    return op, y[:, None], x, regimes


def test_separate_cheb_matches_exact():
    """Per-regime Chebyshev log-determinants agree with exact ones."""
    op, y, x, regimes = _raster_sar(30, [0.3, 0.5, 0.6, 0.4])
    exact = torchspreg.ML_Lag_Regimes(y, x, regimes, op, method="ord",
                                      regime_lag_sep=True)  # fmt: skip
    cheb = torchspreg.ML_Lag_Regimes(y, x, regimes, op, method="cheb",
                                     regime_lag_sep=True, probes="exact")  # fmt: skip
    np.testing.assert_allclose(cheb.betas, exact.betas, rtol=1e-5, atol=1e-6)
    for r in exact.multi:  # cropped regime rasters: n_r cells each
        assert cheb.multi[r].w.n == 225 and cheb.multi[r].w.shape == (15, 15)
    err = torchspreg.ML_Error_Regimes(y, x, regimes, op, method="cheb",
                                      regime_err_sep=True)  # fmt: skip
    assert err.betas.shape == (16, 1) and np.isfinite(err.chow.joint[0])


def test_pooled_cheb_raster():
    op, y, x, regimes = _raster_sar(40, [0.5] * 4)
    m = torchspreg.ML_Lag_Regimes(y, x, regimes, op, method="cheb",
                                  spat_impacts="full")  # fmt: skip
    ref = torchspreg.ML_Lag_Regimes(y, x, regimes, op, method="ord",
                                    spat_impacts="full")  # fmt: skip
    assert abs(m.rho - ref.rho) < 1e-3  # 32 Hutchinson probes
    np.testing.assert_allclose(m.betas, ref.betas, rtol=1e-3, atol=1e-3)


@pytest.mark.slow
@pytest.mark.parametrize("device", ["cpu", *ACCEL])
def test_separate_cheb_scale(device):
    """n = 10^6 raster, 4 regimes, separate fits with per-regime Chebyshev."""
    rho = [0.3, 0.5, 0.6, 0.4]
    op, y, x, regimes = _raster_sar(1000, rho, device)
    m = torchspreg.ML_Lag_Regimes(
        y, x, regimes, op, method="cheb", regime_lag_sep=True, spat_impacts=None,
        dtype=device_dtype(device),
    )  # fmt: skip
    assert m.n == 10**6 and m.betas.shape == (16, 1)
    np.testing.assert_allclose(m.betas[3::4].ravel(), rho, atol=0.01)
    assert m.chow.joint[1] < 1e-10
