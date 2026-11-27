"""Full and power impacts for spatial lag and Durbin models (issue #10)."""

import types
import warnings

import libpysal
import numpy as np
import pandas as pd
import pytest
import spreg
import torch
from _utils import ACCEL
from spreg.sputils import _sp_effects
from spreg.sputils import spmultiplier as ref_multiplier

import torchspreg
from torchspreg import (
    ChebLogDet,
    EigLogDet,
    RasterWeights,
    TaylorLogDet,
    as_operator,
)
from torchspreg import _spreg_compat as C  # noqa: N812
from torchspreg.impacts import Impacts, spatial_impacts, spmultiplier


def _quiet(fn, *a, **kw):
    with warnings.catch_warnings():  # islands, spreg's stray deprecations
        warnings.simplefilter("ignore")
        return fn(*a, **kw)


def _impacts_text(summary: str) -> str:
    i = summary.find("\nSPATIAL ")
    i = summary.find("MODEL IMPACTS", i) if i >= 0 else -1
    start = summary.rfind("\n", 0, i)
    return summary[start:].split("=====")[0].strip()


def _row(text: str, name: str) -> list:
    return next(
        line.split() for line in text.splitlines() if line.split()[:1] == [name]
    )


@pytest.fixture
def lattice():
    w = libpysal.weights.lat2W(9, 7, rook=True)
    w.transform = "r"
    return w


@pytest.fixture
def raster():
    return RasterWeights(np.ones((20, 24), bool), "queen")


# -- multipliers ---------------------------------------------------------------
@pytest.mark.parametrize("data", ["columbus", "baltim", "lattice"])
@pytest.mark.parametrize("rho", [0.5, 0.9, -0.3, -0.6])
@pytest.mark.parametrize("method", ["simple", "full", "power"])
def test_multiplier_parity(request, data, rho, method):
    d = request.getfixturevalue(data)
    w = d if data == "lattice" else d["w"]
    ref = ref_multiplier(w, rho, method)
    ours = spmultiplier(as_operator(w), rho, method)
    for key in ("adi", "aii", "ati"):
        assert ours.as_spreg()[key] == pytest.approx(float(ref[key]), rel=1e-8)
    assert ours.pow == ref["pow"]
    assert ours.method == method and ours.adi_se == 0.0
    if method == "power" and rho < 0:  # spreg's truncation at p = 3
        assert ours.pow == 3


def test_power_quirks_columbus(columbus):
    op = as_operator(columbus["graph"])
    for rho in (-0.3, -0.6):
        spreg_like = spmultiplier(op, rho, "power")
        exact = spmultiplier(op, rho, "power", series="exact")
        full = spmultiplier(op, rho, "full")
        assert spreg_like.pow == 3
        assert exact.adi == pytest.approx(full.adi, rel=1e-12)
        assert abs(spreg_like.adi - full.adi) > 5e-4  # far above mtol
    # a rook lattice is bipartite: tr(W^3) = 0 stops spreg's loop at p = 3
    w = libpysal.weights.lat2W(6, 6, rook=True)
    w.transform = "r"
    assert spmultiplier(as_operator(w), 0.7, "power").pow == 3
    assert ref_multiplier(w, 0.7, "power")["pow"] == 3


def test_power_near_unit_rho(columbus):
    # spreg needs 1446 powers at rho = 0.99; the dense path must not stop early
    w = columbus["w"]
    ref = ref_multiplier(w, 0.99, "power")
    ours = spmultiplier(as_operator(w), 0.99, "power")
    assert ours.pow == ref["pow"] and ours.warn == ""
    assert ours.adi == pytest.approx(float(ref["adi"]), rel=1e-8)


def test_reuses_ord_eigenvalues(columbus):
    op = as_operator(columbus["graph"])
    ld = EigLogDet(op)
    a = spmultiplier(op, 0.4, "full", logdet=ld)
    b = spmultiplier(op, 0.4, "full")
    assert a.adi == pytest.approx(b.adi, rel=1e-13)
    assert a.how == "dense"


# -- ML_Lag facade -------------------------------------------------------------
@pytest.mark.parametrize("method", ["full", "ord", "lu"])
@pytest.mark.parametrize(
    ("data", "w_key"), [("columbus", "w"), ("columbus", "graph"), ("baltim", "w")]
)
def test_ml_lag_impacts_parity(request, data, w_key, method):
    d = request.getfixturevalue(data)
    ref = _quiet(
        spreg.ML_Lag, d["y"], d["x"], d["w"], method=method, spat_impacts="all"
    )
    ours = torchspreg.ML_Lag(
        d["y"], d["x"], d[w_key], method=method, spat_impacts="all"
    )
    assert set(ours.sp_multipliers) == {"simple", "full", "power"}
    # both searches stop within xatol = 1e-7 of rho, and the multipliers scale
    # with 1/(1 - rho): 1.7e-7 relative was measured on 313-oldest
    for key, a in ref.sp_multipliers.items():
        np.testing.assert_allclose(
            ours.sp_multipliers[key], np.asarray(a, float), rtol=5e-7
        )
    assert _impacts_text(ours.summary) == _impacts_text(ref.summary)
    imp = ours.impacts["full"]
    assert isinstance(imp, Impacts) and imp.se is None
    np.testing.assert_allclose(imp.total, ours.betas[1:-1, 0] / (1 - ours.rho))


def test_ml_lag_impact_options(columbus):
    y, x, w = columbus["y"], columbus["x"], columbus["w"]
    ref = _quiet(spreg.ML_Lag, y, x, w, spat_impacts=["Full", "bogus"])
    ours = torchspreg.ML_Lag(y, x, w, spat_impacts=["Full", "bogus"])
    assert _impacts_text(ours.summary) == _impacts_text(ref.summary)
    assert "Method 'bogus' not supported" in ours.summary
    m = torchspreg.ML_Lag(
        y,
        x,
        w,
        spat_impacts="full",
        impacts_kw={"durbin": "lesage-pace", "draws": 500},
    )
    frame = m.impacts["full"].to_frame()
    assert list(frame.index) == ["var_1", "var_2"]
    assert (frame["SE Total"] > 0).all()
    assert not hasattr(torchspreg.ML_Lag(y, x, w, spat_impacts=None), "impacts")


# -- spatial Durbin ------------------------------------------------------------
def _sdm(columbus, y="HOVAL", x=("INC", "CRIME"), slx_lags=1, slx_vars="All"):
    gdf = columbus["gdf"]
    xs = list(x)
    reg = _quiet(
        spreg.ML_Lag,
        gdf[[y]].to_numpy(float),
        gdf[xs].to_numpy(float),
        columbus["w"],
        slx_lags=slx_lags,
        slx_vars=slx_vars,
        spat_impacts="all",
        name_x=xs,
    )
    kw = len(xs) if slx_vars == "All" else sum(slx_vars)
    vt = ["o"] + ["x"] * len(xs) + ["wx"] * kw * slx_lags + ["rho"]
    shim = types.SimpleNamespace(
        betas=reg.betas,
        vm=reg.vm,
        rho=reg.rho,
        slx_vars=slx_vars,
        output=pd.DataFrame({"var_names": reg.name_x, "var_type": vt, "regime": 0}),
    )
    return reg, shim


SDM_CASES = [(1, "All"), (2, "All"), (1, [True, False]), (2, [False, True])]


@pytest.mark.parametrize(("slx_lags", "slx_vars"), SDM_CASES)
def test_sdm_matches_spreg(columbus, slx_lags, slx_vars):
    reg, shim = _sdm(columbus, slx_lags=slx_lags, slx_vars=slx_vars)
    op = as_operator(columbus["w"])
    mult, text, imps = C.summary_impacts(shim, op, "all", slx_lags, slx_vars)
    assert text.strip() == _impacts_text(reg.summary)
    variables = shim.output[shim.output["var_type"] == "x"]
    for m in ("simple", "full", "power"):
        spm = ref_multiplier(columbus["w"], reg.rho, m)
        tot, dire, ind = _sp_effects(shim, variables, spm, slx_lags, slx_vars)
        np.testing.assert_allclose(imps[m].total, tot[:, 0], rtol=1e-8)
        np.testing.assert_allclose(imps[m].direct, dire[:, 0], rtol=1e-8)
        np.testing.assert_allclose(imps[m].indirect, ind[:, 0], rtol=1e-8)
        np.testing.assert_allclose(mult[m], reg.sp_multipliers[m], rtol=1e-8)


@pytest.mark.parametrize("slx_lags", [1, 2])
def test_sdm_lesage_pace_equals_dense(columbus, slx_lags):
    reg, shim = _sdm(columbus, "CRIME", ("INC", "HOVAL"), slx_lags=slx_lags)
    op = as_operator(columbus["w"])
    _, text, imps = C.summary_impacts(
        shim, op, ["full", "power"], slx_lags, "All", durbin="lesage-pace"
    )
    W = columbus["w"].full()[0]
    n, rho, b = W.shape[0], float(reg.rho), reg.betas[:, 0]
    Ainv = np.linalg.inv(np.eye(n) - rho * W)
    for r in range(2):
        S = b[1 + r] * np.eye(n)
        for j in range(slx_lags):
            S = S + b[3 + 2 * j + r] * np.linalg.matrix_power(W, j + 1)
        S = Ainv @ S
        np.testing.assert_allclose(imps["full"].direct[r], np.trace(S) / n, rtol=1e-10)
        np.testing.assert_allclose(imps["full"].total[r], S.sum() / n, rtol=1e-10)
        np.testing.assert_allclose(imps["power"].direct[r], np.trace(S) / n, rtol=1e-6)
    if slx_lags == 1:  # the example in the issue: INC direct effect
        spreg_full = _impacts_text(reg.summary).split("'full' method")[1]
        assert _row(spreg_full, "INC")[1] == "-0.9607"
        assert _row(text.split("'full' method")[1], "INC")[1] == "-1.0250"


# -- matrix-free paths -----------------------------------------------------------
@pytest.mark.parametrize("rho", [0.4, 0.85, -0.5])
@pytest.mark.parametrize("ld", ["none", "cheb", "mc"])
def test_full_stochastic(raster, rho, ld):
    logdet = {
        "none": None,
        "cheb": ChebLogDet(raster, probes=64),
        "mc": TaylorLogDet(raster, probes=64),
    }[ld]
    dense = spmultiplier(raster, rho, "full", slx_lags=2, how="dense")
    est = spmultiplier(raster, rho, "full", slx_lags=2, how="stochastic", logdet=logdet)
    assert est.how == "stochastic" and est.adi_se > 0
    assert abs(est.adi - dense.adi) < 4 * est.adi_se
    for j in range(2):
        assert abs(est.durbin[j] - dense.durbin[j]) < 4 * est.durbin_se[j]


@pytest.mark.parametrize("cls", [ChebLogDet, TaylorLogDet])
@pytest.mark.parametrize("rho", [0.6, -0.4])
def test_power_from_exact_moments(raster, cls, rho):
    # identity probes give exact trace moments, so the series match exactly
    logdet = cls(raster, order=200, probes="exact", probe_batch=240)
    for series in ("spreg", "exact"):
        dense = spmultiplier(
            raster, rho, "power", slx_lags=2, series=series, how="dense"
        )
        est = spmultiplier(
            raster,
            rho,
            "power",
            slx_lags=2,
            series=series,
            how="stochastic",
            logdet=logdet,
        )
        assert est.pow == (dense.pow if series == "spreg" else 200)
        assert est.adi == pytest.approx(dense.adi, rel=1e-10)
        np.testing.assert_allclose(est.durbin, dense.durbin, rtol=1e-9)
        assert est.adi_se == 0.0


def test_power_stochastic_se(raster):
    dense = spmultiplier(raster, 0.7, "power", how="dense")
    est = spmultiplier(raster, 0.7, "power", how="stochastic", probes=64)
    assert est.pow == dense.pow
    assert est.adi_se > 0 and abs(est.adi - dense.adi) < 4 * est.adi_se
    dense = spmultiplier(raster, 0.7, "power", slx_lags=3, how="dense")
    est = spmultiplier(raster, 0.7, "power", slx_lags=3, how="stochastic", probes=64)
    assert est.pow == dense.pow
    for j in range(3):
        assert est.durbin_se[j] > 0
        assert abs(est.durbin[j] - dense.durbin[j]) < 4 * est.durbin_se[j]


def test_power_truncation_warns(raster):
    logdet = ChebLogDet(raster, order=20, probes=8)
    m = spmultiplier(raster, 0.3, "power", how="stochastic", logdet=logdet)
    assert m.pow > 0  # order 20 is enough at rho = 0.3: no warning
    with pytest.warns(RuntimeWarning, match="truncated"):
        spmultiplier(raster, 0.999, "power", how="stochastic", probes=4)


# -- simulated inference -----------------------------------------------------------
@pytest.mark.parametrize("method", ["simple", "full", "power"])
def test_simulated_inference(raster, method):
    beta, theta = [1.0, -0.5], [[0.3, 0.2]]
    cov = np.diag([0.01, 0.02, 0.01, 0.01, 0.002])
    kw = dict(method=method, durbin="lesage-pace", cov=cov, draws=400, draw_seed=3)
    dense = spatial_impacts(raster, 0.6, beta, theta, how="dense", **kw)
    # identity probes give exact moments: the stochastic draws match the dense ones
    exact = ChebLogDet(raster, order=200, probes="exact", probe_batch=240)
    stoch = spatial_impacts(
        raster, 0.6, beta, theta, how="stochastic", logdet=exact, **kw
    )
    for key in ("direct", "indirect", "total"):
        np.testing.assert_allclose(stoch.se[key], dense.se[key], rtol=1e-6)
        assert stoch.draws[key].shape == (400, 2)
        assert (dense.se[key] > 0).all()


def test_simulated_total_se(raster):
    # with rho fixed, the total effect is linear in beta: se = sd(beta) / (1 - rho)
    cov = np.diag([0.01, 0.02, 0.0])
    sar = spatial_impacts(raster, 0.6, [1.0, -0.5], cov=cov, draws=4000)
    np.testing.assert_allclose(sar.se["total"], np.sqrt([0.01, 0.02]) / 0.4, rtol=0.05)
    np.testing.assert_allclose(
        sar.se["direct"], sar.se["total"] * 0.4 * sar.multipliers.adi
    )


def test_errors(raster):
    with pytest.raises(ValueError, match="rho"):
        spmultiplier(raster, 1.0, "full")
    with pytest.raises(ValueError, match="method"):
        spmultiplier(raster, 0.5, "magic")
    with pytest.raises(ValueError, match="series"):
        spmultiplier(raster, 0.5, "power", series="other")
    with pytest.raises(ValueError, match="how"):
        spmultiplier(raster, 0.5, "full", how="sometimes")
    with pytest.raises(ValueError, match="durbin"):
        spatial_impacts(raster, 0.5, [1.0], durbin="other")
    with pytest.raises(ValueError, match="cov is required"):
        spatial_impacts(raster, 0.5, [1.0], draws=10)
    with pytest.raises(ValueError, match="shape"):
        spatial_impacts(raster, 0.5, [1.0], cov=np.eye(3), draws=10)
    with pytest.raises(ValueError, match="fewer than two"):
        spatial_impacts(raster, 0.5, [1.0], cov=np.diag([1.0, 100.0]), draws=2)
    shim = types.SimpleNamespace(rho=1.0)
    mult, text, imps = C.summary_impacts(shim, raster, "full")
    assert mult is None and imps == {} and "Omitted" in text


# -- devices and scale ---------------------------------------------------------------
@pytest.mark.parametrize("device", ACCEL)
def test_accelerator_matches_cpu(device):
    mask = np.random.default_rng(0).random((40, 40)) > 0.1
    cpu = RasterWeights(mask, "rook")
    acc = RasterWeights(mask, "rook", device=device, dtype=torch.float32)
    for method in ("full", "power"):
        a = spmultiplier(cpu, 0.7, method, slx_lags=1, how="stochastic")
        b = spmultiplier(acc, 0.7, method, slx_lags=1, how="stochastic")
        assert b.adi == pytest.approx(a.adi, rel=1e-5)
        assert b.durbin[0] == pytest.approx(a.durbin[0], rel=1e-4)


_SCALE = {}


def _scale_reference():
    if "ref" not in _SCALE:  # high-probe reference, CPU float64
        op = RasterWeights(np.ones((1000, 1000), bool), "queen")
        ld = ChebLogDet(op, order=30, probes=64, probe_batch=16, seed=11)
        _SCALE["ref"] = spmultiplier(op, 0.5, "full", logdet=ld)
    return _SCALE["ref"]


@pytest.mark.slow
@pytest.mark.parametrize("device", ["cpu", *ACCEL])
def test_full_scale_raster(device):
    dtype = torch.float64 if device == "cpu" else torch.float32
    op = RasterWeights(np.ones((1000, 1000), bool), "queen", device, dtype)
    ld = ChebLogDet(op, order=30, probes=16, probe_batch=16, seed=3)
    m = spmultiplier(op, 0.5, "full", logdet=ld)
    ref = _scale_reference()
    assert m.how == "stochastic" and m.adi_se > 0
    assert abs(m.adi - ref.adi) < 3 * np.hypot(m.adi_se, ref.adi_se)
