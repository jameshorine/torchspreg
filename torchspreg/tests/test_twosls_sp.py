"""Spatial two-stage least squares: GM_Lag and BaseGM_Lag against spreg (#8)."""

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

from torchspreg import RasterWeights, as_operator, dgp
from torchspreg._facade import SpregFacade
from torchspreg.twosls import TSLSFit
from torchspreg.twosls_sp import BaseGM_Lag, GM_Lag, set_endog, sp_att

#: issue #8 acceptance: betas, vm, ak_test, cfh_test, sp_multipliers rtol 1e-8;
#: predy_e and pr2_e rtol 1e-6
TIGHT = (1e-8, 1e-10)
LAG = (1e-12, 1e-14)  # W X, W y: torch sparse products equal scipy's to rounding
TOL = {
    "betas": TIGHT,
    "vm": TIGHT,
    "varb": TIGHT,
    "std_err": TIGHT,
    "u": TIGHT,
    "predy": TIGHT,
    "sig2": TIGHT,
    "rho": TIGHT,
    "ak_test": TIGHT,
    "cfh_test": TIGHT,
    "z_stat": TIGHT,
    "pr2": TIGHT,
    "predy_e": (1e-6, 1e-8),
    "e_pred": (1e-6, 1e-6),
    "pr2_e": (1e-6, 0),
} | dict.fromkeys(("x", "yend", "q", "z", "h"), LAG)
#: spreg mixes NumPy and Python floats in sp_multipliers; compared by value
SKIP = ("sp_multipliers",)


def _quiet(f):
    with warnings.catch_warnings():  # spreg / libpysal deprecations
        warnings.simplefilter("ignore")
        return f()


@cache
def _data(name):
    shp = {"columbus": "columbus.shp", "baltim": "baltim.shp"}[name]
    gdf = gpd.read_file(libpysal.examples.get_path(shp))
    if name == "columbus":
        g = Graph.build_contiguity(gdf, rook=False).transform("r")
        names = dict(name_y="HOVAL", name_ds="columbus", name_w="columbus_queen")
    else:
        g = Graph.build_knn(gdf, k=4).transform("r")
        names = dict(name_y="PRICE", name_ds="baltim", name_w="baltim_knn4")
    return gdf, g, _quiet(g.to_W), names


def _cols(gdf, names):
    return gdf[list(names)].to_numpy(float)


def _case(name, x=None, yend=None, q=None):
    """``(args, kwargs)`` for spreg.GM_Lag and the Graph for ours."""
    gdf, g, w, names = _data(name)
    if x is None:
        x = ["INC", "CRIME"] if name == "columbus" else ["NROOM", "AGE", "SQFT"]
    kw = dict(names, name_x=list(x))
    args = [_cols(gdf, [names["name_y"]]), _cols(gdf, x)]
    if yend is not None:
        args += [_cols(gdf, yend), _cols(gdf, q)]
        kw |= dict(name_yend=list(yend), name_q=list(q))
    else:
        args += [None, None]
    return args, kw, w, g


def _check_multipliers(ref, ours):
    if not hasattr(ref, "sp_multipliers"):
        assert not hasattr(ours, "sp_multipliers")
        return
    if ref.sp_multipliers is None:
        assert ours.sp_multipliers is None
        return
    assert ref.sp_multipliers.keys() == ours.sp_multipliers.keys()
    for m, vals in ref.sp_multipliers.items():
        np.testing.assert_allclose(ours.sp_multipliers[m], vals, rtol=1e-8, err_msg=m)


def _pair(name, kwargs=None, *, w_key="graph", our_kwargs=None, tol=None, **case):
    args, kw, w, g = _case(name, **case)
    kw |= kwargs or {}
    our_args = [*args[:4], g if w_key == "graph" else w]
    ref, ours = assert_spreg_parity(
        spreg.GM_Lag,
        GM_Lag,
        (*args, w),
        kw,
        our_args=our_args,
        our_kwargs=our_kwargs,
        tol=TOL | (tol or {}),
        skip=SKIP,
    )
    _check_multipliers(ref, ours)
    assert_close(ref.pfora1a2, ours.pfora1a2, *TIGHT, "pfora1a2")
    return ref, ours


ENDOG = dict(x=["INC"], yend=["CRIME"], q=["DISCBD"])


# ---------------------------------------------------------------------------
# GM_Lag: full spreg parity
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("slx_lags", [0, 1])
@pytest.mark.parametrize("w_lags", [1, 2])
@pytest.mark.parametrize("w_key", ["graph", "w"])
def test_gm_lag_parity_columbus(w_key, w_lags, slx_lags):
    kw = dict(w_lags=w_lags, slx_lags=slx_lags, spat_impacts="all", vm=True)
    ref, ours = _pair("columbus", kw, w_key=w_key)
    assert isinstance(ours, SpregFacade) and type(ours).__name__ == "GM_Lag"
    assert isinstance(ours.torch_fit, TSLSFit)
    assert ours.rho.shape == (1,) and ours.rho[0] == ours.betas[-1, 0]
    assert "Anselin-Kelejian Test" in ours.summary
    assert hasattr(ours, "cfh_test") == (slx_lags == 1)
    for m in ("simple", "full", "power"):
        assert set(ours.impacts[m].names) == {"INC", "CRIME"}


@pytest.mark.parametrize("slx_lags", [0, 1])
@pytest.mark.parametrize("w_lags", [1, 2])
def test_gm_lag_parity_columbus_endogenous(w_lags, slx_lags):
    """CRIME instrumented by DISCBD; with SLX, spreg's instruments need spreg_compat."""
    kw = dict(w_lags=w_lags, slx_lags=slx_lags, spat_impacts="all", vm=True)
    ref, ours = _pair("columbus", kw, our_kwargs=dict(spreg_compat=True), **ENDOG)
    assert ours.name_yend == ["CRIME", "W_HOVAL"]
    assert not hasattr(ours, "cfh_test")  # spreg skips it with yend
    if slx_lags == 0:  # the defect does not arise: both instrument sets agree
        default = GM_Lag(*_case("columbus", **ENDOG)[0], w=_data("columbus")[1], **kw)
        np.testing.assert_array_equal(default.betas, ours.betas)


@pytest.mark.parametrize("slx_lags", [0, 1])
@pytest.mark.parametrize("w_lags", [1, 2])
def test_gm_lag_parity_baltim(w_lags, slx_lags):
    kw = dict(w_lags=w_lags, slx_lags=slx_lags, spat_impacts="all")
    _pair("baltim", kw, w_key="w")


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(robust="white"),
        dict(robust="ogmm"),
        dict(sig2n_k=True),
        dict(sig2n_k=True, robust="white"),
        dict(spat_diag=False, spat_impacts=None),
        dict(spat_impacts=["full", "power"]),
        dict(lag_q=False, w_lags=2),
        dict(slx_lags=2, w_lags=2),
        dict(slx_lags=1, robust="white", spat_impacts="full"),
        dict(slx_lags=1, slx_vars=[False, True], w_lags=2),
        dict(slx_lags=1, slx_vars=[True, False], spat_impacts="all"),
    ],
    ids=lambda kw: "-".join(f"{k}={v}" for k, v in kw.items()),
)
def test_gm_lag_options_parity(kwargs):
    ref, ours = _pair("columbus", kwargs)
    if isinstance(kwargs.get("slx_vars"), list):
        assert ours.name_x0 == ref.name_x0 and not hasattr(ours, "cfh_test")


def test_gm_lag_endogenous_options_parity():
    """Two endogenous variables, lag_q off, White."""
    case = dict(x=["INC"], yend=["CRIME", "OPEN"], q=["DISCBD", "PLUMB"])
    kw = dict(lag_q=False, w_lags=2, robust="white")
    ref, ours = _pair("columbus", kw, **case)
    assert ours.kstar == 3 and ours.name_q == ref.name_q


def _kernel(name):
    gdf = _data(name)[0]
    return _quiet(
        lambda: libpysal.weights.Kernel.from_dataframe(
            gdf, k=5, function="triangular", fixed=False
        )
    )


def test_gm_lag_hac_parity():
    gwk = _kernel("columbus")
    kw = dict(robust="hac", gwk=gwk, name_gwk="kernel")
    ref, ours = _pair("columbus", kw)
    assert "not available for HAC" in ours.warning and not hasattr(ours, "ak_test")
    ref, ours = _pair("columbus", dict(kw, slx_lags=1, spat_impacts="full"))


def test_gm_lag_pandas_inputs():
    gdf = _data("columbus")[0].assign(ONE=1.0)
    g, w = _data("columbus")[1:3]
    args = (gdf["HOVAL"], gdf[["INC", "CRIME", "ONE"]])
    ref, ours = assert_spreg_parity(
        spreg.GM_Lag,
        GM_Lag,
        args,
        dict(w=w),
        our_kwargs=dict(),
        tol=TOL,
        skip=SKIP,
    )
    assert ours.name_x == ["CONSTANT", "INC", "CRIME"]
    assert "removed for being constant" in ours.warning
    ours_g = GM_Lag(*args, w=g)
    np.testing.assert_allclose(ours_g.betas, ref.betas, rtol=1e-10)


def test_gm_lag_rho_outside_bounds():
    """HOVAL on INC with w_lags=2 and slx_lags=1 puts rho at 1.08 (spreg too)."""
    case = dict(x=["INC"])
    kw = dict(w_lags=2, slx_lags=1, spat_impacts="all")
    ref, ours = _pair("columbus", kw, **case)
    assert ours.rho[0] > 1 and "outside the boundary" in ours.warning
    assert not hasattr(ours, "pr2_e") and np.all(ours.predy_e == 0)
    assert "Omitted since spatial autoregressive parameter" in ours.summary
    args, kw2, _, g = _case("columbus", **case)
    with pytest.raises(ValueError, match="outside the maximum/minimum bounds"):
        GM_Lag(*args, w=g, hard_bound=True, **kw2, **kw)


# ---------------------------------------------------------------------------
# instruments: the default set and spreg's (spreg_compat)
# ---------------------------------------------------------------------------
def _powers(W, a, p):
    for _ in range(p):
        a = W @ a
    return a


@pytest.mark.parametrize("w_lags", [1, 2])
@pytest.mark.parametrize("slx_lags", [1, 2])
def test_instrument_sets(slx_lags, w_lags):
    """With yend and slx_lags = s, spreg's instruments start at W^(s+2) X.

    The default instruments are W^(s+1) X, ..., W^(s+w) X, as their names
    say; ``spreg_compat=True`` reproduces spreg's.
    """
    args, kw, w, g = _case("columbus", **ENDOG)
    y, x, yend, q = args
    W = w.sparse
    kw |= dict(w_lags=w_lags, slx_lags=slx_lags)
    ref = _quiet(lambda: spreg.GM_Lag(y, x, yend, q, w=w, **kw))
    compat = GM_Lag(y, x, yend, q, w=g, spreg_compat=True, **kw)
    default = GM_Lag(y, x, yend, q, w=g, **kw)

    np.testing.assert_allclose(compat.q, ref.q, rtol=1e-12)
    np.testing.assert_allclose(compat.betas, ref.betas, rtol=1e-8)
    assert default.name_q == compat.name_q == ref.name_q
    # columns: [DISCBD, W^(s+j) INC, W^j DISCBD] for j = 1..w_lags
    s = slx_lags
    for j in range(1, w_lags + 1):
        np.testing.assert_allclose(default.q[:, 2 * j - 1], _powers(W, x[:, 0], s + j))
        np.testing.assert_allclose(
            compat.q[:, 2 * j - 1], _powers(W, x[:, 0], s + j + 1)
        )
        for reg in (default, compat):
            np.testing.assert_allclose(reg.q[:, 2 * j], _powers(W, q[:, 0], j))
    assert not np.allclose(default.betas, compat.betas)
    # the SLX regressors and W y are the same either way
    np.testing.assert_array_equal(default.z, compat.z)
    if s == 1:  # the default instruments are those spreg's names describe
        names = dict(zip(default.name_q, default.q.T, strict=True))
        np.testing.assert_allclose(names["W2_INC"], _powers(W, x[:, 0], 2))
    else:  # spreg's set_name_q_sp calls W^3 INC "W_W2_INC"
        assert default.name_q[1] == "W_W2_INC"


def test_set_endog_without_yend_matches_spreg():
    """Without yend the instruments are the same with and without spreg_compat."""
    from spreg.utils import set_endog as spreg_set_endog

    args, _, w, g = _case("baltim")
    y, x = args[:2]
    op = as_operator(g)
    t = torch.tensor
    for s, wl in [(0, 1), (0, 3), (1, 2), (2, 1)]:
        out = set_endog(op, t(y), t(x), None, None, wl, True, s)
        ref = _quiet(lambda: spreg_set_endog(y, x, w, None, None, wl, True, s, "All"))  # noqa: B023
        for a, b in zip(out, ref, strict=False):
            if b is None:
                assert a is None
            else:
                np.testing.assert_allclose(a.numpy(), b, rtol=1e-12)
        compat = set_endog(op, t(y), t(x), None, None, wl, True, s, spreg_compat=True)
        for a, b in zip(out, compat, strict=True):
            assert (a is None and b is None) or torch.equal(a, b)


# ---------------------------------------------------------------------------
# BaseGM_Lag
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "kwargs",
    [
        dict(w_lags=2),
        dict(slx_lags=1, robust="white"),
        dict(slx_lags=1, slx_vars=[True, False], sig2n_k=True),
    ],
    ids=str,
)
def test_base_gm_lag_parity(kwargs):
    args, _, w, g = _case("columbus")
    y, x = args[:2]
    X = np.hstack([np.ones((49, 1)), x])
    ref = _quiet(lambda: spreg.twosls_sp.BaseGM_Lag(y, X, w=w, **kwargs))
    ours = BaseGM_Lag(y, X, w=g, **kwargs)
    assert_attribute_parity(ref, ours, TOL)
    assert_close(ref.pfora1a2, ours.pfora1a2, *TIGHT, "pfora1a2")


def test_base_gm_lag_endogenous_and_tensors():
    args, _, w, g = _case("columbus", **ENDOG)
    y, x, yend, q = args
    X = np.hstack([np.ones((49, 1)), x])
    ref = _quiet(lambda: spreg.twosls_sp.BaseGM_Lag(y, X, yend, q, w=w, w_lags=2))
    ours = BaseGM_Lag(y, X, yend, q, w=g, w_lags=2)
    assert_attribute_parity(ref, ours, TOL)
    # tensors in: z and h stay tensors, results are NumPy
    t = torch.tensor
    tens = BaseGM_Lag(t(y), t(X), t(yend), t(q), w=g, w_lags=2)
    assert isinstance(tens.z, torch.Tensor) and isinstance(tens.h, torch.Tensor)
    assert isinstance(tens.u, np.ndarray)
    np.testing.assert_allclose(tens.betas, ref.betas, rtol=1e-10)
    np.testing.assert_allclose(tens.vm, ref.vm, rtol=1e-10)
    assert tens.mean_y == pytest.approx(ref.mean_y, rel=1e-12)


def test_errors():
    args, kw, _, g = _case("columbus")
    y, x = args[:2]
    with pytest.raises(ValueError, match="At least 2 regimes"):  # GM_Lag_Regimes
        GM_Lag(y, x, w=g, regimes=[0] * 49)
    with pytest.raises(ValueError, match="weights matrix"):
        GM_Lag(y, x)
    with pytest.raises(ValueError, match="weights matrix"):
        BaseGM_Lag(y, np.hstack([np.ones((49, 1)), x]))
    with pytest.raises(ValueError, match="slx_vars incompatible"):
        GM_Lag(y, x, w=g, slx_lags=1, slx_vars=[True])
    with pytest.raises(ValueError, match="Did you mean 'all'"):
        GM_Lag(y, x, w=g, slx_lags=1, slx_vars="some")
    with pytest.raises(ValueError, match="slx_lags"):
        GM_Lag(y, x, w=g, slx_lags=-1)
    # spreg silently uses one lag for w_lags = 0 and leaves name_q empty
    with pytest.raises(ValueError, match="w_lags must be a positive int"):
        GM_Lag(y, x, w=g, w_lags=0)
    with pytest.raises(ValueError, match="together"):
        BaseGM_Lag(y, np.hstack([np.ones((49, 1)), x]), yend=x[:, :1], w=g)
    with pytest.raises(ValueError, match="robust"):
        GM_Lag(y, x, w=g, robust="hc3")


def test_sp_att_matches_spreg():
    from spreg.utils import sp_att as spreg_sp_att

    args, _, w, g = _case("columbus")
    reg = GM_Lag(args[0], args[1], w=g)
    op = as_operator(g)
    wy = w.sparse @ reg.y
    for rho in (0.4, -0.7, np.array([0.95])):
        ours = sp_att(op, reg.y, reg.predy, wy, rho)
        ref = spreg_sp_att(w, reg.y, reg.predy, wy, rho)
        # spreg's Neumann series stops at an increment norm of 1e-10
        np.testing.assert_allclose(ours[0], ref[0], rtol=1e-6, atol=1e-8)
        np.testing.assert_allclose(ours[1], ref[1], rtol=1e-6, atol=1e-8)
        assert ours[2] is None
    pe, ep, warn = sp_att(op, reg.y, reg.predy, wy, 1.2)
    assert "outside the boundary" in warn and not pe.any() and not ep.any()


# ---------------------------------------------------------------------------
# devices and scale
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("device", ACCEL)
def test_float32_accelerator(device):
    args, kw, _, g = _case("columbus")
    kw = dict(kw, slx_lags=1, robust="white", spat_impacts="full")
    ref = GM_Lag(*args, w=g, **kw)
    ours = GM_Lag(*args, w=g, **kw, device=device, dtype=torch.float32)
    assert ours.device.type == device and ours.dtype == torch.float32
    for attr in ("betas", "vm", "u", "predy_e", "ak_test", "cfh_test"):
        a, b = np.asarray(getattr(ref, attr)), np.asarray(getattr(ours, attr))
        scale = np.abs(a).max()
        np.testing.assert_allclose(b, a, rtol=1e-4, atol=1e-4 * scale, err_msg=attr)
    np.testing.assert_allclose(
        ours.sp_multipliers["full"], ref.sp_multipliers["full"], rtol=1e-4
    )


def _raster_lag(side, rho=0.5, seed=0):
    """Spatial Durbin data on a queen raster (float64, CPU)."""
    op = RasterWeights(np.ones((side, side), bool), "queen")
    x = dgp.make_x(seed, op.n, mu=[0, 0], varu=[1, 1], method="normal")
    wx = op.matmat(x)
    xb = dgp.make_xb(x, [1.0, 2.0, -1.0]) + wx @ torch.tensor(
        [[0.5], [-0.5]], dtype=x.dtype
    )
    u = dgp.make_error(seed + 1, op.n)
    y = dgp.dgp_lag(u, xb, op, rho=rho, imethod="cheb")
    return op, y.numpy(), x.numpy()


@pytest.mark.slow
@pytest.mark.parametrize("device", ["cpu", *ACCEL])
def test_scale_raster(device):
    """n = 10^6 queen raster: spatial Durbin by IV with spat_diag, no n x n object."""
    op, y, x = _raster_lag(1000)
    dtype = device_dtype(device)
    t0 = time.perf_counter()
    m = GM_Lag(y, x, w=op.to(device, dtype), slx_lags=1, spat_impacts="simple")
    elapsed = time.perf_counter() - t0
    assert m.n == 10**6 and m.device.type == device and m.dtype == dtype
    assert elapsed < 120
    np.testing.assert_allclose(m.betas[1:5, 0], [2.0, -1.0, 0.5, -0.5], atol=0.02)
    assert m.rho[0] == pytest.approx(0.5, abs=0.02)
    # no spatial error: the AK test should not reject; the common factor test does
    assert np.isfinite(m.ak_test[0]) and m.ak_test[1] > 1e-4
    assert m.cfh_test[1] < 1e-6
    assert m.predy_e.shape == (10**6, 1) and 0 < m.pr2_e < 1
    assert isinstance(m.x, np.ndarray) and m.h.shape == (10**6, 7)
