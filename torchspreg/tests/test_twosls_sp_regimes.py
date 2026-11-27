"""S2SLS lag model with regimes (#25)."""

import time
import warnings
from functools import cache

import geopandas as gpd
import libpysal
import numpy as np
import pandas as pd
import pytest
import spreg
import torch
from _parity import assert_attribute_parity, assert_close, assert_summary_close
from _utils import ACCEL, device_dtype
from libpysal.graph import Graph

from torchspreg import GM_Lag, GM_Lag_Regimes, RasterWeights
from torchspreg import regimes as R  # noqa: N812
from torchspreg.twosls_regimes import RegimeTSLSFit

#: the issue's tolerance: betas, vm, chow, ak_test
TIGHT = (1e-8, 1e-10)
TOL = dict.fromkeys(
    ("betas", "vm", "u", "predy", "predy_e", "e_pred", "varb", "ak_test", "std_err",
     "sig2", "z_stat", "rho", "pr2_e", "cfh_test"),
    TIGHT,
)  # fmt: skip
#: compared separately: Chow objects, per-regime fits, sparse designs
SKIP = {"chow", "multi", "x", "z", "h", "q", "yend"}
ROBUST = [None, "white", "hac", "ogmm"]


def _quiet(f, *args, **kw):
    with warnings.catch_warnings():  # spreg / libpysal / pandas deprecations
        warnings.simplefilter("ignore")
        return f(*args, **kw)


@cache
def _load(name):
    if name == "columbus":
        gdf = gpd.read_file(libpysal.examples.get_path("columbus.shp"))
        g = Graph.build_contiguity(gdf, rook=False).transform("r")
        yx, regime, extra = ("HOVAL", ["INC", "CRIME"]), "NSA", ("DISCBD", "PLUMB")
    else:
        gdf = gpd.read_file(libpysal.examples.get_path("baltim.shp"))
        g = Graph.build_knn(gdf, k=4).transform("r")
        yx, regime, extra = ("PRICE", ["NROOM", "AGE", "SQFT"]), "CITCOU", None
    w = _quiet(g.to_W)
    _quiet(setattr, w, "transform", "r")  # spreg re-applies it to the regime W's
    gwk = _quiet(
        libpysal.weights.Kernel.from_dataframe,
        gdf, k=5, function="triangular", fixed=False, diagonal=True,
    )  # fmt: skip
    cols = lambda names: gdf[list(names)].to_numpy(float)  # noqa: E731
    d = dict(
        args=(cols([yx[0]]), cols(yx[1]), gdf[regime].tolist()),
        graph=g, w=w, gwk=gwk, gdf=gdf,
    )  # fmt: skip
    if extra:
        d["yend"], d["q"] = cols([extra[0]]), cols([extra[1]])
    return d


def _fit(d, **kw):
    """spreg's and our GM_Lag_Regimes on the same data (spreg gets the libpysal W)."""
    if kw.get("robust") == "hac":
        kw.setdefault("gwk", d["gwk"])
    ours = GM_Lag_Regimes(*d["args"], w=d["graph"], **kw)
    kw.pop("spreg_compat", None)
    ref = _quiet(spreg.GM_Lag_Regimes, *d["args"], w=d["w"], **kw)
    return ref, ours


def _check(ref, ours, skip=()):
    """Attributes, Chow, the expanded design, summary, output and per-regime fits."""
    multi = hasattr(ref, "multi")
    top = SKIP | set(skip) | ({"sig2n_k"} if multi else set())
    assert_attribute_parity(ref, ours, TOL, top)
    assert_close(ref.chow.joint, ours.chow.joint, *TIGHT, "chow.joint")
    assert_close(ref.chow.regi, ours.chow.regi, *TIGHT, "chow.regi")
    for a in ("x", "z", "h", "q", "yend"):
        if a in vars(ref):
            np.testing.assert_allclose(
                getattr(ours, a).toarray(), vars(ref)[a].toarray(), rtol=0, atol=1e-10
            )
    assert_summary_close(ref.summary, ours.summary)
    pd.testing.assert_frame_equal(ours.output, ref.output, rtol=1e-4)
    if multi:
        assert list(ours.multi) == list(ref.multi)
        for r in ref.multi:
            assert_attribute_parity(ref.multi[r], ours.multi[r], TOL, {"w", *skip})
            assert ours.multi[r].w.n == ref.multi[r].w.n


# ---------------------------------------------------------------------------
# the issue's parity grid
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("robust", ROBUST)
@pytest.mark.parametrize("lag_sep", [False, True])
@pytest.mark.parametrize("data", ["columbus", "baltim"])
def test_parity(data, lag_sep, robust):
    d = _load(data)
    ref, ours = _fit(d, robust=robust, regime_lag_sep=lag_sep, spreg_compat=True)
    _check(ref, ours)
    assert type(ours).__name__ == "GM_Lag_Regimes"
    assert isinstance(ours.torch_fit, RegimeTSLSFit)
    separate = lag_sep and robust != "hac"
    assert ours.torch_fit.method == ("separate" if separate else "pooled")
    if robust == "hac":
        assert not hasattr(ours, "ak_test")
    elif separate:
        assert all(hasattr(m, "ak_test") for m in ours.multi.values())
    else:
        assert "Anselin-Kelejian Test" in ours.summary


@pytest.mark.parametrize("robust", [None, "white"])
@pytest.mark.parametrize("lag_sep", [False, True])
@pytest.mark.parametrize("data", ["columbus", "baltim"])
def test_default_equals_compat(data, lag_sep, robust):
    """Without spreg's defects in play, both modes give spreg's results."""
    d = _load(data)
    ref, ours = _fit(d, robust=robust, regime_lag_sep=lag_sep)
    _check(ref, ours)


@pytest.mark.parametrize(
    "kw",
    [
        dict(constant_regi="one"),
        dict(constant_regi="one", regime_lag_sep=True),
        dict(cols2regi=[True, False]),
        dict(slx_lags=1),
        dict(slx_lags=2, w_lags=2),
        dict(slx_lags=1, regime_lag_sep=True),
        dict(slx_lags=1, constant_regi="one", regime_lag_sep=True),
        dict(w_lags=2, lag_q=False),
        dict(sig2n_k=True, robust="ogmm"),
        dict(sig2n_k=True, robust="ogmm", regime_lag_sep=True),
        dict(spat_impacts="all", vm=True),
        dict(spat_impacts="all", regime_lag_sep=True),
        dict(spat_impacts=None, spat_diag=False),
        dict(vm=True, name_regimes="NSA", name_ds="columbus", name_w="queen",
             name_y="HOVAL", name_x=["INC", "CRIME"]),
    ],
    ids=lambda kw: "-".join(f"{k}={v}" for k, v in kw.items()),
)  # fmt: skip
def test_options_parity(kw):
    ref, ours = _fit(_load("columbus"), spreg_compat=True, **kw)
    _check(ref, ours)


@pytest.mark.parametrize(
    "kw",
    [
        dict(),
        dict(regime_lag_sep=True),
        dict(cols2regi=[True, False, True], regime_lag_sep=True),
        dict(cols2regi=[True, True, False], regime_lag_sep=True),
        dict(constant_regi="one", robust="ogmm"),
        dict(slx_lags=1),
        dict(slx_lags=1, regime_lag_sep=True),
        dict(lag_q=False, regime_lag_sep=True, robust="ogmm"),
    ],
    ids=lambda kw: "-".join(f"{k}={v}" for k, v in kw.items()),
)
def test_yend_parity(kw):
    d = _load("columbus")
    ref, ours = _fit(d, yend=d["yend"], q=d["q"], spreg_compat=True, **kw)
    _check(ref, ours)


def test_libpysal_w_binary_subsets():
    """A W with transform 'O': spreg's regime subsets are binary; so are ours."""
    d = _load("columbus")
    w = _quiet(d["graph"].to_W)
    assert w.get_transform() == "O"
    ref = _quiet(spreg.GM_Lag_Regimes, *d["args"], w=w, regime_lag_sep=True)
    ours = GM_Lag_Regimes(*d["args"], w=w, regime_lag_sep=True)
    _check(ref, ours)
    assert not ours.multi[0].w.row_standardized


def test_gm_lag_dispatch():
    d = _load("columbus")
    kw = dict(regimes=d["args"][2], regime_lag_sep=True)
    ref = _quiet(spreg.GM_Lag, *d["args"][:2], w=d["w"], **kw)
    ours = GM_Lag(*d["args"][:2], w=d["graph"], **kw)
    assert type(ours) is GM_Lag_Regimes and type(ref).__name__ == "GM_Lag_Regimes"
    _check(ref, ours)  # GM_Lag's robust=None is passed on, as in spreg
    assert ours.multi[0].robust == "unadjusted"


# ---------------------------------------------------------------------------
# deliberate differences from spreg (spreg_compat=False)
# ---------------------------------------------------------------------------
def test_pooled_lag_sep_rho_by_regime():
    """Pooled regime_lag_sep: every rho, impacts by regime, hard_bound applies."""
    d = _load("columbus")
    kw = dict(constant_regi="one", regime_lag_sep=True, spat_impacts="simple")
    ref, ours = _fit(d, **kw)
    pos = [ours.name_z.index(f"{r}_W_dep_var") for r in ours.regimes_set]
    np.testing.assert_allclose(ours.rho, ours.betas[pos, 0], rtol=0)
    assert ref.rho == pytest.approx(ours.rho[-1], rel=1e-10)  # spreg: the last
    np.testing.assert_allclose(ours.predy_e, ref.predy_e, rtol=1e-10)
    # 'simple': direct = beta, total = beta / (1 - rho_r) with the regime's rho
    lines = ours.summary.split("'simple' method.\n")[1].splitlines()[1:5]
    for line, nm in zip(
        lines, ["0_var_1", "0_var_2", "1_var_1", "1_var_2"], strict=True
    ):
        name, direct, _, total = line.split()
        b = ours.betas[ours.name_z.index(nm), 0]
        rho = ours.rho[int(nm[0])]
        assert name == nm
        assert float(direct) == pytest.approx(b, abs=1e-4)
        assert float(total) == pytest.approx(b / (1 - rho), abs=1e-4)
    assert set(ours.sp_multipliers["simple"]) == {0, 1}
    # a global variable averages the regimes by size
    kw2 = dict(cols2regi=[True, False], regime_lag_sep=True, constant_regi="one")
    _, o2 = _fit(d, **kw2)
    line = o2.summary.split("'simple' method.\n")[1].splitlines()[3]
    n_r = np.unique(d["args"][2], return_counts=True)[1]
    b = o2.betas[o2.name_z.index("_Global_var_2"), 0]
    total = b * (n_r / n_r.sum()) @ (1 / (1 - o2.rho))
    assert line.split()[0] == "_Global_var_2"
    assert float(line.split()[3]) == pytest.approx(total, abs=1e-4)


def test_hard_bound():
    d = _load("columbus")
    with pytest.raises(ValueError, match="bounds"):
        GM_Lag_Regimes(*d["args"], w=d["graph"], slx_lags=1, hard_bound=True)
    kw = dict(yend=d["yend"], q=d["q"], cols2regi=[True, False, True])
    kw |= dict(regime_lag_sep=True, hard_bound=True)
    with pytest.raises(ValueError, match="bounds"):  # rho_0 > 1; spreg ignores it
        GM_Lag_Regimes(*d["args"], w=d["graph"], **kw)
    GM_Lag_Regimes(*d["args"], w=d["graph"], spreg_compat=True, **kw)


def test_slx_lag_sep_uses_regime_w():
    """With SLX and regime_lag_sep, W y comes from the regime W (spreg: full W)."""
    d = _load("columbus")
    y, _, regimes = d["args"]
    ref, ours = _fit(d, slx_lags=1, regime_lag_sep=True)
    _, compat = _fit(d, slx_lags=1, regime_lag_sep=True, spreg_compat=True)
    full = d["graph"].sparse @ y
    for r in ours.regimes_set:
        ids = np.flatnonzero(np.asarray(regimes) == r)
        w_r = ours.multi[r].w.to_scipy()
        np.testing.assert_allclose(ours.multi[r].yend[:, -1:], w_r @ y[ids], rtol=1e-12)
        np.testing.assert_allclose(compat.multi[r].yend[:, -1:], full[ids], rtol=1e-12)
        # instruments: the regime W applied to the full-W lag W X
        wx = ours.multi[r].x[:, 3:]
        np.testing.assert_allclose(ours.multi[r].q, w_r @ wx, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(compat.betas, ref.betas, rtol=1e-8)
    assert np.abs(ours.betas - ref.betas).max() > 1e-3


def test_slx_labels_by_name():
    """constant_regi='one' with SLX: spreg marks one W column of two as 'wx'."""
    d = _load("columbus")
    kw = dict(slx_lags=1, constant_regi="one", spat_diag=False)  # spreg's cfh raises
    ref, ours = _fit(d, **kw)
    _, compat = _fit(d, spreg_compat=True, **kw)
    is_wx = np.asarray(ours._var_type) == "wx"  # output() moves var_type there
    wx = ours.output["var_names"][is_wx].tolist()
    assert wx == ["0_W_var_1", "0_W_var_2", "1_W_var_1", "1_W_var_2"]
    assert (np.asarray(ref._var_type) == "wx").sum() == 2
    pd.testing.assert_frame_equal(compat.output, ref.output, rtol=1e-4)
    np.testing.assert_allclose(ours.betas, ref.betas, rtol=1e-8)


def test_slx_all_names_every_instrument():
    """slx_vars='all' with four x: spreg names three instruments."""
    d = _load("baltim")
    y, x, regimes = d["args"]
    x4 = np.hstack([x, d["gdf"][["LOTSZ"]].to_numpy(float)])
    ours = GM_Lag_Regimes(y, x4, regimes, w=d["graph"], slx_lags=1)
    assert len(ours.name_q) == ours.q.shape[1] == 8
    compat = GM_Lag_Regimes(y, x4, regimes, w=d["graph"], slx_lags=1, spreg_compat=True)
    assert len(compat.name_q) == 6
    np.testing.assert_allclose(compat.betas, ours.betas, rtol=1e-10)


def test_separate_w_lags_3():
    """spreg's separate fits duplicate W^2 X for w_lags=3 (singular H'H)."""
    d = _load("columbus")
    with pytest.raises(Exception, match="singular"):
        _quiet(spreg.GM_Lag_Regimes, *d["args"], w=d["w"], w_lags=3,
               regime_lag_sep=True)  # fmt: skip
    ours = GM_Lag_Regimes(*d["args"], w=d["graph"], w_lags=3, regime_lag_sep=True)
    m = ours.multi[0]
    w_r = m.w.to_scipy()
    x = m.x[:, 1:]
    expect = np.hstack([w_r @ x, w_r @ (w_r @ x), w_r @ (w_r @ (w_r @ x))])
    np.testing.assert_allclose(m.q, expect, rtol=1e-12, atol=1e-14)
    assert m.name_q == ["0_W_var_1", "0_W_var_2", "0_W2_var_1", "0_W2_var_2",
                        "0_W3_var_1", "0_W3_var_2"]  # fmt: skip


def test_ogmm_uses_its_residuals():
    d = _load("columbus")
    ref, ours = _fit(d, robust="ogmm")
    assert ours.utu == pytest.approx(float(np.sum(ours.u**2)), rel=1e-12)
    np.testing.assert_allclose(ours.betas, ref.betas, rtol=1e-8)
    np.testing.assert_allclose(ours.vm, ref.vm, rtol=1e-8)
    assert ours.ak_test[0] != pytest.approx(ref.ak_test[0], rel=1e-3)


def test_errors():
    d = _load("columbus")
    with pytest.raises(ValueError, match="weights matrix"):
        GM_Lag_Regimes(*d["args"])
    with pytest.raises(ValueError, match="robust"):
        GM_Lag_Regimes(*d["args"], w=d["graph"], robust="bad")
    with pytest.raises(ValueError, match="Did you mean 'all'"):
        GM_Lag_Regimes(*d["args"], w=d["graph"], slx_lags=1, slx_vars="some")
    with pytest.raises(ValueError, match="draws"):
        GM_Lag_Regimes(*d["args"], w=d["graph"], impacts_kw=dict(draws=10))
    with pytest.raises(ValueError, match="less observations"):
        GM_Lag_Regimes(*d["args"], w=d["graph"], regime_lag_sep=True,
                       yend=np.random.default_rng(0).normal(size=(49, 30)),
                       q=np.random.default_rng(1).normal(size=(49, 30)))  # fmt: skip


@pytest.mark.parametrize("device", ACCEL)
@pytest.mark.parametrize("lag_sep", [False, True])
def test_device_matches_cpu(device, lag_sep):
    d = _load("columbus")
    kw = dict(regime_lag_sep=lag_sep, spat_impacts="simple")
    cpu = GM_Lag_Regimes(*d["args"], w=d["graph"], **kw)
    dev = GM_Lag_Regimes(
        *d["args"], w=d["graph"], device=device, dtype=device_dtype(device), **kw
    )
    assert dev.device.type == device
    np.testing.assert_allclose(dev.betas, cpu.betas, rtol=1e-3, atol=1e-4)
    np.testing.assert_allclose(dev.predy_e, cpu.predy_e, rtol=1e-3, atol=1e-3)
    assert dev.chow.joint[0] == pytest.approx(cpu.chow.joint[0], rel=1e-3)


# ---------------------------------------------------------------------------
# scale: n = 10^6 raster, 4 regimes
# ---------------------------------------------------------------------------
@pytest.mark.slow
@pytest.mark.parametrize("device", ["cpu", *ACCEL])
def test_scale(device):
    """n = 10^6 raster with 4 regimes (quadrants); no n x n object."""
    side, rho = 1000, 0.4
    n = side * side
    dtype = device_dtype(device)
    op64 = RasterWeights(np.ones((side, side), bool), "rook")
    quad = (np.arange(side)[:, None] >= side // 2) * 2 + (
        np.arange(side)[None, :] >= side // 2
    )
    reg = quad.ravel()
    rng = np.random.default_rng(0)
    x = rng.normal(size=(n, 2))
    slope = 1.0 + 0.25 * reg
    xb = 1.0 + slope * x[:, 0] - x[:, 1] + rng.normal(size=n)
    # y = (I - rho W_r)^-1 xb on the regime-restricted W (block diagonal)
    union = R.restrict(op64, reg)
    from torchspreg import resolvent

    y = resolvent(union, rho, torch.from_numpy(xb)).numpy()[:, None]
    op = op64.to(device, dtype)
    t0 = time.perf_counter()
    sep = GM_Lag_Regimes(y, x, reg, w=op, regime_lag_sep=True, device=device,
                         dtype=dtype)  # fmt: skip
    pooled = GM_Lag_Regimes(y, x, reg, w=op, device=device, dtype=dtype,
                            spat_impacts=None)  # fmt: skip
    elapsed = time.perf_counter() - t0
    rhos = [float(sep.multi[r].rho[0]) for r in sep.regimes_set]
    np.testing.assert_allclose(rhos, rho, atol=0.03)
    np.testing.assert_allclose(sep.betas[1::4, 0], 1.0 + 0.25 * np.arange(4), atol=0.02)
    assert pooled.z.shape == (n, 13) and abs(float(pooled.rho[0]) - rho) < 0.05
    assert all(0 <= m.ak_test[1] <= 1 for m in sep.multi.values())
    assert elapsed < 300


def test_slx_vars_list_separate():
    """spreg's separate fits fail with an slx_vars list (output types miscounted)."""
    d = _load("columbus")
    kw = dict(slx_lags=1, slx_vars=[True, False], regime_lag_sep=True)
    with pytest.raises(ValueError, match="same length"):
        _quiet(spreg.GM_Lag_Regimes, *d["args"], w=d["w"], **kw)
    ours = GM_Lag_Regimes(*d["args"], w=d["graph"], **kw)
    m = ours.multi[0]
    assert m.name_x == ["0_CONSTANT", "0_var_1", "0_var_2", "0_W_var_1"]
    assert m.output["var_type"].tolist() == ["o", "x", "x", "wx", "rho"]
    b = m.betas.ravel()
    assert m.sp_multipliers["simple"][2] == pytest.approx(1 / (1 - b[4]))
    rows = [ln.split() for ln in ours.summary.splitlines()]
    total = {r[0]: float(r[3]) for r in rows if len(r) == 4 and r[0][:2] == "0_"}
    assert total["0_var_1"] == pytest.approx((b[1] + b[3]) / (1 - b[4]), abs=1e-4)
    assert total["0_var_2"] == pytest.approx(b[2] / (1 - b[4]), abs=1e-4)


@pytest.mark.parametrize("compat", [False, True])
def test_slx_vars_list_pooled(compat):
    """Pooled fit with an slx_vars list: spreg's parity without spat_diag; with it
    spreg's common factor test raises, here it is skipped."""
    d = _load("columbus")
    kw = dict(slx_lags=1, slx_vars=[True, False], spreg_compat=compat)
    ref, ours = _fit(d, spat_diag=False, **kw)
    _check(ref, ours)
    kw.pop("spreg_compat")
    with pytest.raises(ValueError, match="broadcast"):
        _quiet(spreg.GM_Lag_Regimes, *d["args"], w=d["w"], **kw)
    ours = GM_Lag_Regimes(*d["args"], w=d["graph"], spreg_compat=compat, **kw)
    assert "Anselin-Kelejian Test" in ours.summary and not hasattr(ours, "cfh_test")
