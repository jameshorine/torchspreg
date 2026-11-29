"""GM error models with regimes: KP98, het (#31), hom and GMM_Error_Regimes (#32)."""

import time
import warnings
from functools import cache

import geopandas as gpd
import libpysal
import numpy as np
import pandas as pd
import pytest
import scipy.sparse
import spreg
import torch
from _parity import assert_attribute_parity, assert_close, assert_summary_close
from _utils import ACCEL, device_dtype
from libpysal.graph import Graph

import torchspreg
from torchspreg import RasterWeights, resolvent
from torchspreg import error_sp_regimes as M  # noqa: N812
from torchspreg import regimes as R  # noqa: N812

#: the issue's tolerances: lambda 1e-6 absolute, betas and chow 1e-6 relative
TOL = {
    "betas": (1e-6, 1e-8),
    "vm": (1e-5, 1e-10),
    "std_err": (1e-5, 1e-10),
    "z_stat": (1e-4, 1e-10),
}
#: iterative options away from the issue's grid (L-BFGS-B steps): 1e-5
LOOSE = dict.fromkeys(
    ("betas", "vm", "std_err", "predy", "u", "e_filtered"), (1e-5, 1e-6)
)
#: compared separately (objects, sparse designs) or not spreg attributes
SKIP = {"x", "z", "h", "yend", "chow", "multi", "regimes", "utu", "sig2n", "sig2n_k"}
SUB_SKIP = {"w", "utu", "sig2n", "sig2n_k"}
HET = ("GM_Error_Het_Regimes", "GM_Endog_Error_Het_Regimes", "GM_Combo_Het_Regimes")
HOM = ("GM_Error_Hom_Regimes", "GM_Endog_Error_Hom_Regimes", "GM_Combo_Hom_Regimes")
ERROR = ("GM_Error_Regimes", "GM_Error_Het_Regimes", "GM_Error_Hom_Regimes")
ENDOG = ("GM_Endog_Error_Regimes", "GM_Endog_Error_Het_Regimes", HOM[1])
COMBO = ("GM_Combo_Regimes", "GM_Combo_Het_Regimes", "GM_Combo_Hom_Regimes")


def _quiet(f, *args, **kw):
    with warnings.catch_warnings():  # spreg / libpysal / pandas deprecations
        warnings.simplefilter("ignore")
        try:
            return f(*args, **kw)
        except AttributeError as err:
            # upstream: spreg.error_sp_hom.get_vc_hom tests scipy.sparse.csr.csr_matrix,
            # a namespace scipy 2.0 (dev) removes (#137)
            if "'csr'" in str(err) and not hasattr(scipy.sparse, "csr"):
                pytest.xfail("spreg uses scipy.sparse.csr, removed in scipy 2.0")
            raise


@cache
def _data():
    gdf = gpd.read_file(libpysal.examples.get_path("columbus.shp"))
    g = Graph.build_contiguity(gdf, rook=False).transform("r")
    w = _quiet(g.to_W)
    _quiet(setattr, w, "transform", "r")  # spreg re-applies it to the regime W's
    cols = lambda *names: gdf[list(names)].to_numpy(float)  # noqa: E731
    return dict(
        y=cols("HOVAL"), x=cols("INC", "CRIME"), x1=cols("INC"), yend=cols("CRIME"),
        q=cols("DISCBD"), regimes=gdf["NSA"].tolist(), graph=g, w=w,
    )  # fmt: skip


def _args(name):
    """Positional arguments of a class on Columbus (HOVAL ~ INC + CRIME)."""
    d = _data()
    if name in ERROR or name == "GMM_Error_Regimes":
        return (d["y"], d["x"], d["regimes"])
    if name in ENDOG:  # CRIME endogenous, instrumented by DISCBD
        return (d["y"], d["x1"], d["yend"], d["q"], d["regimes"])
    return (d["y"], d["x1"], d["regimes"], d["yend"], d["q"])


def _fit(name, args=None, our_kw=None, **kw):
    d = _data()
    args = _args(name) if args is None else args
    ref = _quiet(getattr(spreg, name), *args, w=d["w"], **kw)
    ours = getattr(torchspreg, name)(*args, w=d["graph"], **kw, **(our_kw or {}))
    return ref, ours


def _check(ref, ours, tol=TOL, chow_rtol=1e-6):
    assert_attribute_parity(ref, ours, tol, SKIP)
    assert type(ours).__name__ == type(ref).__name__
    lam_r = ref.betas[-1, 0] if not hasattr(ref, "multi") else ref.betas[:, 0]
    lam_o = ours.betas[-1, 0] if not hasattr(ref, "multi") else ours.betas[:, 0]
    np.testing.assert_allclose(lam_o, lam_r, rtol=tol["betas"][0], atol=1e-6)
    assert_close(ref.chow.joint, ours.chow.joint, chow_rtol, 1e-8, "chow.joint")
    assert_close(ref.chow.regi, ours.chow.regi, chow_rtol, 1e-8, "chow.regi")
    for a in ("x", "z", "h", "yend"):
        if a in vars(ref):
            got, want = getattr(ours, a).toarray(), vars(ref)[a].toarray()
            np.testing.assert_allclose(got, want, rtol=0, atol=1e-10)
    if hasattr(ref, "multi"):
        assert list(ours.multi) == list(ref.multi)
        for r in ref.multi:
            assert_attribute_parity(ref.multi[r], ours.multi[r], tol, SUB_SKIP)
            if "w" in vars(ref.multi[r]):
                assert ours.multi[r].w.n == ref.multi[r].w.n
            # every regime's lambda
            assert abs(ours.multi[r].betas[-1, 0] - ref.multi[r].betas[-1, 0]) < 1e-6
    assert_summary_close(ref.summary, ours.summary)
    pd.testing.assert_frame_equal(ours.output, ref.output, rtol=1e-4)


# ---------------------------------------------------------------------------
# the issue's parity grid
# ---------------------------------------------------------------------------
GRID = (
    [
        (name, sep, None)
        for name in ("GM_Error_Regimes", "GM_Endog_Error_Regimes", "GM_Combo_Regimes")
        for sep in (False, True)
    ]
    + [
        (name, sep, it)
        for name in HET
        for sep in (False, True)
        for it in ((1, False), (5, False), (1, True), (5, True))
    ]
    + [
        (name, sep, it)
        for name in HOM
        for sep in (False, True)
        for it in ((1, "het"), (5, "het"), (1, "hom_sc"), (5, "hom"))
    ]
)


@pytest.mark.parametrize(("name", "sep", "it"), GRID)
def test_parity(name, sep, it):
    kw = {"regime_lag_sep" if name in COMBO else "regime_err_sep": sep}
    if it is not None:
        kw.update(max_iter=it[0], **{"A1" if name in HOM else "step1c": it[1]})
    ref, ours = _fit(name, our_kw=dict(spreg_compat=True), **kw)
    _check(ref, ours)
    assert hasattr(ours, "multi") == sep
    if name in COMBO and not sep:
        assert ours.rho == pytest.approx(ref.rho, abs=1e-6)


@pytest.mark.parametrize(
    ("name", "kw"),
    [
        ("GM_Error_Regimes", {}),
        ("GM_Error_Regimes", dict(regime_err_sep=True)),
        ("GM_Endog_Error_Regimes", {}),
        ("GM_Endog_Error_Regimes", dict(regime_err_sep=True)),
        ("GM_Combo_Regimes", {}),
        ("GM_Error_Het_Regimes", dict(max_iter=5, step1c=True)),
        ("GM_Error_Het_Regimes", dict(regime_err_sep=True, max_iter=5)),
        ("GM_Endog_Error_Het_Regimes", {}),  # one iteration: lambda1 is current
        ("GM_Combo_Het_Regimes", {}),
        ("GM_Error_Hom_Regimes", {}),
        ("GM_Error_Hom_Regimes", dict(regime_err_sep=True, max_iter=5)),
        ("GM_Endog_Error_Hom_Regimes", dict(A1="hom_sc")),
        ("GM_Endog_Error_Hom_Regimes", dict(regime_err_sep=True, max_iter=5)),
        ("GM_Combo_Hom_Regimes", {}),
        ("GM_Combo_Hom_Regimes", dict(A1="hom")),
    ],
)
def test_default_equals_spreg(name, kw):
    """Where no spreg defect is in play the default mode is spreg's."""
    _check(*_fit(name, **kw))


OPTIONS = (
    [
        (name, kw)
        for name in ERROR
        for kw in (
            dict(constant_regi="one"),
            dict(cols2regi=[True, False]),
            dict(slx_lags=1),
            dict(slx_lags=1, regime_err_sep=True),
            dict(slx_lags=1, slx_vars=[False, True]),
            dict(slx_lags=2, constant_regi="one"),
            dict(
                vm=True,
                name_y="HOVAL",
                name_x=["INC", "CRIME"],
                name_regimes="NSA",
                name_ds="columbus",
                name_w="queen",
            ),
        )  # fmt: skip
    ]
    + [
        (name, kw)
        for name in ENDOG
        for kw in (
            dict(constant_regi="one"),
            dict(cols2regi=[True, False]),
            dict(cols2regi=[False, True]),
            dict(slx_lags=1),
            dict(slx_lags=1, regime_err_sep=True),
            dict(vm=True),
        )
    ]
    + [
        (name, kw)
        for name in COMBO
        for kw in (
            dict(constant_regi="one"),
            dict(slx_lags=1),
            dict(slx_lags=1, regime_lag_sep=True),
            dict(slx_lags=2, w_lags=2),
            dict(w_lags=2),
            dict(lag_q=False),
            dict(regime_err_sep=True),
        )
    ]
)


@pytest.mark.parametrize(("name", "kw"), OPTIONS)
def test_options_parity(name, kw):
    ref, ours = _fit(name, our_kw=dict(spreg_compat=True), **kw)
    _check(ref, ours, tol=TOL | LOOSE, chow_rtol=1e-5)


@pytest.mark.parametrize("name", COMBO)
@pytest.mark.parametrize(
    "kw", [dict(slx_lags=1), dict(slx_lags=1, regime_lag_sep=True)]
)
def test_combo_without_yend_parity(name, kw):
    d = _data()
    args = (d["y"], d["x"], d["regimes"])
    ref, ours = _fit(name, args, our_kw=dict(spreg_compat=True), **kw)
    _check(ref, ours, tol=TOL | LOOSE, chow_rtol=1e-5)


# ---------------------------------------------------------------------------
# spreg's defects: corrected by default, reproduced with spreg_compat
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["GM_Endog_Error_Het_Regimes", "GM_Combo_Het_Regimes"])
def test_pooled_het_filters_with_current_lambda(name):
    cls, args = getattr(torchspreg, name), _args(name)
    w = _data()["graph"]
    fits = {
        (mi, s1, c): cls(*args, w=w, max_iter=mi, step1c=s1, spreg_compat=c)
        for mi in (1, 5) for s1 in (False, True) for c in (False, True)
    }  # fmt: skip
    b = {k: m.betas[:-1, 0] for k, m in fits.items()}
    # spreg filters with lambda1 throughout: max_iter does not change the betas
    np.testing.assert_allclose(b[(1, False, True)], b[(5, False, True)], rtol=1e-12)
    np.testing.assert_allclose(b[(1, True, True)], b[(5, True, True)], rtol=1e-12)
    # one iteration without step 1c: lambda1 is the current lambda
    np.testing.assert_allclose(b[(1, False, False)], b[(1, False, True)], rtol=1e-12)
    # otherwise the current lambda filters the data
    assert fits[(5, False, False)].iteration > 1
    assert not np.allclose(b[(5, False, False)], b[(5, False, True)], rtol=1e-6)
    assert not np.allclose(b[(1, True, False)], b[(1, True, True)], rtol=1e-6)


@pytest.mark.parametrize("name", HOM)
def test_pooled_hom_filters_with_current_lambda(name):
    """spreg's pooled hom fits filter with lambda1 in every iteration."""
    cls, args = getattr(torchspreg, name), _args(name)
    w = _data()["graph"]
    fits = {
        (mi, c): cls(*args, w=w, max_iter=mi, spreg_compat=c)
        for mi in (1, 5) for c in (False, True)
    }  # fmt: skip
    b = {k: m.betas[:-1, 0] for k, m in fits.items()}
    np.testing.assert_allclose(b[(1, True)], b[(5, True)], rtol=1e-12)
    np.testing.assert_allclose(b[(1, False)], b[(1, True)], rtol=1e-12)
    assert fits[(5, False)].iteration > 1
    assert not np.allclose(b[(5, False)], b[(5, True)], rtol=1e-6)


def test_hom_a1_and_attributes():
    g, name = _data()["graph"], "GM_Error_Hom_Regimes"
    with pytest.raises(ValueError, match="A1 must be one of"):
        torchspreg.GM_Error_Hom_Regimes(*_args(name), w=g, A1="bad")
    m = torchspreg.GM_Error_Hom_Regimes(*_args(name), w=g, A1="hom_sc")
    assert m.A1 == "hom_sc" and "A1 type" in m.summary
    assert not hasattr(m, "step1c")
    assert m.vm.shape == (m.betas.shape[0],) * 2  # joint in lambda


# ---------------------------------------------------------------------------
# GMM_Error_Regimes and GMM_Error(regimes=...)
# ---------------------------------------------------------------------------
_MODELS = {
    "error": ("x", {}),
    "endog": ("x1", dict(yend="yend", q="q")),
    "combo": ("x1", dict(yend="yend", q="q", add_wy=True)),
}
_DISPATCH = {
    "het": HET,
    "hom": HOM,
    "kp98": ("GM_Error_Regimes", "GM_Endog_Error_Regimes", "GM_Combo_Regimes"),
}


def _gmm_inputs(model):
    d = _data()
    xname, extra = _MODELS[model]
    kw = {k: (d[v] if isinstance(v, str) else v) for k, v in extra.items()}
    return (d["y"], d[xname], d["regimes"]), kw


@pytest.mark.parametrize("model", list(_MODELS))
@pytest.mark.parametrize("estimator", list(_DISPATCH))
def test_gmm_error_regimes_dispatch(estimator, model):
    d = _data()
    args, kw = _gmm_inputs(model)
    ref = _quiet(spreg.GMM_Error_Regimes, *args, w=d["w"], estimator=estimator, **kw)
    ours = torchspreg.GMM_Error_Regimes(*args, w=d["graph"], estimator=estimator,
                                        spreg_compat=True, **kw)  # fmt: skip
    _check(ref, ours)
    direct = getattr(torchspreg, _DISPATCH[estimator][list(_MODELS).index(model)])
    assert isinstance(ours, direct) and ours.title == ref.title
    # **kwargs reach the dispatched class
    if estimator != "kp98":
        kw2 = dict(max_iter=3) | (dict(A1="hom") if estimator == "hom" else {})
        ref = _quiet(spreg.GMM_Error_Regimes, *args, w=d["w"], estimator=estimator,
                     regime_err_sep=True, regime_lag_sep=True, **kw, **kw2)  # fmt: skip
        ours = torchspreg.GMM_Error_Regimes(
            *args, w=d["graph"], estimator=estimator, regime_err_sep=True,
            regime_lag_sep=True, spreg_compat=True, **kw, **kw2,
        )  # fmt: skip
        _check(ref, ours, tol=TOL | LOOSE, chow_rtol=1e-5)


def test_gmm_error_regimes_fallback():
    d = _data()
    args, _ = _gmm_inputs("error")
    ref = _quiet(spreg.GMM_Error_Regimes, *args, w=d["w"], estimator="bad")
    ours = torchspreg.GMM_Error_Regimes(*args, w=d["graph"], estimator="bad")
    _check(ref, ours)
    assert M._GMM_WARN in ours.warning
    assert ours.title == torchspreg.GM_Error_Het_Regimes(*args, w=d["graph"]).title


@pytest.mark.parametrize("estimator", list(_DISPATCH))
def test_gmm_error_with_regimes(estimator):
    """GMM_Error(regimes=...) becomes GMM_Error_Regimes, as spreg."""
    d = _data()
    (y, x, reg), _ = _gmm_inputs("error")
    ref = _quiet(spreg.GMM_Error, y, x, d["w"], regimes=reg, estimator=estimator)
    ours = torchspreg.GMM_Error(y, x, d["graph"], regimes=reg, estimator=estimator)
    assert type(ours) is torchspreg.GMM_Error_Regimes
    _check(ref, ours)
    # hard_bound and slx_vars are passed on (spreg drops them)
    if estimator != "kp98":
        m = torchspreg.GMM_Error(
            y,
            x,
            d["graph"],
            regimes=reg,
            estimator=estimator,
            slx_lags=1,
            slx_vars=[False, True],
            hard_bound=True,
        )
        assert m.name_x[-2] == "1_W_var_2"  # fmt: skip


@pytest.mark.parametrize("model", ["endog", "combo"])
@pytest.mark.parametrize("estimator", list(_DISPATCH))
def test_gmm_error_with_regimes_drops_unused_options(estimator, model):
    """hard_bound (KP98) and slx_vars (endog, combo) are dropped, as spreg."""
    d = _data()
    (y, x, reg), kw = _gmm_inputs(model)
    m = torchspreg.GMM_Error(
        y, x, d["graph"], regimes=reg, estimator=estimator, slx_lags=1,
        slx_vars=[True], hard_bound=True, **kw,
    )  # fmt: skip
    assert type(m) is torchspreg.GMM_Error_Regimes
    m = torchspreg.GMM_Error(
        y, d["x"], d["graph"], regimes=reg, estimator="kp98", hard_bound=True
    )
    assert type(m) is torchspreg.GMM_Error_Regimes


def test_combo_het_clips_rho():
    """Default pooled combo clips rho to [-0.9, 0.9] (GM_Combo_Het); spreg does not."""
    d = _data()
    op = torchspreg.as_operator(d["graph"])
    rng = np.random.default_rng(1)
    x = d["x1"]
    xb = 2.0 + x[:, 0] + rng.normal(scale=0.5, size=x.shape[0])
    y = resolvent(op, 0.97, torch.from_numpy(xb)).numpy()[:, None]
    args = (y, x, d["regimes"], d["yend"], d["q"])
    ours = torchspreg.GM_Combo_Het_Regimes(*args, w=d["graph"])
    ref = _quiet(spreg.GM_Combo_Het_Regimes, *args, w=d["w"])
    compat = torchspreg.GM_Combo_Het_Regimes(*args, w=d["graph"], spreg_compat=True)
    assert abs(ref.rho[0]) > 0.9 and ours.rho[0] == 0.9
    np.testing.assert_allclose(compat.betas, ref.betas, rtol=1e-6)


def test_separate_endog_het_names_and_clipping():
    name = "GM_Endog_Error_Het_Regimes"
    ref, ours = _fit(name, regime_err_sep=True)
    _, compat = _fit(name, our_kw=dict(spreg_compat=True), regime_err_sep=True)
    assert ref.multi[0].name_z[-1] == compat.multi[0].name_z[-1] == "0lambda"
    assert ours.multi[0].name_z[-1] == "0_lambda"
    np.testing.assert_allclose(ours.betas, ref.betas, rtol=1e-6)  # |b| < 0.9


def test_combo_cols2regi_warning():
    """spreg warns about cols2regi="all" too; the default only for a False flag."""
    kw = dict(regime_lag_sep=True)
    ref, ours = _fit("GM_Combo_Regimes", **kw)
    _, compat = _fit("GM_Combo_Regimes", our_kw=dict(spreg_compat=True), **kw)
    assert M._C2R_WARN in ref.warning and M._C2R_WARN in compat.warning
    assert M._C2R_WARN not in ours.warning
    np.testing.assert_allclose(ours.betas, ref.betas, rtol=1e-6, atol=1e-6)
    _, flagged = _fit("GM_Combo_Regimes", cols2regi=[True, False], **kw)
    assert M._C2R_WARN in flagged.warning


@pytest.mark.parametrize("name", COMBO)
def test_combo_slx_lag_sep_uses_regime_w(name):
    """Default: W y from the regime W's and a rho per regime; spreg: full W."""
    d = _data()
    args, kw = _args(name), dict(slx_lags=1, regime_lag_sep=True)
    ours = getattr(torchspreg, name)(*args, w=d["graph"], **kw)
    compat = getattr(torchspreg, name)(*args, w=d["graph"], spreg_compat=True, **kw)
    for r in ours.regimes_set:
        m, c = ours.multi[r], compat.multi[r]
        assert "Spatial Pseudo" in m.other_top and "Spatial Pseudo" not in c.other_top
        assert m.rho == m.betas[-2] and not hasattr(c, "rho")
        assert "COMBO" in m.title
        # W y on the regime W: its column is W_r y_r
        ids = np.flatnonzero(np.asarray(d["regimes"]) == r)
        w_r, _ = R.w_regime(d["graph"], ids, r)
        np.testing.assert_allclose(
            m.yend[:, -1], w_r.to_scipy() @ m.y[:, 0], rtol=1e-12
        )
    assert ours.predy_e.shape == (ours.n, 1)


def test_chow_located_by_design():
    """Pooled endogenous model with a global constant: spreg's buildR1var
    restricts the wrong columns; the default locates them by the design."""
    kw = dict(constant_regi="one")
    ref, ours = _fit("GM_Endog_Error_Regimes", **kw)
    _, compat = _fit("GM_Endog_Error_Regimes", our_kw=dict(spreg_compat=True), **kw)
    assert_close(ref.chow.joint, compat.chow.joint, 1e-5, 1e-8, "compat chow")
    assert not np.allclose(ours.chow.regi, ref.chow.regi)
    b, vm = ours.betas[:-1, 0], ours.vm
    names = ours.name_z[:-1]
    i, j = names.index("0_endogenous_1"), names.index("1_endogenous_1")
    stat = (b[i] - b[j]) ** 2 / (vm[i, i] + vm[j, j] - 2 * vm[i, j])
    assert ours.chow.regi[-1, 0] == pytest.approx(stat, rel=1e-10)


# ---------------------------------------------------------------------------
# option rules and errors
# ---------------------------------------------------------------------------
def test_option_rules():
    g = _data()["graph"]
    for name in (*ERROR, *ENDOG):
        with pytest.raises(ValueError, match="All coefficients must vary"):
            getattr(torchspreg, name)(*_args(name), w=g, regime_err_sep=True,
                                      constant_regi="one")  # fmt: skip
    # regime_lag_sep is accepted and unused by the error-only models
    for name in (*ERROR, *ENDOG):
        a = getattr(torchspreg, name)(*_args(name), w=g)
        b = getattr(torchspreg, name)(*_args(name), w=g, regime_lag_sep=True)
        np.testing.assert_allclose(a.betas, b.betas, rtol=1e-12)
    # combo: regime_lag_sep forces regime_err_sep, which alone is reset
    for name in COMBO:
        m = getattr(torchspreg, name)(*_args(name), w=g, regime_lag_sep=True)
        assert m.regime_err_sep and M._LAG_SEP_WARN in m.warning
        m = getattr(torchspreg, name)(*_args(name), w=g, regime_err_sep=True)
        assert not m.regime_err_sep and M._ERR_SEP_WARN in m.warning
        assert not hasattr(m, "multi")
        with pytest.raises(ValueError, match="All coefficients must vary"):
            getattr(torchspreg, name)(*_args(name), w=g, regime_lag_sep=True,
                                      constant_regi="one")  # fmt: skip
    with pytest.raises(ValueError, match="weights matrix"):
        torchspreg.GM_Error_Regimes(*_args("GM_Error_Regimes"), w=None)
    with pytest.raises(ValueError, match="max_iter"):
        torchspreg.GM_Error_Het_Regimes(*_args("GM_Error_Het_Regimes"), w=g, max_iter=0)


@pytest.mark.parametrize("name", HET + HOM)
def test_hard_bound_reaches_the_solver(name, monkeypatch):
    """The het/hom regimes classes pass hard_bound to every moment solve (spreg)."""
    seen = []
    orig = M.optim_moments

    def spy(*args, **kw):
        seen.append(kw.get("hard_bound"))
        return orig(*args, **kw)

    monkeypatch.setattr(M, "optim_moments", spy)
    monkeypatch.setattr(torchspreg.error_sp_hom, "optim_moments", spy)
    kw = {} if name in HOM else dict(step1c=True)
    # hom: separate fits too (het separate fits check the bound at the end)
    for sep in (False, True) if name in HOM else (False,):
        seen.clear()
        key = "regime_lag_sep" if name in COMBO else "regime_err_sep"
        getattr(torchspreg, name)(*_args(name), w=_data()["graph"], hard_bound=True,
                                  max_iter=3, **{key: sep}, **kw)  # fmt: skip
        assert len(seen) >= 3 and all(seen)


def test_raster_separate_matches_sparse():
    """Separate fits on raster weights: regime W's from the label-aware stencil."""
    side = 12
    ras = RasterWeights(np.ones((side, side), bool), "rook")
    sp_op = torchspreg.as_operator(ras.to_scipy())
    reg = (np.arange(side * side) % side >= side // 2).astype(int)
    rng = np.random.default_rng(2)
    x = rng.normal(size=(side * side, 2))
    y = (1 + x @ [1.0, 2.0] + rng.normal(size=side * side))[:, None]
    for name in ERROR:
        a = getattr(torchspreg, name)(y, x, reg, ras, regime_err_sep=True)
        b = getattr(torchspreg, name)(y, x, reg, sp_op, regime_err_sep=True)
        np.testing.assert_allclose(a.betas, b.betas, rtol=1e-6, atol=1e-8)


# ---------------------------------------------------------------------------
# devices and scale
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("device", ACCEL)
@pytest.mark.parametrize("name", list(M.__all__))
def test_device_matches_cpu(device, name):
    g, args = _data()["graph"], _args(name)
    cpu = getattr(torchspreg, name)(*args, w=g)
    dev = getattr(torchspreg, name)(*args, w=g, device=device,
                                    dtype=device_dtype(device))  # fmt: skip
    assert dev.device.type == device
    np.testing.assert_allclose(dev.betas, cpu.betas, rtol=1e-3, atol=1e-3)


def _raster(side, seed=0):
    n = side * side
    op = RasterWeights(np.ones((side, side), bool), "rook")
    quad = (np.arange(side)[:, None] >= side // 2) * 2 + (
        np.arange(side)[None, :] >= side // 2
    )
    reg = quad.ravel()
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 2))
    u = resolvent(op, 0.4, torch.from_numpy(rng.normal(size=n))).numpy()
    xb = 1.0 + (1.0 + 0.25 * reg) * x[:, 0] - x[:, 1] + u
    y_sarar = resolvent(op, 0.3, torch.from_numpy(xb)).numpy()[:, None]
    return op, reg, x, xb[:, None], y_sarar


@pytest.mark.slow
@pytest.mark.parametrize("device", ["cpu", *ACCEL])
def test_scale(device):
    """n = 10^6 raster with 4 regimes (quadrants); nothing n x n."""
    op64, reg, x, y, ys = _raster(1000)
    dtype = device_dtype(device)
    op = op64.to(device, dtype)
    kw = dict(device=device, dtype=dtype)
    slopes = 1.0 + 0.25 * np.arange(4)
    t0 = time.perf_counter()
    for cls in (M.GM_Error_Regimes, M.GM_Error_Het_Regimes):
        pooled = cls(y, x, reg, op, **kw)
        sep = cls(y, x, reg, op, regime_err_sep=True, **kw)
        np.testing.assert_allclose(pooled.betas[1:12:3, 0], slopes, atol=0.01)
        assert abs(pooled.betas[-1, 0] - 0.4) < 0.02
        kb = sep.betas.shape[0] // 4
        np.testing.assert_allclose(sep.betas[kb - 1 :: kb, 0], 0.4, atol=0.03)
        assert pooled.x.shape == (op.n, 12)
    combo = M.GM_Combo_Het_Regimes(ys, x, reg, w=op, **kw)
    assert abs(float(combo.rho[0]) - 0.3) < 0.02
    assert abs(combo.betas[-1, 0] - 0.4) < 0.03
    sep = M.GM_Combo_Regimes(ys, x, reg, w=op, regime_lag_sep=True, **kw)
    assert len(sep.multi) == 4 and sep.predy_e.shape == (op.n, 1)
    assert time.perf_counter() - t0 < 240


@pytest.mark.slow
@pytest.mark.parametrize("device", ["cpu", *ACCEL])
def test_scale_hom(device):
    """Hom variants: n = 10^6 raster with 4 regimes (quadrants); nothing n x n."""
    op64, reg, x, y, ys = _raster(1000)
    dtype = device_dtype(device)
    op = op64.to(device, dtype)
    kw = dict(device=device, dtype=dtype)
    slopes = 1.0 + 0.25 * np.arange(4)
    t0 = time.perf_counter()
    pooled = M.GM_Error_Hom_Regimes(y, x, reg, op, **kw)
    sep = M.GM_Error_Hom_Regimes(y, x, reg, op, regime_err_sep=True, **kw)
    np.testing.assert_allclose(pooled.betas[1:12:3, 0], slopes, atol=0.01)
    assert abs(pooled.betas[-1, 0] - 0.4) < 0.02
    assert pooled.vm.shape == (13, 13)
    np.testing.assert_allclose(sep.betas[3::4, 0], 0.4, atol=0.03)
    combo = M.GM_Combo_Hom_Regimes(ys, x, reg, w=op, **kw)
    assert abs(float(combo.rho[0]) - 0.3) < 0.02
    assert abs(combo.betas[-1, 0] - 0.4) < 0.03
    # x2 treated as endogenous, instrumented by a noisy copy
    q = x[:, 1:] + np.random.default_rng(3).normal(scale=0.5, size=(op.n, 1))
    endog = M.GMM_Error_Regimes(y, x[:, :1], reg, op, yend=x[:, 1:], q=q,
                                estimator="hom", **kw)  # fmt: skip
    assert abs(endog.betas[-1, 0] - 0.4) < 0.03
    assert time.perf_counter() - t0 < 240
