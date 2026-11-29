"""OLS with regimes, OLS_Regimes (issue #28)."""

import functools
import warnings

import geopandas as gpd
import libpysal
import numpy as np
import pandas as pd
import pytest
import spreg
import torch
from _parity import assert_close, assert_summary_close
from _utils import ACCEL, DEVICES, device_dtype
from libpysal.graph import Graph
from libpysal.weights import Kernel
from libpysal.weights.util import get_points_array
from spreg.diagnostics_sp import LMtests, MoranRes

import torchspreg
from torchspreg import OLS, OLS_Regimes, RasterWeights

pytestmark = pytest.mark.filterwarnings(
    "ignore:Casting complex values:numpy.exceptions.ComplexWarning:spreg"
)

RTOL = 1e-8  # the issue's tolerance on betas, vm and chow
DATA = {
    "columbus": ("CRIME", ["INC", "HOVAL"], "NSA"),
    "baltim": ("PRICE", ["NROOM", "AGE", "SQFT"], "CITCOU"),
}
CLASSIC = ["lme", "lml", "rlme", "rlml", "sarma"]
LM_ATTR = dict(
    zip(
        CLASSIC, ["lm_error", "lm_lag", "rlm_error", "rlm_lag", "lm_sarma"], strict=True
    )
)
# compared separately (types differ, or spreg objects)
SPECIAL = {"summary", "output", "x", "multi", "chow", "name_y", "w"}


@functools.cache
def _load(name):
    yv, xv, rv = DATA[name]
    gdf = gpd.read_file(libpysal.examples.get_path(f"{name}.shp"))
    if name == "columbus":
        g = Graph.build_contiguity(gdf, rook=False)
    else:
        g = Graph.build_knn(gdf, k=4)
    w = g.to_W()
    w.transform = "r"
    pts = get_points_array(gdf.geometry)
    gwk = Kernel(pts, k=5, function="triangular", fixed=False)
    return dict(
        y=gdf[[yv]].to_numpy(float, copy=True),
        x=gdf[xv].to_numpy(float, copy=True),
        regimes=gdf[rv].tolist(),
        w=w,
        gwk=gwk,
        names=dict(name_y=yv, name_x=xv, name_regimes=rv, name_ds=name),
    )


def _quiet(cls, *args, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return cls(*args, **kw)


def _prop(obj, name):
    try:
        return getattr(obj, name)
    except AttributeError:  # spreg loses vm of separate fits with spat_diag
        return None


def _assert_parity(ref, ours, tol=None):
    """Every public attribute of ``ref`` (spreg) on ``ours``, summary, output."""
    tol = tol or {}
    names = {a for a in vars(ref) if not a.startswith("_")}
    assert not names - set(vars(ours)), names - set(vars(ours))
    props = {"vm", "utu", "sig2n", "sig2n_k", "mean_y", "std_y"}
    for a in sorted((names | props) - SPECIAL):
        val = _prop(ref, a)
        if val is None:
            continue
        rtol, atol = tol.get(a, (RTOL, 1e-10))
        assert_close(val, getattr(ours, a), rtol, atol, a)
    if "x" in names:
        np.testing.assert_array_equal(ours.x.toarray(), ref.x.toarray())
    np.testing.assert_allclose(ours.chow.joint, ref.chow.joint, rtol=RTOL)
    np.testing.assert_allclose(ours.chow.regi, ref.chow.regi, rtol=RTOL)
    assert_summary_close(ref.summary, ours.summary)
    pd.testing.assert_frame_equal(ours.output, ref.output, rtol=1e-6)
    if "multi" in names:
        assert list(ours.multi) == list(ref.multi)
        assert ours.name_y == [m.name_y for m in ref.multi.values()]
        for r, m in ref.multi.items():
            sub = {a for a in vars(m) if not a.startswith("_")} - {"w"}
            assert not sub - set(vars(ours.multi[r]))
            for a in sorted(sub | props):
                assert_close(getattr(m, a), getattr(ours.multi[r], a), RTOL, 1e-10, a)
            if "w" in vars(m):
                np.testing.assert_allclose(
                    ours.multi[r].w.to_scipy().toarray(), m.w.full()[0], rtol=1e-12
                )
    else:
        assert ours.name_y == ref.name_y


def _fit_both(name, kw):
    """spreg and ours (``spreg_compat=True``) on the same data."""
    d = _load(name)
    args = (d["y"], d["x"], d["regimes"])
    kw = {"w": d["w"], **d["names"], **kw}
    ref = _quiet(spreg.OLS_Regimes, *args, **kw)
    ours = OLS_Regimes(*args, **kw, spreg_compat=True)
    return ref, ours


# ---------------------------------------------------------------------------
# spreg parity
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("robust", [None, "white", "hac"])
@pytest.mark.parametrize("constant_regi", ["many", "one"])
@pytest.mark.parametrize("regime_err_sep", [True, False])
@pytest.mark.parametrize("name", ["columbus", "baltim"])
def test_parity(name, regime_err_sep, constant_regi, robust):
    kw = dict(
        regime_err_sep=regime_err_sep,
        constant_regi=constant_regi,
        robust=robust,
        gwk=_load(name)["gwk"] if robust == "hac" else None,
        vm=True,
        # spreg's White on a pooled design with regime constants is singular
        white_test=not (
            robust is None and not regime_err_sep and constant_regi == "many"
        ),
    )
    if regime_err_sep and constant_regi == "many" and robust != "hac":
        kw["vm"] = False  # spreg's separate report prints an empty matrix
    ref, ours = _fit_both(name, kw)
    _assert_parity(ref, ours)
    sep = regime_err_sep and robust != "hac"
    if sep and constant_regi == "many":
        assert ours.torch_fit.method == "separate"
    elif sep and robust is None:
        assert ours.torch_fit.method == "groupwise"
    else:
        assert ours.torch_fit.method == "pooled"


@pytest.mark.parametrize("cols2regi", [[True, False], [False, True]])
@pytest.mark.parametrize("name", ["columbus", "baltim"])
def test_parity_cols2regi(name, cols2regi):
    cols2regi = cols2regi + [True] * (len(DATA[name][1]) - 2)
    for c in ("one", "many"):
        ref, ours = _fit_both(
            name,
            dict(
                cols2regi=cols2regi,
                constant_regi=c,
                regime_err_sep=False,
                white_test=c == "one",
            ),
        )
        _assert_parity(ref, ours)
        # some coefficients fixed: group-wise FGLS
        ref, ours = _fit_both(name, dict(cols2regi=cols2regi, constant_regi=c, vm=True))
        assert ours.torch_fit.method == "groupwise"
        _assert_parity(ref, ours)


@pytest.mark.parametrize(
    ("regime_err_sep", "constant_regi", "robust"),
    [
        (True, "many", None),
        (True, "many", "white"),
        (True, "one", None),
        (False, "many", "white"),
        (False, "one", "ogmm"),
    ],
)
def test_parity_sig2n(regime_err_sep, constant_regi, robust):
    """``sig2n_k=False`` (and ``"ogmm"``, White in spreg's OLS)."""
    kw = dict(
        regime_err_sep=regime_err_sep,
        constant_regi=constant_regi,
        robust=robust,
        sig2n_k=False,
    )
    _assert_parity(*_fit_both("baltim", kw))


@pytest.mark.parametrize("regime_err_sep", [True, False])
def test_parity_slx(regime_err_sep):
    ref, ours = _fit_both(
        "columbus", dict(slx_lags=1, regime_err_sep=regime_err_sep, constant_regi="one")
    )
    _assert_parity(ref, ours)
    assert "W_INC" in ours.name_x_r
    ref, ours = _fit_both("columbus", dict(slx_lags=2, slx_vars=[True, False]))
    _assert_parity(ref, ours)


def test_ols_dispatch():
    d = _load("columbus")
    kw = dict(regimes=d["regimes"], **d["names"])
    kw.pop("name_regimes")
    ref = _quiet(spreg.OLS, d["y"], d["x"], d["w"], **kw)
    ours = OLS(d["y"], d["x"], d["w"], spreg_compat=True, **kw)
    assert type(ours) is OLS_Regimes and type(ref).__name__ == "OLS_Regimes"
    _assert_parity(ref, ours)


# ---------------------------------------------------------------------------
# spatial diagnostics through direct calls
# ---------------------------------------------------------------------------
def _ref_spatial(name, kw, k=None, fresh=False):
    """spreg's LMtests and MoranRes called directly on an OLS_Regimes fit."""
    d = _load(name)
    ref = _quiet(
        spreg.OLS_Regimes, d["y"], d["x"], d["regimes"], nonspat_diag=False, **kw
    )
    if hasattr(ref, "multi"):  # what spat_diag=True would add
        ref._get_spat_diag_props(np.hstack([np.ones((len(d["y"]), 1)), d["x"]]), True)
    if k is not None:
        ref.k = k
    if fresh:  # drop spreg's cached first-stage u'u
        ref._cache.clear()
    lm = LMtests(ref, d["w"], tests=CLASSIC)
    mr = MoranRes(ref, d["w"], z=True)
    return ref, {t: getattr(lm, t) for t in CLASSIC}, (mr.I, mr.zI, mr.p_norm)


def _assert_spatial(ours, lm, mi, rtol=1e-8):
    for t, attr in LM_ATTR.items():
        np.testing.assert_allclose(getattr(ours, attr), lm[t], rtol=rtol, err_msg=t)
    np.testing.assert_allclose(ours.moran_res, mi, rtol=rtol)


@pytest.mark.parametrize("constant_regi", ["many", "one"])
@pytest.mark.parametrize("regime_err_sep", [True, False])
@pytest.mark.parametrize("name", ["columbus", "baltim"])
def test_spatial_diagnostics(name, regime_err_sep, constant_regi):
    kw = dict(regime_err_sep=regime_err_sep, constant_regi=constant_regi)
    ref, lm, mi = _ref_spatial(name, kw)
    d = _load(name)
    args = (d["y"], d["x"], d["regimes"], d["w"])
    sd = dict(spat_diag=True, moran=True, **kw)
    compat = OLS_Regimes(*args, spreg_compat=True, **sd)
    _assert_spatial(compat, lm, mi)
    assert not hasattr(compat, "lm_wx")  # no Koley-Bera tests (spreg omits them)
    ours = OLS_Regimes(*args, **sd)
    method = ours.torch_fit.method
    if method == "pooled":
        _assert_spatial(ours, lm, mi)
    elif method == "separate":  # Moran's moments with all nr * kr regressors
        _, lm2, mi2 = _ref_spatial(name, kw, k=ref.kr * ref.nr)
        _assert_spatial(ours, lm2, mi2)
        assert ours.moran_res[1] != pytest.approx(compat.moran_res[1], rel=1e-6)
    else:  # group-wise: u'u of the FGLS residuals
        _, lm2, mi2 = _ref_spatial(name, kw, fresh=True)
        _assert_spatial(ours, lm2, mi2)
        assert ours.utu == pytest.approx(float((ours.u**2).sum()), rel=1e-12)
        assert compat.utu == pytest.approx(ref.utu, rel=1e-12)


def test_raster_spatial_diagnostics_match_sparse():
    side = 12
    rng = np.random.default_rng(1)
    op = RasterWeights(np.ones((side, side), dtype=bool))
    n = side * side
    regimes = (np.arange(n) % side >= side // 2).astype(int)
    x = rng.normal(size=(n, 2))
    y = (x @ [1.0, -1.0] + regimes + rng.normal(size=n))[:, None]
    kw = dict(spat_diag=True, moran=True, regime_err_sep=False)
    a = OLS_Regimes(y, x, regimes, op, **kw)
    b = OLS_Regimes(y, x, regimes, op.to_scipy(), **kw)
    for attr in ("lm_error", "lm_lag", "rlm_lag", "lm_sarma", "moran_res"):
        np.testing.assert_allclose(getattr(a, attr), getattr(b, attr), rtol=1e-10)


def test_white_counts_the_rank():
    """Pooled design with regime constants: n R^2 of u^2 on the products, by lstsq."""
    d = _load("columbus")
    ours = OLS_Regimes(
        d["y"], d["x"], d["regimes"], regime_err_sep=False, white_test=True
    )
    X = ours.x.toarray()
    K = X.shape[1]
    cols = [X[:, i] for i in range(K)]
    cols += [X[:, i] * X[:, j] for i in range(K) for j in range(i, K)]
    A = np.unique(np.column_stack(cols), axis=1)
    A = A[:, A.max(0) != A.min(0)]
    A = np.hstack([np.ones((len(A), 1)), A])
    e = ours.u[:, 0] ** 2
    fit = np.linalg.lstsq(A, e, rcond=None)
    r2 = 1 - ((e - A @ fit[0]) ** 2).sum() / ((e - e.mean()) ** 2).sum()
    assert ours.white["df"] == fit[2] - 1 == A.shape[1] - 2
    assert ours.white["wh"] == pytest.approx(len(e) * r2, rel=1e-8)


# ---------------------------------------------------------------------------
# devices, scale, errors
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("device", ACCEL)
def test_accelerator(device):
    d = _load("baltim")
    args = (d["y"], d["x"], d["regimes"], d["w"])
    for kw in (dict(), dict(regime_err_sep=False, white_test=True)):
        kw.update(spat_diag=True, moran=True)
        ref = OLS_Regimes(*args, **kw)
        got = OLS_Regimes(*args, device=device, dtype=device_dtype(device), **kw)
        assert got.device.type == device
        # float32 sums on the device; inverting X'X amplifies them in vm to
        # about 1.2e-4 relative on baltim (measured over 10 runs on MPS)
        for attr in ("betas", "vm", "lm_error", "lm_lag", "moran_res"):
            np.testing.assert_allclose(
                getattr(got, attr), getattr(ref, attr), rtol=5e-4, atol=1e-8
            )
        np.testing.assert_allclose(got.chow.joint, ref.chow.joint, rtol=5e-4)


@pytest.mark.slow
@pytest.mark.parametrize("device", DEVICES)
def test_scale_1e6_100_regimes(device):
    """Acceptance: n = 10^6, R = 100 (10 x 10 blocks of a raster)."""
    side, blocks = 1000, 10
    n = side * side
    rng = np.random.default_rng(0)
    i, j = np.divmod(np.arange(n), side)
    regimes = (i // (side // blocks)) * blocks + j // (side // blocks)
    x = rng.standard_normal((n, 2))
    coef = rng.normal(size=(100, 3))
    y = coef[regimes, 0] + (x * coef[regimes, 1:]).sum(1) + rng.standard_normal(n)
    dtype = device_dtype(device)
    op = RasterWeights(np.ones((side, side), dtype=bool), device=device, dtype=dtype)
    for kw in (dict(), dict(regime_err_sep=False, spat_diag=True, moran=True)):
        m = OLS_Regimes(y[:, None], x, regimes, op, device=device, dtype=dtype, **kw)
        assert m.device.type == device and m.betas.shape == (300, 1)
        np.testing.assert_allclose(m.betas.reshape(100, 3), coef, atol=0.06)
        assert m.chow.regi.shape == (3, 2) and m.chow.joint[1] < 1e-10
    assert abs(m.moran_res[1]) < 4  # no spatial dependence in the errors


def test_errors():
    d = _load("columbus")
    y, x, reg = d["y"], d["x"], d["regimes"]
    with pytest.raises(ValueError, match="robust"):
        OLS_Regimes(y, x, reg, robust="bogus")
    with pytest.raises(ValueError, match="same number"):
        OLS_Regimes(y, x, reg[:-1])
    with pytest.raises(ValueError, match="weights"):
        OLS_Regimes(y, x, reg, spat_diag=True)
    with pytest.raises(ValueError, match="constant_regi"):
        OLS_Regimes(y, x, reg, constant_regi="few", regime_err_sep=False)
    with pytest.raises(ValueError, match="cols2regi"):
        OLS_Regimes(y, x, reg, cols2regi=[True])
    with pytest.raises(ValueError, match="HAC requires"):
        torchspreg.regimes.regime_ols(
            y, x, torchspreg.regimes.RegimeDesign(reg, 2), robust="hac"
        )


def test_tensor_inputs_and_hac_warning():
    d = _load("columbus")
    ref = OLS_Regimes(d["y"], d["x"], d["regimes"])
    got = OLS_Regimes(
        d["y"], d["x"], torch.tensor(d["regimes"]), device="cpu", dtype=torch.float64
    )
    np.testing.assert_allclose(got.betas, ref.betas, rtol=1e-12)
    hac = OLS_Regimes(d["y"], d["x"], d["regimes"], robust="hac", gwk=d["gwk"])
    assert "Error by regimes is not available" in hac.warning
    assert hac.torch_fit.robust == "hac"
