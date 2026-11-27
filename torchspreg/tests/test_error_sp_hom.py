"""Homoskedastic GM/GS2SLS models and GMM_Error against spreg (#20)."""

import warnings
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.sparse as sp
import spreg
import torch
from _parity import assert_spreg_parity
from _utils import ACCEL, device_dtype
from libpysal.weights import lat2W
from spreg.error_sp_hom import get_vc_hom
from spreg.error_sp_hom import moments_hom as spreg_moments_hom
from spreg.utils import get_A1_het, get_A1_hom, get_A2_hom, get_spFilter

from torchspreg import RasterWeights, as_operator, dgp
from torchspreg.error_sp import GM_Combo, GM_Endog_Error, GM_Error
from torchspreg.error_sp_het import GM_Combo_Het, GM_Endog_Error_Het, GM_Error_Het
from torchspreg.error_sp_hom import (
    GM_Combo_Hom,
    GM_Endog_Error_Hom,
    GM_Error_Hom,
    GMM_Error,
    _Hom,
    moments_hom,
    psi_hom,
)
from torchspreg.operators import A1Operator, A2Operator

# spreg's get_vc_hom tests ``scipy.sparse.csr.csr_matrix`` (and ``csc``) when
# z_s is None, a namespace SciPy 1.x deprecates
pytestmark = pytest.mark.filterwarnings(
    "ignore:Please import `cs[rc]_matrix` from the `scipy.sparse`:DeprecationWarning"
)


def _has_sparse_submodules() -> bool:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            sp.csr.csr_matrix  # noqa: B018
    except AttributeError:
        return False
    return True


#: spreg's GM_Error_Hom fails on SciPy >= 2.0 (scipy.sparse.csr was removed)
SPREG_ERROR_HOM = pytest.mark.skipif(
    not _has_sparse_submodules(),
    reason="spreg.error_sp_hom.get_vc_hom references scipy.sparse.csr, removed "
    "in SciPy 2.0; spreg's GM_Error_Hom raises AttributeError",
)

A1_KINDS = ["hom_sc", "hom", "het"]
SKIP = ("utu", "sig2n", "sig2n_k")
#: issue #20 acceptance: lambda within 1e-6 absolute, betas 1e-6 relative, vm
#: 1e-5 relative
TOL = {
    "betas": (1e-6, 1e-8),
    "vm": (1e-5, 1e-10),
    "std_err": (1e-5, 1e-10),
    "sig2": (1e-6, 0),
    "predy_e": (1e-6, 1e-8),
}
NAMES = dict(name_y="HOVAL", name_ds="columbus", name_w="queen")
ENDOG_NAMES = dict(name_x=["INC"], name_yend=["CRIME"], name_q=["DISCBD"], **NAMES)


@pytest.fixture
def col(columbus):
    gdf = columbus["gdf"]
    return dict(
        columbus,
        x1=gdf[["INC"]].to_numpy(float),
        yend=gdf[["CRIME"]].to_numpy(float),
        q=gdf[["DISCBD"]].to_numpy(float),
    )


def _parity(ref_cls, our_cls, args, kw, our_args=None, our_kw=None):
    ref, ours = assert_spreg_parity(
        ref_cls,
        our_cls,
        args,
        kw,
        our_args=our_args,
        our_kwargs=our_kw,
        tol=TOL,
        skip=SKIP,
    )
    assert abs(ours.betas[-1, 0] - ref.betas[-1, 0]) < 1e-6  # lambda
    return ref, ours


def _spreg_a1(ws, kind):
    if kind == "het":
        return get_A1_het(ws)
    return get_A1_hom(ws, scalarKP=kind == "hom_sc")


# ---------------------------------------------------------------------------
# moments, traces and Psi
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("kind", A1_KINDS)
def test_traces_and_diag_match_dense(columbus, kind):
    """tr(A1^2), 2 tr(A1 A2), 2 tr(A2^2) and diag(A1) from the trace kernels."""
    ws = sp.csr_array(columbus["w"].sparse)
    A1, A2 = _spreg_a1(ws, kind).toarray(), get_A2_hom(ws).toarray()
    hom = _Hom(as_operator(columbus["graph"]), kind)
    np.testing.assert_allclose(hom.tr11, np.trace(A1 @ A1), rtol=1e-12)
    np.testing.assert_allclose(hom.tr12, np.trace(A1 @ (2 * A2)), rtol=1e-12)
    np.testing.assert_allclose(hom.tr22, np.trace(2 * A2 @ A2), rtol=1e-12)
    np.testing.assert_allclose(
        hom.d.numpy().ravel(), np.diag(A1), rtol=1e-12, atol=1e-15
    )


@pytest.mark.parametrize("kind", A1_KINDS)
def test_moments_and_psi_match_spreg(col, kind):
    ws = col["w"].sparse
    op = as_operator(col["graph"])
    wA1, wA2 = _spreg_a1(ws, kind), get_A2_hom(ws)
    x1 = np.hstack((np.ones((49, 1)), col["x1"]))
    tsls = spreg.twosls.BaseTSLS(col["y"], x1, col["yend"], col["q"])
    u, lam = tsls.u, 0.3
    a1, a2 = A1Operator(op, kind), A2Operator(op)
    for ref, ours in zip(
        spreg_moments_hom(ws, wA1, wA2, u), moments_hom(a1, a2, u), strict=True
    ):
        np.testing.assert_allclose(ours, ref, rtol=1e-12)
    e = get_spFilter(ws, lam, u)
    reg = SimpleNamespace(u=u, h=tsls.h)
    # z_s given (2SLS): Psi, [a1, a2]
    zs = get_spFilter(ws, lam, tsls.z)
    psi, ra1, ra2, P = get_vc_hom(ws, wA1, wA2, reg, lam, zs)
    hom = _Hom(op, kind)
    a, P_ours = hom.a1a2(
        torch.from_numpy(e), torch.from_numpy(zs), torch.from_numpy(tsls.h), tsls.hthi
    )
    np.testing.assert_allclose(a.numpy(), np.hstack((ra1, ra2)), rtol=1e-10)
    np.testing.assert_allclose(P_ours, P, rtol=1e-10)
    np.testing.assert_allclose(psi_hom(a1, e, a), psi, rtol=1e-10)
    # z_s None (OLS): no a terms
    if _has_sparse_submodules():
        ref = get_vc_hom(ws, wA1, wA2, reg, lam)[0]
        np.testing.assert_allclose(psi_hom(a1, e), ref, rtol=1e-12)
    with pytest.raises(ValueError, match="A1 must be one of"):
        _Hom(op, "dense")


# ---------------------------------------------------------------------------
# facades
# ---------------------------------------------------------------------------
@SPREG_ERROR_HOM
@pytest.mark.parametrize("max_iter", [1, 5])
@pytest.mark.parametrize("A1", A1_KINDS)
def test_gm_error_hom_parity(columbus, A1, max_iter):
    y, x = columbus["y"], columbus["x"]
    kw = dict(A1=A1, max_iter=max_iter, vm=True, name_x=["INC", "CRIME"], **NAMES)
    ref, ours = _parity(
        spreg.GM_Error_Hom,
        GM_Error_Hom,
        (y, x, columbus["w"]),
        kw,
        our_args=(y, x, columbus["graph"]),
    )
    assert ours.vm.shape == (ours.k + 1, ours.k + 1)
    if A1 != "het":  # the third-moment cross term (zero when diag(A1) = 0)
        assert np.all(ours.vm[-1, :-1] != 0)
    assert "A1 type" in ours.summary and A1 in ours.summary


@SPREG_ERROR_HOM
@pytest.mark.parametrize("kw", [dict(slx_lags=1), dict(slx_lags=1, epsilon=1e-9)])
def test_gm_error_hom_slx_parity(columbus, kw):
    y, x = columbus["y"], columbus["x"]
    ref, ours = _parity(
        spreg.GM_Error_Hom, GM_Error_Hom, (y, x, columbus["w"]), dict(max_iter=5, **kw)
    )
    assert "SLX" in ours.title


@pytest.mark.parametrize("max_iter", [1, 5])
@pytest.mark.parametrize("A1", A1_KINDS)
def test_gm_endog_error_hom_parity(col, A1, max_iter):
    args = (col["y"], col["x1"], col["yend"], col["q"], col["w"])
    kw = dict(A1=A1, max_iter=max_iter, vm=True, **ENDOG_NAMES)
    _parity(
        spreg.GM_Endog_Error_Hom,
        GM_Endog_Error_Hom,
        args,
        kw,
        our_args=(*args[:4], col["graph"]),
    )


def test_gm_endog_error_hom_slx_parity(col):
    args = (col["y"], col["x1"], col["yend"], col["q"], col["w"])
    _parity(spreg.GM_Endog_Error_Hom, GM_Endog_Error_Hom, args, dict(slx_lags=1))


@pytest.mark.parametrize("max_iter", [1, 5])
@pytest.mark.parametrize("A1", A1_KINDS)
def test_gm_combo_hom_parity(col, A1, max_iter):
    args = (col["y"], col["x1"], col["yend"], col["q"], col["w"])
    kw = dict(A1=A1, max_iter=max_iter, vm=True, **ENDOG_NAMES)
    ref, ours = _parity(
        spreg.GM_Combo_Hom,
        GM_Combo_Hom,
        args,
        kw,
        our_args=(*args[:4], col["graph"]),
    )
    assert ours.rho.shape == (1,)


@pytest.mark.parametrize("w_lags", [1, 2])
def test_gm_combo_hom_spreg_compat(col, w_lags):
    """With yend and SLX: spreg's instruments on request, W^(s+1) X by default."""
    args = (col["y"], col["x1"], col["yend"], col["q"], col["w"])
    kw = dict(slx_lags=1, w_lags=w_lags, max_iter=2, vm=True, **ENDOG_NAMES)
    ref, ours = _parity(
        spreg.GM_Combo_Hom,
        GM_Combo_Hom,
        args,
        kw,
        our_args=(*args[:4], col["graph"]),
        our_kw=dict(spreg_compat=True),
    )
    default = GM_Combo_Hom(*args[:4], col["graph"], **kw)
    assert default.name_q == ours.name_q
    assert not np.allclose(default.betas, ours.betas)


@pytest.mark.parametrize(
    "kw",
    [
        dict(w_lags=2),
        dict(slx_lags=1, max_iter=3),
        dict(slx_lags=1, slx_vars=[False, True]),
    ],
)
def test_gm_combo_hom_gns_parity(columbus, kw):
    y, x = columbus["y"], columbus["x"]
    _parity(spreg.GM_Combo_Hom, GM_Combo_Hom, (y, x), dict(w=columbus["w"], **kw))


def test_hom_hard_bound_and_input_errors(col):
    """lambda at the bound raises with hard_bound (in any GM step), as spreg."""
    w = lat2W(20, 20)
    w.transform = "r"
    rng = np.random.default_rng(0)
    i, j = np.divmod(np.arange(w.n), 20)
    x = rng.normal(size=(w.n, 1))
    # checkerboard errors: W u is close to -u, so lambda goes to -0.99
    u = ((-1.0) ** (i + j)).reshape(-1, 1) * (5 + 0.1 * rng.normal(size=(w.n, 1)))
    y = 1 + x + u
    assert GM_Error_Hom(y, x, w).betas[-1, 0] < -0.98
    with pytest.raises(ValueError, match="outside the bounds"):
        GM_Error_Hom(y, x, w, hard_bound=True)
    y, x, g = col["y"], col["x"], col["graph"]
    with pytest.raises(ValueError, match="A1 must be one of"):
        GM_Error_Hom(y, x, g, A1="kp")
    with pytest.raises(ValueError, match="max_iter"):
        GM_Combo_Hom(y, x, w=g, max_iter=0)
    with pytest.raises(ValueError, match="epsilon"):
        GM_Endog_Error_Hom(y, col["x1"], col["yend"], col["q"], g, epsilon=np.nan)
    # spreg crashes (UnboundLocalError) when epsilon >= 1; here one pass runs
    loose = GM_Error_Hom(y, x, g, epsilon=1.0, max_iter=5)
    assert loose.iteration == 1
    np.testing.assert_allclose(loose.betas, GM_Error_Hom(y, x, g).betas)


# ---------------------------------------------------------------------------
# GMM_Error: all nine estimator and model combinations
# ---------------------------------------------------------------------------
DISPATCH = [
    pytest.param("hom", {}, GM_Error_Hom, marks=SPREG_ERROR_HOM),
    ("hom", {"endog": True}, GM_Endog_Error_Hom),
    ("hom", {"add_wy": True}, GM_Combo_Hom),
    ("hom", {"add_wy": True, "endog": True, "A1": "hom"}, GM_Combo_Hom),
    pytest.param(
        "hom", {"A1": "het", "max_iter": 3}, GM_Error_Hom, marks=SPREG_ERROR_HOM
    ),
    ("het", {}, GM_Error_Het),
    ("het", {"endog": True}, GM_Endog_Error_Het),
    ("het", {"add_wy": True}, GM_Combo_Het),
    ("kp98", {}, GM_Error),
    ("kp98", {"endog": True}, GM_Endog_Error),
    ("kp98", {"add_wy": True}, GM_Combo),
]


@pytest.mark.parametrize(("estimator", "opts", "cls"), DISPATCH)
def test_gmm_error_dispatch(col, estimator, opts, cls):
    opts = dict(opts)
    kw = dict(estimator=estimator, vm=True, name_y="HOVAL")
    if opts.pop("endog", False):
        kw.update(yend=col["yend"], q=col["q"], name_yend=["CRIME"])
    kw.update(opts)
    args = (col["y"], col["x1"], col["w"])
    ref, ours = _parity(
        spreg.GMM_Error, GMM_Error, args, kw, our_args=(*args[:2], col["graph"])
    )
    assert isinstance(ours, cls) and type(ours).__name__ == "GMM_Error"
    assert ours.title == ref.title


def test_gmm_error_reexported_from_het():
    from torchspreg import error_sp_het

    assert error_sp_het.GMM_Error is GMM_Error
    with pytest.raises(AttributeError):
        error_sp_het.no_such_name  # noqa: B018


# ---------------------------------------------------------------------------
# scale
# ---------------------------------------------------------------------------
def _raster(side, device, rho=None, lam=0.4, seed=0):
    op = RasterWeights(np.ones((side, side), bool), "queen")
    x = dgp.make_x(seed, op.n, mu=[0, 0], varu=[1, 1], method="normal")
    xb = dgp.make_xb(x, [1.0, 2.0, -1.0])
    u = dgp.make_error(seed + 1, op.n)
    if rho is None:
        y = dgp.dgp_sperror(u, xb, op, lam=lam, imethod="cheb")
    else:
        y = dgp.dgp_lagerr(u, xb, op, rho=rho, lam=lam, imethod="cheb")
    return op.to(device, device_dtype(device)), y.numpy(), x.numpy()


def test_hom_small_raster_matches_sparse():
    """RasterWeights (stencil traces) and SparseWeights give the same fit."""
    for cls, rho, kw in ((GM_Error_Hom, None, {}), (GM_Combo_Hom, 0.4, {"w_lags": 2})):
        op, y, x = _raster(30, "cpu", rho=rho, lam=0.3)
        a = cls(y, x, w=op, max_iter=3, **kw)
        b = cls(y, x, w=op.to_scipy(), max_iter=3, **kw)
        # both searches stop within xatol = 1e-7 of lambda
        np.testing.assert_allclose(a.betas, b.betas, rtol=1e-5)
        np.testing.assert_allclose(a.vm, b.vm, rtol=1e-5)


@pytest.mark.slow
@pytest.mark.parametrize("device", ["cpu", *ACCEL])
def test_scale_raster(device):
    """GM_Error_Hom and GM_Combo_Hom at n = 10^6 (queen raster)."""
    op, y, x = _raster(1000, device)
    m = GM_Error_Hom(y, x, op)
    assert m.n == 10**6 and m.device.type == device
    assert m.betas[-1, 0] == pytest.approx(0.4, abs=0.01)
    assert np.all(np.isfinite(m.std_err))
    op, y, x = _raster(1000, device, rho=0.5, lam=0.3)
    m = GM_Combo_Hom(y, x, w=op, max_iter=2)
    assert m.rho[0] == pytest.approx(0.5, abs=0.02)
    assert m.betas[-1, 0] == pytest.approx(0.3, abs=0.03)
    assert np.all(np.isfinite(m.std_err))
