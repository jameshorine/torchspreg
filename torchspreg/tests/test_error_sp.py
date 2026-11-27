"""GM moment engine and the KP98/99 GM models against spreg (#7)."""

import numpy as np
import pytest
import scipy.sparse as sp
import spreg
import torch
from _parity import assert_spreg_parity
from _utils import ACCEL, device_dtype
from libpysal.weights import lat2W
from spreg.error_sp import _momentsGM_Error
from spreg.ols import BaseOLS
from spreg.utils import _moments2eqs, get_A1_het, get_spFilter
from spreg.utils import optim_moments as spreg_optim_moments

from torchspreg import RasterWeights, as_operator
from torchspreg.error_sp import (
    GM_Combo,
    GM_Endog_Error,
    GM_Error,
    GMFit,
    moments_2eqs,
    moments_kp98,
    optim_moments,
    spatial_filter,
)
from torchspreg.operators import A1Operator

#: spreg's GM classes do not derive from RegressionPropsVM
SKIP = ("utu", "sig2n", "sig2n_k")
#: issue #7 acceptance: lambda within 1e-6 absolute, betas 1e-6 relative, vm
#: 1e-5 relative, predy_e 1e-6 relative. (L-BFGS-B with numerical gradients
#: can turn a 1e-14 change in the moments into 1e-6 in lambda, so on CPU
#: float64 the products follow spreg's rounding; see error_sp._cross.)
TOL = {
    "betas": (1e-6, 1e-8),
    "vm": (1e-5, 1e-10),
    "std_err": (1e-5, 1e-10),
    "predy_e": (1e-6, 1e-8),
}
NAMES = dict(name_y="HOVAL", name_ds="columbus", name_w="queen")


@pytest.fixture
def col(columbus):
    gdf = columbus["gdf"]
    return dict(
        columbus,
        x1=gdf[["INC"]].to_numpy(float),
        yend=gdf[["CRIME"]].to_numpy(float),
        q=gdf[["DISCBD"]].to_numpy(float),
    )


def _parity(ref_cls, our_cls, args, kw, our_args=None, our_kw=None, tol=None):
    ref, ours = assert_spreg_parity(
        ref_cls,
        our_cls,
        args,
        kw,
        our_args=our_args,
        our_kwargs=our_kw,
        tol=TOL | (tol or {}),
        skip=SKIP,
        summary_rel=1e-4,
    )
    assert abs(ours.betas[-1, 0] - ref.betas[-1, 0]) < 1e-6  # lambda
    return ref, ours


# ---------------------------------------------------------------------------
# moment engine
# ---------------------------------------------------------------------------
def test_moments_kp98_match_spreg(columbus):
    ols = BaseOLS(columbus["y"], columbus["x"])
    op = as_operator(columbus["graph"])
    G, g = moments_kp98(op, ols.u)
    Gr, gr = _momentsGM_Error(columbus["w"].sparse, ols.u)
    np.testing.assert_allclose(G, Gr, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(g, gr, rtol=1e-12)
    assert G.shape == (3, 3) and g.shape == (3, 1)


def test_moments_2eqs_match_spreg(columbus):
    ols = BaseOLS(columbus["y"], columbus["x"])
    op = as_operator(columbus["graph"])
    ws = columbus["w"].sparse
    G, g = moments_2eqs(A1Operator(op, "het"), op, torch.from_numpy(ols.u))
    Gr, gr = _moments2eqs(get_A1_het(ws), ws, ols.u)
    np.testing.assert_allclose(G, Gr, rtol=1e-12)
    np.testing.assert_allclose(g, gr, rtol=1e-12)


def test_optim_moments_matches_spreg(columbus):
    ols = BaseOLS(columbus["y"], columbus["x"])
    ws = columbus["w"].sparse
    m3 = _momentsGM_Error(ws, ols.u)
    assert optim_moments(m3) == pytest.approx(spreg_optim_moments(m3), abs=1e-12)
    np.testing.assert_allclose(
        optim_moments(m3, all_par=True),
        spreg_optim_moments(m3, all_par=True),
        atol=1e-12,
    )
    m2 = _moments2eqs(get_A1_het(ws), ws, ols.u)
    vc = np.array([[2.0, 0.3], [0.3, 1.0]])
    assert optim_moments(m2, vc) == pytest.approx(
        spreg_optim_moments(m2, vc), abs=1e-12
    )
    # all-zero weights are ignored, as spreg
    assert optim_moments(m2, np.zeros((2, 2))) == optim_moments(m2)


def test_optim_moments_four_columns():
    """KKP panel form: (lambda, lambda^2, sigma_v^2, sigma_1^2)."""
    rng = np.random.default_rng(0)
    G = rng.normal(size=(4, 4))
    par = np.array([[0.4], [0.16], [1.5], [2.0]])
    g = G @ par
    np.testing.assert_allclose(
        optim_moments([G, g], all_par=True),
        spreg_optim_moments([G, g], all_par=True),
        atol=1e-10,
    )
    np.testing.assert_allclose(
        optim_moments([G, g], all_par=True, start=[0.3, 1.0, 1.0]),
        spreg_optim_moments([G, g], all_par=True, start=[0.3, 1.0, 1.0]),
        atol=1e-10,
    )


def test_optim_moments_hard_bound():
    G = np.array([[1.0, 0.5], [0.2, 1.0]])
    g = G @ np.array([[5.0], [25.0]])  # lambda = 5 is outside the bounds
    assert optim_moments([G, g]) == pytest.approx(0.99)
    with pytest.raises(ValueError, match="outside the bounds"):
        optim_moments([G, g], hard_bound=True)
    with pytest.raises(ValueError, match="unsupported moment"):
        optim_moments([np.ones((5, 5)), np.ones((5, 1))])


def test_spatial_filter_single_and_panel(columbus):
    op = as_operator(columbus["graph"])
    ws = columbus["w"].sparse
    X = np.column_stack([columbus["y"], columbus["x"]])
    np.testing.assert_allclose(
        spatial_filter(op, 0.4, torch.from_numpy(X)).numpy(),
        get_spFilter(ws, 0.4, X),
        rtol=1e-13,
    )
    panel = np.vstack([X, 2 * X + 1, -X])  # T = 3 periods, period-major
    ref = panel - 0.4 * (sp.kron(sp.identity(3), ws) @ panel)
    out = spatial_filter(op, 0.4, torch.from_numpy(panel))
    np.testing.assert_allclose(out.numpy(), ref, rtol=1e-13)
    vec = spatial_filter(op, 0.4, torch.from_numpy(panel[:, 0]))
    np.testing.assert_allclose(vec.numpy(), ref[:, 0], rtol=1e-13)
    with pytest.raises(ValueError, match="multiple of n"):
        spatial_filter(op, 0.4, torch.ones(50, 1, dtype=torch.float64))


# ---------------------------------------------------------------------------
# facades
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("slx_lags", [0, 1])
@pytest.mark.parametrize("w_key", ["w", "graph"])
def test_gm_error_parity(columbus, slx_lags, w_key):
    y, x = columbus["y"], columbus["x"]
    kw = dict(slx_lags=slx_lags, vm=True, name_x=["INC", "CRIME"], **NAMES)
    ref, ours = _parity(
        spreg.GM_Error,
        GM_Error,
        (y, x, columbus["w"]),
        kw,
        our_args=(y, x, columbus[w_key]),
    )
    assert isinstance(ours.torch_fit, GMFit)
    assert ours.vm.shape == (ours.k, ours.k)  # betas only, as spreg
    assert type(ours.sig2) is np.float64


def test_gm_error_slx_vars_parity(columbus):
    args = (columbus["y"], columbus["x"], columbus["w"])
    kw = dict(slx_lags=1, slx_vars=[False, True], name_x=["INC", "CRIME"])
    ref, ours = _parity(spreg.GM_Error, GM_Error, args, kw)
    assert ours.name_x[-2] == "W_CRIME"


@pytest.mark.parametrize("slx_lags", [0, 1])
def test_gm_endog_error_parity(col, slx_lags):
    args = (col["y"], col["x1"], col["yend"], col["q"], col["w"])
    kw = dict(
        slx_lags=slx_lags,
        vm=True,
        name_x=["INC"],
        name_yend=["CRIME"],
        name_q=["DISCBD"],
        **NAMES,
    )
    ref, ours = _parity(spreg.GM_Endog_Error, GM_Endog_Error, args, kw)
    assert ours.name_h == ref.name_h
    assert "Instruments: DISCBD" in ours.summary


@pytest.mark.parametrize("slx_lags", [0, 1])
@pytest.mark.parametrize("w_lags", [1, 2])
def test_gm_combo_parity(col, w_lags, slx_lags):
    args = (col["y"], col["x1"], col["yend"], col["q"], col["w"])
    kw = dict(
        w_lags=w_lags,
        slx_lags=slx_lags,
        vm=True,
        name_x=["INC"],
        name_yend=["CRIME"],
        name_q=["DISCBD"],
        **NAMES,
    )
    ref, ours = _parity(
        spreg.GM_Combo,
        GM_Combo,
        args,
        kw,
        our_args=(*args[:4], col["graph"]),
        our_kw=dict(spreg_compat=True),  # spreg's instruments (see below)
    )
    assert ours.rho.shape == (1,) and ours.rho[0] == ours.betas[-2, 0]
    if slx_lags:
        default = GM_Combo(*args[:4], col["graph"], **kw)
        assert default.name_q == ours.name_q
        assert not np.allclose(default.betas, ours.betas)


@pytest.mark.parametrize("spreg_compat", [False, True])
@pytest.mark.parametrize("w_lags", [1, 2])
@pytest.mark.parametrize("slx_lags", [0, 1, 2])
def test_combo_instruments_match_gm_lag(col, slx_lags, w_lags, spreg_compat):
    """GM_Combo's instruments are GM_Lag's (#8): W^(s+1) X by default."""
    from torchspreg.error_sp import _set_endog
    from torchspreg.twosls_sp import set_endog

    op = as_operator(col["graph"])
    y, x, yend, q = (torch.tensor(col[k]) for k in ("y", "x1", "yend", "q"))
    ours = _set_endog(op, y, x, yend, q, w_lags, True, slx_lags, None, spreg_compat)
    ref = set_endog(
        op, y, x, yend, q, w_lags, True, slx_lags, spreg_compat=spreg_compat
    )
    for a, b in zip(ours, ref, strict=True):
        if a is None:
            assert b is None
        else:
            torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.parametrize(
    "kw",
    [
        dict(w_lags=2, slx_lags=1),  # rho outside (-1, 1): warning, no pr2_e
        dict(slx_lags=1, slx_vars=[True, False]),
        dict(w_lags=1, lag_q=False),
    ],
)
def test_gm_combo_without_yend(col, kw):
    y, x = col["y"], col["x"] if "slx_vars" in kw else col["x1"]
    ref, ours = _parity(spreg.GM_Combo, GM_Combo, (y, x), dict(w=col["w"], **kw))
    if kw.get("w_lags") == 2:
        assert "outside the boundary" in ours.warning
        assert not hasattr(ours, "pr2_e")
        assert np.all(ours.predy_e == 0)


def test_raster_operator_and_float32():
    """A RasterWeights operator gives the same fit as its sparse matrix."""
    rng = np.random.default_rng(1)
    op = RasterWeights(np.ones((15, 12), bool), "rook")
    x = rng.normal(size=(op.n, 2))
    y = x @ [[1.0], [-1.0]] + rng.normal(size=(op.n, 1))
    w = lat2W(15, 12, rook=True)
    w.transform = "r"
    ref, ours = _parity(spreg.GM_Error, GM_Error, (y, x, w), {}, our_args=(y, x, op))
    f32 = GM_Error(y, x, op, dtype=torch.float32)
    assert f32.dtype == torch.float32
    np.testing.assert_allclose(f32.betas, ref.betas, rtol=1e-3, atol=1e-3)


def test_input_errors(col):
    y, x, w = col["y"], col["x"], col["graph"]
    with pytest.raises(ValueError, match="Did you mean 'all'"):
        GM_Error(y, x, w, slx_lags=1, slx_vars="some")
    with pytest.raises(ValueError, match="slx_vars incompatible"):
        GM_Error(y, x, w, slx_lags=1, slx_vars=[True])
    with pytest.raises(ValueError, match="slx_lags"):
        GM_Combo(y, x, w=w, slx_lags=-1)
    with pytest.raises(ValueError, match="w must be provided"):
        GM_Combo(y, x)


def test_hard_bound(col):
    """The no-yend GNS case with INC only puts lambda at -0.99."""
    y, x, w = col["y"], col["x1"], col["graph"]
    m = GM_Combo(y, x, w=w, w_lags=2, slx_lags=1)
    assert m.betas[-1, 0] == pytest.approx(-0.99)
    with pytest.raises(ValueError, match="outside the bounds"):
        GM_Combo(y, x, w=w, w_lags=2, slx_lags=1, hard_bound=True)


def _raster_data(side, device, dtype, lam=0.4, rho=None, seed=0):
    from torchspreg import dgp

    op = RasterWeights(np.ones((side, side), bool), "queen")
    x = dgp.make_x(seed, op.n, mu=[0, 0], varu=[1, 1], method="normal")
    xb = dgp.make_xb(x, [1.0, 2.0, -1.0])
    u = dgp.make_error(seed + 1, op.n)
    if rho is None:
        y = dgp.dgp_sperror(u, xb, op, lam=lam, imethod="cheb")
    else:
        y = dgp.dgp_lagerr(u, xb, op, rho=rho, lam=lam, imethod="cheb")
    acc = op.to(device, dtype)
    return acc, y.numpy(), x.numpy()


@pytest.mark.slow
@pytest.mark.parametrize("device", ["cpu", *ACCEL])
def test_scale_raster(device):
    """GM_Error and GM_Combo at n = 10^6 (queen raster)."""
    dtype = device_dtype(device)
    op, y, x = _raster_data(1000, device, dtype)
    m = GM_Error(y, x, op)
    assert m.n == 10**6 and m.device.type == device
    assert m.betas[-1, 0] == pytest.approx(0.4, abs=0.01)
    np.testing.assert_allclose(m.betas[:3, 0], [1.0, 2.0, -1.0], atol=0.01)
    op, y, x = _raster_data(1000, device, dtype, lam=0.3, rho=0.5)
    m = GM_Combo(y, x, w=op)
    assert m.rho[0] == pytest.approx(0.5, abs=0.02)
    assert m.betas[-1, 0] == pytest.approx(0.3, abs=0.03)
    assert m.predy_e.shape == (10**6, 1) and np.isfinite(m.pr2_e)
