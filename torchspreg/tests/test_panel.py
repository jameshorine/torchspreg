"""Spatial panel foundations: PanelOperator, data preparation, PooledOLS,
PanelFE and PanelRE against spreg.panel."""

import warnings

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import torch
from _parity import CLOSED_RTOL, assert_attribute_parity, assert_summary_close
from _utils import ACCEL, ncovr_path
from libpysal.graph import Graph

import torchspreg
import torchspreg.panel as TP  # noqa: N812
from torchspreg import RasterWeights, SparseWeights, WeightsOperator, as_operator
from torchspreg.models import spatial_lags

MODELS = ("PooledOLS", "PanelFE", "PanelRE")
#: closed form (_parity.CLOSED); overrides:
TOL = {
    "vm": (CLOSED_RTOL, 1e-13),
    "x": (1e-12, 1e-14),  # spatial lags: sparse sums in another order
}
EAST = [9, 10, 11, 12, 13, 23, 24, 25, 33, 34, 36, 37, 42, 44, 45, 50, 51, 54]


def _np(t):
    return t.detach().cpu().double().numpy()


def _quiet(build):
    with warnings.catch_warnings():  # islands, disconnected components
        warnings.simplefilter("ignore")
        return build()


def _spreg_panel_utils():
    """spreg.panel_utils with time effects (spreg >= 1.9.2); skip otherwise.

    spreg 1.9.0 (the oldest supported) predates time_effects, time_inv_check
    and the current titles, so the parity tests target the newer reference.
    """
    mod = pytest.importorskip("spreg.panel_utils")
    if not hasattr(mod, "time_inv_check"):
        pytest.skip("this spreg's panel module predates time effects (< 1.9.2)")
    return mod


@pytest.fixture
def P():
    """spreg's panel module (the reference); skipped where spreg lacks it."""
    _spreg_panel_utils()
    mod = pytest.importorskip("spreg.panel")
    if not hasattr(mod, "PanelRE"):
        pytest.skip("this spreg has no PooledOLS / PanelFE / PanelRE")
    return mod


@pytest.fixture
def PU():
    return _spreg_panel_utils()


@pytest.fixture(scope="module")
def ncovr():
    """spreg's panel test data: NCOVR eastern states, HR70/80/90 ~ RD + PS."""
    path = ncovr_path()
    db = gpd.read_file(path)
    db = db[db["STFIPS"].isin(EAST)]
    g = _quiet(lambda: Graph.build_contiguity(db, rook=False).transform("r"))
    return {
        "y": db[["HR70", "HR80", "HR90"]],
        "x": db[["RD70", "RD80", "RD90", "PS70", "PS80", "PS90"]],
        "graph": g,
        "w": _quiet(g.to_W),
    }


@pytest.fixture
def cpanel(columbus):
    """A T = 3 panel on the Columbus queen weights with unit effects."""
    rng = np.random.default_rng(7)
    N, T = 49, 3
    mu = rng.normal(size=(N, 1))
    x1 = rng.normal(size=(N, T)) + 0.5 * mu
    x2 = rng.normal(size=(N, T))
    y = 1.0 + 2.0 * x1 - 1.0 * x2 + mu + rng.normal(size=(N, T))
    x = np.hstack([x1, x2])
    names = dict(name_y=["Y1", "Y2", "Y3"], name_x=["A1", "A2", "A3", "B1", "B2", "B3"])
    return {"y": y, "x": x, "graph": columbus["graph"], "w": columbus["w"], **names}


def _ref_kw(model, kw):
    """spreg's PooledOLS and PanelRE run the BSK tests by default."""
    return kw if model == "PanelFE" else {"spat_diag": False, **kw}


def _fit_pair(P, model, data, kw=None, ref_data=None, **names):
    kw = _ref_kw(model, kw or {})
    ref_data = ref_data or data
    with warnings.catch_warnings():
        # spreg.diagnostics.condition_index casts complex eigenvalues
        warnings.simplefilter("ignore", np.exceptions.ComplexWarning)
        ref = getattr(P, model)(
            ref_data["y"], ref_data["x"], ref_data["w"], **kw, **names
        )
    ours = getattr(TP, model)(data["y"], data["x"], data["graph"], **kw, **names)
    return ref, ours


def _assert_parity(ref, ours, tol=None):
    assert_attribute_parity(ref, ours, TOL | (tol or {}), closed=True)
    assert_summary_close(ref.summary, ours.summary)
    pd.testing.assert_frame_equal(ours.output, ref.output, rtol=CLOSED_RTOL)


# ---------------------------------------------------------------------------
# PanelOperator
# ---------------------------------------------------------------------------
def _kron(W, T):
    return sp.csr_array(sp.kron(sp.eye_array(T), sp.csr_array(W), format="csr"))


@pytest.mark.parametrize("T", [1, 3])
def test_panel_operator_products(columbus, T):
    W = sp.csr_array(columbus["w"].sparse)
    Pop = TP.PanelOperator(columbus["graph"], T)
    K = _kron(W, T)
    assert (Pop.n, Pop.N, Pop.T) == (49 * T, 49, T)
    X = np.random.default_rng(0).normal(size=(Pop.n, 3))
    Xt = torch.from_numpy(X)
    np.testing.assert_allclose(_np(Pop.matmat(Xt)), K @ X, atol=1e-13)
    np.testing.assert_allclose(_np(Pop.rmatmat(Xt)), K.T @ X, atol=1e-13)
    np.testing.assert_allclose(_np(Pop @ Xt[:, 0]), K @ X[:, 0], atol=1e-13)
    assert (Pop.to_scipy() != K).nnz == 0
    np.testing.assert_array_equal(_np(Pop.to_blocks(Xt)), X.reshape(T, 49, 3))
    np.testing.assert_array_equal(_np(Pop.from_blocks(Pop.to_blocks(Xt))), X)


def test_panel_operator_autograd(columbus):
    Pop = TP.PanelOperator(columbus["graph"], 2)
    X = torch.randn(Pop.n, 2, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda z: Pop.matmat(z), (X,))
    assert torch.autograd.gradcheck(lambda z: Pop.rmatmat(z), (X,))


@pytest.mark.parametrize("kind", ["sparse", "raster"])
def test_panel_operator_traces(columbus, kind):
    """Every trace is T times that of W, and equals the trace of I_T kron W."""
    T = 3
    if kind == "sparse":
        op = as_operator(columbus["graph"])
    else:
        mask = np.ones((6, 7), bool)
        mask[2, 3] = mask[0, 0] = False
        op = RasterWeights(mask, "queen")
    Pop = TP.PanelOperator(op, T)
    big = SparseWeights(_kron(op.to_scipy(), T))
    for name in ("s0", "s1", "trace_wtw", "trace_w2", "trace_wtww", "frob_wtw"):
        assert getattr(Pop, name) == pytest.approx(T * getattr(op, name), rel=1e-12)
        assert getattr(Pop, name) == pytest.approx(getattr(big, name), rel=1e-12)
    np.testing.assert_allclose(_np(Pop.diag_wtw), _np(big.diag_wtw), rtol=1e-12)
    e = np.random.default_rng(1).random(Pop.n)
    for form in ("w*w", "w*wt", "wtw*w", "wtw*wtw"):
        assert Pop.hadamard_form(e, form) == pytest.approx(
            big.hadamard_form(e, form), rel=1e-12
        )
    assert Pop.estimate_se == {}
    for key in ("n_unit", "n_negunit", "n_isolates"):
        assert getattr(Pop, key) == T * getattr(op, key) == getattr(big, key)
    assert Pop.row_standardized and Pop.symmetrizable


class _ProductsOnly(WeightsOperator):
    """An operator with no stored values: only products with W and W'."""

    def __init__(self, W):
        self._W = SparseWeights(W)
        self.n, self.device, self.dtype = self._W.n, self._W.device, self._W.dtype

    def _matmat(self, X):
        return self._W._matmat(X)

    def _rmatmat(self, X):
        return self._W._rmatmat(X)


def test_panel_operator_hutchinson_fallback(columbus):
    W = sp.csr_array(columbus["w"].sparse)
    T = 2
    Pop = TP.PanelOperator(_ProductsOnly(W), T)
    exact = TP.PanelOperator(SparseWeights(W), T)
    assert not Pop.row_standardized and Pop.n_unit == 0
    est, se = Pop.trace_wtww, Pop.estimate_se["trace_wtww"]
    assert se > 0 and abs(est - exact.trace_wtww) <= 4 * se
    e = np.random.default_rng(2).random(Pop.n)
    est = Pop.hadamard_form(e, "wtw*w")
    se = Pop.estimate_se["wtw*w"]
    assert se > 0 and abs(est - exact.hadamard_form(e, "wtw*w")) <= 4 * se


def test_panel_operator_misc(columbus):
    Pop = TP.PanelOperator(columbus["graph"], 2)
    assert "T=2" in repr(Pop)
    P32 = Pop.to(dtype=torch.float32)
    assert isinstance(P32, TP.PanelOperator) and P32.dtype == torch.float32
    assert P32.T == 2 and P32.op.dtype == torch.float32
    with pytest.raises(ValueError, match="positive integer"):
        TP.PanelOperator(columbus["graph"], 0)
    with pytest.raises(TypeError, match="already a PanelOperator"):
        TP.PanelOperator(Pop, 2)
    with pytest.raises(ValueError, match="expected 98 rows"):
        Pop.matmat(torch.ones(49, 1, dtype=torch.float64))


def test_spatial_lags_through_panel_operator(columbus):
    T = 4
    X = torch.from_numpy(np.random.default_rng(3).normal(size=(49 * T, 2)))
    a, na = spatial_lags(TP.PanelOperator(columbus["graph"], T), X, 2)
    b, nb = spatial_lags(columbus["graph"], X, 2, panel=True)
    np.testing.assert_allclose(_np(a), _np(b), rtol=1e-13)
    assert na == nb


# ---------------------------------------------------------------------------
# data preparation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("phi", [0.0, 0.4])
def test_demean_panel(PU, phi):
    N, T = 5, 3
    a = np.random.default_rng(4).normal(size=(N * T, 2))
    ref = PU.demean_panel(a, N, T, phi=phi)
    np.testing.assert_allclose(TP.demean_panel(a, N, T, phi), ref, atol=1e-14)
    out = TP.demean_panel(torch.from_numpy(a), N, T, phi)
    assert isinstance(out, torch.Tensor)
    np.testing.assert_allclose(_np(out), ref, atol=1e-14)
    v = TP.demean_panel(a[:, 0], N, T, phi)
    assert v.shape == (N * T,)
    np.testing.assert_allclose(v, ref[:, 0], atol=1e-14)
    np.testing.assert_allclose(TP.panel_means(a, T), a.reshape(T, N, 2).mean(0))
    with pytest.raises(ValueError, match="expected 12 rows"):
        TP.demean_panel(a, 4, 3)
    with pytest.raises(ValueError, match="multiple"):
        TP.panel_means(a[:-1], T)


def test_time_inv_check(PU):
    N, T = 6, 3
    rng = np.random.default_rng(5)
    x = np.hstack(
        [np.tile(rng.normal(size=(N, 1)), (T, 1)), rng.normal(size=(N * T, 1))]
    )
    dem = TP.demean_panel(x, N, T)
    with pytest.raises(ValueError) as ref:
        PU.time_inv_check(dem, ["region", "z"])
    with pytest.raises(ValueError) as ours:
        TP.time_inv_check(dem, ["region", "z"])
    assert str(ours.value) == str(ref.value)
    TP.time_inv_check(dem[:, 1:], ["z"])
    # float32 tensors: the demeaning leaves rounding noise (variance ~1e-7
    # here) in a large time-invariant column; the undemeaned x sets the scale
    N, T = 1000, 7
    region = np.tile(rng.normal(size=(N, 1)) * 1e3 + 5e3, (T, 1))
    x32 = torch.from_numpy(np.hstack([region, rng.normal(size=(N * T, 1))]))
    x32 = x32.to(torch.float32)
    d32 = TP.demean_panel(x32, N, T)
    assert d32[:, 0].double().var() > 1e-12  # spreg's threshold misses it
    with pytest.raises(ValueError, match="region"):
        TP.time_inv_check(d32, ["region", "z"], x32)
    TP.time_inv_check(d32[:, 1:], ["z"], x32[:, 1:])
    # PanelFE and PanelRE pass x: float32 drops the column as float64 does
    y = (x32[:, 1:].double() + torch.from_numpy(rng.normal(size=(N * T, 1)))).numpy()
    W = sp.diags_array([np.ones(N - 1), np.ones(N - 1)], offsets=[-1, 1])
    with pytest.raises(ValueError, match="detected: var_1\\."):
        TP.PanelFE(y, x32.double().numpy(), W, dtype=torch.float32)
    re32 = TP.PanelRE(y, x32.double().numpy(), W, dtype=torch.float32)
    re64 = TP.PanelRE(y, x32.double().numpy(), W)
    assert re32.hausman_df == re64.hausman_df == 1


def test_check_panel_wide_long(PU, ncovr):
    y, x, w = ncovr["y"], ncovr["x"], ncovr["w"]
    for args in [(y, x), (y.to_numpy(), x.to_numpy())]:
        ref = PU.check_panel(*args, w, None, None)
        ours = TP.check_panel(*args, w.n, None, None)
        for a, b in zip(ref, ours, strict=True):
            if isinstance(a, np.ndarray):
                np.testing.assert_array_equal(b, a)
            else:
                assert a == b
    bigy, bigx, *_ = ours
    ref = PU.check_panel(bigy, bigx, w, "HR", ["RD", "PS"])
    ours = TP.check_panel(bigy, bigx, ncovr["graph"], "HR", ["RD", "PS"])
    assert ours[2:] == ref[2:]
    np.testing.assert_array_equal(ours[1], bigx)
    # a 1-D long y works too
    assert TP.check_panel(bigy.ravel(), bigx, w.n)[0].shape == bigy.shape
    with pytest.raises(ValueError, match="ntx1 or nxt"):
        TP.check_panel(bigy[:-1], bigx[:-1], w.n)
    with pytest.raises(ValueError, match="k or k\\*t"):
        TP.check_panel(y, x, w.n, name_x=["a", "b", "c"])
    with pytest.raises(TypeError, match="name_y"):
        TP.check_panel(bigy, bigx, w.n, name_y=1)


@pytest.mark.parametrize(
    "kw",
    [
        dict(),
        dict(time_effects=True),
        dict(slx_lags=1),
        dict(slx_lags=2, time_effects=True),
        dict(slx_lags=1, time_effects=True, slx_vars=[False, True]),
        dict(slx_lags=1, add_constant=False, time_effects=True),
        dict(slx_lags=1, slx_vars=[True, False], add_constant=False),
    ],
)
def test_prepare_panel(PU, ncovr, kw):
    kw = dict(slx_lags=0, slx_vars="all", time_effects=False, add_constant=True) | kw
    ref = PU.prepare_panel(
        ncovr["y"], ncovr["x"], ncovr["w"], None, None, title="T", **kw
    )
    ours = TP.prepare_panel(ncovr["y"], ncovr["x"], ncovr["graph"], title="T", **kw)
    bigy, bigx, name_y, name_x, _, warn, slx_lags, slx_vars, title, kx, kwx, T = ref
    # lags through SciPy's CSR kernel, as spreg's kron(I_T, W): bit-identical
    np.testing.assert_array_equal(ours.y, bigy)
    np.testing.assert_array_equal(ours.x, bigx)
    np.testing.assert_array_equal(_np(ours.X), bigx)
    np.testing.assert_array_equal(_np(ours.Y), bigy)
    assert (ours.name_y, ours.name_x, ours.warn) == (name_y, name_x, warn)
    assert (ours.slx_lags, ours.slx_vars, ours.title) == (slx_lags, slx_vars, title)
    assert (ours.kx, ours.kwx, ours.T, ours.N) == (kx, kwx, T, 789)
    assert isinstance(ours.op, TP.PanelOperator) and ours.op.T == T


def test_prepare_panel_errors(ncovr):
    y, x, g = ncovr["y"], ncovr["x"], ncovr["graph"]
    with pytest.raises(ValueError, match="slx_vars length"):
        TP.prepare_panel(y, x, g, slx_lags=1, time_effects=True, slx_vars=[True])
    with pytest.raises(ValueError, match="'all' or a list"):
        TP.prepare_panel(y, x, g, slx_lags=1, time_effects=True, slx_vars="some")
    with pytest.raises(ValueError, match="Mismatch"):
        TP.prepare_panel(y, x, g, slx_lags=1, slx_vars=[True])
    with pytest.raises(ValueError, match="must be provided"):
        TP.prepare_panel(y, x, None)
    with pytest.raises(ValueError, match="not N \\* T"):  # wide y with 2N rows
        TP.prepare_panel(pd.concat([y, y]), pd.concat([x, x]), g)
    # a PanelOperator is unwrapped to its cross-section
    d = TP.prepare_panel(y, x, TP.PanelOperator(g, 3))
    assert d.op.N == 789 and d.op.T == 3


# ---------------------------------------------------------------------------
# estimators: parity with spreg.panel
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("time_effects", [False, True])
@pytest.mark.parametrize("model", MODELS)
def test_ncovr_parity(P, ncovr, model, time_effects):
    """spreg's panel tests (NCOVR east), with time effects on and off."""
    ref, ours = _fit_pair(P, model, ncovr, dict(time_effects=time_effects, vm=True))
    _assert_parity(ref, ours)
    if model == "PanelRE":
        assert (
            np.isfinite(ours.hausman_stat) and ours.hausman_df == 2 + time_effects * 2
        )


def test_panel_re_unscaled_columns(P, ncovr):
    """#145: the between regression's rank does not depend on the columns'
    scales: RD as 1e5 + 1e4 RD (cond(X) ~ 1e5) is closed form as spreg."""
    x = ncovr["x"].copy()
    for c in ("RD70", "RD80", "RD90"):
        x[c] = 1e5 + 1e4 * x[c]
    ref, ours = _fit_pair(P, "PanelRE", dict(ncovr, x=x), dict(vm=True))
    _assert_parity(ref, ours)


@pytest.mark.parametrize(
    ("model", "kw"),
    [
        ("PooledOLS", dict(robust="white", nonspat_diag=True, time_effects=True)),
        ("PooledOLS", dict(slx_lags=1, nonspat_diag=True)),
        ("PanelFE", dict(slx_lags=1, time_effects=True)),
        ("PanelFE", dict(slx_lags=2, slx_vars=[True, False])),
        ("PanelRE", dict(slx_lags=1)),
        ("PanelRE", dict(slx_lags=2, time_effects=True)),
    ],
)
def test_ncovr_parity_options(P, ncovr, model, kw):
    ref, ours = _fit_pair(P, model, ncovr, kw)
    _assert_parity(ref, ours)


@pytest.mark.parametrize("model", MODELS)
def test_long_format(P, ncovr, model):
    """Long (time-major) input: same fit as wide, and spreg's long fit."""
    wide = getattr(TP, model)(ncovr["y"], ncovr["x"], ncovr["graph"])
    long = {
        "y": wide.y,
        "x": wide.x[:, 1:3] if model != "PanelFE" else wide.x,
        "graph": ncovr["graph"],
        "w": ncovr["w"],
    }
    names = dict(name_y="HR", name_x=["RD", "PS"])
    ref, ours = _fit_pair(P, model, long, **names)
    _assert_parity(ref, ours)
    np.testing.assert_allclose(ours.betas, wide.betas, rtol=1e-12)
    assert "long format" in ours.warning and "wide format" in wide.warning


@pytest.mark.parametrize("time_effects", [False, True])
@pytest.mark.parametrize("model", MODELS)
def test_columbus_parity(P, cpanel, model, time_effects):
    names = dict(name_y=cpanel["name_y"], name_x=cpanel["name_x"], name_ds="col")
    ref, ours = _fit_pair(P, model, cpanel, dict(time_effects=time_effects), **names)
    _assert_parity(ref, ours)
    assert ours.name_x[-1] == ("time_3" if time_effects else "B")


def test_random_effects_variance_clipped(P, columbus):
    """No unit effect and smooth unit means: sigma2_mu < 0 is set to 0."""
    rng = np.random.default_rng(11)
    N, T = 49, 4
    x = rng.normal(size=(N, T))
    e = rng.normal(size=(N, T))
    y = 1.0 + x + e - e.mean(1, keepdims=True)  # no between variation in e
    data = {"y": y, "x": x, "graph": columbus["graph"], "w": columbus["w"]}
    ref, ours = _fit_pair(P, "PanelRE", data)
    _assert_parity(ref, ours)
    assert ours.sigma2_mu == 0.0 and type(ours.sigma2_mu) is float
    assert ours.theta == 0.0
    assert "Random effects variance is negative" in ours.warning
    pooled = TP.PooledOLS(y, x, columbus["graph"])
    np.testing.assert_allclose(ours.betas, pooled.betas, rtol=1e-12)


def test_hausman():
    stat, p, ok = TP.hausman(
        [[1.0], [2.0]], np.diag([2.0, 3.0]), [[0.0], [1.0]], np.eye(2)
    )
    assert ok and stat == pytest.approx(1.0 + 0.5)
    assert p == pytest.approx(1 - __import__("scipy").stats.chi2.cdf(1.5, 2))
    stat, p, ok = TP.hausman([[1.0]], [[1.0]], [[0.0]], [[1.0]])
    assert not ok and np.isnan(stat) and np.isnan(p)


def test_hausman_failure_reported(cpanel, monkeypatch):
    monkeypatch.setattr(TP, "hausman", lambda *a: (np.nan, np.nan, False))
    m = TP.PanelRE(cpanel["y"], cpanel["x"], cpanel["graph"], spat_diag=False)
    assert np.isnan(m.hausman_stat) and np.isnan(m.hausman_p)
    assert "Hausman test failed" in m.warning
    assert "DIAGNOSTIC TESTS" not in m.summary


def test_fixed_effects_attributes(cpanel):
    m = TP.PanelFE(cpanel["y"], cpanel["x"], cpanel["graph"])
    assert m.mu_i is m.fixed_effects and m.mu_i.shape == (49, 1)
    assert m.df_resid == 49 * 3 - 49 - 2
    # the unit effects recover y-bar_i - x-bar_i' beta
    ybar = TP.panel_means(m.y, 3)
    xbar = TP.panel_means(m.x, 3)
    np.testing.assert_allclose(m.mu_i, ybar - xbar @ m.betas, atol=1e-12)
    np.testing.assert_allclose(m.predy, m.y - m.u)
    assert isinstance(m.torch_fit, TP.PanelFit)
    assert m.torch_fit.U.shape == (147, 1)


def test_fixed_effects_one_regressor(P, cpanel):
    """spreg's F test divides by k - 1 = 0; torchspreg does not warn."""
    data = cpanel | {"x": cpanel["x"][:, :3]}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ref = P.PanelFE(data["y"], data["x"], data["w"])
    ours = TP.PanelFE(data["y"], data["x"], data["graph"])
    _assert_parity(ref, ours)


def test_errors(cpanel):
    y, x, g = cpanel["y"], cpanel["x"], cpanel["graph"]
    with pytest.raises(ValueError, match="robust='hac'"):
        TP.PooledOLS(y, x, g, robust="hac")
    with pytest.raises(ValueError, match="unknown BSK tests"):
        TP.PooledOLS(y, x, g, BSK_list=["LM3"])
    region = np.repeat(np.arange(49.0)[:, None] % 3, 3, axis=1)  # time-invariant
    with pytest.raises(ValueError, match="Time-invariant variables detected: R"):
        TP.PanelFE(
            y, np.hstack([x, region]), g, name_x=[*cpanel["name_x"], "R", "R", "R"]
        )


def test_non_row_standardized_weights(cpanel):
    """Panel OLS needs no row-standardized W (and does not warn)."""
    W = sp.csr_array(cpanel["w"].sparse)
    W.data[:] = 1.0
    a = TP.PooledOLS(cpanel["y"], cpanel["x"], W, slx_lags=1)
    b = TP.PooledOLS(cpanel["y"], cpanel["x"], cpanel["graph"], slx_lags=1)
    assert not np.allclose(a.betas, b.betas)


# ---------------------------------------------------------------------------
# devices
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("device", ["cpu", *ACCEL])
@pytest.mark.parametrize("model", MODELS)
def test_float32_devices(cpanel, model, device):
    ref = getattr(TP, model)(cpanel["y"], cpanel["x"], cpanel["graph"], slx_lags=1)
    m = getattr(TP, model)(
        cpanel["y"],
        cpanel["x"],
        cpanel["graph"],
        slx_lags=1,
        device=device,
        dtype=torch.float32,
    )
    assert m.device.type == device and m.dtype == torch.float32
    assert m.u.dtype == np.float64 and m.betas.dtype == np.float64
    np.testing.assert_allclose(m.betas, ref.betas, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(m.vm, ref.vm, rtol=1e-3, atol=1e-6)
    if model == "PanelRE":
        assert m.hausman_stat == pytest.approx(ref.hausman_stat, rel=1e-3)


# ---------------------------------------------------------------------------
# regressors that are constant in one period (#289)
# ---------------------------------------------------------------------------
def _treated_panel(T=4, N=60):
    """x and two treatment dummies, both 0 for every unit in the first period."""
    rng = np.random.default_rng(0)
    i = np.arange(N - 1)
    W = sp.csr_array((np.ones(N - 1), (i, i + 1)), shape=(N, N))
    W = W + W.T
    W = sp.csr_array(W / W.sum(1)[:, None])
    x = rng.normal(size=(N, T))
    d1, d2 = (rng.random((2, N, T)) < 0.5) * 1.0
    d1[:, 0] = d2[:, 0] = 0.0
    y = 1 + 2 * x + 3 * d1 - d2 + rng.normal(size=(N, T))
    return y, {"x": x, "d": d1, "e": d2}, W


@pytest.mark.parametrize("names", [None, "k", "kT"])
@pytest.mark.parametrize("order", ["xde", "dxe"])
@pytest.mark.parametrize("T", [2, 4])
@pytest.mark.parametrize("model", ["PooledOLS", "PanelFE", "ML_LagFE", "ML_LagPooled"])
def test_regressor_constant_in_one_period(model, T, order, names):
    """Wide and long input give the same fit."""
    y, x, W = _treated_panel(T)
    cls = getattr(torchspreg, model)
    big = np.column_stack([x[v].ravel("F") for v in order])
    long = cls(y.reshape(-1, 1, order="F"), big, W, name_x=list(order))
    name_x = {"k": list(order), "kT": [f"{v}{t}" for v in order for t in range(T)]}
    wide = cls(y, np.hstack([x[v] for v in order]), W, name_x=name_x.get(names))
    np.testing.assert_allclose(wide.betas, long.betas, rtol=1e-10)
    np.testing.assert_allclose(wide.vm, long.vm, rtol=1e-10)
    assert "removed for being constant" not in wide.warning
    if names:
        assert wide.name_x == long.name_x


def test_wide_x_with_a_column_of_ones():
    """One constant column is dropped; other columns that do not fit fail."""
    y, x, W = _treated_panel()
    X = np.hstack([x["x"], x["d"] + (np.arange(4) == 0) * x["e"][:, 1:2]])
    ref = torchspreg.PooledOLS(y, X, W)
    m = torchspreg.PooledOLS(y, np.column_stack([np.ones(60), X]), W)
    np.testing.assert_array_equal(m.betas, ref.betas)
    assert "removed for being constant" in m.warning
    # with a period of d constant as well, the columns can't be told apart
    X = np.column_stack([np.ones(60), x["x"], x["d"]])
    with pytest.raises(ValueError, match="wide x needs 4 columns per variable"):
        torchspreg.PooledOLS(y, X, W)
    with pytest.raises(ValueError, match="wide x needs 4 columns per variable"):
        torchspreg.PooledOLS(y, x["x"][:, :3], W)


@pytest.mark.parametrize("wide", [True, False])
def test_regressor_constant_in_every_period_is_removed(wide):
    y, x, W = _treated_panel()
    x["d"] = np.full_like(y, 5.0)
    if wide:
        m = torchspreg.PooledOLS(y, np.hstack([*x.values()]), W, name_x=list(x))
    else:
        big = np.column_stack([v.ravel("F") for v in x.values()])
        m = torchspreg.PooledOLS(y.reshape(-1, 1, order="F"), big, W, name_x=list(x))
    assert m.name_x == ["CONSTANT", "x", "e"]
    assert "removed for being constant" in m.warning
