"""GM spatial error panels (issue #42): GM_ErrorPooled, GM_ErrorRE and the
deprecated GM_KKP against spreg.panel and spreg.sp_panels."""

import warnings

import geopandas as gpd
import libpysal
import numpy as np
import pytest
import scipy.sparse as sp
import torch
from _parity import assert_spreg_parity
from _utils import ACCEL, device_dtype
from libpysal.graph import Graph

import torchspreg
import torchspreg.panel_gm as PG  # noqa: N812
from torchspreg import (
    BSK_tests,
    PanelOperator,
    PooledOLS,
    RasterWeights,
    SparseWeights,
    WeightsOperator,
    as_operator,
)
from torchspreg.solve import resolvent

EAST = [9, 10, 11, 12, 13, 23, 24, 25, 33, 34, 36, 37, 42, 44, 45, 50, 51, 54]
#: spreg's GM classes do not derive from RegressionPropsVM
SKIP = ("utu", "sig2n", "sig2n_k")
#: issue #42 acceptance: lambda within 1e-6 absolute, betas rtol 1e-6
LAM_ATOL = 1e-6
#: the BSK LMC_RE test after both GM fits
BSK_RTOL = 1e-6
#: sigma2_v and sigma2_1 come from the bounded moment solver, whose stopping
#: point moves with 1e-16 changes in the moments (spreg PR 216 sees ~1e-5
#: across platforms): 1e-5 for them and the GLS covariance (theta), the
#: coefficients at 1e-6 (_check_re)
RE_TOL = {"betas": (1e-5, 1e-8), "vm": (1e-5, 1e-10), "std_err": (1e-5, 1e-10)}


def _quiet(build, *args, **kw):
    with warnings.catch_warnings():  # islands, wide-format notes
        warnings.simplefilter("ignore")
        return build(*args, **kw)


@pytest.fixture
def P():
    """spreg.panel with the GM panel models (spreg >= 1.9.2); else skip."""
    utils = pytest.importorskip("spreg.panel_utils")
    mod = pytest.importorskip("spreg.panel")
    # spreg 1.9.0 has GM_ErrorRE but not time_effects or the current titles
    if not (hasattr(utils, "time_inv_check") and hasattr(mod, "GM_ErrorRE")):
        pytest.skip("this spreg's panel module predates GM_ErrorRE / time effects")
    return mod


@pytest.fixture
def SPP():  # noqa: N802
    mod = pytest.importorskip("spreg.sp_panels")
    if not hasattr(mod, "GM_KKP"):
        pytest.skip("this spreg has no sp_panels.GM_KKP")
    return mod


@pytest.fixture(scope="module")
def ncovr():
    """spreg's panel test data: NCOVR eastern states, HR70/80/90 ~ RD + PS."""
    try:
        path = libpysal.examples.get_path("NAT.shp")
    except Exception:
        path = None
    if path is None:
        try:
            libpysal.examples.load_example("NCOVR")
            path = libpysal.examples.get_path("NAT.shp")
        except Exception:
            pytest.skip("NCOVR example not available")
    db = gpd.read_file(path)
    db = db[db["STFIPS"].isin(EAST)]
    g = _quiet(lambda: Graph.build_contiguity(db, rook=False).transform("r"))
    return {
        "y": db[["HR70", "HR80", "HR90"]],
        "x": db[["RD70", "RD80", "RD90", "PS70", "PS80", "PS90"]],
        "graph": g,
        "w": _quiet(g.to_W),
        "south": db["SOUTH"].tolist(),
    }


def _check_lambda(ref, ours, pos=-1):
    assert abs(ours.betas[pos, 0] - ref.betas[pos, 0]) < LAM_ATOL


def _check_re(ref, ours):
    """Issue #42: coefficients at rtol 1e-6, lambda within 1e-6."""
    np.testing.assert_allclose(ours.betas[:-3], ref.betas[:-3], rtol=1e-6)
    _check_lambda(ref, ours, -3)


# ---------------------------------------------------------------------------
# PR 216: spreg's Tau and the corrected T_W
# ---------------------------------------------------------------------------
def _tau_fixed(ws, trace_w2):
    """spreg PR 216's ``_get_Tau`` (the T_W of KKP 2007)."""
    N = ws.shape[0]
    t12 = 2 * trace_w2
    wtw = ws.T.dot(ws)
    t22 = 2 * wtw.power(2).sum()
    t23 = wtw.multiply(ws.T + ws).sum()
    t33 = (ws.multiply(ws.T).sum(0) + wtw.diagonal()).sum()
    return np.array([[2 * N, t12, 0], [t12, t22, t23], [0, t23, t33]]) / N


def _spreg_tau(P):
    """spreg's own ``_get_Tau``: a method before PR 216, a function after."""
    if hasattr(P.BaseGM_ErrorRE, "_get_Tau"):
        return lambda ws, t: P.BaseGM_ErrorRE._get_Tau(None, ws, t)
    return P._get_Tau


def _spreg_tau_fixed(P) -> bool:
    W = sp.csr_matrix(np.array([[0, 1.0, 0], [0.5, 0, 0.5], [0, 1.0, 0]]))
    tau = _spreg_tau(P)(W, W.power(2).sum())
    return bool(np.allclose(tau, _tau_fixed(W, W.power(2).sum()), rtol=1e-12))


def _patch_fixed_tau(monkeypatch, P, SPP=None):
    """Re-baseline spreg on PR 216 whether or not it is merged."""
    if hasattr(P.BaseGM_ErrorRE, "_get_Tau"):
        monkeypatch.setattr(
            P.BaseGM_ErrorRE, "_get_Tau", lambda self, ws, t: _tau_fixed(ws, t)
        )
    else:
        monkeypatch.setattr(P, "_get_Tau", _tau_fixed)
    if SPP is not None:
        monkeypatch.setattr(SPP, "_get_Tau", _tau_fixed)


def _tau_dense(W):
    """T_W of KKP (2007) from dense traces."""
    N, wtw = W.shape[0], W.T @ W
    t12, t22 = 2 * np.trace(wtw), 2 * np.trace(wtw @ wtw)
    t23, t33 = np.trace(wtw @ (W + W.T)), np.trace(W @ W + wtw)
    return np.array([[2 * N, t12, 0], [t12, t22, t23], [0, t23, t33]]) / N


def test_kkp_tau(P, columbus):
    """T_W from the trace kernels equals dense traces; compat equals spreg's."""
    for w in (columbus["graph"], RasterWeights(np.ones((7, 7), bool), "queen")):
        op = as_operator(w)
        want = _tau_dense(op.to_scipy().toarray())
        np.testing.assert_allclose(PG.kkp_tau(op), want, rtol=1e-12)
    ws = sp.csr_matrix(columbus["w"].sparse)
    trw = ws.power(2).sum()
    np.testing.assert_allclose(PG.kkp_tau(as_operator(ws)), _tau_fixed(ws, trw))
    if not _spreg_tau_fixed(P):
        spreg = _spreg_tau(P)(ws, trw)
        np.testing.assert_allclose(PG.kkp_tau(as_operator(ws), True), spreg)


def test_kkp_tau_hutchinson(columbus):
    """An operator with products only: Hutchinson traces within 4 SE."""

    class ProductsOnly(WeightsOperator):
        def __init__(self, W):
            self._W = SparseWeights(W)
            self.n, self.device, self.dtype = self._W.n, self._W.device, self._W.dtype

        def _matmat(self, X):
            return self._W._matmat(X)

        def _rmatmat(self, X):
            return self._W._rmatmat(X)

    W = sp.csr_array(columbus["w"].sparse)
    est_op, exact = ProductsOnly(W), SparseWeights(W)
    est = PG.kkp_tau(est_op)
    se = est_op.estimate_se
    assert {"trace_wtw", "frob_wtw", "trace_wtww", "trace_w2"} <= set(se)
    want = PG.kkp_tau(exact)
    assert abs(est[1, 1] - want[1, 1]) <= 4 * 2 * se["frob_wtw"] / W.shape[0]
    assert abs(est[2, 2] - want[2, 2]) <= 4 * (se["trace_w2"] + se["trace_wtw"]) / 49


def test_kkp_moments(P, ncovr):
    """The six moments equal spreg's _moments_kkp (both Q0 and Q1)."""
    m = _quiet(P.GM_ErrorRE, ncovr["y"], ncovr["x"], ncovr["w"])
    ws = ncovr["w"].sparse
    op = PanelOperator(ncovr["graph"], 3)
    u = np.random.default_rng(0).normal(size=(op.n, 1))
    ref0, trw = m._moments_kkp(ws, u, 0)
    ref1, _ = m._moments_kkp(ws, u, 1, trw)
    U = torch.from_numpy(u)
    for ref, i in ((ref0, 0), (ref1, 1)):
        G, g = PG.kkp_moments(op, U, i)
        np.testing.assert_allclose(G, ref[0], rtol=1e-12, atol=1e-15)
        np.testing.assert_allclose(g, ref[1], rtol=1e-12)
    # the torch path (no NumPy shortcut) on a raster
    rop = PanelOperator(RasterWeights(np.ones((6, 6), bool), "rook"), 4)
    u = np.random.default_rng(1).normal(size=(rop.n, 1))
    ws = rop.op.to_scipy()
    ref = m._moments_kkp(sp.csr_matrix(ws), u, 1)[0]
    G, g = PG.kkp_moments(rop, torch.from_numpy(u), 1)
    np.testing.assert_allclose(G, ref[0], rtol=1e-10, atol=1e-14)
    np.testing.assert_allclose(g, ref[1], rtol=1e-10)
    with pytest.raises(ValueError, match="Q0"):
        PG.kkp_moments(rop, torch.from_numpy(u), 2)


# ---------------------------------------------------------------------------
# parity with spreg.panel
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "kw",
    [
        {},
        {"vm": True, "name_ds": "NCOVR", "name_w": "queen"},
        {"time_effects": True},
        {"slx_lags": 1},
        {"max_iter": 3, "step1c": True},
    ],
)
def test_pooled_parity(P, ncovr, kw):
    """GM_ErrorPooled and its BSK LMC_RE (default nonspat_diag=True)."""
    ref, ours = assert_spreg_parity(
        P.GM_ErrorPooled,
        PG.GM_ErrorPooled,
        (ncovr["y"], ncovr["x"], ncovr["w"]),
        kw,
        our_args=(ncovr["y"], ncovr["x"], ncovr["graph"]),
        skip=(*SKIP, "w", "bsk"),
    )
    _check_lambda(ref, ours)
    assert list(ours.bsk["Test"]) == ["LM Conditional RE"]
    np.testing.assert_allclose(
        ours.bsk["Statistic"], ref.bsk["Statistic"], rtol=BSK_RTOL
    )
    np.testing.assert_allclose(ours.bsk["p-value"], ref.bsk["p-value"], atol=1e-12)
    assert "have not been\n         established" in ours.summary
    assert ours.iteration == ref.iteration and ours.w is ncovr["graph"]


@pytest.mark.parametrize(
    "kw",
    [
        {},
        {"vm": True, "name_ds": "NCOVR", "name_w": "queen"},
        {"time_effects": True},
        {"slx_lags": 1},
        {"slx_lags": 1, "time_effects": True},
        {"full_weights": True},
    ],
)
def test_re_parity(P, ncovr, kw):
    """GM_ErrorRE against spreg main as it is (spreg_compat when PR 216 is open)."""
    ours_kw = {}
    if kw.get("full_weights") and not _spreg_tau_fixed(P):
        ours_kw["spreg_compat"] = True
    ref, ours = assert_spreg_parity(
        P.GM_ErrorRE,
        PG.GM_ErrorRE,
        (ncovr["y"], ncovr["x"], ncovr["w"]),
        kw,
        our_args=(ncovr["y"], ncovr["x"], ncovr["graph"]),
        our_kwargs=ours_kw,
        tol=RE_TOL,
        skip=SKIP,
    )
    _check_re(ref, ours)
    assert ours.name_x[-3:] == ["lambda", " sigma2_v", "sigma2_1"]
    assert ours.lam == ours.betas[-3, 0] and ours.vm.shape == (ours.k, ours.k)


def test_re_full_weights_rebaselined(P, ncovr, monkeypatch):
    """full_weights=True is spreg with PR 216 (its baselines included)."""
    _patch_fixed_tau(monkeypatch, P)
    args = (ncovr["y"], ncovr["x"], ncovr["w"])
    ref, ours = assert_spreg_parity(
        P.GM_ErrorRE,
        PG.GM_ErrorRE,
        args,
        {"full_weights": True},
        our_args=(ncovr["y"], ncovr["x"], ncovr["graph"]),
        tol=RE_TOL,
        skip=SKIP,
    )
    _check_re(ref, ours)
    # spreg PR 216's expected values (spreg/tests/test_panel.py)
    want = [7.613709, 4.340652, 0.981145, 0.448915, 24.18813, 40.364909]
    np.testing.assert_allclose(ours.betas[:4, 0], want[:4], atol=1e-4)
    np.testing.assert_allclose(ours.betas[4:, 0], want[4:], rtol=1e-4)
    np.testing.assert_allclose(
        ours.vm.diagonal(), [0.068669, 0.030833, 0.036947], atol=1e-4
    )
    g = ncovr["graph"]
    compat = PG.GM_ErrorRE(*args[:2], g, full_weights=True, spreg_compat=True)
    assert abs(compat.betas[-3, 0] - ours.betas[-3, 0]) > 1e-3  # PR 216 matters
    # spreg_compat only changes T_W: no effect with the identity weights
    ident = PG.GM_ErrorRE(*args[:2], g, spreg_compat=True)
    np.testing.assert_allclose(
        ident.betas, PG.GM_ErrorRE(*args[:2], g).betas, rtol=1e-12
    )


def test_re_errors(ncovr):
    args = (ncovr["y"], ncovr["x"], ncovr["graph"])
    with pytest.raises(NotImplementedError, match="Regimes"):
        PG.GM_ErrorRE(*args, regimes=ncovr["south"])
    one = PG.GM_ErrorRE  # one period
    with pytest.raises(ValueError, match="two periods"):
        one(ncovr["y"][["HR70"]], ncovr["x"][["RD70", "PS70"]], ncovr["graph"])


# ---------------------------------------------------------------------------
# GM_KKP (spreg.sp_panels, deprecated)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "kw",
    [
        {},
        {"vm": True, "name_y": ["HR70", "HR80", "HR90"], "name_ds": "NCOVR"},
        {"full_weights": True},
    ],
)
def test_kkp_parity(SPP, ncovr, kw):
    """spreg forms Q0 and Q1 as sparse NT x NT matrices: moments to ~1e-16."""
    y, x = ncovr["y"].to_numpy(), ncovr["x"].to_numpy()
    if "name_y" in kw:
        kw = {**kw, "name_x": list(ncovr["x"].columns)}
    ours_kw = {}
    if kw.get("full_weights"):
        ours_kw["spreg_compat"] = not _spreg_kkp_tau_fixed(SPP)
    ref, ours = assert_spreg_parity(
        _quiet_cls(SPP.GM_KKP),
        PG.GM_KKP,
        (y, x, ncovr["w"]),
        kw,
        our_args=(y, x, ncovr["graph"]),
        our_kwargs=ours_kw,
        tol=RE_TOL,
        skip=(*SKIP, "output"),  # the deprecated class has no output table
    )
    _check_re(ref, ours)
    assert ours.n == 789 and ours.t == 3 and "deprecated" in ours.warning


def _quiet_cls(cls):
    """spreg's GM_KKP prints a wide-format note; keep the test output clean."""
    import contextlib
    import io

    def build(*a, **k):
        with contextlib.redirect_stdout(io.StringIO()):
            return _quiet(cls, *a, **k)

    return build


def _spreg_kkp_tau_fixed(SPP) -> bool:
    W = sp.csr_matrix(np.array([[0, 1.0, 0], [0.5, 0, 0.5], [0, 1.0, 0]]))
    t = W.power(2).sum()
    return bool(np.allclose(SPP._get_Tau(W, t), _tau_fixed(W, t), rtol=1e-12))


def test_kkp_full_weights_rebaselined(P, SPP, ncovr, monkeypatch):
    _patch_fixed_tau(monkeypatch, P, SPP)
    y, x = ncovr["y"].to_numpy(), ncovr["x"].to_numpy()
    ref, ours = assert_spreg_parity(
        _quiet_cls(SPP.GM_KKP),
        PG.GM_KKP,
        (y, x, ncovr["w"]),
        {"full_weights": True},
        our_args=(y, x, ncovr["graph"]),
        tol=RE_TOL,
        skip=(*SKIP, "output"),
    )
    _check_re(ref, ours)
    re = PG.GM_ErrorRE(ncovr["y"], ncovr["x"], ncovr["graph"], full_weights=True)
    np.testing.assert_allclose(ours.betas, re.betas, rtol=1e-12)


@pytest.mark.parametrize("repeat", [False, True])
def test_kkp_regimes_parity(SPP, ncovr, repeat):
    """Regimes (N or N T labels) and the Chow test."""
    y, x = ncovr["y"].to_numpy(), ncovr["x"].to_numpy()
    regimes = ncovr["south"] * (3 if repeat else 1)
    kw = {
        "regimes": regimes,
        "vm": True,
        "name_y": list(ncovr["y"].columns),
        "name_x": list(ncovr["x"].columns),
        "name_regimes": "SOUTH",
    }
    ref, ours = assert_spreg_parity(
        _quiet_cls(SPP.GM_KKP),
        PG.GM_KKP,
        (y, x, ncovr["w"]),
        kw,
        our_args=(y, x, ncovr["graph"]),
        tol=RE_TOL,
        skip=(*SKIP, "output", "x", "chow"),
    )
    _check_re(ref, ours)
    np.testing.assert_array_equal(ours.x.toarray(), ref.x.toarray())
    np.testing.assert_allclose(ours.chow.joint, ref.chow.joint, rtol=1e-6)
    np.testing.assert_allclose(ours.chow.regi, ref.chow.regi, rtol=1e-6)
    assert ours.name_x[:2] == ["0_CONSTANT", "0_RD"] and ours.kf == 3


def test_kkp_inputs(ncovr):
    """Long input equals wide; spreg's input errors."""
    y, x, g = ncovr["y"].to_numpy(), ncovr["x"].to_numpy(), ncovr["graph"]
    wide = PG.GM_KKP(y, x, g)
    bigy = y.reshape(-1, 1, order="F")
    bigx = np.column_stack([x[:, 3 * j : 3 * (j + 1)].ravel("F") for j in (0, 1)])
    long = PG.GM_KKP(bigy, bigx, g)
    np.testing.assert_allclose(long.betas, wide.betas, rtol=1e-12)
    assert wide.name_x[:3] == ["CONSTANT", "var_1", "var_2"]
    pandas = PG.GM_KKP(ncovr["y"], ncovr["x"], g)
    assert pandas.name_y == "HR" and pandas.name_x[1:3] == ["RD", "PS"]
    with pytest.raises(ValueError, match="n or n\\*t"):
        PG.GM_KKP(y, x, g, regimes=[0, 1])
    with pytest.raises(ValueError, match="k\\*t elements"):
        PG.GM_KKP(y, x, g, name_x=["a", "b", "c"])


# ---------------------------------------------------------------------------
# BSK_tests with GM_BSK
# ---------------------------------------------------------------------------
def test_bsk_gm_refit(P, ncovr):
    """GM_BSK=True refits the pooled SEM by GM, as spreg."""
    SB = pytest.importorskip("spreg.diagnostics_panel")
    ref_ols = P.PooledOLS(ncovr["y"], ncovr["x"], ncovr["w"], spat_diag=False)
    ref = SB.BSK_tests(ref_ols, ncovr["w"], ["LMC_RE"], GM_BSK=True)
    ols = PooledOLS(ncovr["y"], ncovr["x"], ncovr["graph"], spat_diag=False)
    res = BSK_tests(ols, ncovr["graph"], "LMC_RE", GM_BSK=True, spreg_compat=True)
    np.testing.assert_allclose(res["Statistic"], ref["Statistic"], rtol=BSK_RTOL)
    gm = PG.GM_ErrorPooled(ncovr["y"], ncovr["x"], ncovr["graph"])
    np.testing.assert_allclose(gm.bsk["Statistic"], res["Statistic"], rtol=1e-12)
    # ignored when the model is already the GM pooled SEM
    again = BSK_tests(gm, ncovr["graph"], "LMC_RE", GM_BSK=True)
    np.testing.assert_allclose(again["Statistic"], gm.bsk["Statistic"], rtol=1e-12)


# ---------------------------------------------------------------------------
# weights, devices, scale
# ---------------------------------------------------------------------------
def _re_panel(side, T, lam, seed=0, sigma_mu=1.0):
    """KKP's model: y = 1 + 2 x1 - x2 + u, u = (I - lam W)^-1 (mu_i + e) per period."""
    g = torch.Generator().manual_seed(seed)
    w = RasterWeights(np.ones((side, side), bool), "queen")
    N = w.n
    op = PanelOperator(w, T)
    f64 = dict(generator=g, dtype=torch.float64)
    mu = sigma_mu * torch.randn(1, N, 1, **f64)
    x = torch.randn(T * N, 2, **f64)
    e = torch.randn(T * N, 1, **f64) + mu.expand(T, N, 1).reshape(-1, 1)
    y = 1.0 + x @ torch.tensor([[2.0], [-1.0]], dtype=torch.float64)
    y = y + resolvent(op, lam, e)
    return y.numpy(), x.numpy()


def test_raster_equals_sparse():
    """A RasterWeights panel gives the fit of its SparseWeights matrix."""
    y, x = _re_panel(12, 4, 0.4)
    r = RasterWeights(np.ones((12, 12), bool), "queen")
    s = SparseWeights(r.to_scipy())
    for cls, kw in (
        (PG.GM_ErrorRE, {"full_weights": True}),
        (PG.GM_ErrorPooled, {}),
    ):
        a, b = cls(y, x, r, **kw), cls(y, x, s, **kw)
        # different product kernels: iterative results at 1e-5
        np.testing.assert_allclose(a.betas, b.betas, rtol=1e-5)
        np.testing.assert_allclose(a.vm, b.vm, rtol=1e-5, atol=1e-12)


def test_never_densifies(monkeypatch, quiet_precision):
    """No to_scipy above the dense-trace size (N > 5000), BSK included."""

    def boom(*a, **k):
        raise AssertionError("densified")

    y, x = _re_panel(75, 3, 0.5)
    monkeypatch.setattr(RasterWeights, "to_scipy", boom)
    monkeypatch.setattr(PanelOperator, "to_scipy", boom)
    w = RasterWeights(np.ones((75, 75), bool), "queen")
    re = PG.GM_ErrorRE(y, x, w, full_weights=True)
    np.testing.assert_allclose(re.betas[:3, 0], [1.0, 2.0, -1.0], atol=0.1)
    assert abs(re.lam - 0.5) < 0.05
    pooled = PG.GM_ErrorPooled(y, x, w)
    assert pooled.bsk["Statistic"][0] > 10  # unit effects


@pytest.mark.parametrize("device", ["cpu", *ACCEL])
@pytest.mark.parametrize("model", ["GM_ErrorPooled", "GM_ErrorRE"])
def test_float32_devices(ncovr, device, model, quiet_precision):
    args = (ncovr["y"], ncovr["x"], ncovr["graph"])
    cls = getattr(PG, model)
    ref = cls(*args, slx_lags=1)
    m = cls(*args, slx_lags=1, device=device, dtype=torch.float32)
    assert m.device.type == device and m.dtype == torch.float32
    assert m.u.dtype == np.float64 and m.betas.dtype == np.float64
    np.testing.assert_allclose(m.betas, ref.betas, rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(m.vm, ref.vm, rtol=5e-3, atol=1e-6)


def test_exports():
    assert torchspreg.GM_ErrorRE is PG.GM_ErrorRE
    assert torchspreg.GM_ErrorPooled is PG.GM_ErrorPooled
    assert torchspreg.GM_KKP is PG.GM_KKP


@pytest.mark.slow
@pytest.mark.parametrize("device", ["cpu", *ACCEL])
def test_scale_panel_gm(device, quiet_precision):
    """N = 10^6 raster cells, T = 10 (10^7 rows)."""
    side, T = 1000, 10
    y, x = _re_panel(side, T, 0.5)
    w = RasterWeights(
        np.ones((side, side), bool), "queen", device, device_dtype(device)
    )
    re = PG.GM_ErrorRE(y, x, w, full_weights=True)
    assert re.n == 10**7 and re.device.type == device
    np.testing.assert_allclose(re.betas[:3, 0], [1.0, 2.0, -1.0], atol=0.01)
    assert abs(re.lam - 0.5) < 0.01
    assert abs(re.sig2_v - 1.0) < 0.02 and abs(re.sig2_1 - (T + 1)) < 0.2
    assert np.all(np.isfinite(re.std_err))
    pooled = PG.GM_ErrorPooled(y, x, w)  # with the BSK LMC_RE test
    np.testing.assert_allclose(pooled.betas[:3, 0], [1.0, 2.0, -1.0], atol=0.01)
    assert np.all(np.isfinite(pooled.std_err)) and pooled.device.type == device
    assert pooled.bsk["Statistic"][0] > 10  # the unit effects
