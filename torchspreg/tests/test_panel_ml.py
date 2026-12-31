"""Spatial panel ML (issue #33): ML_LagFE, ML_ErrorFE, ML_ErrorPooled and the
deprecated Panel_FE_Lag / Panel_FE_Error against spreg.panel and
spreg.panel_fe; ML_LagPooled (#286) against the same model on I_T kron W."""

import math
import warnings

import geopandas as gpd
import numpy as np
import pytest
import scipy.sparse as sp
import torch
from _parity import DATA_TOL, ITER_RTOL, LOGLL, assert_spreg_parity
from _utils import ACCEL, ncovr_path
from libpysal.graph import Graph

import torchspreg
import torchspreg.panel_ml as PM  # noqa: N812
from torchspreg import PanelOperator, as_operator, make_logdet

EAST = [9, 10, 11, 12, 13, 23, 24, 25, 33, 34, 36, 37, 42, 44, 45, 50, 51, 54]
#: iterative fits (_parity.DEFAULT_TOL). FE data are demeaned (spreg by a
#: sparse kron(J_T, I_N) product, here by unit means): y and x agree to
#: rounding (DATA_TOL's 1e-14).
FE_TOL = {**DATA_TOL, "y": DATA_TOL["x"]}
#: compared separately: spreg's 'full' multipliers are np.float64, ours float
SKIP = ("sp_multipliers",)
FE_MODELS = ("ML_LagFE", "ML_ErrorFE")


def _quiet(build):
    with warnings.catch_warnings():  # islands, disconnected components
        warnings.simplefilter("ignore")
        return build()


@pytest.fixture
def P():
    """spreg.panel with the ML panel models (spreg >= 1.9.2); else skip."""
    utils = pytest.importorskip("spreg.panel_utils")
    mod = pytest.importorskip("spreg.panel")
    if not (hasattr(utils, "time_inv_check") and hasattr(mod, "ML_LagFE")):
        pytest.skip("this spreg's panel module predates ML_LagFE / time effects")
    return mod


@pytest.fixture
def PFE(P):
    return pytest.importorskip("spreg.panel_fe")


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
    """A T = 4 spatial lag panel on the Columbus queen weights, unit effects."""
    rng = np.random.default_rng(3)
    N, T = 49, 4
    W = sp.csr_array(columbus["w"].sparse)
    mu = rng.normal(size=(N, 1))
    x1 = rng.normal(size=(N, T)) + 0.5 * mu
    x2 = rng.normal(size=(N, T))
    e = 2.0 * x1 - x2 + mu + rng.normal(size=(N, T))
    y = np.linalg.solve(np.eye(N) - 0.4 * W.toarray(), e)
    names = dict(name_y=["Y1", "Y2", "Y3", "Y4"], name_x=[*"AAAA", *"BBBB"])
    return {**columbus, "y": y, "x": np.hstack([x1, x2]), **names}


def _ref_kw(model, kw):
    """spreg's ML_ErrorPooled runs the BSK test by default (issue #34)."""
    return {"nonspat_diag": False, **kw} if model == "ML_ErrorPooled" else kw


def _parity(P, model, data, kw=None, ours_kw=None, skip=(), **names):
    kw = _ref_kw(model, dict(kw or {}, **names))
    tol = FE_TOL if model in FE_MODELS else {}
    ref, ours = assert_spreg_parity(
        getattr(P, model),
        getattr(PM, model),
        (data["y"], data["x"], data["w"]),
        kw,
        our_args=(data["y"], data["x"], data["graph"]),
        our_kwargs=ours_kw,
        tol=tol,
        skip=(*SKIP, *skip),
    )
    if hasattr(ref, "sp_multipliers"):
        assert ours.sp_multipliers.keys() == ref.sp_multipliers.keys()
        for m, a in ref.sp_multipliers.items():
            np.testing.assert_allclose(ours.sp_multipliers[m], a, rtol=ITER_RTOL)
    return ref, ours


def _pooled_skip(model, method):
    # ML_ErrorPooled keeps the weights as passed (a W for spreg, a Graph here);
    # spreg forces method 'LU'
    if model != "ML_ErrorPooled":
        return ()
    return ("w", "method") if method != "lu" else ("w",)


# ---------------------------------------------------------------------------
# parity with spreg.panel
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("method", ["lu", "full"])
@pytest.mark.parametrize("model", ["ML_LagFE", "ML_ErrorFE", "ML_ErrorPooled"])
def test_ncovr_parity(P, ncovr, model, method):
    """spreg's panel tests (NCOVR east); spreg uses LU for every method."""
    _parity(
        P, model, ncovr, {"vm": True}, {"method": method}, _pooled_skip(model, method)
    )


@pytest.mark.parametrize(
    ("model", "kw"),
    [
        ("ML_LagFE", dict(time_effects=True)),
        ("ML_LagFE", dict(slx_lags=1, spat_impacts="all")),
        ("ML_LagFE", dict(slx_lags=1, time_effects=True, spat_impacts="all")),
        ("ML_LagFE", dict(slx_lags=2, slx_vars=[True, False], spat_impacts="full")),
        ("ML_LagFE", dict(spat_impacts=["power", "simple"])),
        ("ML_LagFE", dict(spat_impacts=None)),
        ("ML_ErrorFE", dict(time_effects=True)),
        ("ML_ErrorFE", dict(slx_lags=1, time_effects=True)),
        ("ML_ErrorPooled", dict(time_effects=True)),
        ("ML_ErrorPooled", dict(slx_lags=1)),
    ],
)
def test_ncovr_parity_options(P, ncovr, model, kw):
    _parity(P, model, ncovr, kw, skip=_pooled_skip(model, "lu"))


@pytest.mark.parametrize("model", ["ML_LagFE", "ML_ErrorFE", "ML_ErrorPooled"])
def test_columbus_parity(P, cpanel, model):
    names = dict(name_y=cpanel["name_y"], name_x=cpanel["name_x"], name_ds="col")
    _parity(P, model, cpanel, {"name_w": "queen"}, skip=_pooled_skip(model, "lu"))
    _, ours = _parity(P, model, cpanel, skip=_pooled_skip(model, "lu"), **names)
    assert ours.name_x[:2] == (["CONSTANT", "A"] if "Pooled" in model else ["A", "B"])


@pytest.mark.parametrize("model", ["Panel_FE_Lag", "Panel_FE_Error"])
def test_deprecated_aliases(PFE, ncovr, model):
    """The deprecated classes equal spreg.panel_fe (legacy summary included)."""
    ref, ours = assert_spreg_parity(
        getattr(PFE, model),
        getattr(PM, model),
        (ncovr["y"], ncovr["x"], ncovr["w"]),
        {"vm": True, "name_ds": "NCOVR"},
        our_args=(ncovr["y"], ncovr["x"], ncovr["graph"]),
        tol=FE_TOL,
        skip=("output",),  # the deprecated classes have no output table
    )
    assert "deprecated" in ours.warning
    # the same fit as the current class; logll lower by (NT/2) log(NT)
    new = getattr(PM, "ML_LagFE" if "Lag" in model else "ML_ErrorFE")(
        ncovr["y"], ncovr["x"], ncovr["graph"]
    )
    # Panel_FE_Lag searches (-1, 1), ML_LagFE (-0.99, 0.99): other search paths
    np.testing.assert_allclose(ours.betas, new.betas, rtol=ITER_RTOL)
    n = ours.n
    assert ours.logll == pytest.approx(new.logll - n / 2 * math.log(n), rel=1e-12)


def test_unit_effects(cpanel):
    """mu_i = ybar_i - xbar_i' b (- rho W ybar_i for the lag model)."""
    lag = PM.ML_LagFE(cpanel["y"], cpanel["x"], cpanel["graph"])
    err = PM.ML_ErrorFE(cpanel["y"], cpanel["x"], cpanel["graph"])
    W = sp.csr_array(cpanel["w"].sparse)
    ybar = cpanel["y"].mean(1, keepdims=True)
    xbar = np.column_stack([cpanel["x"][:, :4].mean(1), cpanel["x"][:, 4:].mean(1)])
    want = ybar - xbar @ lag.betas[:-1] - lag.rho * (W @ ybar)
    np.testing.assert_allclose(lag.mu_i, want, atol=1e-12)
    np.testing.assert_allclose(err.mu_i, ybar - xbar @ err.betas[:-1], atol=1e-12)
    assert lag.mu_i is lag.fixed_effects and lag.mu_i.shape == (49, 1)
    assert isinstance(lag.mean_mu_i, float) and isinstance(err.mean_mu_i, np.float64)
    # the DGP: rho = 0.4, beta = (2, -1)
    np.testing.assert_allclose(lag.betas.ravel(), [2.0, -1.0, 0.4], atol=0.25)
    assert isinstance(lag.torch_fit, torchspreg.MLFit)


# ---------------------------------------------------------------------------
# pooled spatial lag (#286): not in spreg.panel
# ---------------------------------------------------------------------------
def _stacked(panel, T=4):
    """Long y and x (without a constant) and the sparse I_T kron W."""
    y = np.asarray(panel["y"]).reshape(-1, 1, order="F")
    x = np.asarray(panel["x"])
    X = np.column_stack([x[:, i : i + T].ravel("F") for i in range(0, x.shape[1], T)])
    return y, X, PanelOperator(as_operator(panel["graph"]), T).to_scipy()


def _assert_same_lag_fit(m, ref):
    np.testing.assert_allclose(m.betas, ref.betas, rtol=ITER_RTOL)
    atol = 1e-8 * np.abs(ref.vm).max()
    np.testing.assert_allclose(m.vm, ref.vm, rtol=ITER_RTOL, atol=atol)
    np.testing.assert_allclose(m.u, ref.u, rtol=ITER_RTOL, atol=1e-6)
    np.testing.assert_allclose(m.predy_e, ref.predy_e, rtol=ITER_RTOL)
    np.testing.assert_allclose(m.e_pred, m.y - m.predy_e, atol=1e-12)
    # the inverse of the information matrix without sigma^2
    info = np.linalg.inv(m.vm1)
    np.testing.assert_allclose(m.varb, np.linalg.inv(info[:-1, :-1]), rtol=1e-6)
    assert m.sig2.item() == pytest.approx(ref.sig2, rel=ITER_RTOL)
    for name in ("logll", "aic", "schwarz"):
        assert getattr(m, name) == pytest.approx(getattr(ref, name), rel=LOGLL[0])
    assert (m.pr2, m.pr2_e) == pytest.approx((ref.pr2, ref.pr2_e), rel=ITER_RTOL)
    assert (m.n, m.k) == (ref.n, ref.k)


@pytest.mark.parametrize("data", ["ncovr", "cpanel"])
def test_pooled_lag_equals_spreg_on_the_stacked_weights(request, data):
    """spreg.ML_Lag with the NT x NT weights is the same model."""
    spreg = pytest.importorskip("spreg")
    from libpysal.weights import WSP

    panel = request.getfixturevalue(data)
    y, X, big = _stacked(panel, T=panel["y"].shape[1])
    w = _quiet(lambda: WSP(sp.csr_matrix(big)).to_W())  # spreg: not a csr_array
    ref = _quiet(lambda: spreg.ML_Lag(y, X, w, method="LU", spat_impacts="simple"))
    m = PM.ML_LagPooled(panel["y"], panel["x"], panel["graph"])
    _assert_same_lag_fit(m, ref)
    np.testing.assert_allclose(
        m.sp_multipliers["simple"], ref.sp_multipliers["simple"], rtol=ITER_RTOL
    )


@pytest.mark.parametrize("time_effects", [False, True])
@pytest.mark.parametrize("slx_vars", [None, "all", [False, True]])
def test_pooled_lag_equals_ml_lag(cpanel, slx_vars, time_effects):
    """Spatial lags of x and time dummies: ML_Lag with the columns built here."""
    y, X, big = _stacked(cpanel)
    kw = dict(slx_lags=2, slx_vars=slx_vars) if slx_vars else {}
    m = PM.ML_LagPooled(
        cpanel["y"], cpanel["x"], cpanel["graph"], time_effects=time_effects,
        spat_impacts="full", **kw
    )  # fmt: skip
    keep = [] if not slx_vars else [0, 1] if slx_vars == "all" else [1]
    lags = [big @ X[:, keep], big @ (big @ X[:, keep])] if keep else []
    dummies = np.repeat(np.eye(4)[:, 1:], 49, axis=0) if time_effects else X[:, :0]
    cols = np.column_stack([X, dummies, *lags])
    ref = torchspreg.ML_Lag(y, cols, big, method="lu", spat_impacts=None)
    # the order of the columns is the panel facade's: match them by coefficient
    at = [np.flatnonzero(np.isclose(ref.betas[:, 0], b, rtol=1e-5)) for b in m.betas]
    assert [len(i) for i in at] == [1] * m.k == [1] * ref.k
    at = np.concatenate(at)
    np.testing.assert_allclose(
        m.vm, ref.vm[np.ix_(at, at)], rtol=1e-5, atol=1e-8 * np.abs(ref.vm).max()
    )
    assert m.logll == pytest.approx(ref.logll, rel=LOGLL[0])
    # impacts of x: dense (I - rho W)^-1 (beta + W theta_1 + W^2 theta_2)
    W = cpanel["w"].sparse.toarray()
    S = np.linalg.inv(np.eye(49) - m.rho * W)
    names, b = list(m.output["var_names"]), m.betas[:, 0]
    imp = m.impacts["full"]
    for name in ("var_1", "var_2"):
        P = b[names.index(name)] * np.eye(49)
        for j, lag in enumerate((f"W_{name}", f"W2_{name}")):
            if lag in names:
                P = P + b[names.index(lag)] * np.linalg.matrix_power(W, j + 1)
        total = imp.total[imp.names.index(name)]
        assert total == pytest.approx((S @ P).sum() / 49, rel=1e-8)


def test_pooled_lag_summary_and_names(cpanel):
    kw = dict(name_y=cpanel["name_y"], name_x=cpanel["name_x"], name_ds="col")
    m = PM.ML_LagPooled(cpanel["y"], cpanel["x"], cpanel["graph"], vm=True, **kw)
    assert m.name_x == ["CONSTANT", "A", "B", "W_Y"]
    assert m.impacts["simple"].names == ["A", "B"]
    assert m.t == 4 and m.n == 196 and m.rho == m.betas[-1, 0]
    assert isinstance(m.torch_fit, torchspreg.MLFit)
    np.testing.assert_allclose(m.u, m.y - m.predy, atol=1e-12)
    for part in (
        "ML POOLED SPATIAL LAG MODEL (SAR)",
        "Spatial Pseudo R-squared",
        "SPATIAL LAG MODEL IMPACTS",
        "COEFFICIENTS VARIANCE MATRIX",
    ):
        assert part in m.summary
    plain = PM.ML_LagPooled(
        cpanel["y"], cpanel["x"], cpanel["graph"], time_effects=True, spat_impacts=None
    )
    assert "WITH TIME EFFECTS" in plain.title and "IMPACTS" not in plain.summary
    with pytest.raises(ValueError, match="unsupported method"):
        PM.ML_LagPooled(cpanel["y"], cpanel["x"], cpanel["graph"], method="eig")


def test_pooled_lag_passes_its_options_on(cpanel):
    args = (cpanel["y"], cpanel["x"], cpanel["graph"])
    m = PM.ML_LagPooled(
        *args,
        name_ds="data",
        name_w="weights",
        epsilon=1e-3,
        vm_traces="stochastic",
        impacts_kw={"draws": 20},
    )
    head = m.summary.splitlines()
    assert "Data set            :        data" in head
    assert "Weights matrix      :     weights" in head
    assert m.epsilon == 1e-3 and m.torch_fit.traces.how == "stochastic"
    ref = PM.ML_LagPooled(*args)
    assert m.torch_fit.nfev < ref.torch_fit.nfev
    assert set(m.impacts["simple"].se) == {"direct", "indirect", "total"}
    latex = _quiet(lambda: PM.ML_LagPooled(*args, latex=True)).summary
    assert "tabular" in latex and "tabular" not in ref.summary


def test_pooled_lag_searches_the_whole_interval():
    """rho = 0.97: beyond a narrower search interval."""
    op = torchspreg.RasterWeights(np.ones((15, 15), bool), "rook")
    rng = np.random.default_rng(0)
    x = rng.normal(size=(4 * op.n, 1))
    e = torch.from_numpy(1 + 2 * x + rng.normal(size=x.shape))
    y = torchspreg.resolvent(PanelOperator(op, 4), 0.97, e).numpy()
    m = PM.ML_LagPooled(y, x, op, spat_impacts=None)
    assert abs(m.rho - 0.97) < 4 * m.std_err[-1] < 0.03


def test_pooled_lag_recovers_simulated_values():
    """No unit effects: estimates within 3.5 standard errors of the truth."""
    op = torchspreg.RasterWeights(np.ones((30, 30), bool), "queen")
    rng = np.random.default_rng(0)
    x = rng.normal(size=(5 * op.n, 2))
    e = torch.from_numpy(1 + x @ [[2.0], [-1.0]] + rng.normal(size=(5 * op.n, 1)))
    y = torchspreg.resolvent(PanelOperator(op, 5), 0.6, e).numpy()
    m = PM.ML_LagPooled(y, x, op, method="cheb")
    z = (m.betas.ravel() - [1.0, 2.0, -1.0, 0.6]) / m.std_err
    assert np.abs(z).max() < 3.5


# ---------------------------------------------------------------------------
# log-determinant methods and the torch core
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "model", ["ML_LagFE", "ML_ErrorFE", "ML_ErrorPooled", "ML_LagPooled"]
)
def test_methods_agree(ncovr, model, quiet_precision):
    """'ord' is exact; 'cheb' and 'mc' (exact moments) to truncation."""
    args = (ncovr["y"], ncovr["x"], ncovr["graph"])
    cls = getattr(PM, model)
    ref = cls(*args, method="lu")
    ords = cls(*args, method="ord")
    np.testing.assert_allclose(ords.betas, ref.betas, rtol=ITER_RTOL)
    np.testing.assert_allclose(ords.vm, ref.vm, rtol=ITER_RTOL)
    assert ords.logll == pytest.approx(ref.logll, rel=LOGLL[0])
    for method in ("cheb", "mc"):
        m = cls(*args, method=method, probes="exact", order=200)
        np.testing.assert_allclose(m.betas, ref.betas, rtol=1e-4, atol=1e-6)
        np.testing.assert_allclose(m.std_err, ref.std_err, rtol=1e-3)
        assert m.logll == pytest.approx(ref.logll, rel=1e-6)


def test_panel_logdet(columbus):
    op = as_operator(columbus["graph"])
    inner = make_logdet(op, "full")
    ld = PM.PanelLogDet(inner, 3)
    assert ld.n == 3 * 49 and ld.method == "full" and ld.exact
    assert ld.value(0.3) == pytest.approx(3 * inner.value(0.3), rel=1e-14)
    # exact against the NT x NT matrix
    big = PanelOperator(op, 3).to_scipy().toarray()
    want = np.linalg.slogdet(np.eye(147) - 0.3 * big)[1]
    assert ld.value(0.3) == pytest.approx(want, rel=1e-12)
    t1, t2 = ld.traces(0.3)
    i1, i2 = inner.traces(0.3)
    assert (t1, t2) == pytest.approx((3 * i1, 3 * i2), rel=1e-12)
    assert ld.error_bound(0.3) == 0.0 and "T=3" in repr(ld)
    cheb = PM.PanelLogDet(make_logdet(op, "cheb", order=30), 3)
    assert cheb.error_bound(0.5) == pytest.approx(
        3 * cheb.inner.error_bound(0.5), rel=1e-12
    )


def test_panel_core_matches_stacked(columbus):
    """PanelSpatialLag/Error equal SpatialLag/Error on I_T kron W."""
    rng = np.random.default_rng(0)
    T, N = 3, 49
    big = PanelOperator(columbus["graph"], T).to_scipy()
    X = np.column_stack([np.ones(N * T), rng.normal(size=(N * T, 2))])
    y = X @ [1.0, 2.0, -1.0] + rng.normal(size=N * T)
    for ours_cls, ref_cls in [
        (PM.PanelSpatialLag, torchspreg.SpatialLag),
        (PM.PanelSpatialError, torchspreg.SpatialError),
    ]:
        a = ours_cls(columbus["graph"], T, method="full").fit(y, X)
        b = ref_cls(big, method="lu").fit(y, X)
        np.testing.assert_allclose(a.betas, b.betas, rtol=ITER_RTOL)
        vm_atol = 1e-8 * np.abs(b.vm).max()
        np.testing.assert_allclose(a.vm, b.vm, rtol=ITER_RTOL, atol=vm_atol)
        assert a.logll == pytest.approx(b.logll, rel=LOGLL[0])
    m = PM.PanelSpatialLag(PanelOperator(columbus["graph"], T))
    assert m.T == T and m.method == "ord" and m.tr3 == "exact"
    assert PM.PanelSpatialLag(columbus["graph"], T, tr3="symmetrized").tr3 == (
        "symmetrized"
    )
    with pytest.raises(ValueError, match="T = 2"):
        PM.PanelSpatialLag(PanelOperator(columbus["graph"], T), 2)
    with pytest.raises(ValueError, match="T is required"):
        PM.PanelSpatialError(columbus["graph"])


def test_errors(cpanel):
    y, x, g = cpanel["y"], cpanel["x"], cpanel["graph"]
    with pytest.raises(ValueError, match="unsupported method"):
        PM.ML_LagFE(y, x, g, method="eig")
    region = np.repeat(np.arange(49.0)[:, None] % 3, 4, axis=1)  # time-invariant
    for cls in (PM.ML_LagFE, PM.ML_ErrorFE, PM.Panel_FE_Lag):
        with pytest.raises(ValueError, match="Time-invariant variables detected: R"):
            cls(y, np.hstack([x, region]), g, name_x=[*cpanel["name_x"], *"RRRR"])


def test_long_format(cpanel):
    wide = PM.ML_LagFE(cpanel["y"], cpanel["x"], cpanel["graph"])
    bigy = cpanel["y"].reshape(-1, 1, order="F")
    bigx = np.column_stack(
        [cpanel["x"][:, j * 4 : (j + 1) * 4].ravel("F") for j in (0, 1)]
    )
    long = PM.ML_LagFE(bigy, bigx, cpanel["graph"])
    np.testing.assert_allclose(long.betas, wide.betas, rtol=1e-12)
    assert "long format" in long.warning


# ---------------------------------------------------------------------------
# devices
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("device", ["cpu", *ACCEL])
@pytest.mark.parametrize(
    "model", ["ML_LagFE", "ML_ErrorFE", "ML_ErrorPooled", "ML_LagPooled"]
)
def test_float32_devices(cpanel, model, device, quiet_precision):
    args = (cpanel["y"], cpanel["x"], cpanel["graph"])
    cls = getattr(PM, model)
    ref = cls(*args, slx_lags=1)
    m = cls(*args, slx_lags=1, device=device, dtype=torch.float32)
    assert m.device.type == device and m.dtype == torch.float32
    assert m.u.dtype == np.float64 and m.betas.dtype == np.float64
    np.testing.assert_allclose(m.betas, ref.betas, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(m.vm, ref.vm, rtol=1e-3, atol=1e-6)
