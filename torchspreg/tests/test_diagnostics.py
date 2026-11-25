import os

import numpy as np
import pytest
import spreg
import spreg.diagnostics as SD  # noqa: N812
import torch
from _utils import ACCEL

from torchspreg import datasets
from torchspreg import diagnostics as D  # noqa: N812
from torchspreg.models import SpatialError, SpatialLag

RTOL = 1e-8
# spreg.diagnostics.condition_index (also run by spreg.OLS) takes the max of
# complex eigenvalues
pytestmark = pytest.mark.filterwarnings(
    "ignore:Casting complex values:numpy.exceptions.ComplexWarning:spreg"
)


@pytest.fixture(params=["columbus", "baltim"])
def data(request):
    return request.getfixturevalue(request.param)


def _ols(data):
    reg = spreg.OLS(data["y"], data["x"])
    return reg, reg.x, reg.u


def _close(a, b, rtol=RTOL):
    np.testing.assert_allclose(np.asarray(a, float), np.asarray(b, float), rtol=rtol)


def _same_dict(ours, ref, rtol=RTOL):
    assert ours.keys() == ref.keys()
    for key in ref:
        _close(ours[key], ref[key], rtol)


# ---------------------------------------------------------------- issue #16


def test_fit_statistics_match_spreg(data):
    reg, X, _ = _ols(data)
    n, k = X.shape
    G = D.gram(X, data["y"])
    for df in (0, 1, 2):
        _close(D.f_stat(G, n, df), SD.f_stat(reg, df))
    rss = D.nested_rss(G)
    utu, ss_tot = rss[-1], rss[1]
    _close(rss[0], (data["y"] ** 2).sum())
    _close(utu, reg.utu)
    betas = np.linalg.solve(G[:k, :k], G[:k, k])
    vm = utu / (n - k) * np.linalg.inv(G[:k, :k])
    _close(D.se_betas(vm), SD.se_betas(reg))
    _close(D.t_stat(betas, vm, n, k), SD.t_stat(reg))
    r2 = D.r2(utu, ss_tot)
    _close(r2, SD.r2(reg))
    _close(D.ar2(r2, n, k), SD.ar2(reg))
    logll = D.log_likelihood(utu, n)
    _close(logll, reg.logll)
    _close(D.akaike(logll, k), reg.aic)
    _close(D.schwarz(logll, k, n), reg.schwarz)


def test_f_stat_rejects_bad_df(columbus):
    G = D.gram(np.column_stack([np.ones(49), columbus["x"]]), columbus["y"])
    with pytest.raises(ValueError, match="df"):
        D.f_stat(G, 49, df=4)


def test_t_stat_variants(columbus):
    gdf = columbus["gdf"]
    y, x, yd, q = (
        gdf[[c]].to_numpy(float) for c in ("CRIME", "INC", "HOVAL", "DISCBD")
    )
    reg = spreg.TSLS(y, x, yd, q)
    for z in (False, True):
        ours = D.t_stat(reg.betas, reg.vm, reg.n, reg.k, z_stat=z, all_betas=True)
        _close(ours, spreg.t_stat(reg, z_stat=z))
    # the ML first-len(vm) variant
    lag = spreg.ML_Lag(columbus["y"], columbus["x"], columbus["w"])
    _close(D.t_stat(lag.betas, lag.vm, z_stat=True), SD.t_stat(lag, z_stat=True))
    with pytest.raises(ValueError, match="betas"):
        D.t_stat(lag.betas, lag.vm[:-1, :-1], z_stat=True, all_betas=True)
    with pytest.raises(ValueError, match="n and k"):
        D.t_stat(lag.betas, lag.vm)


@pytest.mark.parametrize("ml", [spreg.ML_Lag, spreg.ML_Error])
def test_likratiotest_and_ml_criteria_match_spreg(data, ml):
    ols, *_ = _ols(data)
    reg = ml(data["y"], data["x"], data["w"], method="full")
    ours = D.likratiotest(ols.logll, reg.logll, ols.k, reg.k)
    ref = SD.likratiotest(ols, reg)
    assert ours["df"] == ref["df"] == 1
    _same_dict(ours, ref)
    # spreg's k: ML_Lag counts rho, ML_Error does not count lambda
    _close(D.akaike(reg.logll, reg.k), reg.aic)
    _close(D.schwarz(reg.logll, reg.k, reg.n), reg.schwarz)
    # the order of the models does not matter (the statistic is made positive)
    assert D.likratiotest(reg.logll, ols.logll, ols.k, reg.k)["likr"] == ours["likr"]


def test_likratiotest_interval():
    out = D.likratiotest(-100.0, -90.0, 3, 4, logll_sd=1.0, level=0.95)
    lo, hi = out["interval"]
    np.testing.assert_allclose([lo, hi], 20.0 + np.array([-1, 1]) * 1.959964 * 2, 1e-6)
    assert out["p-value interval"][0] <= out["p-value"] <= out["p-value interval"][1]
    # an interval that crosses zero folds onto [0, max |LR|]
    out = D.likratiotest(-100.0, -99.5, 3, 4, logll_sd=(1.0, 1.0), logll_bound=0.1)
    half = 1.959964 * 2 * np.sqrt(2) + 0.2  # bound of logll1
    np.testing.assert_allclose(out["interval"], (0.0, 1.0 + half), rtol=1e-6)
    out = D.likratiotest(-90.0, -100.0, 3, 4, logll_sd=1.0)
    assert out["interval"][0] > 0 and out["likr"] == 20.0


@pytest.mark.skipif(
    not (
        os.environ.get("TORCHSPREG_NETWORK")
        or any((datasets._data_home(None) / s[2]).is_file() for s in datasets.SOURCES)
    ),
    reason="needs the California data; set TORCHSPREG_NETWORK=1 to download",
)
@pytest.mark.parametrize("model", [SpatialLag, SpatialError])
def test_mc_lr_interval_contains_exact_lr_on_california(model):
    data = datasets.california_housing()
    y, X = data.y, data.X
    n = len(y)
    ll0 = D.log_likelihood(D.nested_rss(D.gram(X, y))[-1], n)
    exact = model(data.w, method="lu").fit(y, X)
    lr_exact = D.likratiotest(ll0, exact.logll, 9, 10)["likr"]
    mc = model(data.w, method="mc")
    fit = mc.fit(y, X)
    sd = mc.logdet.stochastic_sd(fit.spatial)
    assert sd > 0
    out = D.likratiotest(ll0, fit.logll, 9, 10, sd, fit.logdet_error_bound)
    assert out["likr"] != lr_exact
    assert out["interval"][0] <= lr_exact <= out["interval"][1]


@pytest.mark.parametrize("model", [SpatialLag, SpatialError])
def test_z_interval_from_stochastic_traces_contains_dense(columbus, model):
    X = np.column_stack([np.ones(49), columbus["x"]])
    dense = model(columbus["w"], method="full", vm_traces="dense").fit(columbus["y"], X)
    st = model(columbus["w"], method="full", vm_traces="stochastic")
    fit = st.fit(columbus["y"], X)
    se = D.vm_trace_se(fit)
    assert fit.traces.t3_se > 0 and se[-1] > 0
    if model is SpatialError:  # the betas' variance does not involve the traces
        assert not se[:-1].any()
    for (z, _, (lo, hi)), (z0, _) in zip(
        D.t_stat(fit.betas, fit.vm, z_stat=True, var_se=se),
        D.t_stat(dense.betas, dense.vm, z_stat=True),
        strict=True,
    ):
        assert lo <= z <= hi and lo <= z0 <= hi


# ---------------------------------------------------------------- issue #17


def test_specification_tests_match_spreg(data):
    reg, X, u = _ols(data)
    _same_dict(D.jarque_bera(u), SD.jarque_bera(reg))
    _same_dict(D.breusch_pagan(u, X), SD.breusch_pagan(reg))
    _same_dict(D.koenker_bassett(u, X), SD.koenker_bassett(reg))
    _same_dict(D.white(u, X), SD.white(reg))
    _close(D.condition_index(D.gram(X)), SD.condition_index(reg))
    ours, ref = D.vif(X), SD.vif(reg)
    assert ours[0] is ref[0] is None  # MISSINGVALUE for the constant
    _close(ours[1:], ref[1:])
    assert D.constant_check(X) and not D.constant_check(X[:, 1:])


def test_custom_z_equals_direct_regression(baltim):
    reg, X, u = _ols(baltim)
    u = u[:, 0]
    n = len(u)
    z = np.column_stack([np.ones(n), X[:, 1], X[:, 2] ** 2])
    e = u**2
    fitted = z @ np.linalg.lstsq(z, e, rcond=None)[0]
    # Koenker-Bassett: n R^2 of u^2 on z
    nr2 = n * (1 - ((e - fitted) ** 2).sum() / ((e - e.mean()) ** 2).sum())
    kb = D.koenker_bassett(u, X, z=z)
    assert kb["df"] == 2
    _close(kb["kb"], nr2)
    # Breusch-Pagan: half the explained sum of squares of u^2 / sigma^2 - 1
    g = e / e.mean() - 1
    gfit = z @ np.linalg.lstsq(z, g, rcond=None)[0]
    _close(D.breusch_pagan(u, X, z=z)["bp"], 0.5 * (gfit**2).sum())
    # z = X * X reproduces the default
    _same_dict(D.breusch_pagan(u, X, z=X * X), D.breusch_pagan(u, X))
    # exact duplicate columns of z are dropped, as spreg does
    _same_dict(D.koenker_bassett(u, X, z=np.column_stack([z, z[:, 1]])), kb)


def test_white_multicollinear(columbus):
    rng = np.random.default_rng(0)
    x = np.column_stack(
        [columbus["x"], columbus["x"][:, 0] + 1e-3 * rng.normal(size=49)]
    )
    reg = spreg.OLS(columbus["y"], x)
    assert SD.condition_index(reg) > 30
    assert (
        D.white(reg.u, reg.x)
        == SD.white(reg)
        == ("Not computed due to multicollinearity.")
    )


def test_streaming_in_small_blocks(monkeypatch):
    # a dummy (d * d == d), and a column equal to another in the first block only
    rng = np.random.default_rng(3)
    n = 300
    x1 = rng.normal(size=n)
    d = (rng.random(n) > 0.5).astype(float)
    x3 = np.where(np.arange(n) < 40, x1, rng.normal(size=n))
    y = (1 + x1 + d + rng.normal(size=n) * (1 + d))[:, None]
    reg = spreg.OLS(y, np.column_stack([x1, d, x3]))
    X, u = reg.x, reg.u
    monkeypatch.setattr(D, "_CHUNK", 600)  # blocks of a few dozen rows
    _same_dict(D.white(u, X), SD.white(reg))
    _same_dict(D.breusch_pagan(u, X), SD.breusch_pagan(reg))
    _same_dict(D.koenker_bassett(u, X), SD.koenker_bassett(reg))
    _same_dict(D.jarque_bera(u), SD.jarque_bera(reg))
    _close(D.vif(X)[1:], SD.vif(reg)[1:])
    _close(D.gram(X, y), np.column_stack([X, y]).T @ np.column_stack([X, y]))


@pytest.mark.parametrize("device", ACCEL)
def test_accelerator_float32(baltim, device):
    reg, X, u = _ols(baltim)
    Xt = torch.from_numpy(X).float().to(device)
    ut = torch.from_numpy(u).float().to(device)
    _same_dict(D.jarque_bera(ut), SD.jarque_bera(reg), 1e-5)
    _same_dict(D.breusch_pagan(ut, Xt), SD.breusch_pagan(reg), 1e-4)
    _same_dict(D.koenker_bassett(ut, Xt), SD.koenker_bassett(reg), 1e-4)
    _same_dict(D.white(ut, Xt), SD.white(reg), 1e-4)
    _close(D.vif(Xt)[1:], SD.vif(reg)[1:], 1e-4)
    _close(D.condition_index(D.gram(Xt)), SD.condition_index(reg), 1e-4)


@pytest.mark.slow
@pytest.mark.parametrize("device", ["cpu", *ACCEL])
def test_scale(device):
    # n = 10^7, k = 10: the White products (55 columns) are never materialized
    dtype = torch.float64 if device == "cpu" else torch.float32
    n, k = 10**7, 10
    g = torch.Generator().manual_seed(0)
    X = torch.randn(n, k, generator=g, dtype=torch.float32)
    X[:, 0] = 1.0
    u = torch.randn(n, generator=g, dtype=torch.float32) * (1 + 0.5 * X[:, 1].abs())
    X, u = X.to(dtype).to(device), u.to(dtype).to(device)
    for test, key, df in [
        (D.jarque_bera, "jb", 2),
        (D.breusch_pagan, "bp", k - 1),
        (D.koenker_bassett, "kb", k - 1),
        (D.white, "wh", (k - 1) * (k + 2) // 2),  # x_j, x_i x_j (i <= j, no 1)
    ]:
        out = test(u) if key == "jb" else test(u, X)
        assert out["df"] == df and out[key] > 1e4 and out["pvalue"] < 1e-12
    assert D.condition_index(D.gram(X)) < 1.01
    v = D.vif(X)
    assert v[0] is None
    np.testing.assert_allclose([vj for vj, _ in v[1:]], 1.0, atol=1e-3)


def test_vif_large_means_and_singular_condition_index():
    # VIF from the inverse correlation matrix stays exact when X'X is badly
    # conditioned by large means
    rng = np.random.default_rng(1)
    x = 1e5 + rng.normal(size=(500, 2))
    x[:, 1] += 0.5 * x[:, 0]
    X = np.column_stack([np.ones(500), x])
    ref = np.diag(np.linalg.inv(np.corrcoef(x.T)))
    _close([v for v, _ in D.vif(X)[1:]], ref, 1e-12)
    # an exactly collinear X: infinite condition index, and White declines
    Xs = np.column_stack([X, X[:, 1] + X[:, 2]])
    assert D.condition_index(D.gram(Xs)) > 30
    assert D.white(rng.normal(size=500), Xs).startswith("Not computed")
    # integer tensors are accepted
    Xi = torch.tensor([[1, 2], [1, 5], [1, 3], [1, 9]])
    assert D.vif(Xi)[0] is None and D.constant_check(Xi)
