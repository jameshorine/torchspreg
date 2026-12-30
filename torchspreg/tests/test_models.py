"""Torch-native core: likelihood consistency, devices, and recovery at scale."""

import numpy as np
import pytest
import torch
from _utils import ACCEL, DEVICES

from torchspreg import (
    ML_Error,
    ML_Lag,
    RasterWeights,
    SpatialError,
    SpatialLag,
    as_operator,
    info_traces,
    resolvent,
)


def _X(columbus):
    return np.column_stack([np.ones(49), columbus["x"]])


@pytest.mark.parametrize("cls", [SpatialLag, SpatialError])
def test_loglik_at_mle_and_score(columbus, cls):
    X = _X(columbus)
    model = cls(columbus["graph"], method="full", epsilon=1e-10)
    fit = model.fit(columbus["gdf"]["HOVAL"], X)
    k = X.shape[1]
    beta = torch.tensor(fit.betas[:k, 0], dtype=torch.float64, requires_grad=True)
    sp_ = torch.tensor(fit.spatial, dtype=torch.float64, requires_grad=True)
    s2 = torch.tensor(fit.sig2, dtype=torch.float64, requires_grad=True)
    ll = model.log_likelihood(columbus["y"], X, beta, sp_, s2)
    assert float(ll.detach()) == pytest.approx(fit.logll, rel=1e-10)
    g = torch.autograd.grad(ll, (beta, sp_, s2))
    assert all(float(gi.abs().max()) < 1e-4 for gi in g)


def test_observed_hessian_close_to_information(columbus):
    X = _X(columbus)
    model = SpatialLag(columbus["graph"], method="full", epsilon=1e-10)
    fit = model.fit(columbus["y"], X)
    theta0 = torch.tensor([*fit.betas[:, 0], fit.sig2], dtype=torch.float64)

    def negll(theta):
        return -model.log_likelihood(columbus["y"], X, theta[:3], theta[3], theta[4])

    H = torch.autograd.functional.hessian(negll, theta0).numpy()
    se_obs = np.sqrt(np.diag(np.linalg.inv(H))[:4])
    np.testing.assert_allclose(se_obs, fit.std_err, rtol=0.15)


def test_fit_result_fields(columbus):
    fit = SpatialLag(columbus["w"], method="ord").fit(columbus["y"], _X(columbus))
    assert fit.model == "lag" and fit.method == "ord" and fit.n == 49
    assert (
        fit.betas.shape == (4, 1) and fit.vm.shape == (4, 4) and fit.vm1.shape == (5, 5)
    )
    assert set(fit.extra) == {"predy_e", "e_pred"}
    assert fit.logdet_error_bound == 0.0 and fit.nfev > 0
    np.testing.assert_allclose(fit.predy + fit.u, columbus["y"])
    fit_e = SpatialError(columbus["w"], method="ord").fit(columbus["y"], _X(columbus))
    assert fit_e.vm1.shape == (2, 2) and set(fit_e.extra) == {"e_filtered"}


def test_input_validation(columbus):
    model = SpatialLag(columbus["w"], method="full")
    with pytest.raises(ValueError, match="rows"):
        model.fit(columbus["y"][:10], _X(columbus)[:10])
    with pytest.raises(ValueError, match="single column"):
        model.fit(np.ones((49, 2)), _X(columbus))
    bad = columbus["y"].copy()
    bad[0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        model.fit(bad, _X(columbus))


@pytest.mark.parametrize("device", ACCEL)
@pytest.mark.parametrize("cls", [SpatialLag, SpatialError])
def test_float32_accelerator_matches_cpu(columbus, device, cls):
    X = _X(columbus)
    cpu = cls(columbus["w"], method="full").fit(columbus["y"], X)
    acc = cls(columbus["w"], method="full", device=device, dtype=torch.float32).fit(
        columbus["y"], X
    )
    se = cpu.std_err
    assert np.all(np.abs(acc.betas[:, 0] - cpu.betas[:, 0]) < 1e-3 * se)
    assert acc.logll == pytest.approx(cpu.logll, rel=1e-6)
    np.testing.assert_allclose(acc.std_err, se, rtol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("n", [100_000, 100_003])  # whole blocks; a tail block
def test_float32_gram_accuracy(device, n):
    # #167: MPS's float32 matmul over 10^5 rows had relative errors of 1.6e-5;
    # summing row blocks in float64 keeps every device near CPU's 3e-7
    from torchspreg.models import _gram

    g = torch.Generator().manual_seed(0)
    Z = (torch.randn(n, 66, generator=g, dtype=torch.float64) + 1.0).float()
    ref = (Z.double().T @ Z.double()).numpy()
    scale = np.sqrt(np.outer(np.diag(ref), np.diag(ref)))
    assert np.max(np.abs(_gram(Z.to(device)) - ref) / scale) < 2e-6


@pytest.mark.parametrize("device", ACCEL)
def test_float32_error_model_many_regressors(device):
    # #167: at k = 32 the error model's lambda on MPS was 0.32 SE off float64
    side, k = 316, 32
    rng = np.random.default_rng(0)
    op = RasterWeights(np.ones((side, side), dtype=bool), contiguity="rook")
    X = np.column_stack([np.ones(op.n), rng.standard_normal((op.n, k))])
    beta = np.resize([2.0, -1.0], k + 1)
    eps = torch.from_numpy(rng.standard_normal(op.n))
    y = (torch.from_numpy(X @ beta) + resolvent(op, 0.7, eps)).numpy()
    cpu = SpatialError(op, method="cheb").fit(y, X)
    acc = SpatialError(op, method="cheb", device=device, dtype=torch.float32).fit(y, X)
    se = cpu.std_err
    assert abs(acc.spatial - cpu.spatial) < 0.05 * se[-1]
    assert np.all(np.abs(acc.betas[:, 0] - cpu.betas[:, 0]) < 0.05 * se)


def test_mps_default_dtype_warns():
    from _utils import HAS_MPS

    from torchspreg import PrecisionWarning

    if not HAS_MPS:
        pytest.skip("no MPS")
    with pytest.warns(PrecisionWarning):
        op = as_operator(np.array([[0, 1.0], [1.0, 0]]), device="mps")
    assert op.dtype == torch.float32
    with pytest.raises(TypeError, match="float64"):
        as_operator(np.array([[0, 1.0], [1.0, 0]]), device="mps", dtype=torch.float64)


def _raster_dgp(shape, rho, model, seed=0):
    rng = np.random.default_rng(seed)
    mask = rng.random(shape) > 0.05
    op = RasterWeights(mask, contiguity="rook")
    n = op.n
    X = np.column_stack([np.ones(n), rng.standard_normal((n, 2))])
    beta = np.array([1.0, 2.0, -1.0])
    eps = torch.from_numpy(rng.standard_normal(n))
    xb = torch.from_numpy(X @ beta)
    lag = model == "lag"
    y = resolvent(op, rho, xb + eps) if lag else xb + resolvent(op, rho, eps)
    return op, X, y.numpy(), beta


@pytest.mark.parametrize("model", ["lag", "error"])
@pytest.mark.parametrize("rho", [0.3, 0.8])
def test_raster_recovery_cheb_vs_lu(model, rho):
    op, X, y, beta = _raster_dgp((120, 150), rho, model)
    cls = SpatialLag if model == "lag" else SpatialError
    cheb = cls(op, method="cheb", probes=32).fit(y, X)
    lu = cls(op, method="lu").fit(y, X)
    se = lu.std_err
    # the stochastic log-determinant moves the estimate by a tiny fraction of an SE
    assert abs(cheb.spatial - lu.spatial) < 0.05 * se[-1]
    assert np.all(np.abs(cheb.betas[:, 0] - lu.betas[:, 0]) < 0.05 * se)
    np.testing.assert_allclose(cheb.std_err, se, rtol=0.02)
    # and both recover the truth
    truth = np.r_[beta, rho]
    assert np.all(np.abs(lu.betas[:, 0] - truth) < 4 * se)
    assert cheb.traces.how == "stochastic" and cheb.logdet_error_bound < 1e-6


@pytest.mark.parametrize("model", ["lag", "error"])
def test_trace_probe_options(model):
    """They reach info_traces, move the standard errors only, and default to
    the values the models always used."""
    op, X, y, _ = _raster_dgp((20, 25), 0.6, model)
    core = SpatialLag if model == "lag" else SpatialError
    facade = ML_Lag if model == "lag" else ML_Error

    def fit(**kw):
        return core(op, method="lu", vm_traces="stochastic", **kw).fit(y, X)

    default = fit()
    for kw in ({}, {"trace_seed": 7}, {"trace_probe_batch": 5}):
        got = fit(**kw)
        want = info_traces(
            op,
            got.spatial,
            how="stochastic",
            seed=kw.get("trace_seed", 1),
            probe_batch=kw.get("trace_probe_batch", 16),
        )
        assert (got.traces.t1, got.traces.t3) == (want.t1, want.t3)
        np.testing.assert_array_equal(got.betas, default.betas)
        assert (got.traces.t3 != default.traces.t3) == bool(kw)
        # the facade passes them on
        m = facade(y[:, None], X[:, 1:], op, method="lu", vm_traces="stochastic", **kw)
        np.testing.assert_allclose(m.std_err, got.std_err, rtol=1e-12)


def test_trace_seeds_average_out():
    """Over seeds the stochastic trace varies around the exact one."""
    op, X, y, _ = _raster_dgp((20, 25), 0.6, "error")
    exact = SpatialError(op, method="lu", vm_traces="dense").fit(y, X).traces.t3
    t3 = np.array(
        [
            SpatialError(op, method="lu", vm_traces="stochastic", trace_seed=s)
            .fit(y, X)
            .traces.t3
            for s in range(40)
        ]
    )
    assert len(set(t3)) == 40
    assert abs(t3.mean() - exact) < 4 * t3.std(ddof=1) / np.sqrt(40)
