import numpy as np
import pytest
import torch
from _utils import ACCEL

from torchspreg import (
    ChebLogDet,
    LULogDet,
    RasterWeights,
    as_operator,
    info_traces,
    resolvent,
)


@pytest.fixture
def op(columbus):
    return as_operator(columbus["w"])


@pytest.mark.parametrize("method", ["cheb", "neumann", "direct", "auto"])
@pytest.mark.parametrize("rho", [-0.8, 0.0, 0.5, 0.95])
def test_resolvent(op, method, rho):
    W = op.to_scipy().toarray()
    B = np.random.default_rng(0).standard_normal((op.n, 2))
    ref = np.linalg.solve(np.eye(op.n) - rho * W, B)
    out = resolvent(op, rho, torch.from_numpy(B), method=method).numpy()
    np.testing.assert_allclose(out, ref, rtol=1e-9, atol=1e-9)


def test_resolvent_knn_auto_uses_neumann(baltim):
    op = as_operator(baltim["w"])
    W = op.to_scipy().toarray()
    b = np.random.default_rng(1).standard_normal(op.n)
    out = resolvent(op, 0.6, torch.from_numpy(b)).numpy()
    np.testing.assert_allclose(
        out, np.linalg.solve(np.eye(op.n) - 0.6 * W, b), atol=1e-9
    )


def test_resolvent_bad_args(op):
    with pytest.raises(ValueError):
        resolvent(op, 1.0, torch.zeros(op.n, dtype=torch.float64))
    with pytest.raises(ValueError):
        resolvent(op, 0.1, torch.zeros(op.n, dtype=torch.float64), method="cg")


def _dense_traces(op, rho):
    W = op.to_scipy().toarray()
    M = W @ np.linalg.inv(np.eye(op.n) - rho * W)
    return np.trace(M), np.trace(M @ M), np.trace(M.T @ M)


@pytest.mark.parametrize("rho", [-0.4, 0.3, 0.8])
def test_info_traces_dense(op, rho):
    t = info_traces(op, rho, how="dense")
    np.testing.assert_allclose([t.t1, t.t2, t.t3], _dense_traces(op, rho), rtol=1e-10)
    assert t.how == "dense" and t.t3_se == 0


def test_info_traces_stochastic_exact_probes(op):
    rho = 0.6
    ref = _dense_traces(op, rho)
    ld = ChebLogDet(op, order=120, probes="exact")
    t = info_traces(op, rho, logdet=ld, how="stochastic", probes="exact")
    np.testing.assert_allclose([t.t1, t.t2, t.t3], ref, rtol=1e-8)
    # without a differentiable log-determinant, t1 and t2 use Hutchinson too
    t = info_traces(op, rho, logdet=LULogDet(op), how="stochastic", probes="exact")
    np.testing.assert_allclose([t.t1, t.t2, t.t3], ref, rtol=1e-8)


def test_info_traces_stochastic_random(op):
    rho = 0.5
    ref = _dense_traces(op, rho)
    t = info_traces(op, rho, how="stochastic", probes=400, seed=2)
    assert t.t3_se > 0
    assert abs(t.t3 - ref[2]) < 5 * t.t3_se


def test_a_probe_batch_below_one_is_an_error(op):
    with pytest.raises(ValueError, match="at least 1"):
        info_traces(op, 0.5, how="stochastic", probe_batch=0)
    with pytest.raises(ValueError, match="at least 1"):
        ChebLogDet(op, probe_batch=0)


def test_info_traces_symmetrized(op):
    t = info_traces(op, 0.4, how="dense", tr3="symmetrized")
    assert t.t3 == t.t2
    with pytest.raises(ValueError):
        info_traces(op, 0.4, how="dense", tr3="other")
    with pytest.raises(ValueError):
        info_traces(op, 0.4, how="sometimes")


@pytest.mark.parametrize("device", ACCEL)
def test_resolvent_on_accelerator(device):
    mask = np.random.default_rng(1).random((20, 30)) > 0.1
    cpu = RasterWeights(mask, "rook")
    acc = RasterWeights(mask, "rook", device=device, dtype=torch.float32)
    b = np.random.default_rng(2).standard_normal((cpu.n, 1))
    ref = resolvent(cpu, 0.8, torch.from_numpy(b)).numpy()
    out = resolvent(acc, 0.8, torch.from_numpy(b).float().to(device)).cpu().numpy()
    np.testing.assert_allclose(out, ref, rtol=1e-4, atol=1e-4)
