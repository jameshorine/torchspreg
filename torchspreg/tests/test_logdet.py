import numpy as np
import pytest
import torch
from _utils import ACCEL

from torchspreg import (
    ChebLogDet,
    DenseLogDet,
    EigLogDet,
    LULogDet,
    RasterWeights,
    TaylorLogDet,
    as_operator,
    make_logdet,
)

RHOS = [-0.9, -0.5, 0.0, 0.3, 0.7, 0.9, 0.99]


def _exact(op, rho):
    W = op.to_scipy().toarray()
    return np.linalg.slogdet(np.eye(op.n) - rho * W)[1]


@pytest.fixture
def ops(columbus, baltim):
    raster = RasterWeights(np.random.default_rng(0).random((12, 15)) > 0.15, "rook")
    return {
        "columbus": as_operator(columbus["w"]),
        "baltim": as_operator(baltim["w"]),
        "raster": raster,
    }


@pytest.mark.parametrize("cls", [DenseLogDet, EigLogDet, LULogDet])
@pytest.mark.parametrize("name", ["columbus", "baltim", "raster"])
def test_exact_methods(ops, cls, name):
    op = ops[name]
    ld = cls(op)
    for rho in RHOS:
        assert ld.value(rho) == pytest.approx(_exact(op, rho), abs=1e-9)
    assert ld.error_bound(0.5) == 0.0


@pytest.mark.parametrize("name", ["columbus", "raster"])
def test_cheb_exact_probes_within_bound(ops, name):
    op = ops[name]
    ld = ChebLogDet(op, order=40, probes="exact")
    for rho in RHOS:
        err = abs(ld.value(rho) - _exact(op, rho))
        assert err <= ld.error_bound(rho) + 1e-8, (rho, err)
    # high order is essentially exact for moderate rho
    hi = ChebLogDet(op, order=200, probes="exact")
    assert hi.value(0.9) == pytest.approx(_exact(op, 0.9), abs=1e-9)


@pytest.mark.parametrize("name", ["columbus", "baltim", "raster"])
def test_taylor_exact_probes_within_bound(ops, name):
    op = ops[name]
    ld = TaylorLogDet(op, order=60, probes="exact")
    for rho in [-0.5, 0.0, 0.3, 0.7, 0.9]:
        err = abs(ld.value(rho) - _exact(op, rho))
        assert err <= ld.error_bound(rho) + 1e-8, (rho, err)


def test_deflation_keeps_boundary_behaviour(ops):
    # rook raster: eigenvalues +1 and -1 are deflated, so the estimate tracks
    # the exact value close to both ends of the interval
    op = ops["raster"]
    ld = ChebLogDet(op, order=200, probes="exact")
    for rho in (-0.999, 0.999):
        assert ld.value(rho) == pytest.approx(_exact(op, rho), rel=1e-3)


def test_cheb_stochastic_close(ops):
    op = ops["raster"]
    ld = ChebLogDet(op, order=80, probes=64, seed=3)
    for rho in (0.3, 0.7):
        sd = ld.stochastic_sd(rho)
        assert sd > 0
        assert abs(ld.value(rho) - _exact(op, rho)) < 5 * sd + 1e-6


def test_cheb_requires_real_spectrum(ops):
    with pytest.raises(ValueError, match="symmetric"):
        ChebLogDet(ops["baltim"])


def test_series_require_row_standardized():
    A = np.array([[0, 1.0, 0], [1.0, 0, 1.0], [0, 1.0, 0]])
    with pytest.warns(UserWarning, match="row-standardized"):
        op = as_operator(A)
    with pytest.raises(ValueError, match="row-standardized"):
        TaylorLogDet(op)


@pytest.mark.parametrize("cls", [DenseLogDet, EigLogDet])
def test_traces_from_autograd(ops, cls):
    for name in ("columbus", "baltim"):
        op = ops[name]
        ld = cls(op)
        W = op.to_scipy().toarray()
        rho = 0.4
        M = W @ np.linalg.inv(np.eye(op.n) - rho * W)
        t1, t2 = ld.traces(rho)
        assert t1 == pytest.approx(np.trace(M), rel=1e-9)
        assert t2 == pytest.approx(np.trace(M @ M), rel=1e-9)


def test_lu_not_differentiable(ops):
    with pytest.raises(NotImplementedError):
        LULogDet(ops["columbus"]).traces(0.3)


def test_make_logdet(ops):
    assert make_logdet(ops["columbus"]).method == "ord"
    assert make_logdet(ops["columbus"], "FULL").method == "full"
    big = RasterWeights(np.ones((60, 60), dtype=bool))
    assert make_logdet(big, probes=4, order=10).method == "cheb"
    with pytest.raises(ValueError, match="unknown method"):
        make_logdet(ops["columbus"], "magic")
    with pytest.raises(TypeError):
        make_logdet(ops["columbus"], "full", order=3)


def test_order_validation(ops):
    with pytest.raises(ValueError, match="order"):
        ChebLogDet(ops["columbus"], order=2)
    with pytest.raises(ValueError, match="probes"):
        ChebLogDet(ops["columbus"], probes=0)


def test_logdet_is_differentiable_tensor(ops):
    ld = ChebLogDet(ops["columbus"], order=30, probes="exact")
    rho = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
    out = ld(rho)
    out.backward()
    assert out.dtype == torch.float64 and rho.grad is not None


@pytest.mark.parametrize("device", ACCEL)
def test_cheb_on_accelerator_matches_cpu(device):
    mask = np.random.default_rng(1).random((40, 50)) > 0.1
    cpu = ChebLogDet(RasterWeights(mask, "queen"), order=60, probes=16, seed=7)
    acc = ChebLogDet(
        RasterWeights(mask, "queen", device=device, dtype=torch.float32),
        order=60,
        probes=16,
        seed=7,
    )
    for rho in (0.2, 0.6, 0.9):
        assert acc.value(rho) == pytest.approx(cpu.value(rho), rel=1e-4)
