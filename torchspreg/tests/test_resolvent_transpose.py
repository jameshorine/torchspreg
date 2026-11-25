import time

import numpy as np
import pytest
import scipy.sparse as sp
import torch
from _utils import ACCEL
from scipy.sparse.linalg import spsolve
from spreg.utils import inverse_prod

from torchspreg import RasterWeights, SparseWeights, as_operator, resolvent

RHOS = [-0.9, -0.5, 0.0, 0.5, 0.9]
METHODS = ["cheb", "neumann", "direct", "auto", "true_inv"]


@pytest.fixture(params=["columbus", "baltim"])
def data(request):
    w = request.getfixturevalue(request.param)["w"]
    return w, as_operator(w)


def _rhs(n, p=2, seed=0):
    return np.random.default_rng(seed).standard_normal((n, p))


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("rho", RHOS)
def test_transpose_matches_scipy(data, method, rho):
    w, op = data
    if method == "cheb" and not op.symmetrizable:
        pytest.skip("Chebyshev needs a symmetrizable W")
    B = _rhs(op.n)
    A = sp.csc_array(sp.eye_array(op.n, format="csc") - rho * op.to_scipy())
    ref = spsolve(A.T.tocsc(), B)
    out = resolvent(op, rho, torch.from_numpy(B), method=method, transpose=True)
    np.testing.assert_allclose(out.numpy(), ref, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("rho", RHOS)
def test_transpose_matches_spreg(data, rho):
    w, op = data
    b = _rhs(op.n, 1)
    ref = inverse_prod(w, b, rho, post_multiply=True).T
    out = resolvent(op, rho, torch.from_numpy(b), transpose=True).numpy()
    np.testing.assert_allclose(out, ref, rtol=1e-8, atol=1e-10)
    ref = inverse_prod(w, b, rho, post_multiply=True, inv_method="true_inv").T
    out = resolvent(op, rho, torch.from_numpy(b), "true_inv", transpose=True)
    np.testing.assert_allclose(out.numpy(), ref, rtol=1e-8, atol=1e-10)


def test_transpose_vector_and_column_sums(data):
    # column sums of (I - rho W)^{-1}, as in spreg's i_multipliers
    _, op = data
    rho = 0.6
    ones = torch.ones(op.n, dtype=torch.float64)
    out = resolvent(op, rho, ones, transpose=True)
    assert out.shape == (op.n,)
    W = op.to_scipy().toarray()
    ref = np.linalg.inv(np.eye(op.n) - rho * W).sum(0)
    np.testing.assert_allclose(out.numpy(), ref, rtol=1e-10)


@pytest.mark.parametrize("method", ["cheb", "neumann"])
def test_raster_and_sparse_agree(method):
    mask = np.random.default_rng(3).random((15, 22)) > 0.15
    ras = RasterWeights(mask, "queen")
    spw = SparseWeights(ras.to_scipy())
    b = torch.from_numpy(_rhs(ras.n, 3, seed=4))
    out_r = resolvent(ras, 0.85, b, method=method, transpose=True)
    out_s = resolvent(spw, 0.85, b, method=method, transpose=True)
    ref = resolvent(spw, 0.85, b, method="direct", transpose=True)
    np.testing.assert_allclose(out_r.numpy(), out_s.numpy(), rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(out_r.numpy(), ref.numpy(), rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("method", ["cheb", "neumann", "direct"])
def test_gradcheck(columbus, method, transpose):
    op = as_operator(columbus["w"])
    B = torch.from_numpy(_rhs(op.n, 2, seed=5)).requires_grad_()

    def f(X):
        return resolvent(op, 0.7, X, method=method, transpose=transpose)

    assert torch.autograd.gradcheck(f, (B,))
    assert torch.autograd.gradgradcheck(f, (B,))


def test_neumann_divergence_raises(columbus):
    # binary contiguity has spectral radius > 1, so 0.9 W diverges
    W = as_operator(columbus["w"]).to_scipy()
    op = SparseWeights(sp.csr_array((W > 0).astype(float)))
    b = torch.ones(op.n, dtype=torch.float64)
    for transpose in (False, True):
        with pytest.raises(ValueError, match="does not converge"):
            resolvent(op, 0.9, b, method="neumann", transpose=transpose)


@pytest.mark.parametrize("rho", [0.5, 0.9])
def test_neumann_oscillating_converges(rho):
    # spectrally normalized star: the increment oscillates with period 2 but the
    # series converges, so the divergence check must not raise
    m = 49
    C = sp.lil_array((m + 1, m + 1))
    C[0, 1:] = C[1:, 0] = 1.0
    W = sp.csr_array(C) / np.sqrt(m)
    op = SparseWeights(W)
    A = (sp.eye_array(m + 1) - rho * W).tocsc()
    for b in (np.r_[0.0, np.ones(m)], np.r_[1.0, np.zeros(m)]):
        for transpose in (False, True):
            ref = spsolve(A.T.tocsc() if transpose else A, b)
            out = resolvent(
                op, rho, torch.from_numpy(b), "neumann", transpose=transpose
            )
            np.testing.assert_allclose(out.numpy(), ref, rtol=1e-10, atol=1e-12)


def test_power_exp_alias(columbus):
    op = as_operator(columbus["w"])
    b = torch.from_numpy(_rhs(op.n, 1))
    a = resolvent(op, 0.4, b, method="power_exp", transpose=True)
    c = resolvent(op, 0.4, b, method="neumann", transpose=True)
    assert torch.equal(a, c)


@pytest.mark.parametrize("device", ACCEL)
def test_transpose_on_accelerator(device):
    mask = np.random.default_rng(1).random((20, 30)) > 0.1
    cpu = RasterWeights(mask, "rook")
    acc = RasterWeights(mask, "rook", device=device, dtype=torch.float32)
    b = _rhs(cpu.n, 1, seed=2)
    ref = resolvent(cpu, 0.8, torch.from_numpy(b), transpose=True).numpy()
    out = resolvent(acc, 0.8, torch.from_numpy(b).float().to(device), transpose=True)
    np.testing.assert_allclose(out.cpu().numpy(), ref, rtol=1e-4, atol=1e-4)


def _best_time(fn, device, reps=3):
    best = float("inf")
    for _ in range(reps):
        start = time.perf_counter()
        out = fn()
        if device != "cpu":
            getattr(torch, device).synchronize()
        best = min(best, time.perf_counter() - start)
    return out, best


@pytest.mark.slow
@pytest.mark.parametrize("device", ["cpu", *ACCEL])
def test_transpose_scale(device):
    dtype = torch.float64 if device == "cpu" else torch.float32
    op = RasterWeights(np.ones((1000, 1000), bool), "queen", device, dtype)
    b = torch.randn(op.n, 1, generator=torch.Generator().manual_seed(0))
    b = b.to(dtype).to(device)
    _, t_fwd = _best_time(lambda: resolvent(op, 0.9, b), device)
    x, t_tr = _best_time(lambda: resolvent(op, 0.9, b, transpose=True), device)
    assert t_tr < 2.0 * t_fwd + 0.05
    resid = (x - 0.9 * op.rmatmat(x) - b).abs().max().item()
    assert resid < (1e-9 if device == "cpu" else 1e-3)
