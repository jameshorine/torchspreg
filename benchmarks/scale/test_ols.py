"""Scale benchmarks: ols (moved from torchspreg/tests, #126)."""

import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest
import torch
from _utils import ACCEL, HAS_CUDA, device_dtype
from scipy.stats import norm

from torchspreg.nslx import fit_nslx, nslx_weights
from torchspreg.ols import fit_ols
from torchspreg.robust import KernelWeights, robust_psi0

_SCALE_SCRIPT = textwrap.dedent(
    """
    import resource, sys
    import numpy as np
    from torchspreg.ols import fit_ols
    n, k = 10**7, 20
    rng = np.random.default_rng(0)
    X = np.empty((n, k))
    for j in range(k):
        X[:, j] = rng.standard_normal(n)
    X[:, 0] = 1.0
    y = X @ np.linspace(1.0, 2.0, k) + rng.standard_normal(n)
    y = y[:, None]
    unit = 1 if sys.platform == "darwin" else 1024
    base = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit
    fit = fit_ols(y, X, robust="white")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit
    assert np.abs(fit.betas[:, 0] - np.linspace(1.0, 2.0, k)).max() < 1e-2
    print((peak - base) / X.nbytes)
    """
)


def _design(n, k, seed=0):
    """``X`` with a constant and a large-mean column (hard in float32)."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, k))
    X[:, 0] = 1.0
    X[:, 1] += 50.0
    u = rng.standard_normal(n) * (1.0 + 0.5 * np.abs(X[:, 2]))
    return X, (X @ np.linspace(1.0, 2.0, k) + u)[:, None]


def _rel(a, b):
    return np.abs(a - b).max() / np.abs(b).max()


def _simulate(n, transform, alpha, k=8, seed=0, sd=1.0):
    rng = np.random.default_rng(seed)
    coords, x = rng.uniform(size=(n, 2)), rng.standard_normal((n, 2))
    w = nslx_weights(coords, k, transform=transform)
    W = w.to_csr()
    W.data = np.exp(-alpha * W.data) if transform == "exponential" else W.data**alpha
    mu = 1.0 + x @ [1.0, -1.0] + W @ x[:, 1]
    return coords, x, w, mu, rng


class TestOls:
    """From torchspreg/tests/test_ols.py."""

    @pytest.mark.skipif(sys.platform == "win32", reason="peak memory uses resource")
    def test_scale_cpu_memory(self):
        """Acceptance: n = 10^7, k = 20 on the CPU; peak memory dominated by X."""
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
        out = subprocess.run(
            [sys.executable, "-c", _SCALE_SCRIPT],
            capture_output=True, text=True, env=env, check=True, timeout=600,
        )  # fmt: skip
        extra = float(out.stdout.strip().splitlines()[-1])
        # beyond X and y: u, predy (n each) and one row block, well under X itself
        assert extra < 0.5, out.stdout

    @pytest.mark.parametrize("device", ACCEL)
    def test_scale_accelerator(self, device):
        """Acceptance: n = 10^7, k = 20 on an accelerator, float32."""
        n, k = 10**7, 20
        g = torch.Generator().manual_seed(0)
        X = torch.randn(n, k, generator=g)
        X[:, 0] = 1.0
        y = X @ torch.linspace(1.0, 2.0, k) + torch.randn(n, generator=g)
        Xd, yd = X.to(device), y.to(device)
        del X
        if device == "cuda" and HAS_CUDA:
            torch.cuda.reset_peak_memory_stats()
        fit = fit_ols(yd, Xd, robust="white")
        assert fit.device.type == device and fit.dtype == torch.float32
        np.testing.assert_allclose(fit.betas[:, 0], np.linspace(1.0, 2.0, k), atol=2e-3)
        if device == "cuda" and HAS_CUDA:
            extra = torch.cuda.max_memory_allocated() - Xd.nbytes - yd.nbytes
            assert extra < 0.5 * Xd.nbytes

    @pytest.mark.parametrize("device", ACCEL)
    def test_float32_accelerator(self, device):
        """Acceptance: float32 within rtol 1e-4 of float64 (n = 10^6, k = 10)."""
        X, y = _design(10**6, 10)
        for robust in (None, "white"):
            ref = fit_ols(y, X, robust=robust)
            got = fit_ols(y, X, robust=robust, device=device, dtype=torch.float32)
            assert got.device.type == device and got.dtype == torch.float32
            for attr in ("betas", "vm", "sig2", "xtx", "u", "predy"):
                assert _rel(getattr(got, attr), getattr(ref, attr)) < 1e-4, attr


class TestRobust:
    """From torchspreg/tests/test_robust.py."""

    @pytest.mark.parametrize("device", ["cpu", *ACCEL])
    def test_hac_scale(self, device):
        n, k = 10**6, 20
        rng = np.random.default_rng(0)
        K = KernelWeights.from_coordinates(rng.random((n, 2)), k=k, fixed=False)
        assert K.to_scipy().nnz == n * (k + 1)
        X = np.hstack([np.ones((n, 1)), rng.normal(size=(n, 2))])
        u = rng.normal(size=(n, 1))
        xu = X * u
        ref = xu.T @ (K.to_scipy() @ xu)
        dtype = device_dtype(device)
        Kd = K.to(device, dtype)
        Xd = torch.from_numpy(X).to(dtype).to(device)
        ud = torch.from_numpy(u).to(dtype).to(device)
        psi0 = robust_psi0(Xd, ud, Kd)
        tol = 1e-10 if dtype == torch.float64 else 1e-3
        np.testing.assert_allclose(psi0, ref, rtol=tol, atol=tol * np.abs(ref).max())


class TestNslx:
    """From torchspreg/tests/test_nslx.py."""

    @pytest.mark.parametrize(
        ("transform", "alpha", "seed"), [("exponential", 3.0, 10), ("power", 2.0, 11)]
    )
    def test_monte_carlo_coverage(self, transform, alpha, seed):
        """95% Wald intervals from vm cover 93-97% of 2000 replications."""
        n, reps = 400, 2000
        coords, x, w, mu, _ = _simulate(n, transform, alpha, seed=1)
        X = np.column_stack([np.ones(n), x])
        theta = np.array([1.0, 1.0, -1.0, alpha])
        rng = np.random.default_rng(seed)
        z, hits = norm.ppf(0.975), np.zeros(4)
        threads = torch.get_num_threads()
        torch.set_num_threads(1)  # tiny tensors: thread start-up dominates
        try:
            for _ in range(reps):
                fit = fit_nslx(mu + rng.standard_normal(n), X, x[:, [1]], w)
                hits += np.abs(fit.betas - theta) <= z * np.sqrt(np.diag(fit.vm))
        finally:
            torch.set_num_threads(threads)
        cover = hits / reps
        assert ((cover >= 0.93) & (cover <= 0.97)).all(), cover

    @pytest.mark.parametrize("device", ["cpu", *ACCEL])
    def test_scale_one_million(self, device):
        """n = 10^6 points, 10 neighbours: alpha recovered, nothing n x n."""
        n = 10**6
        coords, x, w, mu, rng = _simulate(n, "exponential", 3.0, k=10, seed=5)
        y = mu + rng.standard_normal(n)
        X = np.column_stack([np.ones(n), x])
        fit = fit_nslx(y, X, x[:, [1]], w, device=device, dtype=device_dtype(device))
        assert fit.success and fit.device.type == device
        se = np.sqrt(np.diag(fit.vm))
        assert np.all(np.abs(fit.betas - [1.0, 1.0, -1.0, 3.0]) < 5 * se)
        assert fit.predy.shape == (n, 1) and fit.wx.shape == (n, 1)
        assert abs(fit.sig2 - 1.0) < 0.01
