"""Scale benchmarks: probit (moved from torchspreg/tests, #126)."""

import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest
import torch
from _utils import ACCEL, HAS_CUDA, device_dtype

from torchspreg import RasterWeights
from torchspreg import diagnostics_probit as PD
from torchspreg.probit import fit_probit

_SCALE_SCRIPT = textwrap.dedent(
    """
    import resource, sys
    import numpy as np
    from torchspreg.probit import fit_probit
    n, k = 10**7, 10
    rng = np.random.default_rng(0)
    X = np.empty((n, k))
    for j in range(k):
        X[:, j] = rng.standard_normal(n)
    X[:, 0] = 1.0
    beta = np.linspace(-0.5, 0.5, k)
    y = (X @ beta + rng.standard_normal(n) > 0).astype(float)
    unit = 1 if sys.platform == "darwin" else 1024
    base = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit
    fit = fit_probit(y, X)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit
    assert not fit.warning
    assert np.abs(fit.betas[:, 0] - beta).max() < 5e-3, fit.betas
    print((peak - base) / X.nbytes)
    """
)


def _raster_fit(shape, seed=0, lam=0.0, device="cpu", dtype=torch.float64):
    """Probit on a raster; latent SAR errors (Neumann series) when lam > 0."""
    op = RasterWeights(np.ones(shape, dtype=bool), "queen", device, dtype)
    g = torch.Generator().manual_seed(seed)
    n = op.n
    X = torch.randn(n, 3, generator=g, dtype=torch.float64)
    X[:, 0] = 1.0
    e = torch.randn(n, 1, generator=g, dtype=torch.float64)
    Wop = op.to("cpu", torch.float64)
    term, err = e, e.clone()
    for _ in range(40 if lam else 0):
        term = lam * Wop.matmat(term)
        err += term
    y = X @ torch.tensor([[0.2], [0.8], [-0.6]], dtype=torch.float64) + err > 0
    fit = fit_probit(y.to(dtype).to(device), X.to(dtype).to(device))
    return op, fit


class TestProbit:
    """From torchspreg/tests/test_probit.py."""

    def test_scale_cpu_memory(self):
        """n = 10^7, k = 10 on the CPU; beyond X, the n-vectors of the result."""
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
        out = subprocess.run(
            [sys.executable, "-c", _SCALE_SCRIPT],
            capture_output=True, text=True, env=env, check=True, timeout=900,
        )  # fmt: skip
        extra = float(out.stdout.strip().splitlines()[-1])
        # five float64 n-vectors (xb, predy, phiy, u_naive, u_gen) are half of X;
        # predybin and one row block come on top
        assert extra < 1.0, out.stdout

    @pytest.mark.parametrize("device", ACCEL)
    def test_scale_accelerator(self, device):
        """n = 10^7, k = 10 on an accelerator, float32."""
        n, k = 10**7, 10
        g = torch.Generator().manual_seed(0)
        X = torch.randn(n, k, generator=g)
        X[:, 0] = 1.0
        beta = torch.linspace(-0.5, 0.5, k)
        y = (X @ beta + torch.randn(n, generator=g) > 0).to(torch.float32)
        Xd, yd = X.to(device), y.to(device)
        del X
        if device == "cuda" and HAS_CUDA:
            torch.cuda.reset_peak_memory_stats()
        fit = fit_probit(yd, Xd)
        assert fit.device.type == device and fit.dtype == torch.float32
        assert not fit.warning
        np.testing.assert_allclose(fit.betas[:, 0], beta.numpy(), atol=5e-3)
        if device == "cuda" and HAS_CUDA:
            extra = torch.cuda.max_memory_allocated() - Xd.nbytes - yd.nbytes
            assert extra < 0.5 * Xd.nbytes


class TestProbitSp:
    """From torchspreg/tests/test_probit_sp.py."""

    def test_scale_cpu(self):
        """n = 10^6: modest under the null, large under SAR errors."""
        op, fit = _raster_fit((1000, 1000))
        lm, kp, ps = PD.sp_tests(fit, w=op)
        assert lm[0] < 25 and ps[0] < 25 and abs(kp[0]) < 5
        op, fit = _raster_fit((1000, 1000), lam=0.5)
        lm, kp, ps = PD.sp_tests(fit, w=op)
        assert lm[0] > 100 and ps[0] > 100 and kp[0] > 10

    @pytest.mark.parametrize("device", ACCEL)
    def test_scale_accelerator(self, device):
        """n = 10^6 on an accelerator (float32 on MPS, float64 on CUDA) against the
        CPU float64 tests."""
        dtype = device_dtype(device)
        op_cpu, fit_cpu = _raster_fit((1000, 1000), lam=0.5)
        ref = PD.sp_tests(fit_cpu, w=op_cpu)
        op, fit = _raster_fit((1000, 1000), lam=0.5, device=device, dtype=dtype)
        assert fit.device.type == device and op.device.type == device
        got = PD.sp_tests(fit, w=op)
        for a, b in zip(got, ref, strict=True):
            # measured 5e-8 on MPS
            np.testing.assert_allclose(a[0], b[0], rtol=1e-4)
