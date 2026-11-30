"""Scale benchmarks: gm (moved from torchspreg/tests, #126)."""

import json
import os
import subprocess
import sys
import textwrap
import time

import numpy as np
import pytest
import torch
from _utils import ACCEL, device_dtype

from torchspreg import RasterWeights, dgp
from torchspreg.diagnostics_sp import ak_test
from torchspreg.error_sp import GM_Combo, GM_Error
from torchspreg.error_sp_het import GM_Combo_Het, GM_Error_Het
from torchspreg.error_sp_hom import GM_Combo_Hom, GM_Error_Hom
from torchspreg.twosls import BaseTSLS
from torchspreg.twosls_sp import GM_Lag


def _iv_data(n, kx, kstar, kq, seed=0):
    """Instruments Q, endogenous E correlated with the error through V."""
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g, dtype=torch.float32)  # noqa: E731
    X, Q, V = r(n, kx), r(n, kq), r(n, kstar)
    X[:, 0] = 1.0
    E = Q[:, :kstar] + 0.5 * Q[:, kstar : 2 * kstar] + V
    bx = torch.linspace(1.0, -1.0, kx)
    be = torch.linspace(0.5, -0.5, kstar)
    y = X @ bx[:, None] + E @ be[:, None] + V.sum(1, keepdim=True) + r(n, 1)
    return (y, X, E, Q), np.concatenate([bx.numpy(), be.numpy()])


def _s2sls_raster(side, device, dtype, seed=0):
    """Spatial 2SLS residuals of a SARAR process on a rook raster."""
    op = RasterWeights(np.ones((side, side), bool), "rook")
    x = dgp.make_x(seed, op.n, mu=[0, 0], varu=[1, 1], method="normal")
    e = dgp.make_error(seed + 1, op.n)
    y = dgp.dgp_lagerr(e, dgp.make_xb(x, [1.0, 2.0, -1.0]), op, rho=0.4, lam=0.3)
    wx = op.matmat(x)
    q = torch.cat([wx, op.matmat(wx)], dim=1)
    X = torch.cat([torch.ones_like(y), x], dim=1)
    cast = lambda t: t.to(dtype).to(device)  # noqa: E731
    reg = BaseTSLS(cast(y), cast(X), cast(op.matmat(y)), q=cast(q))
    return op.to(device, dtype), reg


def _ak_scipy(u, z, varb, W):
    """spreg's akTest formula with SciPy sparse products (float64)."""
    n, s0 = W.shape[0], W.sum()
    wu = W @ u
    T = ((W.T + W) @ W).diagonal().sum()
    utu = (u.T @ u).item()
    mi = n * (u.T @ wu).item() / (s0 * utu)
    etwz = u.T @ (W @ z)
    a = (etwz @ varb @ etwz.T).item()
    phi2 = (T + 4.0 / (utu / n) * a) / ((s0 / n) ** 2 * n)
    return mi, n * mi**2 / phi2


def _raster_lag(side, rho=0.5, seed=0):
    """Spatial Durbin data on a queen raster (float64, CPU)."""
    op = RasterWeights(np.ones((side, side), bool), "queen")
    x = dgp.make_x(seed, op.n, mu=[0, 0], varu=[1, 1], method="normal")
    wx = op.matmat(x)
    xb = dgp.make_xb(x, [1.0, 2.0, -1.0]) + wx @ torch.tensor(
        [[0.5], [-0.5]], dtype=x.dtype
    )
    u = dgp.make_error(seed + 1, op.n)
    y = dgp.dgp_lag(u, xb, op, rho=rho, imethod="cheb")
    return op, y.numpy(), x.numpy()


def _raster_data(side, device, dtype, lam=0.4, rho=None, seed=0):
    from torchspreg import dgp

    op = RasterWeights(np.ones((side, side), bool), "queen")
    x = dgp.make_x(seed, op.n, mu=[0, 0], varu=[1, 1], method="normal")
    xb = dgp.make_xb(x, [1.0, 2.0, -1.0])
    u = dgp.make_error(seed + 1, op.n)
    if rho is None:
        y = dgp.dgp_sperror(u, xb, op, lam=lam, imethod="cheb")
    else:
        y = dgp.dgp_lagerr(u, xb, op, rho=rho, lam=lam, imethod="cheb")
    acc = op.to(device, dtype)
    return acc, y.numpy(), x.numpy()


def _raster_error_sp_het(side, device, rho=None, lam=0.4, seed=0):
    op = RasterWeights(np.ones((side, side), bool), "queen")
    x = dgp.make_x(seed, op.n, mu=[0, 0], varu=[1, 1], method="normal")
    xb = dgp.make_xb(x, [1.0, 2.0, -1.0])
    # heteroskedastic innovations: variance grows with the first regressor
    u = dgp.make_error(seed + 1, op.n) * (1 + x[:, :1].abs())
    if rho is None:
        y = dgp.dgp_sperror(u, xb, op, lam=lam, imethod="cheb")
    else:
        y = dgp.dgp_lagerr(u, xb, op, rho=rho, lam=lam, imethod="cheb")
    return op.to(device, device_dtype(device)), y.numpy(), x.numpy()


_PEAK = textwrap.dedent(
    """
    import json, resource, sys
    import numpy as np
    from torchspreg import RasterWeights, SpatialLag, dgp
    from torchspreg.error_sp_het import GM_Combo_Het, GM_Error_Het

    op = RasterWeights(np.ones((1000, 1000), bool), "queen")
    x = dgp.make_x(0, op.n, mu=[0, 0], varu=[1, 1], method="normal")
    y = dgp.dgp_lagerr(
        dgp.make_error(1, op.n), dgp.make_xb(x, [1.0, 2.0, -1.0]), op,
        rho=0.5, lam=0.3, imethod="cheb",
    ).numpy()
    x = x.numpy()
    base = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    which = sys.argv[1]
    if which == "lag":
        X = np.hstack([np.ones((op.n, 1)), x])
        SpatialLag(op, method="cheb").fit(y, X)
    elif which == "error_het":
        GM_Error_Het(y, x, op)
    else:
        GM_Combo_Het(y, x, w=op)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps(peak - base))
    """
)


def _raster_error_sp_hom(side, device, rho=None, lam=0.4, seed=0):
    op = RasterWeights(np.ones((side, side), bool), "queen")
    x = dgp.make_x(seed, op.n, mu=[0, 0], varu=[1, 1], method="normal")
    xb = dgp.make_xb(x, [1.0, 2.0, -1.0])
    u = dgp.make_error(seed + 1, op.n)
    if rho is None:
        y = dgp.dgp_sperror(u, xb, op, lam=lam, imethod="cheb")
    else:
        y = dgp.dgp_lagerr(u, xb, op, rho=rho, lam=lam, imethod="cheb")
    return op.to(device, device_dtype(device)), y.numpy(), x.numpy()


class TestTwosls:
    """From torchspreg/tests/test_twosls.py."""

    @pytest.mark.parametrize("device", ["cpu", *ACCEL])
    def test_scale(self, device):
        """n = 10^7, k + l = 20: one streamed Gram, no n x n and no host copies of Z."""
        n = 10**7
        data, truth = _iv_data(n, kx=6, kstar=2, kq=6)  # k = 8, l = 12
        dtype = device_dtype(device)
        # no wall-clock bound: shared CI runners vary too much (273 s on macOS)
        reg = BaseTSLS(
            *[a.to(dtype).to(device) for a in data[:3]], q=data[3].to(dtype).to(device)
        )
        assert reg.k + reg.h.shape[1] == 20 and reg.u.shape == (n, 1)
        assert reg.z.device.type == device and reg.device.type == device
        np.testing.assert_allclose(reg.betas.ravel(), truth, atol=5e-3)
        assert reg.torch_fit.dwh()[0] > 1e4  # E is endogenous
        if device != "cpu":
            ref = BaseTSLS(*[a.double() for a in data[:3]], q=data[3].double())
            np.testing.assert_allclose(reg.betas, ref.betas, rtol=1e-4, atol=1e-6)
            vmax = np.abs(ref.vm).max()
            np.testing.assert_allclose(reg.vm, ref.vm, rtol=1e-4, atol=1e-4 * vmax)
            np.testing.assert_allclose(
                reg.torch_fit.dwh(), ref.torch_fit.dwh(), rtol=1e-4
            )

    @pytest.mark.parametrize("device", ["cpu", *ACCEL])
    def test_ak_scale_raster(self, device):
        """S2SLS residuals at n = 10^6 on a raster."""
        op, reg = _s2sls_raster(1000, "cpu", torch.float64)
        ref = ak_test(reg.u, reg.z, reg.varb, op)
        assert op.n == 10**6 and ref["ak"] > 100 and ref["p"] < 1e-12  # lambda = 0.3
        if device == "cpu":
            z = reg.z.numpy()
            mi, ak = _ak_scipy(reg.u, z, reg.varb, op.to_scipy())
            np.testing.assert_allclose([ref["mi"], ref["ak"]], [mi, ak], rtol=1e-8)
            return
        op32, reg32 = _s2sls_raster(1000, device, torch.float32)
        t0 = time.perf_counter()
        got = ak_test(
            torch.from_numpy(reg32.u).float().to(device), reg32.z, reg32.varb, op32
        )
        assert time.perf_counter() - t0 < 60
        for key in ("mi", "ak"):
            np.testing.assert_allclose(got[key], ref[key], rtol=1e-3, err_msg=key)


class TestTwoslsSp:
    """From torchspreg/tests/test_twosls_sp.py."""

    @pytest.mark.parametrize("device", ["cpu", *ACCEL])
    def test_scale_raster(self, device):
        """n = 10^6 queen raster: spatial Durbin by IV with spat_diag, no n x n
        object."""
        op, y, x = _raster_lag(1000)
        dtype = device_dtype(device)
        t0 = time.perf_counter()
        m = GM_Lag(y, x, w=op.to(device, dtype), slx_lags=1, spat_impacts="simple")
        elapsed = time.perf_counter() - t0
        assert m.n == 10**6 and m.device.type == device and m.dtype == dtype
        assert elapsed < 120
        np.testing.assert_allclose(m.betas[1:5, 0], [2.0, -1.0, 0.5, -0.5], atol=0.02)
        assert m.rho[0] == pytest.approx(0.5, abs=0.02)
        # no spatial error: the AK test should not reject; the common factor test does
        assert np.isfinite(m.ak_test[0]) and m.ak_test[1] > 1e-4
        assert m.cfh_test[1] < 1e-6
        assert m.predy_e.shape == (10**6, 1) and 0 < m.pr2_e < 1
        assert isinstance(m.x, np.ndarray) and m.h.shape == (10**6, 7)


class TestErrorSp:
    """From torchspreg/tests/test_error_sp.py."""

    @pytest.mark.parametrize("device", ["cpu", *ACCEL])
    def test_scale_raster(self, device):
        """GM_Error and GM_Combo at n = 10^6 (queen raster)."""
        dtype = device_dtype(device)
        op, y, x = _raster_data(1000, device, dtype)
        m = GM_Error(y, x, op)
        assert m.n == 10**6 and m.device.type == device
        assert m.betas[-1, 0] == pytest.approx(0.4, abs=0.01)
        np.testing.assert_allclose(m.betas[:3, 0], [1.0, 2.0, -1.0], atol=0.01)
        op, y, x = _raster_data(1000, device, dtype, lam=0.3, rho=0.5)
        m = GM_Combo(y, x, w=op)
        assert m.rho[0] == pytest.approx(0.5, abs=0.02)
        assert m.betas[-1, 0] == pytest.approx(0.3, abs=0.03)
        assert m.predy_e.shape == (10**6, 1) and np.isfinite(m.pr2_e)


class TestErrorSpHet:
    """From torchspreg/tests/test_error_sp_het.py."""

    @pytest.mark.parametrize("device", ["cpu", *ACCEL])
    def test_scale_raster(self, device):
        """GM_Error_Het and GM_Combo_Het at n = 10^6 (queen raster)."""
        op, y, x = _raster_error_sp_het(1000, device)
        m = GM_Error_Het(y, x, op)
        assert m.n == 10**6 and m.device.type == device
        assert m.betas[-1, 0] == pytest.approx(0.4, abs=0.01)
        assert np.all(np.isfinite(m.std_err))
        op, y, x = _raster_error_sp_het(1000, device, rho=0.5, lam=0.3)
        m = GM_Combo_Het(y, x, w=op, step1c=True)
        assert m.rho[0] == pytest.approx(0.5, abs=0.02)
        assert m.betas[-1, 0] == pytest.approx(0.3, abs=0.03)
        assert np.all(np.isfinite(m.std_err))

    @pytest.mark.skipif(sys.platform == "win32", reason="resource is POSIX only")
    @pytest.mark.skipif(
        "PYTEST_XDIST_WORKER" in os.environ,
        reason="peak memory is only meaningful without parallel test workers",
    )
    def test_peak_memory_at_most_ml_cheb(self):
        """n = 10^6 on the CPU: the het models peak no higher than ML cheb."""

        def peak(which):
            out = subprocess.run(
                [sys.executable, "-c", _PEAK, which],
                capture_output=True,
                text=True,
                check=True,
                env=os.environ.copy(),
            )
            return json.loads(out.stdout.strip().splitlines()[-1])

        lag = peak("lag")
        assert peak("error_het") <= lag
        assert peak("combo_het") <= lag


class TestErrorSpHom:
    """From torchspreg/tests/test_error_sp_hom.py."""

    @pytest.mark.parametrize("device", ["cpu", *ACCEL])
    def test_scale_raster(self, device):
        """GM_Error_Hom and GM_Combo_Hom at n = 10^6 (queen raster)."""
        op, y, x = _raster_error_sp_hom(1000, device)
        m = GM_Error_Hom(y, x, op)
        assert m.n == 10**6 and m.device.type == device
        assert m.betas[-1, 0] == pytest.approx(0.4, abs=0.01)
        assert np.all(np.isfinite(m.std_err))
        op, y, x = _raster_error_sp_hom(1000, device, rho=0.5, lam=0.3)
        m = GM_Combo_Hom(y, x, w=op, max_iter=2)
        assert m.rho[0] == pytest.approx(0.5, abs=0.02)
        assert m.betas[-1, 0] == pytest.approx(0.3, abs=0.03)
        assert np.all(np.isfinite(m.std_err))
