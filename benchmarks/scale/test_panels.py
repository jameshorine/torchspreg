"""Scale benchmarks: panels (moved from torchspreg/tests, #126)."""

import numpy as np
import pytest
import torch
from _utils import ACCEL, device_dtype

import torchspreg.panel as TP
import torchspreg.panel_gm as PG
import torchspreg.panel_ml as PM
import torchspreg.panel_re_ml as RE
from torchspreg import PanelOperator, RasterWeights
from torchspreg.solve import resolvent


def _scale_panel_panel(N_side, T, device, seed=0):
    """y = 1 + 2 x1 - x2 + mu_i + e, x1 correlated with mu_i (FE consistent)."""
    g = torch.Generator().manual_seed(seed)
    N = N_side * N_side
    mu = torch.randn(1, N, 1, generator=g, dtype=torch.float64)
    x1 = torch.randn(T, N, 1, generator=g, dtype=torch.float64) + 0.5 * mu
    x2 = torch.randn(T, N, 1, generator=g, dtype=torch.float64)
    e = torch.randn(T, N, 1, generator=g, dtype=torch.float64)
    y = 1.0 + 2.0 * x1 - x2 + mu + e
    X = torch.cat([x1, x2], dim=2).reshape(N * T, 2)
    return y.reshape(N * T, 1).numpy(), X.numpy()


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


def _scale_panel_panel_ml(side, T, rho, lam, device):
    """y = (I - rho W)^-1 (2 x1 - x2 + mu_i + u), u = (I - lam W)^-1 e, per period."""
    g = torch.Generator().manual_seed(0)
    N = side * side
    op = PanelOperator(RasterWeights(np.ones((side, side), bool), "queen"), T)
    f64 = dict(generator=g, dtype=torch.float64)
    mu = torch.randn(1, N, 1, **f64)
    x1 = torch.randn(T, N, 1, **f64) + 0.5 * mu
    x2 = torch.randn(T, N, 1, **f64)
    e = torch.randn(T, N, 1, **f64).reshape(N * T, 1)
    u = resolvent(op, lam, e) if lam else e
    xb = (2.0 * x1 - x2 + mu).reshape(N * T, 1)
    y = resolvent(op, rho, xb + u) if rho else xb + u
    X = torch.cat([x1, x2], dim=2).reshape(N * T, 2)
    w = RasterWeights(
        np.ones((side, side), bool), "queen", device, device_dtype(device)
    )
    return y.numpy(), X.numpy(), w


def _scale_panel_panel_re_ml(side, T, rho, lam, device):
    """y = (I - rho W)^-1 (1 + 2 x1 - x2 + mu_i + u), u = (I - lam W)^-1 e."""
    g = torch.Generator().manual_seed(0)
    N = side * side
    op = PanelOperator(RasterWeights(np.ones((side, side), bool), "queen"), T)
    f64 = dict(generator=g, dtype=torch.float64)
    mu = torch.randn(1, N, 1, **f64).expand(T, N, 1)
    x1 = torch.randn(T, N, 1, **f64)
    x2 = torch.randn(T, N, 1, **f64)
    e = torch.randn(T * N, 1, **f64)
    u = resolvent(op, lam, e) if lam else e
    xb = (1.0 + 2.0 * x1 - x2 + mu).reshape(N * T, 1)
    y = resolvent(op, rho, xb + u) if rho else xb + u
    X = torch.cat([x1, x2], dim=2).reshape(N * T, 2)
    w = RasterWeights(
        np.ones((side, side), bool), "queen", device, device_dtype(device)
    )
    return y.numpy(), X.numpy(), w


class TestPanel:
    """From torchspreg/tests/test_panel.py."""

    @pytest.mark.parametrize("device", ["cpu", *ACCEL])
    def test_scale_panel(self, device):
        """N = 10^6 units (a raster), T = 10: FE, RE and pooled OLS with SLX."""
        N_side, T = 1000, 10
        y, x = _scale_panel_panel(N_side, T, device)
        dtype = device_dtype(device)
        op = RasterWeights(np.ones((N_side, N_side), bool), "queen", device, dtype)
        # no wall-clock bound: shared CI runners vary too much (376 s on macOS)
        fe = TP.PanelFE(y, x, op, slx_lags=1, time_effects=True)
        re = TP.PanelRE(y, x, op)
        po = TP.PooledOLS(y, x, op, robust="white")
        assert fe.n == re.n == po.n == 10**7 and fe.mu_i.shape == (10**6, 1)
        assert fe.device.type == re.device.type == device
        # x1, x2, time dummies (zero), W_x1, W_x2 (zero): within 5 standard errors
        true = np.array([2.0, -1.0] + [0.0] * (T - 1) + [0.0, 0.0])
        assert np.all(np.abs(fe.betas[:, 0] - true) < 5 * fe.std_err)
        assert re.sigma2_epsilon == pytest.approx(1.0, rel=5e-3)
        assert 0.0 < re.theta < 1.0
        # x1 is correlated with the unit effects, so RE is badly inconsistent and
        # V_FE - V_RE is indefinite: spreg's statistic is large and negative here
        assert np.isfinite(re.hausman_stat) and abs(re.hausman_stat) > 100
        assert np.all(np.isfinite(po.std_err))


class TestPanelGm:
    """From torchspreg/tests/test_panel_gm.py."""

    @pytest.mark.parametrize("device", ["cpu", *ACCEL])
    def test_scale_panel_gm(self, device, quiet_precision):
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


class TestPanelMl:
    """From torchspreg/tests/test_panel_ml.py."""

    @pytest.mark.parametrize("device", ["cpu", *ACCEL])
    def test_scale_panel_ml(self, device, quiet_precision):
        """N = 10^6 raster cells, T = 10 (10^7 rows), method='cheb'."""
        side, T = 1000, 10
        y, x, w = _scale_panel_panel_ml(side, T, 0.5, 0.0, device)
        lag = PM.ML_LagFE(y, x, w, method="cheb")
        assert lag.n == 10**7 and lag.mu_i.shape == (10**6, 1)
        assert lag.device.type == device
        np.testing.assert_allclose(lag.betas.ravel(), [2.0, -1.0, 0.5], atol=0.01)
        assert np.all(np.isfinite(lag.std_err)) and lag.std_err[-1] < 0.01
        assert "SPATIAL LAG MODEL IMPACTS" in lag.summary
        y, x, w = _scale_panel_panel_ml(side, T, 0.0, 0.5, device)
        err = PM.ML_ErrorFE(y, x, w, method="cheb")
        np.testing.assert_allclose(err.betas.ravel(), [2.0, -1.0, 0.5], atol=0.01)
        assert np.all(np.isfinite(err.std_err))


class TestPooledLag:
    """#286."""

    @pytest.mark.parametrize("device", ["cpu", *ACCEL])
    def test_scale_pooled_lag(self, device, quiet_precision):
        """N = 10^6 raster cells, T = 3, method='cheb', no unit effects."""
        N, T = 10**6, 3
        rng = np.random.default_rng(0)
        x = rng.normal(size=(N * T, 2))
        e = torch.from_numpy(1 + x @ [[2.0], [-1.0]] + rng.normal(size=(N * T, 1)))
        mask = np.ones((1000, 1000), bool)
        y = resolvent(PanelOperator(RasterWeights(mask, "queen"), T), 0.5, e).numpy()
        w = RasterWeights(mask, "queen", device, device_dtype(device))
        m = PM.ML_LagPooled(y, x, w, method="cheb")
        assert m.n == N * T and m.device.type == device
        np.testing.assert_allclose(m.betas.ravel(), [1.0, 2.0, -1.0, 0.5], atol=0.02)
        assert np.all(np.isfinite(m.std_err)) and m.std_err[-1] < 0.01


class TestPanelReMl:
    """From torchspreg/tests/test_panel_re_ml.py."""

    @pytest.mark.parametrize("device", ["cpu", *ACCEL])
    def test_scale_panel_re(self, device, quiet_precision):
        """N = 10^6 raster cells, T = 10 (10^7 rows), method='cheb'."""
        side, T = 1000, 10
        y, x, w = _scale_panel_panel_re_ml(side, T, 0.5, 0.0, device)
        lag = RE.ML_LagRE(y, x, w, method="cheb", spat_impacts=None)
        assert lag.n == 10**7 and lag.device.type == device
        np.testing.assert_allclose(lag.betas[1:4].ravel(), [2.0, -1.0, 0.5], atol=0.01)
        assert np.all(np.isfinite(lag.std_err))
        y, x, w = _scale_panel_panel_re_ml(side, T, 0.0, 0.5, device)
        err = RE.ML_ErrorRE(y, x, w, method="cheb")
        # sigma2 = 1, sigma2_u = 1
        np.testing.assert_allclose(
            err.betas[1:].ravel(), [2.0, -1.0, 0.5, 1.0], atol=0.02
        )
        assert np.all(np.isfinite(err.std_err)) and err.std_err[-2] < 0.01
