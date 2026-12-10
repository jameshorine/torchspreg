"""Scale benchmarks: diagnostics (moved from torchspreg/tests, #126)."""

import time

import numpy as np
import pytest
import torch
from _utils import ACCEL, device_dtype

import torchspreg.diagnostics_panel as TD
from torchspreg import (
    BSK_tests,
    ML_ErrorPooled,
    PanelOperator,
    PooledOLS,
    RasterWeights,
    dgp,
    spsearch,
)
from torchspreg import diagnostics as D
from torchspreg.diagnostics_sp import LM_TESTS, SpatialDiagCache
from torchspreg.solve import resolvent

MORAN = ["I", "eI", "vI", "zI", "p_norm"]


def _sar_data(side, device, dtype, seed=0):
    """SAR-error data on a rook raster, with OLS residuals."""
    op = RasterWeights(np.ones((side, side), bool), "rook", device, dtype)
    x = dgp.make_x(seed, op.n, mu=[0, 0], varu=[1, 1], method="normal", dtype=dtype)
    x = x.to(device)
    xb = dgp.make_xb(x, [1.0, 2.0, -1.0])
    e = dgp.make_error(seed + 1, op.n, device=device, dtype=dtype)
    y = dgp.dgp_sperror(e, xb, op, lam=0.3)
    X = torch.cat([torch.ones_like(y), x], dim=1)
    X64, y64 = X.cpu().double(), y.cpu().double()
    b = torch.linalg.lstsq(X64, y64).solution
    u = (y64 - X64 @ b).to(dtype).to(device)
    return op, u, y, X


TESTS = list(TD.BSK_TESTS)


def _raster(side, seed=0):
    op = RasterWeights(np.ones((side, side), bool), "rook")
    x = dgp.make_x(seed, op.n, mu=[0, 0], varu=[1, 1], method="normal")
    xb = dgp.make_xb(x, [1.0, 2.0, -1.0])
    u = dgp.make_error(seed + 1, op.n)
    ys = {
        "LAG": dgp.dgp_lag(u, xb, op, rho=0.4, imethod="cheb"),
        "ERROR": dgp.dgp_sperror(u, xb, op, lam=0.4, imethod="cheb"),
        "SARSAR": dgp.dgp_lagerr(u, xb, op, rho=0.4, lam=0.4, imethod="cheb"),
    }
    return op, {k: v.numpy() for k, v in ys.items()}, x.numpy()


def _recovers(op, ys, x, atol):
    for truth, y in ys.items():
        result, finreg = spsearch.stge_classic(y, x, op, mprint=False)
        assert result.startswith(truth) and "Exception" not in result, (truth, result)
        assert finreg.device.type == op.device.type
        np.testing.assert_allclose(finreg.betas[-1], 0.4, atol=atol)


class TestDiagnostics:
    """From torchspreg/tests/test_diagnostics.py."""

    @pytest.mark.parametrize("device", ["cpu", *ACCEL])
    def test_scale(self, device):
        # n = 10^7, k = 10: the White products (55 columns) are never materialized
        dtype = torch.float64 if device == "cpu" else torch.float32
        n, k = 10**7, 10
        g = torch.Generator().manual_seed(0)
        X = torch.randn(n, k, generator=g, dtype=torch.float32)
        X[:, 0] = 1.0
        u = torch.randn(n, generator=g, dtype=torch.float32) * (1 + 0.5 * X[:, 1].abs())
        X, u = X.to(dtype).to(device), u.to(dtype).to(device)
        # Jarque-Bera's power sums run in float64 on the CPU for float32 input,
        # so it is checked only where it stays on the device (#241).
        jb = [(D.jarque_bera, "jb", 2)] if dtype == torch.float64 else []
        if device == "cuda":
            jb = [(lambda r: D.jarque_bera(r.double()), "jb", 2)]
        for test, key, df in [
            *jb,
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


class TestDiagnosticsSp:
    """From torchspreg/tests/test_diagnostics_sp.py."""

    @pytest.mark.parametrize("device", ["cpu", *ACCEL])
    def test_scale_raster(self, device):
        """n = 10^6 rook raster; float32 on an accelerator agrees with float64."""
        op, u, y, X = _sar_data(1000, "cpu", torch.float64)
        ref = SpatialDiagCache(u, X, op, y)
        lm64, mr64 = ref.lm_tests(), ref.moran()
        assert op.n == 10**6 and lm64["lme"][0] > 1000  # lambda = 0.3
        assert mr64["zI"] > 30 and mr64["vI"] > 0
        if device == "cpu":
            return
        cast = lambda t: t.to(torch.float32).to(device)  # noqa: E731
        t0 = time.perf_counter()
        cache = SpatialDiagCache(
            cast(u), cast(X), op.to(device, torch.float32), cast(y)
        )
        lm, mr = cache.lm_tests(), cache.moran()
        assert time.perf_counter() - t0 < 60
        for t in LM_TESTS:
            np.testing.assert_allclose(lm[t][0], lm64[t][0], rtol=1e-4, err_msg=t)
        for k in MORAN[:-1]:
            np.testing.assert_allclose(mr[k], mr64[k], rtol=1e-4, err_msg=k)


class TestDiagnosticsPanel:
    """From torchspreg/tests/test_diagnostics_panel.py."""

    @pytest.mark.parametrize("device", ["cpu", *ACCEL])
    def test_scale_panel_lm(self, device):
        """N = 10^6 raster, T = 10 (10^7 rows): size under H0, power under SMA
        errors."""
        side, T = 1000, 10
        N = side * side
        dtype = device_dtype(device)
        op = RasterWeights(np.ones((side, side), bool), "queen", device, dtype)
        P = PanelOperator(op.to("cpu", torch.float64), T)
        g = torch.Generator().manual_seed(0)
        x = torch.randn(N * T, 2, generator=g, dtype=torch.float64)
        e = torch.randn(N * T, 1, generator=g, dtype=torch.float64)
        xb = 1.0 + x @ torch.tensor([[2.0], [-1.0]], dtype=torch.float64)
        null = TD.panel_lm_tests((xb + e).numpy(), x.numpy(), op)
        # chi2(1) under H0: P(stat > 30) < 5e-8
        assert all(stat < 30 for stat, _ in null.values())
        sma = TD.panel_lm_tests((xb + e + 0.2 * P.matmat(e)).numpy(), x.numpy(), op)
        assert sma["lme"][0] > 1e3 and sma["lme"][1] < 1e-12


class TestBsk:
    """From torchspreg/tests/test_bsk.py."""

    @pytest.mark.parametrize("device", ["cpu", *ACCEL])
    def test_scale_bsk(self, device, quiet_precision):
        """N = 10^6 raster cells, T = 10 (10^7 rows): size under the null, power
        with unit effects and SAR errors (lambda = 0.3)."""
        side, T = 1000, 10
        N = side * side
        dtype = device_dtype(device)
        w = RasterWeights(np.ones((side, side), bool), "queen", device, dtype)
        P = PanelOperator(RasterWeights(np.ones((side, side), bool), "queen"), T)
        g = torch.Generator().manual_seed(0)
        f64 = dict(generator=g, dtype=torch.float64)
        x = torch.randn(N * T, 2, **f64)
        xb = 1.0 + x @ torch.tensor([[2.0], [-1.0]], dtype=torch.float64)
        e = torch.randn(N * T, 1, **f64)
        null = PooledOLS((xb + e).numpy(), x.numpy(), w)  # LM1, LM2, LMJ
        assert null.n == 10**7
        # N(0, 1) under H0: |z| < 5.5 with probability 1 - 4e-8
        assert np.all(np.abs(null.bsk["Statistic"][:2]) < 5.5)
        mu = torch.randn(1, N, 1, **f64).expand(T, N, 1).reshape(N * T, 1)
        y = (xb + 0.5 * mu + resolvent(P, 0.3, e)).numpy()
        res = BSK_tests(PooledOLS(y, x.numpy(), w, spat_diag=False), w, TESTS[:4])
        assert (res["Statistic"] > 20).all() and (res["p-value"] < 1e-12).all()
        sem = ML_ErrorPooled(y, x.numpy(), w, method="cheb")
        assert sem.device.type == device
        # the unit effects bias lambda down (0.25 seen); LMC_RE detects them
        assert 0.2 < sem.lam < 0.3 and sem.bsk["Statistic"][0] > 20


class TestSpsearch:
    """From torchspreg/tests/test_spsearch.py."""

    @pytest.mark.parametrize("device", ["cpu", *ACCEL])
    def test_scale_raster(self, device):
        """stge_classic recovers SAR, SEM and SARAR at n = 10^6 (rook raster)."""
        op, ys, x = _raster(1000)
        acc = op.to(device, device_dtype(device))
        assert acc.n == 10**6 and acc.dtype in (torch.float32, torch.float64)
        _recovers(acc, ys, x, atol=0.01)
