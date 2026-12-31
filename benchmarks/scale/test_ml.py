"""Scale benchmarks: ml (moved from torchspreg/tests, #126)."""

import warnings

import numpy as np
import pytest
import torch
from _utils import ACCEL, device_dtype

import torchspreg
from torchspreg import ChebLogDet, RasterWeights, dgp, resolvent
from torchspreg.impacts import spmultiplier
from torchspreg.models import spatial_lags


def _np(t):
    return t.detach().cpu().numpy()


_SCALE = {}


def _scale_reference():
    if "ref" not in _SCALE:  # high-probe reference, CPU float64
        op = RasterWeights(np.ones((1000, 1000), bool), "queen")
        ld = ChebLogDet(op, order=30, probes=64, probe_batch=16, seed=11)
        _SCALE["ref"] = spmultiplier(op, 0.5, "full", logdet=ld)
    return _SCALE["ref"]


class TestSlx:
    """From torchspreg/tests/test_slx.py."""

    @pytest.mark.parametrize("device", ["cpu", *ACCEL])
    def test_sdm_cheb_raster(self, device):
        """Spatial Durbin with method='cheb' at n = 10^6 on a raster."""
        dtype = device_dtype(device)
        op = RasterWeights(np.ones((1000, 1000), bool), "queen", device, dtype)
        g = torch.Generator().manual_seed(0)
        x = torch.randn(op.n, 2, generator=g, dtype=torch.float64)
        xd = x.to(dtype).to(device)
        WX, _ = spatial_lags(op, xd, 1)
        eps = (
            torch.randn(op.n, 1, generator=g, dtype=torch.float64).to(dtype).to(device)
        )
        b, gam = torch.tensor([[1.0], [-0.5]]), torch.tensor([[0.3], [0.2]])
        rhs = 1.0 + xd @ b.to(dtype).to(device) + WX @ gam.to(dtype).to(device) + eps
        y = resolvent(op, 0.6, rhs)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", torchspreg.PrecisionWarning)
            m = torchspreg.ML_Lag(
                _np(y).astype(float), x.numpy(), op, slx_lags=1, method="cheb"
            )
        assert m.betas.shape == (6, 1) and m.vm.shape == (6, 6)
        np.testing.assert_allclose(
            m.betas[:, 0], [1.0, 1.0, -0.5, 0.3, 0.2, 0.6], atol=0.02
        )
        stat, p = m.cfh_test
        assert np.isfinite(stat) and 0.0 <= p <= 1.0
        assert m.device.type == device


class TestImpacts:
    """From torchspreg/tests/test_impacts.py."""

    @pytest.mark.parametrize("device", ["cpu", *ACCEL])
    def test_full_scale_raster(self, device):
        dtype = torch.float64 if device == "cpu" else torch.float32
        op = RasterWeights(np.ones((1000, 1000), bool), "queen", device, dtype)
        ld = ChebLogDet(op, order=30, probes=16, probe_batch=16, seed=3)
        m = spmultiplier(op, 0.5, "full", logdet=ld)
        ref = _scale_reference()
        assert m.how == "stochastic" and m.adi_se > 0
        assert abs(m.adi - ref.adi) < 3 * np.hypot(m.adi_se, ref.adi_se)


class TestMess:
    """Matrix exponential spatial specification (#245)."""

    @pytest.mark.parametrize("device", ["cpu", *ACCEL])
    def test_mess_raster(self, device):
        """The fit and its impacts recover the truth at n = 10^6."""
        op = RasterWeights(
            np.ones((1000, 1000), bool), "queen", device, device_dtype(device)
        )
        x = dgp.make_x(0, op.n, mu=[0, 0], varu=[1, 1], method="normal")
        y = dgp.dgp_mess(dgp.make_error(1, op.n), dgp.make_xb(x, [1, 2, -1]), op, 0.7)
        m = torchspreg.ML_MESS(_np(y).astype(float), _np(x), op)
        z = (m.betas[:, 0] - [1.0, 2.0, -1.0, np.log(0.3)]) / m.std_err
        assert np.abs(z).max() < 4
        total = m.impacts["full"].total
        np.testing.assert_allclose(total, np.array([2.0, -1.0]) / 0.3, rtol=0.01)
        assert m.device.type == device
