"""Scale benchmarks: operators (moved from torchspreg/tests, #126)."""

import math

import numpy as np
import pytest
import torch
from _utils import ACCEL

from torchspreg import RasterWeights, operators, resolvent
from torchspreg import dgp as td
from torchspreg.impacts import i_multipliers
from torchspreg.operators import A1Operator

RTOL = 1e-12
SCALARS = ("s0", "s1", "trace_wtw", "trace_w2", "trace_wtww", "frob_wtw")
_CENTRE = {}


def _holes(shape, seed=0, frac=0.15):
    mask = np.random.default_rng(seed).random(shape) > frac
    mask[10:14, 20:30] = False  # a block hole
    return mask


def _small_centre(rho):
    """Probing and exact diagonal at the centre of a 101 x 101 queen raster."""
    if rho not in _CENTRE:
        op = RasterWeights(np.ones((101, 101), bool), "queen")
        i = 50 * 101 + 50
        probe = i_multipliers(op, rho, diag="probing")["Direct"].to_numpy()[i]
        e = torch.zeros(op.n, 1, dtype=torch.float64)
        e[i] = 1.0
        _CENTRE[rho] = probe, float(resolvent(op, rho, e)[i, 0])
    return _CENTRE[rho]


class TestDgp:
    """From torchspreg/tests/test_dgp.py."""

    @pytest.mark.parametrize("device", ["cpu", *ACCEL])
    def test_scale_raster(self, device):
        dtype = torch.float64 if device == "cpu" else torch.float32
        tol = 1e-9 if device == "cpu" else 1e-4
        op = RasterWeights(np.ones((1000, 1000), bool), "queen", device, dtype)
        x = td.make_x(
            0, op.n, mu=[0, 0], varu=[1, 1], method="normal", device=device, dtype=dtype
        )
        xb = td.make_xb(x, [1.0, 2.0, -1.0])
        u = td.make_error(1, op.n, reps=2, device=device, dtype=dtype)
        y = td.dgp_lag(u, xb, op, rho=0.7)
        assert y.shape == (op.n, 2) and y.device.type == device
        resid = y - 0.7 * op.matmat(y) - (xb + u)
        assert resid.abs().max().item() < tol * y.abs().max().item()
        alpha = math.log(1 - 0.7)
        y = td.dgp_mess(u, xb, op, rho=0.7)  # e^{-alpha W} v; undo with e^{alpha W}
        back = td._expm_action(op, alpha, y)
        assert (back - (xb + u)).abs().max().item() < tol * y.abs().max().item()


class TestResolventTranspose:
    """From torchspreg/tests/test_resolvent_transpose.py."""

    @pytest.mark.parametrize("device", ["cpu", *ACCEL])
    def test_transpose_scale(self, device):
        dtype = torch.float64 if device == "cpu" else torch.float32
        op = RasterWeights(np.ones((1000, 1000), bool), "queen", device, dtype)
        b = torch.randn(op.n, 1, generator=torch.Generator().manual_seed(0))
        b = b.to(dtype).to(device)
        # correctness at scale; relative speed is a benchmark question, not a test
        x = resolvent(op, 0.9, b, transpose=True)
        resid = (x - 0.9 * op.rmatmat(x) - b).abs().max().item()
        assert resid < (1e-9 if device == "cpu" else 1e-3)


class TestIMultipliers:
    """From torchspreg/tests/test_i_multipliers.py."""

    @pytest.mark.parametrize("device", ["cpu", *ACCEL])
    def test_scale_raster_1e6(self, device):
        dtype = torch.float64 if device == "cpu" else torch.float32
        rho = 0.6
        op = RasterWeights(np.ones((1000, 1000), bool), "queen", device, dtype)
        out = i_multipliers(op, rho)
        assert out.attrs["diag"] == "probing" and len(out) == 1_000_000
        rtol = 1e-10 if device == "cpu" else 1e-4
        np.testing.assert_allclose(
            out["Direct"] + out["EofNbrs"], 1.0 / (1.0 - rho), rtol=rtol
        )
        tot_on = (out["Direct"] + out["EonNbrs"]).mean()
        assert tot_on == pytest.approx(1.0 / (1.0 - rho), rel=rtol)
        # far from the edges, the entries are those of the infinite lattice
        probe, exact = _small_centre(rho)
        centre = out["Direct"].to_numpy()[500 * 1000 + 500]
        assert centre == pytest.approx(probe, rel=rtol)
        assert abs(centre - exact) <= out.attrs["direct_bound"]


class TestTraces:
    """From torchspreg/tests/test_traces.py (the suite keeps a 100 x 100 run)."""

    @pytest.mark.parametrize("holes", [False, True])
    @pytest.mark.parametrize("contiguity", ["rook", "queen"])
    def test_raster_million_cells_without_csr(self, monkeypatch, contiguity, holes):
        shape = (1000, 1000)
        mask = _holes(shape, seed=3) if holes else np.ones(shape, dtype=bool)
        r = RasterWeights(mask, contiguity=contiguity)
        assert r.n > 800_000
        # any CSR construction (or SciPy at all) from here on fails
        monkeypatch.setattr(operators, "sp", None)
        monkeypatch.setattr(RasterWeights, "to_scipy", None)
        vals = {key: getattr(r, key) for key in SCALARS}
        assert vals["s0"] == r.n - r.n_isolates
        np.testing.assert_allclose(vals["s1"], vals["trace_wtw"] + vals["trace_w2"])
        np.testing.assert_allclose(
            float(r.diag_wtw.sum()), vals["trace_wtw"], rtol=RTOL
        )
        if contiguity == "rook":
            assert vals["trace_wtww"] == 0.0  # bipartite: odd traces vanish
        ones = torch.ones(r.n, dtype=torch.float64)
        for key, kind in operators._TRACE_FORM.items():
            np.testing.assert_allclose(
                r.hadamard_form(ones, kind), vals[key], rtol=RTOL
            )
        a1 = A1Operator(r, "het")
        assert np.isfinite(a1.trace_sq) and np.isfinite(a1.psi_het(ones)).all()
