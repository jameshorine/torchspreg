"""Scale benchmarks: regimes (moved from torchspreg/tests, #126)."""

import functools
import time

import numpy as np
import pytest
import scipy.sparse as sp
import torch
from _utils import ACCEL, DEVICES, device_dtype
from scipy.spatial import Delaunay

import torchspreg
from torchspreg import (
    GM_Lag_Regimes,
    OLS_Regimes,
    RasterWeights,
    Skater_reg,
    SparseWeights,
    TSLS_Regimes,
    resolvent,
)
from torchspreg import error_sp_regimes as M
from torchspreg import regimes as R

STRUCT = (
    "row_standardized",
    "symmetric_pattern",
    "symmetrizable",
    "n_unit",
    "n_negunit",
    "n_isolates",
)


def _scale_data(n, nr, seed=0):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g, dtype=torch.float64)  # noqa: E731
    reg = torch.randint(0, nr, (n,), generator=g)
    x, q, v = r(n, 2), r(n, 2), r(n, 1)
    yend = q[:, :1] + 0.5 * q[:, 1:] + v
    slope = -1.0 + reg[:, None].double() / nr
    y = 1.0 + x @ torch.tensor([[1.0], [-1.0]], dtype=torch.float64)
    y = y + slope * yend + v + r(n, 1)
    return y.numpy(), x.numpy(), yend.numpy(), q.numpy(), reg.numpy(), slope


def _raster_error_sp_regimes(side, seed=0):
    n = side * side
    op = RasterWeights(np.ones((side, side), bool), "rook")
    quad = (np.arange(side)[:, None] >= side // 2) * 2 + (
        np.arange(side)[None, :] >= side // 2
    )
    reg = quad.ravel()
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 2))
    u = resolvent(op, 0.4, torch.from_numpy(rng.normal(size=n))).numpy()
    xb = 1.0 + (1.0 + 0.25 * reg) * x[:, 0] - x[:, 1] + u
    y_sarar = resolvent(op, 0.3, torch.from_numpy(xb)).numpy()[:, None]
    return op, reg, x, xb[:, None], y_sarar


def _raster_sar(side, rho, device="cpu"):
    rng = np.random.default_rng(0)
    mask = np.ones((side, side), dtype=bool)
    op = RasterWeights(mask, device=device, dtype=device_dtype(device))
    rows, cols = np.indices((side, side))
    regimes = ((rows >= side // 2) * 2 + (cols >= side // 2)).ravel()
    x = rng.normal(size=(op.n, 2))
    b = np.array([[1.0, 2.0, -1.0], [0.5, 1.0, 0.0], [2.0, -1.0, 1.0], [0.0, 0.5, 0.5]])
    xb = b[regimes, 0] + (x * b[regimes, 1:]).sum(1) + rng.normal(size=op.n)
    rho_i = np.asarray(rho)[regimes]
    blocks = R.restrict(op.to("cpu", torch.float64), regimes)
    y = xb.copy()
    for _ in range(80):  # y = (I - D W_r)^-1 X b by fixed point
        y = xb + rho_i * blocks.matmat(torch.from_numpy(y[:, None])).numpy().ravel()
    return op, y[:, None], x, regimes


def _regime_dgp(n, labels, rng):
    x = rng.normal(size=(n, 2))
    b = np.array(
        [[1.0, 2.0, -1.0], [3.0, -1.0, 1.0], [-2.0, 0.5, 2.0], [0.0, -2.0, -2.0]]
    )
    bb = b[labels]
    y = bb[:, 0] + (bb[:, 1:] * x).sum(axis=1) + 0.5 * rng.normal(size=n)
    return y[:, None], x


def _agreement(a, b):
    """Share of observations whose regime matches under the best label map."""
    k = int(max(a.max(), b.max())) + 1
    table = np.zeros((k, k), dtype=np.int64)
    np.add.at(table, (a, b), 1)
    return table.max(axis=1).sum() / a.size


@functools.cache
def _polygons():
    """n = 10^5 Delaunay neighbours (queen contiguity of Voronoi polygons)."""
    rng = np.random.default_rng(0)
    n = 100_000
    pts = rng.random((n, 2))
    tri = Delaunay(pts).simplices
    i = np.r_[tri[:, 0], tri[:, 1], tri[:, 2]]
    j = np.r_[tri[:, 1], tri[:, 2], tri[:, 0]]
    A = sp.csr_array((np.ones(i.size), (i, j)), shape=(n, n))
    A = ((A + A.T) > 0).astype(np.float64)
    truth = (pts[:, 0] > 0.5) * 2 + (pts[:, 1] > 0.5)
    y, x = _regime_dgp(n, truth, rng)
    return A, pts, truth, y, x, 1_000


@functools.cache
def _raster_skater_reg():
    """n = 10^6 cells, 1000 x 1000 rook."""
    rng = np.random.default_rng(0)
    side = 1000
    op = RasterWeights(np.ones((side, side), dtype=bool), contiguity="rook")
    rows, cols = np.indices((side, side))
    truth = ((rows >= side // 2) * 2 + (cols >= side // 2)).ravel()
    coords = np.c_[rows.ravel(), cols.ravel()] / side
    y, x = _regime_dgp(op.n, truth, rng)
    return op, coords, truth, y, x, 10_000


@functools.cache
def _scale_fit(case, device):
    w, data, truth, y, x, quorum = {
        "polygons": _polygons,
        "raster": _raster_skater_reg,
    }[case]()
    t0 = time.perf_counter()
    res = Skater_reg().fit(
        4, w, data, {"reg": "OLS", "y": y, "x": x}, quorum=quorum,
        device=device, dtype=device_dtype(device),
    )  # fmt: skip
    return res, time.perf_counter() - t0


class TestRegimes:
    """From torchspreg/tests/test_regimes.py."""

    @pytest.mark.parametrize("contiguity", ["queen", "rook"])
    def test_raster_restrict_1000(self, contiguity):
        lab = np.zeros((1000, 1000), dtype=int)
        lab[:500, 500:], lab[500:, :500], lab[500:, 500:] = 1, 2, 3
        op = RasterWeights(np.ones((1000, 1000), bool), contiguity).restrict(lab)
        sw = SparseWeights(op.to_scipy())
        for key in STRUCT:
            assert getattr(op, key) == getattr(sw, key), key
        assert op.n_unit == 4 and op.n_isolates == 0
        assert op.trace_w2 == pytest.approx(sw.trace_w2, rel=1e-12)

    @pytest.mark.parametrize("device", DEVICES)
    def test_segment_gram_1e7(self, device):
        n, nr = 10**7, 1000
        g = torch.Generator().manual_seed(0)
        idx = torch.randint(0, nr, (n,), generator=g)
        X = torch.randn(n, 3, generator=g, dtype=torch.float64)
        y = X.sum(1)
        dtype = device_dtype(device)
        seg = R.segment_gram(
            X.to(device, dtype), idx.to(device), nr, y.to(device, dtype)
        )
        Xn, ix = X.numpy(), idx.numpy()
        ref = np.stack(
            [
                np.stack(
                    [np.bincount(ix, Xn[:, a] * Xn[:, b], nr) for b in range(3)], 1
                )
                for a in range(3)
            ],
            1,
        )
        tol = 1e-12 if dtype == torch.float64 else 1e-5
        assert np.abs(seg.xtx - ref).max() <= tol * np.abs(ref).max()
        atol = 3 * tol * np.abs(ref).max()  # y = X.sum(1)
        np.testing.assert_allclose(seg.xty, ref.sum(2), rtol=0, atol=atol)
        np.testing.assert_array_equal(seg.counts, np.bincount(ix, minlength=nr))


class TestOlsRegimes:
    """From torchspreg/tests/test_ols_regimes.py."""

    @pytest.mark.parametrize("device", DEVICES)
    def test_scale_1e6_100_regimes(self, device):
        """Acceptance: n = 10^6, R = 100 (10 x 10 blocks of a raster)."""
        side, blocks = 1000, 10
        n = side * side
        rng = np.random.default_rng(0)
        i, j = np.divmod(np.arange(n), side)
        regimes = (i // (side // blocks)) * blocks + j // (side // blocks)
        x = rng.standard_normal((n, 2))
        coef = rng.normal(size=(100, 3))
        y = coef[regimes, 0] + (x * coef[regimes, 1:]).sum(1) + rng.standard_normal(n)
        dtype = device_dtype(device)
        op = RasterWeights(
            np.ones((side, side), dtype=bool), device=device, dtype=dtype
        )
        for kw in (dict(), dict(regime_err_sep=False, spat_diag=True, moran=True)):
            m = OLS_Regimes(
                y[:, None], x, regimes, op, device=device, dtype=dtype, **kw
            )
            assert m.device.type == device and m.betas.shape == (300, 1)
            np.testing.assert_allclose(m.betas.reshape(100, 3), coef, atol=0.06)
            assert m.chow.regi.shape == (3, 2) and m.chow.joint[1] < 1e-10
        assert abs(m.moran_res[1]) < 4  # no spatial dependence in the errors


class TestTwoslsRegimes:
    """From torchspreg/tests/test_twosls_regimes.py."""

    @pytest.mark.parametrize("device", ["cpu", *ACCEL])
    def test_scale(self, device):
        """n = 10^6, R = 100 (K = 400 coefficients); no n x n or n x K dense array."""
        n, nr = 10**6, 100
        y, x, yend, q, reg, slope = _scale_data(n, nr)
        dtype = device_dtype(device)
        side = 1000
        from torchspreg import RasterWeights

        op = RasterWeights(np.ones((side, side), bool), "rook").to(device, dtype)
        t0 = time.perf_counter()
        pooled = TSLS_Regimes(
            y, x, yend, q, reg, w=op, robust="ogmm", spat_diag=True, device=device,
            dtype=dtype,
        )  # fmt: skip
        sep = TSLS_Regimes(
            y, x, yend, q, reg, w=op, regime_err_sep=True, robust="white",
            spat_diag=True, device=device, dtype=dtype,
        )  # fmt: skip
        elapsed = time.perf_counter() - t0
        assert pooled.k == 4 * nr and pooled.z.shape == (n, 4 * nr)
        truth = slope.numpy()[np.unique(reg, return_index=True)[1], 0]
        yend_b = pooled.betas[3 * nr :, 0]
        np.testing.assert_allclose(yend_b, truth, atol=0.05)
        np.testing.assert_allclose(sep.betas[3::4, 0], truth, atol=0.05)
        assert 0 <= pooled.ak_test[1] <= 1 and pooled.chow.joint[1] < 1e-12
        if device != "cpu":
            ref = TSLS_Regimes(y, x, yend, q, reg, w=op.to("cpu", torch.float64),
                               robust="ogmm", spat_diag=True)  # fmt: skip
            np.testing.assert_allclose(pooled.betas, ref.betas, rtol=1e-3, atol=1e-4)
            np.testing.assert_allclose(pooled.ak_test[0], ref.ak_test[0], rtol=1e-2)
        assert elapsed < 600


class TestTwoslsSpRegimes:
    """From torchspreg/tests/test_twosls_sp_regimes.py."""

    @pytest.mark.parametrize("device", ["cpu", *ACCEL])
    def test_scale(self, device):
        """n = 10^6 raster with 4 regimes (quadrants); no n x n object."""
        side, rho = 1000, 0.4
        n = side * side
        dtype = device_dtype(device)
        op64 = RasterWeights(np.ones((side, side), bool), "rook")
        quad = (np.arange(side)[:, None] >= side // 2) * 2 + (
            np.arange(side)[None, :] >= side // 2
        )
        reg = quad.ravel()
        rng = np.random.default_rng(0)
        x = rng.normal(size=(n, 2))
        slope = 1.0 + 0.25 * reg
        xb = 1.0 + slope * x[:, 0] - x[:, 1] + rng.normal(size=n)
        # y = (I - rho W_r)^-1 xb on the regime-restricted W (block diagonal)
        union = R.restrict(op64, reg)
        from torchspreg import resolvent

        y = resolvent(union, rho, torch.from_numpy(xb)).numpy()[:, None]
        op = op64.to(device, dtype)
        t0 = time.perf_counter()
        sep = GM_Lag_Regimes(y, x, reg, w=op, regime_lag_sep=True, device=device,
                             dtype=dtype)  # fmt: skip
        pooled = GM_Lag_Regimes(y, x, reg, w=op, device=device, dtype=dtype,
                                spat_impacts=None)  # fmt: skip
        elapsed = time.perf_counter() - t0
        rhos = [float(sep.multi[r].rho[0]) for r in sep.regimes_set]
        np.testing.assert_allclose(rhos, rho, atol=0.03)
        np.testing.assert_allclose(
            sep.betas[1::4, 0], 1.0 + 0.25 * np.arange(4), atol=0.02
        )
        assert pooled.z.shape == (n, 13) and abs(float(pooled.rho[0]) - rho) < 0.05
        assert all(0 <= m.ak_test[1] <= 1 for m in sep.multi.values())
        assert elapsed < 300


class TestErrorSpRegimes:
    """From torchspreg/tests/test_error_sp_regimes.py."""

    @pytest.mark.parametrize("device", ["cpu", *ACCEL])
    def test_scale(self, device):
        """n = 10^6 raster with 4 regimes (quadrants); nothing n x n."""
        op64, reg, x, y, ys = _raster_error_sp_regimes(1000)
        dtype = device_dtype(device)
        op = op64.to(device, dtype)
        kw = dict(device=device, dtype=dtype)
        slopes = 1.0 + 0.25 * np.arange(4)
        t0 = time.perf_counter()
        for cls in (M.GM_Error_Regimes, M.GM_Error_Het_Regimes):
            pooled = cls(y, x, reg, op, **kw)
            sep = cls(y, x, reg, op, regime_err_sep=True, **kw)
            np.testing.assert_allclose(pooled.betas[1:12:3, 0], slopes, atol=0.01)
            assert abs(pooled.betas[-1, 0] - 0.4) < 0.02
            kb = sep.betas.shape[0] // 4
            np.testing.assert_allclose(sep.betas[kb - 1 :: kb, 0], 0.4, atol=0.03)
            assert pooled.x.shape == (op.n, 12)
        combo = M.GM_Combo_Het_Regimes(ys, x, reg, w=op, **kw)
        assert abs(float(combo.rho[0]) - 0.3) < 0.02
        assert abs(combo.betas[-1, 0] - 0.4) < 0.03
        sep = M.GM_Combo_Regimes(ys, x, reg, w=op, regime_lag_sep=True, **kw)
        assert len(sep.multi) == 4 and sep.predy_e.shape == (op.n, 1)
        assert time.perf_counter() - t0 < 240

    @pytest.mark.parametrize("device", ["cpu", *ACCEL])
    def test_scale_hom(self, device):
        """Hom variants: n = 10^6 raster with 4 regimes (quadrants); nothing n x n."""
        op64, reg, x, y, ys = _raster_error_sp_regimes(1000)
        dtype = device_dtype(device)
        op = op64.to(device, dtype)
        kw = dict(device=device, dtype=dtype)
        slopes = 1.0 + 0.25 * np.arange(4)
        t0 = time.perf_counter()
        pooled = M.GM_Error_Hom_Regimes(y, x, reg, op, **kw)
        sep = M.GM_Error_Hom_Regimes(y, x, reg, op, regime_err_sep=True, **kw)
        np.testing.assert_allclose(pooled.betas[1:12:3, 0], slopes, atol=0.01)
        assert abs(pooled.betas[-1, 0] - 0.4) < 0.02
        assert pooled.vm.shape == (13, 13)
        np.testing.assert_allclose(sep.betas[3::4, 0], 0.4, atol=0.03)
        combo = M.GM_Combo_Hom_Regimes(ys, x, reg, w=op, **kw)
        assert abs(float(combo.rho[0]) - 0.3) < 0.02
        assert abs(combo.betas[-1, 0] - 0.4) < 0.03
        # x2 treated as endogenous, instrumented by a noisy copy
        q = x[:, 1:] + np.random.default_rng(3).normal(scale=0.5, size=(op.n, 1))
        endog = M.GMM_Error_Regimes(y, x[:, :1], reg, op, yend=x[:, 1:], q=q,
                                    estimator="hom", **kw)  # fmt: skip
        assert abs(endog.betas[-1, 0] - 0.4) < 0.03
        assert time.perf_counter() - t0 < 240


class TestMlRegimes:
    """From torchspreg/tests/test_ml_regimes.py."""

    @pytest.mark.parametrize("device", ["cpu", *ACCEL])
    def test_separate_cheb_scale(self, device):
        """n = 10^6 raster, 4 regimes, separate fits with per-regime Chebyshev."""
        rho = [0.3, 0.5, 0.6, 0.4]
        op, y, x, regimes = _raster_sar(1000, rho, device)
        m = torchspreg.ML_Lag_Regimes(
            y, x, regimes, op, method="cheb", regime_lag_sep=True, spat_impacts=None,
            dtype=device_dtype(device),
        )  # fmt: skip
        assert m.n == 10**6 and m.betas.shape == (16, 1)
        np.testing.assert_allclose(m.betas[3::4].ravel(), rho, atol=0.01)
        assert m.chow.joint[1] < 1e-10


class TestSkaterReg:
    """From torchspreg/tests/test_skater_reg.py."""

    @pytest.mark.parametrize("case", ["polygons", "raster"])
    @pytest.mark.parametrize("device", DEVICES)
    def test_scale(self, case, device):
        """Four regimes; cuts follow the MST of the coordinates, so recovery is
        partial. Accelerators match the CPU run."""
        _, _, truth, y, x, _ = {"polygons": _polygons, "raster": _raster_skater_reg}[
            case
        ]()
        res, seconds = _scale_fit(case, device)
        assert seconds < 120
        assert _agreement(truth, res.current_labels_) > 0.85
        scores = np.array([d.score for _, d in res._trace[1:]])
        assert (np.diff(scores) < 0).all()
        exact = Skater_reg().score_spreg(
            data_reg={"reg": "OLS", "y": y, "x": x}, all_labels=res.current_labels_
        )[0]
        np.testing.assert_allclose(
            scores[-1], exact, rtol=1e-4 if device != "cpu" else 1e-10
        )
        if device != "cpu":
            cpu, _ = _scale_fit(case, "cpu")
            assert _agreement(cpu.current_labels_, res.current_labels_) > 0.999
            cpu_scores = [d.score for _, d in cpu._trace[1:]]
            np.testing.assert_allclose(scores, cpu_scores, rtol=1e-4)
