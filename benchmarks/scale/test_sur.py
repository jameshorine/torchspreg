"""Scale benchmarks: sur (moved from torchspreg/tests, #126)."""

import time

import libpysal
import numpy as np
import pytest
import scipy.sparse as sp
import spreg.diagnostics_sur as ref_diag
import spreg.summary_output
import torch
from _parity import assert_close as _assert_close
from _parity import assert_summary_close
from _utils import ACCEL, device_dtype

from torchspreg import RasterWeights, SURlagIV, resolvent
from torchspreg import diagnostics_sur as D
from torchspreg.sur import SUR, BaseSUR, BaseThreeSLS
from torchspreg.sur_error import SURerrorGM, SURerrorML

RTOL = 1e-8


def assert_close(a, b, where="", rtol=RTOL):
    """:func:`_parity.assert_close` that also compares sparse matrices and text."""
    if isinstance(a, dict):
        assert a.keys() == b.keys(), where
        for k in a:
            assert_close(a[k], b[k], f"{where}[{k!r}]", rtol)
    elif isinstance(a, list | tuple):
        assert type(a) is type(b) and len(a) == len(b), where
        for i, (u, v) in enumerate(zip(a, b, strict=True)):
            assert_close(u, v, f"{where}[{i}]", rtol)
    elif sp.issparse(a):
        assert sp.issparse(b), where
        assert_close(a.toarray(), b.toarray(), where, rtol)
    elif isinstance(a, str) and "\n" in a:
        assert_summary_close(a, b)
    else:
        _assert_close(a, b, rtol, 1e-10, where)


def _system(n, n_eq, k, seed=0, dtype=torch.float32):
    """``n_eq`` equations with correlated errors; true coefficients alternate."""
    g = torch.Generator().manual_seed(seed)
    L = torch.linalg.cholesky(0.5 * torch.eye(n_eq, dtype=torch.float64) + 0.5)
    E = (torch.randn(n, n_eq, generator=g, dtype=torch.float64) @ L.T).to(dtype)
    beta = torch.linspace(1.0, -1.0, k, dtype=dtype)[:, None]
    bigX, bigy = {}, {}
    for r in range(n_eq):
        X = torch.randn(n, k, generator=g, dtype=torch.float64).to(dtype)
        X[:, 0] = 1.0
        X[:, 1] += 50.0  # a large mean: the Gram is centred before its products
        bigX[r], bigy[r] = X, X @ beta + E[:, r : r + 1]
    return bigy, bigX, beta.double().numpy().ravel()


def _raster_system(side, n_eq, seed=2):
    """``n_eq`` equations on a ``side x side`` rook raster; the first two have
    spatial dependence (``y + 0.05 W y``; errors ``e + 0.3 W e``)."""
    op = RasterWeights(np.ones((side, side), bool), "rook")
    bigy, bigX, beta = _system(side * side, n_eq, 4, seed=seed, dtype=torch.float64)
    bigy[0] = bigy[0] + 0.05 * op.matmat(bigy[0])
    e = bigy[1] - bigX[1] @ torch.as_tensor(beta)[:, None]
    bigy[1] = bigy[1] + 0.3 * op.matmat(e)
    return op, bigy, bigX


def _simulate(op, n_eq, lam, seed=0, k=2):
    """Spatial error SUR data: correlated errors filtered by (I - lam_r W)^-1."""
    n = op.n
    rng = np.random.default_rng(seed)
    cov = 0.5 * np.ones((n_eq, n_eq)) + 0.5 * np.eye(n_eq)
    eps = rng.normal(size=(n, n_eq)) @ np.linalg.cholesky(cov).T
    bigX, bigy = {}, {}
    beta = np.arange(1, k + 2, dtype=float).reshape(-1, 1)
    for r in range(n_eq):
        X = np.column_stack([np.ones(n), rng.normal(size=(n, k))])
        e = torch.from_numpy(np.ascontiguousarray(eps[:, [r]]))
        u = resolvent(op, lam[r], e.to(op.device, op.dtype)).cpu().double().numpy()
        bigX[r], bigy[r] = X, X @ beta + u
    return bigy, bigX, beta


def _raster_lag_system(side, n_eq, rho, seed=3):
    """``y_r = (I - rho_r W)^-1 (X_r b + e_r)`` on a rook raster, errors
    correlated across equations (0.5); the inverse as a Neumann series."""
    op = RasterWeights(np.ones((side, side), bool), "rook")
    n = side * side
    gen = torch.Generator().manual_seed(seed)
    L = torch.linalg.cholesky(0.5 * torch.eye(n_eq, dtype=torch.float64) + 0.5)
    E = torch.randn(n, n_eq, generator=gen, dtype=torch.float64) @ L.T
    beta = torch.tensor([[1.0], [2.0], [-1.0]], dtype=torch.float64)
    bigX, bigy = {}, {}
    for r in range(n_eq):
        X = torch.randn(n, 3, generator=gen, dtype=torch.float64)
        X[:, 0] = 1.0
        bigX[r] = X
        u = X @ beta + E[:, r : r + 1]
        y, term = u.clone(), u
        for _ in range(60):
            term = rho[r] * op.matmat(term)
            y = y + term
        bigy[r] = y
    return op, bigy, bigX, beta.numpy().ravel()


class TestSur:
    """From torchspreg/tests/test_sur.py."""

    @pytest.mark.parametrize("device", ["cpu", *ACCEL])
    def test_scale(self, device):
        """n = 10^6, 5 equations: one streamed Gram; iterations cost no passes."""
        dtype = device_dtype(device)
        bigy, bigX, beta = _system(10**6, 5, 6)
        t0 = time.perf_counter()
        reg = BaseSUR(
            {r: v.to(dtype).to(device) for r, v in bigy.items()},
            {r: v.to(dtype).to(device) for r, v in bigX.items()},
            iter=True,
        )
        assert time.perf_counter() - t0 < 120
        assert reg.device.type == device and reg.bigE.shape == (10**6, 5)
        se = np.sqrt(np.diag(reg.varb)).reshape(5, -1)
        for r in range(5):  # within 5 standard errors (the intercept's is ~0.05)
            assert np.all(np.abs(reg.bSUR[r].ravel() - beta) < 5 * se[r])
        np.testing.assert_allclose(reg.corr[0, 1], 0.5, atol=5e-3)
        if device != "cpu":
            ref = BaseSUR(
                {r: v.double() for r, v in bigy.items()},
                {r: v.double() for r, v in bigX.items()},
                iter=True,
            )
            assert_close(ref.bSUR, reg.bSUR, rtol=1e-4)
            np.testing.assert_allclose(reg.varb, ref.varb, rtol=1e-4, atol=1e-12)
            np.testing.assert_allclose(reg.ldetS1, ref.ldetS1, rtol=1e-5)

    @pytest.mark.parametrize("device", ["cpu", *ACCEL])
    def test_scale_three_sls(self, device):
        """3SLS at n = 10^6 with 5 equations."""
        dtype = device_dtype(device)
        bigy, bigX, _ = _system(10**6, 5, 4, seed=1)
        bigq = {r: bigX[r][:, 2:] ** 2 for r in range(5)}
        yend = {r: bigX[r][:, 2:3] ** 2 + bigy[(r + 1) % 5] * 0.0 for r in range(5)}
        cast = lambda d: {r: v.to(dtype).to(device) for r, v in d.items()}  # noqa: E731
        reg = BaseThreeSLS(cast(bigy), cast(bigX), cast(yend), cast(bigq))
        assert reg.device.type == device and reg.varb.shape == (25, 25)
        if device != "cpu":
            ref = BaseThreeSLS(
                *[
                    {r: v.double() for r, v in d.items()}
                    for d in (bigy, bigX, yend, bigq)
                ]
            )
            assert_close(ref.b3SLS, reg.b3SLS, rtol=1e-3)

    @pytest.mark.parametrize("device", ["cpu", *ACCEL])
    def test_scale_spatial_lm(self, device):
        """n = 10^6 rook raster, 5 equations: both LM tests from the stencil
        operator and its exact traces, against spreg's sparse ``W W`` and ``W'W``."""
        op, bigy, bigX = _raster_system(1000, 5)
        dtype = device_dtype(device)
        cast = lambda d: {r: v.to(dtype).to(device) for r, v in d.items()}  # noqa: E731
        t0 = time.perf_counter()
        reg = SUR(
            cast(bigy),
            cast(bigX),
            w=op.to(device, dtype),
            spat_diag=True,
            nonspat_diag=False,
            device=device,
            dtype=dtype,
        )
        assert time.perf_counter() - t0 < 120
        assert reg.device.type == device and reg.bigE.shape == (10**6, 5)
        if device == "cpu":
            W = libpysal.weights.lat2SW(1000, 1000, "rook", row_st=True).tocsr()
            y = {r: v.numpy() for r, v in bigy.items()}
            X = {r: v.numpy() for r, v in bigX.items()}
            args = (y, X, reg.bigE, reg.bigYP, reg.sig, reg.varb)
            assert_close(ref_diag.surLMe(5, W, reg.bigE, reg.sig), reg.lmEtest)
            assert_close(
                ref_diag.surLMlag(5, W, *args),
                D.surLMlag(5, W, *args, spreg_compat=True),
            )
            assert_close(D.surLMlag(5, W, *args), reg.lmlagtest)
            assert reg.lmEtest[0] > 1000 and reg.lmlagtest[0] > 1000
        else:
            ref = SUR(bigy, bigX, w=op, spat_diag=True, nonspat_diag=False)
            for attr in ("lmEtest", "lmlagtest"):
                np.testing.assert_allclose(
                    getattr(reg, attr)[0],
                    getattr(ref, attr)[0],
                    rtol=1e-3,
                    err_msg=attr,
                )


class TestSurError:
    """From torchspreg/tests/test_sur_error.py."""

    @pytest.mark.parametrize("device", ["cpu", *ACCEL])
    def test_scale_raster(self, device, quiet_precision):
        """n = 10^6 raster, 3 equations, method='cheb', vm from shared probes."""
        side = 1000
        dtype = device_dtype(device)
        op = RasterWeights(np.ones((side, side), bool), device=device, dtype=dtype)
        lam = [0.6, 0.3, -0.2]
        bigy, bigX, beta = _simulate(op, 3, lam, seed=2)
        t0 = time.perf_counter()
        reg = SURerrorML(
            bigy, bigX, op, method="cheb", vm=True, spat_diag=True, device=device,
            dtype=dtype,
        )  # fmt: skip
        elapsed = time.perf_counter() - t0
        se = reg.lamsetp[0].ravel()
        assert np.all(np.abs(reg.lamsur.ravel() - lam) < 4 * se + 2e-3)
        for r in range(3):
            np.testing.assert_allclose(reg.bSUR[r], beta, atol=0.01)
        assert reg.likrlambda[0] > 0 and reg.joinlam[0] > 0
        gm = SURerrorGM(bigy, bigX, op, device=device, dtype=dtype)
        np.testing.assert_allclose(gm.lamsur.ravel(), lam, atol=0.01)
        print(f"\nSURerrorML n=1e6 x 3 eq on {device}: {elapsed:.1f} s")


class TestSurLag:
    """From torchspreg/tests/test_sur_lag.py."""

    @pytest.mark.parametrize("device", ["cpu", *ACCEL])
    def test_scale(self, device):
        """n = 10^6 rook raster, 3 equations: the lags are stencil products, the
        3SLS one streamed Gram."""
        rho = [0.5, 0.3, 0.0]
        op, bigy, bigX, beta = _raster_lag_system(1000, 3, rho)
        dtype = device_dtype(device)
        cast = lambda d: {r: v.to(dtype).to(device) for r, v in d.items()}  # noqa: E731
        t0 = time.perf_counter()
        reg = SURlagIV(
            cast(bigy),
            cast(bigX),
            w=op.to(device, dtype),
            w_lags=2,
            spat_diag=True,
            device=device,
            dtype=dtype,
        )
        assert time.perf_counter() - t0 < 120
        assert reg.device.type == device and reg.bigE.shape == (10**6, 3)
        truth = [np.r_[beta, rho[r]] for r in range(3)]
        se = [reg.tsls_inf[r][:, 0] for r in range(3)]
        for r in range(3):  # within 5 standard errors
            assert np.all(np.abs(reg.b3SLS[r].ravel() - truth[r]) < 5 * se[r])
        np.testing.assert_allclose(reg.corr[0, 1], 0.5, atol=5e-3)
        assert reg.joinrho[0] > 1000
        if device == "cpu":  # spreg's estimator on the same data
            W = libpysal.weights.lat2SW(1000, 1000, "rook", row_st=True).tocsr()
            y = {r: v.numpy() for r, v in bigy.items()}
            X = {r: v.numpy() for r, v in bigX.items()}
            Wy = {r: W @ y[r] for r in range(3)}
            q = {
                r: np.hstack([W @ X[r][:, 1:], W @ (W @ X[r][:, 1:])]) for r in range(3)
            }
            ref = spreg.sur.BaseThreeSLS(y, X, Wy, q)
            assert_close(ref.b3SLS, reg.b3SLS)
            assert_close(ref.varb, reg.varb)
        else:
            ref = SURlagIV(bigy, bigX, w=op, w_lags=2, spat_diag=True)
            assert_close(ref.b3SLS, reg.b3SLS, rtol=1e-3)
            np.testing.assert_allclose(reg.joinrho[0], ref.joinrho[0], rtol=1e-3)
