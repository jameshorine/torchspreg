"""Spatial tests on probit residuals against spreg (#36)."""

import inspect
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import spreg
import spreg.diagnostics_probit as SPD  # noqa: N812
import torch
from _parity import assert_attribute_parity, assert_summary_close
from _utils import ACCEL, PROBIT_OPTIMS, device_dtype
from scipy import stats

from torchspreg import RasterWeights, SparseWeights, WeightsOperator
from torchspreg import diagnostics_probit as PD  # noqa: N812
from torchspreg.probit import Probit, fit_probit

#: issue #36 acceptance: rtol 1e-8 (closed form given the fit)
RTOL = 1e-8
TESTS = ("Pinkse_error", "KP_error", "PS_error")
NAMES = dict(name_y="CRIME", name_x=["INC", "HOVAL"], name_ds="columbus")
#: spreg's sp_tests takes obj_list (statsmodels input) in recent releases
HAS_OBJ_LIST = "obj_list" in inspect.signature(SPD.sp_tests).parameters


@pytest.fixture
def col(columbus):
    gdf = columbus["gdf"]
    return dict(
        columbus,
        yb=(gdf[["CRIME"]].to_numpy(float) > 40).astype(float),
        xp=gdf[["INC", "HOVAL"]].to_numpy(float),
    )


def _quiet(cls, *args, **kw):
    """spreg's probit warns (log(0), 0/0) at BFGS trial points."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return cls(*args, **kw)


def _close(ours, ref):
    for a, b in zip(ours, ref, strict=True):
        assert isinstance(a, np.ndarray) and a.shape == (2,)
        np.testing.assert_allclose(a, np.asarray(b, dtype=float), rtol=RTOL)


class _ProductsOnly(WeightsOperator):
    """Products only: traces and weighted forms fall back to Hutchinson."""

    def __init__(self, W):
        self._W = torch.from_numpy(W.toarray())
        self.n = W.shape[0]
        self.device, self.dtype = torch.device("cpu"), torch.float64

    def _matmat(self, X):
        return self._W @ X

    def _rmatmat(self, X):
        return self._W.T @ X


# ---------------------------------------------------------------------------
# spreg parity (acceptance: columbus CRIME > 40 ~ INC + HOVAL, rtol 1e-8)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("optim", PROBIT_OPTIMS)
def test_probit_spat_diag_parity(col, optim):
    kw = dict(optim=optim, spat_diag=True, name_w="queen", **NAMES)
    ref = _quiet(spreg.Probit, col["yb"], col["xp"], col["w"], **kw)
    ours = Probit(col["yb"], col["xp"], col["w"], **kw)
    tol = dict.fromkeys(set(vars(ref)) | {"vm"}, (RTOL, 1e-12))
    skip = ("mean_y", "std_y", "utu", "sig2n", "sig2n_k")
    assert_attribute_parity(ref, ours, tol, skip)
    assert_summary_close(ref.summary, ours.summary, rel=1e-8, abs=1e-12)
    assert "DIAGNOSTICS FOR SPATIAL DEPENDENCE" in ours.summary


def test_probit_spat_diag_graph_and_slx(col):
    kw = dict(spat_diag=True, slx_lags=1, name_w="queen", **NAMES)
    ref = _quiet(spreg.Probit, col["yb"], col["xp"], col["w"], **kw)
    ours = Probit(col["yb"], col["xp"], col["graph"], **kw)
    _close([getattr(ours, t) for t in TESTS], [getattr(ref, t) for t in TESTS])
    assert ours.summary == ref.summary


def test_sp_tests_regprob(col):
    ref = _quiet(spreg.Probit, col["yb"], col["xp"], col["w"])
    expected = SPD.sp_tests(regprob=ref)
    _close(PD.sp_tests(ref), expected)  # spreg's object as input
    ours = Probit(col["yb"], col["xp"], col["graph"])
    _close(PD.sp_tests(regprob=ours), expected)
    # the torch-native fit, weights given separately
    x = np.hstack([np.ones((ours.n, 1)), col["xp"]])
    _close(PD.sp_tests(fit_probit(col["yb"], x), w=col["graph"]), expected)
    _close(PD.sp_tests(ours, w=SparseWeights(col["w"].sparse)), expected)


@pytest.mark.skipif(not HAS_OBJ_LIST, reason="spreg's sp_tests has no obj_list")
def test_sp_tests_obj_list(col, capsys):
    """statsmodels' ProbitResults pieces (pandas Series), as spreg's example."""
    ref = _quiet(spreg.Probit, col["yb"], col["xp"], col["w"])
    s = lambda a: pd.Series(np.asarray(a).ravel())  # noqa: E731
    obj = [col["w"], s(ref.xb), s(ref.u_naive), s(ref.u_gen)]
    expected = SPD.sp_tests(obj_list=obj)
    printed = capsys.readouterr().out
    _close(PD.sp_tests(obj_list=obj), expected)
    assert capsys.readouterr().out == printed
    PD.sp_tests(obj_list=obj, verbose=False)
    assert capsys.readouterr().out == ""


def test_sp_tests_table_is_spregs(col):
    from spreg.output import _probit_out

    ref = _quiet(spreg.Probit, col["yb"], col["xp"], col["w"], spat_diag=True)
    expected = _probit_out(ref, sptests_only=True)
    assert PD._sp_tests_out(ref.Pinkse_error, ref.KP_error, ref.PS_error) == expected


@pytest.mark.parametrize("kind", ["W", "csr", "operator"])
def test_moran_kp_parity(col, kind):
    rng = np.random.default_rng(0)
    n = col["w"].n
    u = rng.standard_normal((n, 1))
    sig2i = rng.uniform(0.1, 0.25, (n, 1))
    w = {
        "W": col["w"],
        "csr": col["w"].sparse,
        "operator": SparseWeights(col["w"].sparse),
    }[kind]
    expected = SPD.moran_KP(col["w"], u, sig2i)
    np.testing.assert_allclose(PD.moran_KP(w, u, sig2i), expected, rtol=RTOL)
    # tensors and flat vectors
    got = PD.moran_KP(w, torch.from_numpy(u[:, 0]), torch.from_numpy(sig2i[:, 0]))
    np.testing.assert_allclose(got, expected, rtol=RTOL)


def test_unstandardized_weights_with_diagonal():
    """spreg's tests take any W; tr(WW) and tr(W'W) count the diagonal."""
    rng = np.random.default_rng(3)
    n = 40
    # a csr_matrix, as spreg takes; scipy 2.0 (dev) deprecates sparse.random and
    # attributes the warning to scipy._lib, outside conftest's test_ filter
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        W = sp.random(n, n, density=0.15, random_state=4, format="csr")
    u, s2 = rng.standard_normal((n, 1)), rng.uniform(0.1, 0.25, (n, 1))
    np.testing.assert_allclose(PD.moran_KP(W, u, s2), SPD.moran_KP(W, u, s2), rtol=RTOL)
    xb = rng.standard_normal((n, 1))
    Phi = stats.norm.cdf(xb)
    y = (rng.random((n, 1)) < Phi).astype(float)
    reg = SimpleNamespace(
        w=W,
        n=n,
        predy=Phi,
        phiy=stats.norm.pdf(xb),
        u_naive=y - Phi,
        u_gen=stats.norm.pdf(xb) * (y - Phi) / (Phi * (1 - Phi)),
    )
    _close(PD.sp_tests(reg), SPD.sp_tests(regprob=reg))


# ---------------------------------------------------------------------------
# exact traces, Hutchinson fallback, tails
# ---------------------------------------------------------------------------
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


def test_raster_equals_sparse():
    op, fit = _raster_fit((23, 31), lam=0.4)
    sw = SparseWeights(op.to_scipy())
    a, b = PD.sp_tests(fit, w=op), PD.sp_tests(fit, w=sw)
    for x, y in zip(a, b, strict=True):
        np.testing.assert_allclose(x, y, rtol=1e-10)
    # and spreg on the same pieces
    reg = SimpleNamespace(**{k: getattr(fit, k) for k in vars(fit)}, w=op.to_scipy())
    _close(a, SPD.sp_tests(regprob=reg))


def test_products_only_uses_hutchinson():
    op, fit = _raster_fit((20, 20), lam=0.5)
    exact = PD.sp_tests(fit, w=op)
    po = _ProductsOnly(op.to_scipy())
    est = PD.sp_tests(fit, w=po)
    assert {"trace_w2", "trace_wtw", "w*w", "w*wt"} <= set(po.estimate_se)
    # 64 probes, seed 0: measured 0.5%
    for x, y in zip(est, exact, strict=True):
        assert x[0] == pytest.approx(y[0], rel=0.05)


def test_tails_stay_finite():
    """spreg's 1 - Phi is 0 above xb = 8.3; Phi(-xb) is not."""
    n = 30
    W = sp.diags([np.ones(n - 1), np.ones(n - 1)], [-1, 1], format="csr") / 2.0
    W = sp.csr_array(W)
    W[0, 1] = W[n - 1, n - 2] = 1.0
    xb = np.linspace(-2.0, 9.0, n).reshape(-1, 1)
    Phi = stats.norm.cdf(xb)
    y = (xb > 0.3).astype(float)
    reg = SimpleNamespace(
        w=W,
        n=n,
        xb=xb,
        predy=Phi,
        phiy=stats.norm.pdf(xb),
        u_naive=y - Phi,
        u_gen=np.where(y == 1, 1.0, -1.0)
        * stats.norm.pdf(xb)
        / stats.norm.cdf(np.where(y == 1, 1.0, -1.0) * xb),
    )
    out = PD.sp_tests(reg)
    assert all(np.isfinite(t).all() for t in out)
    with np.errstate(divide="ignore", invalid="ignore"):
        ref = SPD.sp_tests(regprob=reg)
    assert not all(np.isfinite(t).all() for t in ref)


# ---------------------------------------------------------------------------
# input checks and devices
# ---------------------------------------------------------------------------
def test_errors(col):
    with pytest.raises(ValueError, match="regprob or obj_list"):
        PD.sp_tests()
    ours = Probit(col["yb"], col["xp"], col["w"])
    with pytest.raises(ValueError, match="observations"):
        PD.sp_tests(ours, w=sp.eye(3, format="csr"))
    with pytest.raises(ValueError, match="square"):
        PD.moran_KP(np.ones((3, 2)), np.ones(3), np.ones(3))
    with pytest.raises(ValueError, match="spat_diag"):
        Probit(col["yb"], col["xp"], spat_diag=True)
    x = np.hstack([np.ones((ours.n, 1)), col["xp"]])
    for no_w in (Probit(col["yb"], col["xp"]), fit_probit(col["yb"], x)):
        with pytest.raises(ValueError, match="need weights"):
            PD.sp_tests(no_w)


@pytest.mark.parametrize("device", ACCEL)
def test_spat_diag_on_accelerator(col, device):
    dtype = device_dtype(device)
    ref = Probit(col["yb"], col["xp"], col["w"], spat_diag=True)
    op = SparseWeights(col["w"].sparse, device=device, dtype=dtype)
    ours = Probit(col["yb"], col["xp"], op, spat_diag=True)
    assert ours.device.type == device
    # a CPU operator follows device=
    moved = Probit(
        col["yb"],
        col["xp"],
        SparseWeights(col["w"].sparse),
        spat_diag=True,
        device=device,
        dtype=dtype,
    )
    assert moved.device.type == device
    for t in TESTS:  # measured 2.5e-7 on MPS
        np.testing.assert_allclose(getattr(ours, t), getattr(ref, t), rtol=1e-4)
        np.testing.assert_allclose(getattr(moved, t), getattr(ref, t), rtol=1e-4)


# ---------------------------------------------------------------------------
# scale (acceptance: n = 10^6 raster on the CPU and one accelerator)
# ---------------------------------------------------------------------------
@pytest.mark.slow
def test_scale_cpu():
    """n = 10^6: modest under the null, large under SAR errors."""
    op, fit = _raster_fit((1000, 1000))
    lm, kp, ps = PD.sp_tests(fit, w=op)
    assert lm[0] < 25 and ps[0] < 25 and abs(kp[0]) < 5
    op, fit = _raster_fit((1000, 1000), lam=0.5)
    lm, kp, ps = PD.sp_tests(fit, w=op)
    assert lm[0] > 100 and ps[0] > 100 and kp[0] > 10


@pytest.mark.slow
@pytest.mark.parametrize("device", ACCEL)
def test_scale_accelerator(device):
    """n = 10^6 on an accelerator (float32) against the CPU float64 tests."""
    dtype = device_dtype(device)
    op_cpu, fit_cpu = _raster_fit((1000, 1000), lam=0.5)
    ref = PD.sp_tests(fit_cpu, w=op_cpu)
    op, fit = _raster_fit((1000, 1000), lam=0.5, device=device, dtype=dtype)
    assert fit.device.type == device and op.device.type == device
    got = PD.sp_tests(fit, w=op)
    for a, b in zip(got, ref, strict=True):
        # measured 5e-8 on MPS
        np.testing.assert_allclose(a[0], b[0], rtol=1e-4)
