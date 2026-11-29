"""Probit and its non-spatial diagnostics against spreg (#38)."""

import os
import subprocess
import sys
import textwrap
import warnings

import numpy as np
import pandas as pd
import pytest
import scipy.special as sps
import spreg
import spreg.diagnostics_probit as SPD  # noqa: N812
import spreg.probit as SPP  # noqa: N812
import torch
from _parity import assert_attribute_parity, assert_summary_close
from _utils import ACCEL, HAS_CUDA, device_dtype
from scipy import stats

import torchspreg.ols as tols
from torchspreg import diagnostics_probit as PD  # noqa: N812
from torchspreg.probit import (
    CDF_UNDERFLOW,
    BaseProbit,
    Probit,
    ProbitFit,
    _Likelihood,
    fit_probit,
    log_ndtr,
    mills,
    ndtr,
    newton,
)

#: spreg's Probit has none of RegressionPropsY/VM's cached properties
SKIP = ("mean_y", "std_y", "utu", "sig2n", "sig2n_k")
#: issue #38 acceptance: every attribute at rtol 1e-8 (atol scaled by the
#: largest reference value, for the entries near zero)
RTOL, ATOL = 1e-8, 1e-12
NAMES = dict(name_y="CRIME", name_x=["INC", "HOVAL"], name_ds="columbus")
#: spreg's documented columbus estimates (6 decimals)
BETAS = [3.353811, -0.199653, -0.029514]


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


def _parity(ref, ours, skip=()):
    names = {a for a in vars(ref) if not a.startswith("_")}
    tol = dict.fromkeys(names | {"vm"}, (RTOL, ATOL))
    assert_attribute_parity(ref, ours, tol, SKIP + tuple(skip))
    if hasattr(ref, "summary"):
        assert_summary_close(ref.summary, ours.summary, rel=1e-8, abs=1e-12)
        pd.testing.assert_frame_equal(ours.output, ref.output, rtol=RTOL)


# ---------------------------------------------------------------------------
# elementwise kernels
# ---------------------------------------------------------------------------
def test_tail_kernels_match_scipy():
    z = np.concatenate([np.linspace(-60.0, 40.0, 20001), [0.0, -1e-300, 1e-300]])
    t = torch.from_numpy(z)
    # atol: subnormal results (|z| > 37.5) differ in the last bits
    np.testing.assert_allclose(ndtr(t).numpy(), sps.ndtr(z), rtol=1e-12, atol=1e-300)
    np.testing.assert_allclose(
        log_ndtr(t).numpy(), sps.log_ndtr(z), rtol=1e-12, atol=1e-300
    )
    ratio = np.exp(stats.norm.logpdf(z) - sps.log_ndtr(z))
    np.testing.assert_allclose(mills(t).numpy(), ratio, rtol=1e-11, atol=1e-300)
    assert torch.isfinite(log_ndtr(t)).all() and torch.isfinite(mills(t)).all()


def test_torch_ndtr_cancels_in_the_tail():
    """Why probit.ndtr exists: torch's erf-based ndtr is 0 at z = -10."""
    z = torch.tensor([-10.0], dtype=torch.float64)
    assert torch.special.ndtr(z).item() == 0.0
    assert ndtr(z).item() == pytest.approx(sps.ndtr(-10.0), rel=1e-13)


def test_cdf_underflow_matches_scipy():
    assert stats.norm.cdf(CDF_UNDERFLOW) > 0.0
    assert stats.norm.cdf(CDF_UNDERFLOW - 1e-3) == 0.0


# ---------------------------------------------------------------------------
# spreg parity
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("scalem", ["phimean", "xmean"])
@pytest.mark.parametrize("optim", ["newton", "bfgs", "ncg"])
def test_probit_parity(col, optim, scalem):
    """Acceptance: columbus CRIME > 40 ~ INC + HOVAL, every attribute."""
    kw = dict(optim=optim, scalem=scalem, vm=True, predflag=True, **NAMES)
    ref = _quiet(spreg.Probit, col["yb"], col["xp"], **kw)
    ours = Probit(col["yb"], col["xp"], **kw)
    _parity(ref, ours)
    assert ours.torch_fit.optim == optim
    # Newton-CG stops earlier, as spreg's does
    atol = 2e-3 if optim == "ncg" else 2e-6
    np.testing.assert_allclose(ours.betas.ravel(), BETAS, atol=atol)


def test_probit_pandas_inputs(col):
    gdf = col["gdf"]
    y = (gdf[["CRIME"]] > 40).astype(float)
    ref = _quiet(spreg.Probit, y, gdf[["INC", "HOVAL"]], name_ds="columbus")
    ours = Probit(y, gdf[["INC", "HOVAL"]], name_ds="columbus")
    _parity(ref, ours)
    assert ours.name_x == ["CONSTANT", "INC", "HOVAL"] and ours.name_y == "CRIME"


@pytest.mark.parametrize("slx_vars", ["All", [True, False]])
@pytest.mark.parametrize("slx_lags", [1, 2])
def test_probit_slx_parity(col, slx_lags, slx_vars):
    kw = dict(slx_lags=slx_lags, slx_vars=slx_vars, name_w="queen", **NAMES)
    ref = _quiet(spreg.Probit, col["yb"], col["xp"], col["w"], **kw)
    ours = Probit(col["yb"], col["xp"], col["graph"], **kw)
    _parity(ref, ours, skip=("w",))  # a Graph here, a W in spreg
    assert ours.w is col["graph"]
    assert "WITH SPATIALLY LAGGED X (SLX)" in ours.summary
    # the same W object for both: w compares equal too
    _parity(ref, Probit(col["yb"], col["xp"], col["w"], **kw))


def test_probit_with_unused_weights(col):
    ref = _quiet(spreg.Probit, col["yb"], col["xp"], col["w"], name_w="queen")
    ours = Probit(col["yb"], col["xp"], col["w"], name_w="queen")
    _parity(ref, ours)


@pytest.mark.parametrize("optim", ["newton", "bfgs", "ncg"])
def test_base_probit_parity(col, optim):
    x = np.hstack([np.ones((col["yb"].shape[0], 1)), col["xp"]])
    ref = _quiet(SPP.BaseProbit, col["yb"], x, optim=optim)
    ours = BaseProbit(col["yb"], x, optim=optim)
    _parity(ref, ours)
    assert isinstance(ours.torch_fit, ProbitFit)


def test_bstart_and_maxiter(col):
    x = np.hstack([np.ones((col["yb"].shape[0], 1)), col["xp"]])
    kw = dict(bstart=[0.0, 0.0, 0.0], maxiter=2)
    ref = _quiet(SPP.BaseProbit, col["yb"], x, **kw)
    ours = BaseProbit(col["yb"], x, **kw)
    _parity(ref, ours)
    assert ours.warning is True and ours.torch_fit.iterations == 2
    full = BaseProbit(col["yb"], x, bstart=[0.0, 0.0, 0.0])
    assert full.warning is False and full.torch_fit.iterations < 100


def test_newton_matches_spreg():
    """The bare iteration on a concave quadratic-plus-quartic objective."""
    A = np.array([[3.0, 1.0], [1.0, 2.0]])
    b = np.array([[1.0], [-2.0]])

    def flogl(p):
        return (0.5 * p.T @ A @ p - b.T @ p + 0.1 * (p**4).sum()).item()

    def fgrad(p):
        return -(A @ p - b + 0.4 * p**3)

    def fhess(p):
        return -(A + np.diag(1.2 * p.ravel() ** 2))

    start = np.zeros((2, 1))
    ref = SPP.newton(flogl, start, fgrad, fhess, 50)
    ours = newton(flogl, start, fgrad, fhess, 50)
    np.testing.assert_allclose(ours[0], ref[0], rtol=1e-12)
    assert ours[1] == pytest.approx(ref[1], rel=1e-12)
    assert ours[2] == ref[2] and ours[3] < 50


def test_spreg_tails_at_bfgs_trial_point(col):
    """spreg's BFGS on columbus tries a point where Phi underflows."""
    x = np.hstack([np.ones((col["yb"].shape[0], 1)), col["xp"]])
    lik = _Likelihood(torch.from_numpy(col["yb"]), torch.from_numpy(x))
    par = np.array([1.15799923, -0.39468395, -0.95105901])
    ll, g, _ = lik(par, spreg_tails=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ref = SPP.BaseProbit.__new__(SPP.BaseProbit)
        ref.y, ref.x, ref.k = col["yb"], x, 3
        ref_ll, ref_g = ref.ll(par).item(), ref.gradient(par)
    assert ll == ref_ll == -np.inf
    np.testing.assert_array_equal(np.isfinite(g), np.isfinite(ref_g))
    # the stable likelihood stays finite there (Newton's path)
    ll2, g2, _ = lik(par)
    assert np.isfinite(ll2) and np.isfinite(g2).all()


@pytest.mark.parametrize("optim", ["newton", "bfgs", "ncg"])
def test_blocks_do_not_change_the_fit(col, monkeypatch, optim):
    """Rounding (here the summation order) moves every optimizer's result by
    about 1e-13: the rtol 1e-8 parity has margin on any BLAS build.

    Entries that cancel (xb[34] = -0.0016 from terms up to 3.35) carry that
    rounding as an absolute error, 2.5e-14 for ncg on x86 MKL (1.6e-11
    relative): atol is 1e-12 of the attribute's largest entry, 200x that.
    """
    x = np.hstack([np.ones((col["yb"].shape[0], 1)), col["xp"]])
    one = fit_probit(col["yb"], x, optim=optim)
    monkeypatch.setattr(tols, "_CHUNK", 30)  # 10 rows per block
    many = fit_probit(col["yb"], x, optim=optim)
    for attr in ("betas", "vm", "xb", "predy", "phiy", "u_gen", "xmean"):
        a, b = getattr(many, attr), getattr(one, attr)
        np.testing.assert_allclose(a, b, rtol=1e-11, atol=1e-12 * np.abs(b).max())
    assert many.logl == pytest.approx(one.logl, rel=1e-13)
    assert many.phimean == pytest.approx(one.phiy.mean(), rel=1e-13)


def test_generalized_residuals_are_spregs_formula(col):
    ours = Probit(col["yb"], col["xp"])
    P = ours.predy
    np.testing.assert_allclose(
        ours.u_gen, ours.phiy * ours.u_naive / (P * (1 - P)), rtol=1e-12
    )
    np.testing.assert_array_equal(ours.u, ours.u_naive)


# ---------------------------------------------------------------------------
# diagnostics
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("scalem", ["phimean", "xmean"])
def test_diagnostics_match_spreg(col, scalem):
    ref = _quiet(spreg.Probit, col["yb"], col["xp"], scalem=scalem)
    ours = Probit(col["yb"], col["xp"], scalem=scalem)
    for fn in ("pred_table", "probit_fit", "probit_lrtest", "mcfad_rho", "probit_ape"):
        expected = getattr(SPD, fn)(ref)
        for reg in (ref, ours):
            got = getattr(PD, fn)(reg)
            _close(expected, got, fn)


def _close(a, b, where):
    if isinstance(a, dict):
        assert a.keys() == b.keys(), where
        for key in a:
            _close(a[key], b[key], f"{where}[{key}]")
    elif isinstance(a, tuple | list):
        assert type(a) is type(b) and len(a) == len(b), where
        for i, (u, v) in enumerate(zip(a, b, strict=True)):
            _close(u, v, f"{where}[{i}]")
    elif isinstance(a, np.ndarray):
        assert isinstance(b, np.ndarray) and a.shape == b.shape, where
        np.testing.assert_allclose(b, a, rtol=RTOL, atol=ATOL, err_msg=where)
    else:
        assert type(a) is type(b), (where, type(a), type(b))
        assert b == pytest.approx(a, rel=RTOL), where


def test_diagnostics_accept_tensors(col):
    ours = Probit(col["yb"], col["xp"])

    class Reg:
        pass

    reg = Reg()
    for attr in ("y", "predybin", "phiy"):
        setattr(reg, attr, torch.from_numpy(getattr(ours, attr)))
    for attr in ("n", "k", "logl", "betas", "vm", "xmean", "scalem"):
        setattr(reg, attr, getattr(ours, attr))
    reg.predtable = PD.pred_table(reg)
    assert reg.predtable == ours.predtable
    reg.LRtest = PD.probit_lrtest(reg)
    assert reg.LRtest == pytest.approx(ours.LRtest, rel=1e-14)
    np.testing.assert_allclose(PD.probit_ape(reg)[1], ours.slopes, rtol=1e-14)


def test_lrtest_degrees_of_freedom(col):
    """spreg counts the constant (df = k); the null imposes k - 1."""
    ours = Probit(col["yb"], col["xp"])
    assert ours.LRtest["df"] == ours.k == 3
    textbook = PD.probit_lrtest(ours, df=ours.k - 1)
    assert textbook["df"] == 2 and textbook["likr"] == ours.LRtest["likr"]
    assert textbook["p-value"] == pytest.approx(stats.chi2.sf(ours.LRtest["likr"], 2))
    assert textbook["p-value"] < ours.LRtest["p-value"]
    alt = Probit(col["yb"], col["xp"], lr_df=2)
    assert (textbook["likr"], textbook["p-value"]) == alt.LR
    assert alt.mcfadrho == ours.mcfadrho


def test_lrtest_is_the_constant_only_likelihood(col):
    ours = Probit(col["yb"], col["xp"])
    null = fit_probit(col["yb"], np.ones((ours.n, 1)))
    assert pytest.approx(null.logl, rel=1e-10) == ours.L0


# ---------------------------------------------------------------------------
# input checks
# ---------------------------------------------------------------------------
def test_errors(col):
    y, x = col["yb"], col["xp"]
    with pytest.raises(ValueError, match="optim"):
        Probit(y, x, optim="lbfgs")
    with pytest.raises(ValueError, match="starting values"):
        Probit(y, x, bstart=[0.0, 0.0])
    with pytest.raises(ValueError, match="binary"):
        Probit(col["y"], x)
    with pytest.raises(ValueError, match="scalem"):
        Probit(y, x, scalem="median")
    with pytest.raises(ValueError, match="spat_diag"):
        Probit(y, x, spat_diag=True)
    with pytest.raises(ValueError, match="weights"):
        Probit(y, x, slx_lags=1)
    with pytest.raises(ValueError, match="shape"):
        fit_probit(y[:-1], np.ones((y.shape[0], 1)))


# ---------------------------------------------------------------------------
# devices
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("device", ACCEL)
def test_probit_on_accelerator(col, device):
    dtype = device_dtype(device)
    ref = Probit(col["yb"], col["xp"])
    ours = Probit(col["yb"], col["xp"], device=device, dtype=dtype)
    assert ours.device.type == device and ours.dtype == dtype
    for attr in ("betas", "vm", "slopes", "slopes_vm", "predy"):
        np.testing.assert_allclose(
            getattr(ours, attr), getattr(ref, attr), rtol=1e-4, atol=1e-6
        )
    assert ours.logl == pytest.approx(ref.logl, rel=1e-5)
    assert ours.predtable == ref.predtable


@pytest.mark.parametrize("device", ACCEL)
def test_probit_slx_on_accelerator(col, device):
    dtype = device_dtype(device)
    ref = Probit(col["yb"], col["xp"], col["graph"], slx_lags=1)
    ours = Probit(
        col["yb"], col["xp"], col["graph"], slx_lags=1, device=device, dtype=dtype
    )
    assert ours.device.type == device
    np.testing.assert_allclose(ours.betas, ref.betas, rtol=1e-4)


def test_tensor_input_keeps_its_device(col):
    X = torch.from_numpy(np.hstack([np.ones((col["yb"].shape[0], 1)), col["xp"]]))
    fit = fit_probit(torch.from_numpy(col["yb"][:, 0]), X.to(torch.float32))
    assert fit.dtype == torch.float32 and fit.device.type == "cpu"
    np.testing.assert_allclose(fit.betas.ravel(), BETAS, rtol=1e-4)


# ---------------------------------------------------------------------------
# scale (acceptance: n = 10^7, k = 10 on the CPU and one accelerator)
# ---------------------------------------------------------------------------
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


@pytest.mark.slow
def test_scale_cpu_memory():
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


@pytest.mark.slow
@pytest.mark.parametrize("device", ACCEL)
def test_scale_accelerator(device):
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
