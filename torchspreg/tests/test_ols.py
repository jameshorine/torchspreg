"""OLS, BaseOLS and BaseWLS on device with spreg's full report (issue #13)."""

import functools
import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest
import spreg
import torch
from _parity import assert_spreg_parity
from _utils import ACCEL, HAS_CUDA, device_dtype
from libpysal.weights import Kernel
from libpysal.weights.util import get_points_array

from torchspreg.ols import OLS, BaseOLS, BaseWLS, OLSFit, fit_ols
from torchspreg.operators import RasterWeights, SparseWeights, as_operator
from torchspreg.robust import KernelWeights

# spreg.diagnostics.condition_index (run by spreg.OLS) takes the max of complex
# eigenvalues
pytestmark = pytest.mark.filterwarnings(
    "ignore:Casting complex values:numpy.exceptions.ComplexWarning:spreg"
)

NAMES = {
    "columbus": dict(
        name_y="HOVAL", name_x=["INC", "CRIME"], name_ds="columbus", name_w="queen"
    ),
    "baltim": dict(
        name_y="PRICE", name_x=["NROOM", "AGE", "SQFT"], name_ds="baltim", name_w="knn4"
    ),
}
# the issue's acceptance tolerance on the fit
FIT_TOL = {
    "betas": (1e-8, 0),
    "vm": (1e-8, 0),
    "u": (1e-8, 1e-10),
    "predy": (1e-8, 1e-10),
}
FULL = dict(spat_diag=True, moran=True, white_test=True, vif=True, vm=True)


@pytest.fixture(params=["columbus", "baltim"])
def data(request):
    d = request.getfixturevalue(request.param)
    return {**d, "name": request.param}


@functools.cache
def _kernel(name):
    import geopandas as gpd
    import libpysal

    shp = {"columbus": "columbus.shp", "baltim": "baltim.shp"}[name]
    gdf = gpd.read_file(libpysal.examples.get_path(shp))
    return Kernel(
        get_points_array(gdf.geometry), k=5, function="triangular", fixed=False
    )


def _with_const(x):
    return np.hstack([np.ones((x.shape[0], 1)), x])


# ---------------------------------------------------------------------------
# spreg parity
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("with_w", [False, True])
def test_fit_parity(data, with_w):
    """Acceptance: betas, vm, u, predy within rtol 1e-8, without diagnostics."""
    w = data["w"] if with_w else None
    g = data["graph"] if with_w else None
    kw = dict(nonspat_diag=False, spat_diag=False, **NAMES[data["name"]])
    ref, ours = assert_spreg_parity(
        spreg.OLS, OLS, (data["y"], data["x"], w), kw,
        our_args=(data["y"], data["x"], g), tol=FIT_TOL,
    )  # fmt: skip
    assert isinstance(ours.torch_fit, OLSFit)
    assert ours.device == torch.device("cpu") and ours.dtype == torch.float64


@pytest.mark.parametrize("w_key", ["w", "graph", "operator"])
def test_full_report_parity(data, w_key):
    w = as_operator(data["graph"]) if w_key == "operator" else data[w_key]
    _, ours = assert_spreg_parity(
        spreg.OLS, OLS, (data["y"], data["x"], data["w"]),
        dict(**FULL, **NAMES[data["name"]]),
        our_args=(data["y"], data["x"], w), tol=FIT_TOL,
    )  # fmt: skip
    for attr in ("lm_wx", "moran_res", "white", "mulColli", "f_stat", "aic"):
        assert hasattr(ours, attr)


@pytest.mark.parametrize("sig2n_k", [True, False])
@pytest.mark.parametrize("robust", ["white", "hac", "ogmm"])
def test_robust_parity(data, robust, sig2n_k):
    # a libpysal Kernel for both (KernelWeights: test_fit_ols_batched_...)
    gwk = _kernel(data["name"]) if robust == "hac" else None
    kw = dict(robust=robust, sig2n_k=sig2n_k, spat_diag=True, white_test=True)
    _, ours = assert_spreg_parity(
        spreg.OLS, OLS, (data["y"], data["x"], data["w"]),
        dict(gwk=gwk, name_gwk="kernel5", **kw),
        our_args=(data["y"], data["x"], data["graph"]), tol=FIT_TOL,
    )  # fmt: skip
    if robust == "hac":  # spatial diagnostics disabled, with spreg's warning
        assert "not available for HAC" in ours.warning
        assert not hasattr(ours, "lm_error")
    if robust in ("white", "hac"):
        assert "White test not available" in ours.warning
        assert not hasattr(ours, "white")
    else:  # 'ogmm' gives White standard errors and keeps the White test
        assert "white" in vars(ours)


def test_gwk_makes_any_robust_hac(columbus):
    # spreg's BaseOLS: robust_vm uses HAC whenever gwk is given
    gwk = _kernel("columbus")
    args = (columbus["y"], columbus["x"])
    assert_spreg_parity(
        spreg.OLS, OLS, args, dict(robust="white", gwk=gwk), tol=FIT_TOL
    )


@pytest.mark.parametrize(
    ("slx_lags", "slx_vars"), [(1, "All"), (2, "All"), (1, [False, True])]
)
def test_slx_parity(columbus, slx_lags, slx_vars):
    kw = dict(slx_lags=slx_lags, slx_vars=slx_vars, spat_diag=True, moran=True)
    _, ours = assert_spreg_parity(
        spreg.OLS, OLS, (columbus["y"], columbus["x"], columbus["w"]),
        dict(**kw, **NAMES["columbus"]),
        our_args=(columbus["y"], columbus["x"], columbus["graph"]), tol=FIT_TOL,
    )  # fmt: skip
    assert ours.title.endswith("(SLX)") and not hasattr(ours, "lm_wx")
    assert ours.name_x[-1].startswith("W2_" if slx_lags == 2 else "W_")


def test_slx_with_kernel_weights(columbus):
    # spreg's check_weights zeroes the kernel diagonal for slx_lags=1, and
    # check_spat_diag disables the spatial diagnostics with a warning
    K = _kernel("columbus")
    args = (columbus["y"], columbus["x"], K)
    _, ours = assert_spreg_parity(
        spreg.OLS, OLS, args, dict(slx_lags=1, spat_diag=True), tol=FIT_TOL
    )
    assert "kernel weights" in ours.warning and not hasattr(ours, "lm_error")


# spreg's LaTeX table passes copy= to pandas (deprecated in pandas 3)
@pytest.mark.filterwarnings("ignore:The copy keyword is deprecated")
def test_pandas_constant_and_latex(columbus):
    gdf = columbus["gdf"].assign(ONE=1.0)
    y, x = gdf["HOVAL"], gdf[["INC", "ONE", "CRIME"]]
    _, ours = assert_spreg_parity(
        spreg.OLS, OLS, (y, x, columbus["w"]),
        dict(robust="white", spat_diag=True, white_test=True, latex=True, vm=True),
        our_args=(y, x, columbus["graph"]), tol=FIT_TOL,
    )  # fmt: skip
    assert ours.warning.startswith("Warning: White test")
    assert "removed for being constant" in ours.warning
    assert ours.name_x == ["CONSTANT", "INC", "CRIME"]


@pytest.mark.parametrize("robust", [None, "white"])
@pytest.mark.parametrize("pinv", [False, True])
def test_base_ols_parity(data, pinv, robust):
    X = _with_const(data["x"])
    assert_spreg_parity(
        spreg.ols.BaseOLS, BaseOLS, (data["y"], X), dict(pinv=pinv, robust=robust),
        tol=FIT_TOL, skip=("summary", "output"),
    )  # fmt: skip


@pytest.mark.parametrize("robust", [None, "white", "hac"])
def test_base_wls_parity(data, robust):
    X = _with_const(data["x"])
    wts = np.random.default_rng(0).uniform(0.2, 3.0, (X.shape[0], 1))
    gwk = _kernel(data["name"]) if robust == "hac" else None
    ref, ours = assert_spreg_parity(
        spreg.ols.BaseWLS, BaseWLS, (data["y"], X, wts),
        dict(robust=robust, gwk=gwk), tol=FIT_TOL, skip=("summary", "output"),
    )  # fmt: skip
    assert ours.weights is wts
    # u and predy on the original scale; the variance from the weighted fit
    np.testing.assert_allclose(ours.predy, X @ ours.betas, rtol=1e-12)
    np.testing.assert_allclose(ours.utu, (wts * ours.u**2).sum(), rtol=1e-10)


def test_pinv_on_collinear_x(columbus):
    X = _with_const(columbus["x"])
    X = np.hstack([X, X[:, 1:2] + X[:, 2:3]])
    assert_spreg_parity(
        spreg.ols.BaseOLS, BaseOLS, (columbus["y"], X), dict(pinv=True),
        tol={"betas": (1e-6, 1e-9), "vm": (1e-6, 1e-9), "xtxi": (1e-6, 1e-9)},
        skip=("summary", "output"),
    )  # fmt: skip
    # without pinv, a singular X'X raises with OpenBLAS/MKL; Apple's Accelerate
    # may return a finite inverse instead, so the outcome is platform-dependent


def test_errors(columbus):
    y, x, g = columbus["y"], columbus["x"], columbus["graph"]
    with pytest.raises(NotImplementedError, match="OLS_Regimes"):
        OLS(y, x, regimes=np.arange(49) % 2)
    with pytest.raises(ValueError, match="must be provided"):
        OLS(y, x, spat_diag=True)
    with pytest.raises(ValueError, match="must be provided"):
        OLS(y, x, slx_lags=1)
    with pytest.raises(ValueError, match="HAC requires"):
        OLS(y, x, robust="hac")
    with pytest.raises(ValueError, match="robust must be"):
        OLS(y, x, robust="bogus")
    with pytest.raises(ValueError, match="slx_vars"):
        OLS(y, x, g, slx_lags=1, slx_vars=[True])
    bad = x.copy()
    bad[3, 1] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        fit_ols(y, _with_const(bad))
    with pytest.raises(ValueError, match="non-negative"):
        BaseWLS(y, _with_const(x), -np.ones((49, 1)))


def test_raster_weights_spatial_diagnostics():
    # matrix-free weights: same report as the explicit sparse matrix
    rw = RasterWeights(np.ones((30, 30), dtype=bool), contiguity="rook")
    rng = np.random.default_rng(3)
    x = rng.normal(size=(rw.n, 2))
    y = x @ [1.0, -1.0] + rng.normal(size=rw.n)
    a = OLS(y[:, None], x, rw, spat_diag=True, moran=True)
    b = OLS(y[:, None], x, SparseWeights(rw.to_scipy()), spat_diag=True, moran=True)
    for attr in ("lm_error", "lm_lag", "rlm_error", "lm_sarma", "lm_wx", "moran_res"):
        np.testing.assert_allclose(getattr(a, attr), getattr(b, attr), rtol=1e-10)


# ---------------------------------------------------------------------------
# native API
# ---------------------------------------------------------------------------
def test_fit_ols_batched_matches_single(baltim):
    X = _with_const(baltim["x"])
    rng = np.random.default_rng(1)
    Y = np.hstack(
        [baltim["y"], X @ rng.normal(size=(4, 3)) + rng.normal(size=(211, 3))]
    )
    gwk = KernelWeights(_kernel("baltim"))
    for robust, kw in [(None, {}), ("white", {}), ("hac", {"gwk": gwk})]:
        fit = fit_ols(Y, X, robust=robust, **kw)
        assert fit.betas.shape == (4, 4) and fit.vm.shape == (4, 4, 4)
        assert fit.std_err.shape == (4, 4) and fit.m == 4
        np.testing.assert_allclose(
            fit.betas, np.linalg.lstsq(X, Y, rcond=None)[0], rtol=1e-9
        )
        for j in range(4):
            one = fit_ols(Y[:, j], X, robust=robust, **kw)
            np.testing.assert_allclose(fit.betas[:, j], one.betas[:, 0], rtol=1e-9)
            np.testing.assert_allclose(fit.vm[j], one.vm[0], rtol=1e-9)
            np.testing.assert_allclose(fit.u[:, j], one.u[:, 0], rtol=1e-9, atol=1e-9)
    # the Gram of [X, y] for the F test, without another pass
    G = fit.gram(2)
    Z = np.column_stack([X, Y[:, 2]])
    np.testing.assert_allclose(G, Z.T @ Z, rtol=1e-12)
    ref = spreg.OLS(baltim["y"], baltim["x"])
    np.testing.assert_allclose(fit.betas[:, :1], ref.betas, rtol=1e-9)


def test_fit_ols_weights_and_tensor_inputs(columbus):
    X = _with_const(columbus["x"])
    wts = np.random.default_rng(2).uniform(0.5, 2.0, 49)
    fit = fit_ols(columbus["y"], X, weights=wts, pinv=True)
    ref = spreg.ols.BaseWLS(columbus["y"], X, wts[:, None])
    np.testing.assert_allclose(fit.betas, ref.betas, rtol=1e-10)
    np.testing.assert_allclose(fit.u, ref.u, rtol=1e-10)
    assert fit.weighted and fit.pinv
    # a float32 tensor keeps its device and dtype by default
    t = fit_ols(torch.tensor(columbus["y"]).float(), torch.tensor(X).float())
    assert t.dtype == torch.float32 and t.device == torch.device("cpu")
    np.testing.assert_allclose(t.betas, ref_ols(columbus).betas, rtol=1e-4)


def ref_ols(d):
    return spreg.OLS(d["y"], d["x"], nonspat_diag=False)


# ---------------------------------------------------------------------------
# devices and scale
# ---------------------------------------------------------------------------
def _design(n, k, seed=0):
    """``X`` with a constant and a large-mean column (hard in float32)."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, k))
    X[:, 0] = 1.0
    X[:, 1] += 50.0
    u = rng.standard_normal(n) * (1.0 + 0.5 * np.abs(X[:, 2]))
    return X, (X @ np.linspace(1.0, 2.0, k) + u)[:, None]


def _rel(a, b):
    return np.abs(a - b).max() / np.abs(b).max()


@pytest.mark.parametrize("device", ACCEL)
def test_float32_accelerator(device):
    """Acceptance: float32 within rtol 1e-4 of float64 (n = 10^6, k = 10)."""
    X, y = _design(10**6, 10)
    for robust in (None, "white"):
        ref = fit_ols(y, X, robust=robust)
        got = fit_ols(y, X, robust=robust, device=device, dtype=torch.float32)
        assert got.device.type == device and got.dtype == torch.float32
        for attr in ("betas", "vm", "sig2", "xtx", "u", "predy"):
            assert _rel(getattr(got, attr), getattr(ref, attr)) < 1e-4, attr


@pytest.mark.parametrize("device", ACCEL)
def test_facade_on_accelerator(baltim, device):
    dtype = device_dtype(device)
    ref = spreg.OLS(baltim["y"], baltim["x"], baltim["w"], **FULL)
    ours = OLS(
        baltim["y"], baltim["x"], baltim["graph"], device=device, dtype=dtype, **FULL
    )
    assert ours.device.type == device
    for attr in ("betas", "vm", "u", "r2", "logll", "f_stat", "mulColli"):
        np.testing.assert_allclose(getattr(ours, attr), getattr(ref, attr), rtol=1e-4)
    for attr in ("jarque_bera", "breusch_pagan", "koenker_bassett", "white"):
        for key, val in getattr(ref, attr).items():
            assert getattr(ours, attr)[key] == pytest.approx(val, rel=1e-4)
    for attr in ("lm_error", "lm_lag", "rlm_error", "rlm_lag", "moran_res", "lm_wx"):
        np.testing.assert_allclose(getattr(ours, attr), getattr(ref, attr), rtol=1e-4)


_SCALE_SCRIPT = textwrap.dedent(
    """
    import resource, sys
    import numpy as np
    from torchspreg.ols import fit_ols
    n, k = 10**7, 20
    rng = np.random.default_rng(0)
    X = np.empty((n, k))
    for j in range(k):
        X[:, j] = rng.standard_normal(n)
    X[:, 0] = 1.0
    y = X @ np.linspace(1.0, 2.0, k) + rng.standard_normal(n)
    y = y[:, None]
    unit = 1 if sys.platform == "darwin" else 1024
    base = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit
    fit = fit_ols(y, X, robust="white")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit
    assert np.abs(fit.betas[:, 0] - np.linspace(1.0, 2.0, k)).max() < 1e-2
    print((peak - base) / X.nbytes)
    """
)


@pytest.mark.slow
@pytest.mark.skipif(sys.platform == "win32", reason="peak memory uses resource")
def test_scale_cpu_memory():
    """Acceptance: n = 10^7, k = 20 on the CPU; peak memory dominated by X."""
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    out = subprocess.run(
        [sys.executable, "-c", _SCALE_SCRIPT],
        capture_output=True, text=True, env=env, check=True, timeout=600,
    )  # fmt: skip
    extra = float(out.stdout.strip().splitlines()[-1])
    # beyond X and y: u, predy (n each) and one row block, well under X itself
    assert extra < 0.5, out.stdout


@pytest.mark.slow
@pytest.mark.parametrize("device", ACCEL)
def test_scale_accelerator(device):
    """Acceptance: n = 10^7, k = 20 on an accelerator, float32."""
    n, k = 10**7, 20
    g = torch.Generator().manual_seed(0)
    X = torch.randn(n, k, generator=g)
    X[:, 0] = 1.0
    y = X @ torch.linspace(1.0, 2.0, k) + torch.randn(n, generator=g)
    Xd, yd = X.to(device), y.to(device)
    del X
    if device == "cuda" and HAS_CUDA:
        torch.cuda.reset_peak_memory_stats()
    fit = fit_ols(yd, Xd, robust="white")
    assert fit.device.type == device and fit.dtype == torch.float32
    np.testing.assert_allclose(fit.betas[:, 0], np.linspace(1.0, 2.0, k), atol=2e-3)
    if device == "cuda" and HAS_CUDA:
        extra = torch.cuda.max_memory_allocated() - Xd.nbytes - yd.nbytes
        assert extra < 0.5 * Xd.nbytes
