"""SLX terms: spatial_lags, the spatial Durbin / SLX-error facades, comfac_test."""

import warnings

import numpy as np
import pandas as pd
import pytest
import spreg
import torch
from _utils import ACCEL, device_dtype
from libpysal.weights import Kernel
from spreg.diagnostics_sp import comfac_test as ref_comfac
from spreg.user_output import set_name_spatial_lags
from spreg.utils import get_lags, get_lags_split
from test_ml_spreg import DEFAULT_TOL, NAMES, SKIP, TOL

import torchspreg
from torchspreg import RasterWeights, resolvent
from torchspreg.models import comfac_test, spatial_lags

MODELS = {
    "lag": (spreg.ML_Lag, torchspreg.ML_Lag),
    "error": (spreg.ML_Error, torchspreg.ML_Error),
}
SPECS = [("lag", 1), ("lag", 2), ("error", 1)]


def _np(t):
    return t.detach().cpu().numpy()


def _assert_summary_close(a: str, b: str):
    """Same text; numbers equal up to one unit in the last printed digit."""
    la, lb = a.splitlines(), b.splitlines()
    assert len(la) == len(lb)
    for xa, xb in zip(la, lb, strict=True):
        ta, tb = xa.split(), xb.split()
        assert len(ta) == len(tb), (xa, xb)
        for u, v in zip(ta, tb, strict=True):
            try:
                fu, fv = float(u), float(v)
            except ValueError:
                assert u == v, (xa, xb)
            else:
                ulp = 10.0 ** -(len(u.split(".")[1]) if "." in u else 0)
                assert abs(fu - fv) <= max(1.01 * ulp, 1e-5 * abs(fu)), (xa, xb)


def _fit_pair(data, data_name, model, method="full", **kw):
    ref_cls, our_cls = MODELS[model]
    names = NAMES[data_name]
    ref = ref_cls(data["y"], data["x"], data["w"], method=method, **names, **kw)
    ours = our_cls(data["y"], data["x"], data["graph"], method=method, **names, **kw)
    return ref, ours


SLX_BETA_RTOL = 1e-5


def _assert_parity(ref, ours, beta_rtol=1e-6):
    ref_attrs = {a for a in vars(ref) if not a.startswith("_")}
    assert not ref_attrs - set(vars(ours)), ref_attrs - set(vars(ours))
    for attr in sorted(ref_attrs - SKIP - {"cfh_test", "betas"}):
        a, b = getattr(ref, attr), getattr(ours, attr)
        rtol, atol = TOL.get(attr, DEFAULT_TOL)
        if isinstance(a, np.ndarray):
            assert a.shape == b.shape, attr
            scale = max(1.0, float(np.abs(a).max()))
            np.testing.assert_allclose(b, a, rtol=rtol, atol=atol * scale, err_msg=attr)
        elif isinstance(a, float | np.floating):
            assert b == pytest.approx(a, rel=rtol, abs=atol), attr
        elif isinstance(a, str):  # formatted report blocks: numbers to rtol
            _assert_summary_close(a, b)
        else:
            assert a == b, attr
    np.testing.assert_allclose(ours.betas, ref.betas, rtol=beta_rtol, atol=1e-8)
    # both optimizers stop within epsilon of rho, which moves near-zero
    # covariances by more than rtol: atol is relative to the largest entry
    vm_atol = 1e-10 * np.abs(ref.vm).max()
    np.testing.assert_allclose(ours.vm, ref.vm, rtol=2e-6, atol=vm_atol)
    pd.testing.assert_frame_equal(ours.output, ref.output, rtol=1e-5)
    assert hasattr(ours, "cfh_test") == hasattr(ref, "cfh_test")
    if hasattr(ref, "cfh_test"):
        np.testing.assert_allclose(ours.cfh_test, ref.cfh_test, rtol=1e-6)
    _assert_summary_close(ref.summary, ours.summary)


# --- facades against spreg -----------------------------------------------------


@pytest.mark.parametrize("method", ["full", "ord", "lu"])
@pytest.mark.parametrize(("model", "slx_lags"), SPECS)
@pytest.mark.parametrize("data_name", ["columbus", "baltim"])
def test_slx_parity(request, data_name, model, slx_lags, method):
    data = request.getfixturevalue(data_name)
    ref, ours = _fit_pair(data, data_name, model, method, slx_lags=slx_lags)
    # both bounded searches stop within xatol = epsilon = 1e-7 of the spatial
    # parameter, and the W_x coefficients follow it: across BLAS builds the
    # coefficients differ by up to about 6e-6 relative (1e-7 on baltim's
    # asymmetric knn W with 'ord'), so parity is checked at 1e-5
    _assert_parity(ref, ours, SLX_BETA_RTOL)
    if model == "lag" and slx_lags == 1:
        assert "Common Factor Hypothesis Test" in ours.summary


@pytest.mark.parametrize("slx_vars", [[True, False, True], [True, True, True]])
@pytest.mark.parametrize(("model", "slx_lags"), SPECS)
def test_slx_vars_list(baltim, model, slx_lags, slx_vars):
    # spreg reports the common factor test only for slx_vars="All"
    ref, ours = _fit_pair(baltim, "baltim", model, slx_lags=slx_lags, slx_vars=slx_vars)
    # spreg stops within xatol = 1e-7 of the spatial parameter (see test_slx_parity)
    _assert_parity(ref, ours, beta_rtol=SLX_BETA_RTOL)
    assert not hasattr(ours, "cfh_test")


def test_sdm_summary_vm(columbus):
    ref, ours = _fit_pair(columbus, "columbus", "lag", slx_lags=1, vm=True)
    _assert_summary_close(ref.summary, ours.summary)
    assert "SPATIAL DURBIN MODEL" in ours.summary


def test_sdm_no_spat_diag_no_impacts(columbus):
    kw = {"slx_lags": 1, "spat_diag": False, "spat_impacts": None}
    ref, ours = _fit_pair(columbus, "columbus", "lag", **kw)
    _assert_parity(ref, ours)
    assert not hasattr(ours, "cfh_test")


@pytest.mark.parametrize(
    ("slx_lags", "slx_vars"),
    [(1, "All"), (2, "All"), (1, [True, False]), (2, [False, True])],
)
def test_sdm_full_power_impacts(columbus, slx_lags, slx_vars):
    """ML_Lag's spatial Durbin impacts (#10 on top of #11) end to end."""
    kw = {"slx_lags": slx_lags, "slx_vars": slx_vars, "spat_impacts": "all"}
    ref, ours = _fit_pair(columbus, "columbus", "lag", **kw)
    _assert_parity(ref, ours)  # includes the impacts block of the summary
    assert "SPATIAL DURBIN MODEL IMPACTS" in ours.summary
    assert ours.sp_multipliers.keys() == ref.sp_multipliers.keys()
    for m, a in ref.sp_multipliers.items():
        # rho differs by up to epsilon between the two bounded searches
        np.testing.assert_allclose(ours.sp_multipliers[m], a, rtol=1e-6)
    assert set(ours.impacts) == {"simple", "full", "power"}


def test_sdm_cheb_matches_full(columbus):
    ref = spreg.ML_Lag(columbus["y"], columbus["x"], columbus["w"], slx_lags=1)
    ours = torchspreg.ML_Lag(
        columbus["y"],
        columbus["x"],
        columbus["graph"],
        slx_lags=1,
        method="cheb",
        probes="exact",
        order=80,
    )
    assert float(ours.rho) == pytest.approx(float(ref.rho), abs=1e-6)
    np.testing.assert_allclose(ours.vm, ref.vm, rtol=1e-5)
    np.testing.assert_allclose(ours.cfh_test, ref.cfh_test, rtol=1e-5)


def test_slx_vars_mismatch(columbus):
    with pytest.raises(ValueError, match="one boolean per column"):
        torchspreg.ML_Lag(
            columbus["y"], columbus["x"], columbus["w"], slx_lags=1, slx_vars=[True]
        )


# --- comfac_test ---------------------------------------------------------------


@pytest.mark.parametrize("k", [1, 3])
def test_comfac_matches_spreg(k):
    rng = np.random.default_rng(k)
    beta, gamma = rng.standard_normal((k, 1)), rng.standard_normal((k, 1))
    A = rng.standard_normal((2 * k + 1, 2 * k + 1))
    vm = A @ A.T + np.eye(2 * k + 1)
    ours = comfac_test(0.4, beta, gamma, vm)
    np.testing.assert_allclose(ours, ref_comfac(0.4, beta, gamma, vm), rtol=1e-10)
    assert all(isinstance(v, np.float64) for v in ours)


# --- spatial_lags --------------------------------------------------------------


@pytest.fixture
def xw(baltim):
    rng = np.random.default_rng(3)
    return rng.standard_normal((baltim["w"].n, 3)), baltim["w"]


@pytest.mark.parametrize("lags", [1, 3])
def test_spatial_lags_match_get_lags(xw, lags):
    x, w = xw
    WX, names = spatial_lags(w, x, lags, names=["a", "b", "c"])
    assert isinstance(WX, torch.Tensor) and WX.dtype == torch.float64
    np.testing.assert_allclose(_np(WX), get_lags(w, x, lags), rtol=1e-12)
    assert names == set_name_spatial_lags(["a", "b", "c"], lags)


def test_spatial_lags_vars_and_default_names(xw):
    x, w = xw
    WX, names = spatial_lags(w, x, 1, vars=None)
    np.testing.assert_allclose(_np(WX), get_lags(w, x, 1), rtol=1e-12)
    assert names == ["W_var_1", "W_var_2", "W_var_3"]
    WX, names = spatial_lags(w, x, 2, vars=[False, True, True])
    np.testing.assert_allclose(_np(WX), get_lags(w, x[:, 1:], 2), rtol=1e-12)
    assert names == ["W_var_2", "W_var_3", "W2_var_2", "W2_var_3"]


def test_spatial_lags_split(xw):
    x, w = xw
    (lo, hi), (nlo, nhi) = spatial_lags(w, x, 4, split_at=1, names=["a", "b", "c"])
    rlo, rhi = get_lags_split(w, x, 4, 1)
    np.testing.assert_allclose(_np(lo), rlo, rtol=1e-12)
    np.testing.assert_allclose(_np(hi), rhi, rtol=1e-12)
    assert (nlo, nhi) == set_name_spatial_lags(["a", "b", "c"], 1, additional=3)


def test_spatial_lags_panel(xw):
    x, w = xw
    xp = np.vstack([x, 2 * x[::-1], -x])  # T = 3 periods
    WX, _ = spatial_lags(w, xp, 2, panel=True)
    np.testing.assert_allclose(_np(WX), get_lags(w, xp, 2, panel=True), rtol=1e-12)
    with pytest.raises(ValueError, match="multiple"):
        spatial_lags(w, xp[:-1], 1, panel=True)


def test_spatial_lags_kernel(columbus):
    pts = np.column_stack([columbus["gdf"].centroid.x, columbus["gdf"].centroid.y])
    kw = Kernel(pts, k=5, function="triangular", fixed=False)
    x = columbus["x"]
    nnz = kw.sparse.nnz
    WX, _ = spatial_lags(kw, x, 1)
    K = kw.sparse.toarray()
    np.fill_diagonal(K, 0.0)
    assert kw.sparse.nnz == nnz and np.all(kw.sparse.diagonal() > 0)  # unchanged
    np.testing.assert_allclose(_np(WX), K @ x, rtol=1e-12)
    with pytest.raises(ValueError, match="kernel"):
        spatial_lags(kw, x, 2)


def test_spatial_lags_errors(xw):
    x, w = xw
    with pytest.raises(ValueError, match="at least 1"):
        spatial_lags(w, x, 0)
    with pytest.raises(ValueError, match="split_at"):
        spatial_lags(w, x, 2, split_at=2)
    with pytest.raises(ValueError, match="names"):
        spatial_lags(w, x, 1, names=["a"])


@pytest.mark.parametrize("device", ACCEL)
def test_spatial_lags_device(xw, device):
    x, w = xw
    dtype = device_dtype(device)
    op = torchspreg.as_operator(w, device=device, dtype=dtype)
    WX, _ = spatial_lags(op, x, 2)
    assert WX.device.type == device and WX.dtype == dtype
    np.testing.assert_allclose(_np(WX), get_lags(w, x, 2), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("device", ACCEL)
@pytest.mark.parametrize("model", ["lag", "error"])
def test_slx_facade_device(columbus, model, device):
    y, x, g = columbus["y"], columbus["x"], columbus["graph"]
    m = MODELS[model][1](y, x, g, slx_lags=1, device=device, dtype=device_dtype(device))
    ref = MODELS[model][0](y, x, columbus["w"], slx_lags=1)
    np.testing.assert_array_equal(m.x[:, :3], ref.x[:, :3])  # user's x kept exact
    np.testing.assert_allclose(m.x, ref.x, rtol=1e-5)
    np.testing.assert_allclose(m.betas, ref.betas, rtol=1e-4)


def test_spatial_lags_differentiable(xw):
    x, w = xw
    X = torch.tensor(x, requires_grad=True)
    WX, _ = spatial_lags(w, X, 2)
    WX.sum().backward()
    assert X.grad is not None and torch.isfinite(X.grad).all()


# --- scale ---------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.parametrize("device", ["cpu", *ACCEL])
def test_sdm_cheb_raster(device):
    """Spatial Durbin with method='cheb' at n = 10^6 on a raster."""
    dtype = device_dtype(device)
    op = RasterWeights(np.ones((1000, 1000), bool), "queen", device, dtype)
    g = torch.Generator().manual_seed(0)
    x = torch.randn(op.n, 2, generator=g, dtype=torch.float64)
    xd = x.to(dtype).to(device)
    WX, _ = spatial_lags(op, xd, 1)
    eps = torch.randn(op.n, 1, generator=g, dtype=torch.float64).to(dtype).to(device)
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
