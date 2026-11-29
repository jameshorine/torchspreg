"""Nonlinear SLX (torchspreg.nslx) against spreg.NSLX and finite differences."""

import contextlib
import io
import warnings
from functools import cache

import geopandas as gpd
import libpysal
import numpy as np
import pytest
import spreg
import torch
from _parity import assert_spreg_parity, assert_summary_close
from _utils import ACCEL, device_dtype, needs_scipy_optim_float64
from scipy.stats import norm
from spreg.utils import make_wnslx

import torchspreg
from torchspreg.nslx import (
    NSLX,
    BaseNSLX,
    NSLXWeights,
    _check_coords,
    fit_nslx,
    nslx_weights,
)

#: spreg's test_nslx.py case (chicagoSDOH)
SDOH_KW = {"slx_vars": [False, False, True], "var_flag": 1}
#: spreg runs on its own iteration path; these never match
#: spreg's NSLX has no RegressionPropsVM (sig2n, sig2n_k)
NOT_COMPARED = ("message", "nit", "success", "status", "w", "sig2n", "sig2n_k")


def _spreg_nslx(*args, **kwargs):
    """spreg.NSLX without its warnings (libpysal's deprecated KDTree, log(0)
    in its power gradient, overflow in its BFGS steps)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return spreg.NSLX(*args, **kwargs)


def _make_wnslx(*args, **kwargs):
    with warnings.catch_warnings():  # deprecated KDTree; 0 / 0 for isolates
        warnings.simplefilter("ignore")
        return make_wnslx(*args, **kwargs)


@cache
def _sdoh():
    try:
        path = libpysal.examples.get_path("Chi-SDOH.shp")
    except Exception:  # pragma: no cover - downloaded on demand by libpysal
        path = None
    if path is None:
        pytest.skip("chicagoSDOH example not installed")
    dfs = gpd.read_file(path)
    return (
        dfs[["HIS_ct"]],
        dfs[["Blk14P", "Hisp14P", "EP_NOHSDP"]],
        dfs[["COORD_X", "COORD_Y"]],
    )


def _simulate(n, transform, alpha, k=8, seed=0, sd=1.0):
    rng = np.random.default_rng(seed)
    coords, x = rng.uniform(size=(n, 2)), rng.standard_normal((n, 2))
    w = nslx_weights(coords, k, transform=transform)
    W = w.to_csr()
    W.data = np.exp(-alpha * W.data) if transform == "exponential" else W.data**alpha
    mu = 1.0 + x @ [1.0, -1.0] + W @ x[:, 1]
    return coords, x, w, mu, rng


# --- coefficients: spreg main on chicagoSDOH ----------------------------------


@pytest.mark.parametrize("transform", ["exponential", "power"])
@pytest.mark.parametrize("bound", [np.inf, 3000.0])
def test_betas_match_spreg(transform, bound):
    y, x, coords = _sdoh()
    kw = SDOH_KW | {"params": [(6 if np.isinf(bound) else 10, bound, transform)]}
    ref = _spreg_nslx(y, x, coords, **kw)
    ours = NSLX(y, x, coords, **kw)
    assert ours.success
    np.testing.assert_allclose(ours.betas, ref.betas, rtol=1e-5)
    np.testing.assert_allclose(ours.utu, ref.utu, rtol=1e-9)


def test_betas_match_spreg_test_values():
    """The values in spreg's own test_nslx.py."""
    y, x, coords = _sdoh()
    ours = NSLX(y, x, coords, params=[(6, np.inf, "exponential")], **SDOH_KW)
    ref = [17.878828, 0.180593, 0.056209, 0.647127, 6.969201]
    np.testing.assert_allclose(ours.betas, ref, rtol=1e-5)


@needs_scipy_optim_float64
@pytest.mark.parametrize("transform", ["exponential", "power"])
def test_spreg_compat_parity(transform):
    """spreg_compat=True: every attribute, the summary and the table.

    spreg's BFGS stops about 1.6e-6 relative from the minimum (measured):
    betas, vm and u, predy (3e-7 of max |u|) get 1e-5 or 3e-6 for margin.
    """
    y, x, coords = _sdoh()
    kw = SDOH_KW | {"params": [(6, np.inf, transform)], "vm": True}
    fit_tol = (1e-5, 3e-6)
    ref, ours = assert_spreg_parity(
        _spreg_nslx,
        NSLX,
        (y, x, coords),
        kw,
        our_kwargs={"spreg_compat": True},
        tol={
            "betas": (1e-5, 0),
            "vm": (1e-5, 0),
            "std_err": (1e-5, 0),
            "u": fit_tol,
            "predy": fit_tol,
        },
        skip=NOT_COMPARED,
    )
    for a, b in zip(ref.w, ours.w, strict=True):
        assert_csr_equal(a, b)
    if transform == "power":  # spreg's power gradient is NaN
        assert np.isnan(ours.vm[-1, -1])


def test_spreg_compat_vm_test_values():
    """spreg's test_nslx.py covariance, reproduced with spreg_compat=True."""
    y, x, coords = _sdoh()
    kw = SDOH_KW | {"params": [(6, np.inf, "exponential")]}
    ours = NSLX(y, x, coords, spreg_compat=True, **kw)
    vm = np.zeros((5, 5))
    vm[:4, :4] = [
        [1.91361545e-01, -2.09518978e-03, -2.89344531e-03, 1.50324352e-04],
        [-2.09518978e-03, 6.58549881e-05, 9.80509736e-05, -1.50773218e-04],
        [-2.89344531e-03, 9.80509736e-05, 2.35720689e-04, -3.57313408e-04],
        [1.50324352e-04, -1.50773218e-04, -3.57313408e-04, 7.66414008e-04],
    ]
    vm[4, 4] = 3.41278119e-02
    np.testing.assert_allclose(ours.vm, vm, rtol=1e-4)


def test_var_flag0_spreg_compat_is_half():
    y, x, coords = _sdoh()
    kw = SDOH_KW | {"params": [(6, np.inf, "exponential")], "var_flag": 0}
    ours = NSLX(y, x, coords, **kw)
    compat = NSLX(y, x, coords, spreg_compat=True, **kw)
    np.testing.assert_allclose(compat.vm, ours.vm / 2, rtol=1e-12)
    np.testing.assert_allclose(compat.ihess * compat.sig2, compat.vm, rtol=1e-12)


def test_summary_matches_spreg_except_std_errors():
    """Default covariance: same summary text and numbers but the inference."""
    y, x, coords = _sdoh()
    kw = SDOH_KW | {"params": [(6, np.inf, "exponential")]}
    ref = _spreg_nslx(y, x, coords, **kw)
    ours = NSLX(y, x, coords, **kw)
    keep = [i for i, line in enumerate(ref.summary.splitlines()) if "  0." not in line]
    for i in keep[:16]:  # header and fit statistics
        assert_summary_close(ref.summary.splitlines()[i], ours.summary.splitlines()[i])
    assert list(ours.output["var_names"]) == list(ref.output["var_names"])


def test_several_params_and_names():
    """One params tuple per column of x, compressed by slx_vars, as spreg."""
    y, x, coords = _sdoh()
    params = [
        (6, np.inf, "exponential"),
        (8, np.inf, "power"),
        (10, 3000, "exponential"),
    ]
    kw = {"params": params, "slx_vars": [True, False, True]}
    ref = _spreg_nslx(y, x, coords, **kw)
    ours = NSLX(y, x, coords, **kw)
    assert ours.name_x == ref.name_x
    assert ours.name_x[-2:] == ["We_Blk14P", "We_EP_NOHSDP"]
    assert ours.knn == [6, 10] and ours.d_upper_bound == [np.inf, 3000]
    assert ours.other_mid == ref.other_mid
    assert len(ours.w) == 2 and ours.success
    # alpha of Blk14P is barely identified (flat SSR); ours is at least as low
    assert ours.utu <= ref.utu * (1 + 1e-12)
    # mixed transforms (spreg's power gradient makes its covariance fail here)
    kw["params"] = [(6, np.inf, "exponential"), (8, np.inf, "power")]
    kw["slx_vars"] = [True, False, True]
    mixed = NSLX(y, x, coords, **kw)
    assert mixed.name_x[-2:] == ["We_Blk14P", "Wp_EP_NOHSDP"]
    assert mixed.transform == ["exponential", "power"] and mixed.success
    assert "Transformation: exponential, power" in mixed.summary


def test_param_mismatch():
    y, x, coords = _sdoh()
    with pytest.raises(ValueError, match="Mismatch"):
        NSLX(
            y,
            x,
            coords,
            params=[(6, np.inf, "power")] * 2,
            slx_vars=[True] + [False] * 2,
        )


# --- covariance -----------------------------------------------------------------


def _residual(theta, y, X, xw, w):
    """y - X b - sum_i W(alpha_i) x_i with the dense CSR (independent of nslx)."""
    k = X.shape[1]
    W = w.to_csr()
    a = theta[k:]
    out = y - X @ theta[:k]
    for i in range(xw.shape[1]):
        Wa = W.copy()
        Wa.data = (
            np.exp(-a[i] * Wa.data) if w.transform == "exponential" else Wa.data ** a[i]
        )
        out = out - Wa @ xw[:, i]
    return out


@pytest.mark.parametrize(("transform", "alpha"), [("exponential", 3.0), ("power", 2)])
def test_vm_equals_finite_difference_gauss_newton(transform, alpha):
    coords, x, w, mu, rng = _simulate(400, transform, alpha)
    y = mu + rng.standard_normal(400)
    X = np.column_stack([np.ones(400), x])
    fit = fit_nslx(y, X, x[:, [1]], w)
    th = fit.betas
    J = np.empty((400, th.size))
    for j in range(th.size):
        h = 1e-6 * max(1.0, abs(th[j]))
        e = np.zeros(th.size)
        e[j] = h
        J[:, j] = -(
            _residual(th + e, y, X, x[:, [1]], w)
            - _residual(th - e, y, X, x[:, [1]], w)
        ) / (2 * h)
    vm = fit.sig2 * np.linalg.inv(J.T @ J)
    np.testing.assert_allclose(fit.vm, vm, rtol=1e-6)


@pytest.mark.parametrize(("transform", "alpha"), [("exponential", 3.0), ("power", 2)])
def test_var_flag0_is_exact_hessian(transform, alpha):
    """var_flag=0: sig2 (H/2)^-1 with H from torch.autograd.functional.hessian."""
    coords, x, w, mu, rng = _simulate(300, transform, alpha, seed=3)
    y = mu + rng.standard_normal(300)
    X = np.column_stack([np.ones(300), x])
    fit = fit_nslx(y, X, x[:, [1]], w, var_flag=0)
    S = w.to_csr()
    dense = S.toarray()
    S.data[:] = 1.0
    nz = S.toarray() > 0  # neighbours; power also drops zero weights (0**a = 0)
    W, nz = (
        torch.tensor(dense),
        torch.tensor(nz & (dense > 0) if transform == "power" else nz),
    )
    Xt, yt, xt = torch.tensor(X), torch.tensor(y), torch.tensor(x[:, 1])

    def ssr(th):
        Ws = torch.where(nz, W, 1.0)  # no 0 ** a in the graph (NaN gradient)
        Wa = torch.exp(-th[3] * Ws) if transform == "exponential" else Ws ** th[3]
        Wa = torch.where(nz, Wa, 0.0)
        r = yt - Xt @ th[:3] - Wa @ xt
        return r @ r

    H = torch.autograd.functional.hessian(ssr, torch.tensor(fit.betas)).numpy()
    np.testing.assert_allclose(fit.ihess, np.linalg.inv(H), rtol=1e-8)
    np.testing.assert_allclose(fit.vm, 2 * fit.sig2 * np.linalg.inv(H), rtol=1e-8)


@pytest.mark.slow
@pytest.mark.parametrize(
    ("transform", "alpha", "seed"), [("exponential", 3.0, 10), ("power", 2.0, 11)]
)
def test_monte_carlo_coverage(transform, alpha, seed):
    """95% Wald intervals from vm cover 93-97% of 2000 replications."""
    n, reps = 400, 2000
    coords, x, w, mu, _ = _simulate(n, transform, alpha, seed=1)
    X = np.column_stack([np.ones(n), x])
    theta = np.array([1.0, 1.0, -1.0, alpha])
    rng = np.random.default_rng(seed)
    z, hits = norm.ppf(0.975), np.zeros(4)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)  # tiny tensors: thread start-up dominates
    try:
        for _ in range(reps):
            fit = fit_nslx(mu + rng.standard_normal(n), X, x[:, [1]], w)
            hits += np.abs(fit.betas - theta) <= z * np.sqrt(np.diag(fit.vm))
    finally:
        torch.set_num_threads(threads)
    cover = hits / reps
    assert ((cover >= 0.93) & (cover <= 0.97)).all(), cover


# --- weights --------------------------------------------------------------------


def assert_csr_equal(a, b, rtol=1e-12):
    a, b = a.tocsr(), b.tocsr()
    assert a.shape == b.shape
    np.testing.assert_array_equal(b.indptr, a.indptr)
    np.testing.assert_array_equal(b.indices, a.indices)
    np.testing.assert_allclose(b.data, a.data, rtol=rtol, atol=1e-15)


@pytest.mark.parametrize("transform", ["exponential", "power"])
@pytest.mark.parametrize(
    ("metric", "bound"),
    [("Euclidean", np.inf), ("Euclidean", 0.06), ("Arc", np.inf), ("Arc", 2.5)],
)
def test_weights_match_make_wnslx(transform, metric, bound):
    rng = np.random.default_rng(0)
    if metric == "Arc":  # longitude, latitude around Chicago
        coords = np.column_stack(
            [rng.uniform(-88.0, -87.5, 300), rng.uniform(41.6, 42.0, 300)]
        )
    else:
        coords = rng.uniform(size=(300, 2))
    ref = _make_wnslx(coords, (7, bound, transform), distance_metric=metric)
    ours = nslx_weights(coords, 7, bound, transform, distance_metric=metric)
    assert_csr_equal(ref, ours.to_csr())
    if not np.isinf(bound):
        assert ours.mask is not None and ours.nnz == ref.nnz < 300 * 7


def test_from_csr_roundtrip_and_fit():
    coords, x, w, mu, rng = _simulate(300, "power", 2.0, seed=4)
    y = mu + rng.standard_normal(300)
    X = np.column_stack([np.ones(300), x])
    ref = _make_wnslx(coords, (8, np.inf, "power"))
    w2 = NSLXWeights.from_csr(ref, "power")
    assert_csr_equal(ref, w2.to_csr())
    a = fit_nslx(y, X, x[:, [1]], w)
    b = fit_nslx(y, X, x[:, [1]], ref, transform="power")
    np.testing.assert_allclose(b.betas, a.betas, rtol=1e-10)
    base = BaseNSLX(y[:, None], X, x[:, [1]], [ref], ["power"])
    np.testing.assert_allclose(base.betas, a.betas, rtol=1e-10)
    assert base.predy.shape == base.u.shape == (300, 1)


def test_weights_errors():
    rng = np.random.default_rng(0)
    pts = rng.uniform(size=(20, 2))
    with pytest.raises(ValueError, match="transform"):
        nslx_weights(pts, 3, transform="gaussian")
    with pytest.raises(ValueError, match="distance_metric"):
        nslx_weights(pts, 3, distance_metric="manhattan")
    with pytest.raises(ValueError, match="k must be"):
        nslx_weights(pts, 20)
    with pytest.raises(ValueError, match="coincident"):
        nslx_weights(np.zeros((5, 2)), 2)


# --- facade inputs --------------------------------------------------------------


def test_coords_inputs():
    y, x, coords = _sdoh()
    xy = coords.to_numpy()
    pts = gpd.GeoSeries(gpd.points_from_xy(xy[:, 0], xy[:, 1]), name="pts")
    pts.index = pts.index + 100  # spreg's check_coords reads data[0]
    for c, name in [(coords, ["COORD_X", "COORD_Y"]), (xy, "unknown"), (pts, "pts")]:
        xy2, nm = _check_coords(c, None)
        np.testing.assert_array_equal(xy2, xy)
        assert nm == name
    kw = SDOH_KW | {"params": [(6, np.inf, "exponential")]}
    a = NSLX(y, x, coords, **kw)
    b = NSLX(y, x, pts, **kw)
    np.testing.assert_array_equal(a.betas, b.betas)
    assert b.name_coords == "pts"
    with pytest.raises(TypeError):
        _check_coords([[0, 1]], None)
    with pytest.raises(ValueError):
        _check_coords(np.zeros((3, 3)), None)


def test_options_and_printing():
    y, x, coords = _sdoh()
    kw = SDOH_KW | {"params": [(6, np.inf, "exponential")]}
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), pytest.warns(UserWarning, match="gtol"):
        reg = NSLX(
            y, x, coords, conv_flag=1, options={"gtol": 1e-6, "disp": True}, **kw
        )
    out = buf.getvalue()
    assert "Convergence Characteristics" in out and "Iterations" in out
    short = NSLX(y, x, coords, options={"maxiter": 1}, **kw)
    assert short.nit == 1 and not short.success and short.status == 2
    assert reg.success


def test_exports():
    for name in ("NSLX", "BaseNSLX", "NSLXFit", "NSLXWeights", "fit_nslx"):
        assert getattr(torchspreg, name) is getattr(torchspreg.nslx, name)
    assert torchspreg.nslx_weights is nslx_weights


# --- devices and scale ----------------------------------------------------------


@pytest.mark.parametrize("transform", ["exponential", "power"])
@pytest.mark.parametrize("device", ACCEL)
def test_device_matches_cpu(device, transform):
    """float32 on the device against float64 on the CPU.

    Measured over 10 MPS runs: betas within 9.4e-5 and standard errors within
    2.5e-4 relative (the SSR is flat in alpha); the tolerances leave 10x.
    """
    y, x, coords = _sdoh()
    kw = SDOH_KW | {"params": [(6, np.inf, transform)]}
    cpu = NSLX(y, x, coords, **kw)
    dev = NSLX(y, x, coords, device=device, dtype=device_dtype(device), **kw)
    assert dev.device.type == device and dev.success
    np.testing.assert_allclose(dev.betas, cpu.betas, rtol=1e-3)
    np.testing.assert_allclose(dev.std_err, cpu.std_err, rtol=3e-3)


@pytest.mark.slow
@pytest.mark.parametrize("device", ["cpu", *ACCEL])
def test_scale_one_million(device):
    """n = 10^6 points, 10 neighbours: alpha recovered, nothing n x n."""
    n = 10**6
    coords, x, w, mu, rng = _simulate(n, "exponential", 3.0, k=10, seed=5)
    y = mu + rng.standard_normal(n)
    X = np.column_stack([np.ones(n), x])
    fit = fit_nslx(y, X, x[:, [1]], w, device=device, dtype=device_dtype(device))
    assert fit.success and fit.device.type == device
    se = np.sqrt(np.diag(fit.vm))
    assert np.all(np.abs(fit.betas - [1.0, 1.0, -1.0, 3.0]) < 5 * se)
    assert fit.predy.shape == (n, 1) and fit.wx.shape == (n, 1)
    assert abs(fit.sig2 - 1.0) < 0.01
