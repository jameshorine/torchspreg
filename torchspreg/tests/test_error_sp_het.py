"""Heteroskedasticity-robust GM/GS2SLS models and GMM_Error against spreg (#6)."""

import json
import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest
import scipy.sparse as sp
import spreg
import torch
from _parity import assert_spreg_parity
from _utils import ACCEL, device_dtype
from libpysal.weights import lat2W
from spreg.error_sp_het import get_psi_sigma, get_vc_het
from spreg.utils import get_A1_het

from torchspreg import RasterWeights, as_operator, dgp
from torchspreg.error_sp import GM_Combo, GM_Endog_Error, GM_Error
from torchspreg.error_sp_het import (
    GM_Combo_Het,
    GM_Endog_Error_Het,
    GM_Error_Het,
    GMM_Error,
    psi_het,
)
from torchspreg.operators import A1Operator

SKIP = ("utu", "sig2n", "sig2n_k")
#: issue #6 acceptance: lambda within 1e-6 absolute, betas 1e-6 relative, vm
#: 1e-5 relative
TOL = {
    "betas": (1e-6, 1e-8),
    "vm": (1e-5, 1e-10),
    "std_err": (1e-5, 1e-10),
    "predy_e": (1e-6, 1e-8),
}
NAMES = dict(name_y="HOVAL", name_ds="columbus", name_w="queen")
ENDOG_NAMES = dict(name_x=["INC"], name_yend=["CRIME"], name_q=["DISCBD"], **NAMES)


@pytest.fixture
def col(columbus):
    gdf = columbus["gdf"]
    return dict(
        columbus,
        x1=gdf[["INC"]].to_numpy(float),
        yend=gdf[["CRIME"]].to_numpy(float),
        q=gdf[["DISCBD"]].to_numpy(float),
    )


def _parity(ref_cls, our_cls, args, kw, our_args=None, our_kw=None):
    ref, ours = assert_spreg_parity(
        ref_cls,
        our_cls,
        args,
        kw,
        our_args=our_args,
        our_kwargs=our_kw,
        tol=TOL,
        skip=SKIP,
    )
    assert abs(ours.betas[-1, 0] - ref.betas[-1, 0]) < 1e-6  # lambda
    return ref, ours


# ---------------------------------------------------------------------------
# Psi
# ---------------------------------------------------------------------------
def test_psi_het_matches_spreg(columbus):
    ws = columbus["w"].sparse
    op = as_operator(columbus["graph"])
    u = spreg.ols.BaseOLS(columbus["y"], columbus["x"]).u
    E = get_psi_sigma(ws, u, 0.3)
    ref = get_vc_het(ws, get_A1_het(ws), E)
    e = E.diagonal()
    psi, se = psi_het(A1Operator(op, "het"), e)
    assert se is None
    np.testing.assert_allclose(psi, ref, rtol=1e-12)
    with pytest.raises(ValueError, match="psi must be one of"):
        psi_het(A1Operator(op, "het"), e, method="dense")


def test_psi_hutchinson_within_three_se():
    """n = 10^4: the probe estimate of every Psi entry is within 3 SE."""
    op = RasterWeights(np.ones((100, 100), bool), "queen")
    a1 = A1Operator(op, "het")
    e = torch.from_numpy(np.random.default_rng(3).chisquare(1, size=op.n))
    exact, _ = psi_het(a1, e)
    est, se = psi_het(a1, e, "hutchinson", probes=64, seed=1)
    assert np.all(se > 0)
    assert np.all(np.abs(est - exact) <= 3 * se), (est, exact, se)
    # the facade option runs the same estimator
    rng = np.random.default_rng(4)
    x = rng.normal(size=(op.n, 2))
    y = x @ [[1.0], [2.0]] + rng.normal(size=(op.n, 1))
    m_ex = GM_Error_Het(y, x, op)
    m_hu = GM_Error_Het(y, x, op, psi="hutchinson", psi_probes=32)
    assert m_hu.torch_fit.extra["psi_se"] is not None
    assert m_hu.betas[-1, 0] == pytest.approx(m_ex.betas[-1, 0], abs=0.01)
    with pytest.raises(ValueError, match="psi must be one of"):
        GM_Error_Het(y, x, op, psi="dense")


# ---------------------------------------------------------------------------
# facades
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("slx_lags", [0, 1])
@pytest.mark.parametrize("step1c", [False, True])
@pytest.mark.parametrize("max_iter", [1, 5])
def test_gm_error_het_parity(columbus, max_iter, step1c, slx_lags):
    y, x = columbus["y"], columbus["x"]
    kw = dict(
        max_iter=max_iter,
        step1c=step1c,
        slx_lags=slx_lags,
        vm=True,
        name_x=["INC", "CRIME"],
        **NAMES,
    )
    ref, ours = _parity(
        spreg.GM_Error_Het,
        GM_Error_Het,
        (y, x, columbus["w"]),
        kw,
        our_args=(y, x, columbus["graph"]),
    )
    assert ours.vm.shape == (ours.k + 1, ours.k + 1)
    assert ours.vm[-1, :-1].any() == 0  # block diagonal, as spreg
    assert "N. of iterations" in ours.summary


@pytest.mark.parametrize("step1c", [False, True])
@pytest.mark.parametrize("max_iter", [1, 5])
def test_gm_endog_error_het_parity(col, max_iter, step1c):
    args = (col["y"], col["x1"], col["yend"], col["q"], col["w"])
    kw = dict(max_iter=max_iter, step1c=step1c, vm=True, **ENDOG_NAMES)
    _parity(spreg.GM_Endog_Error_Het, GM_Endog_Error_Het, args, kw)


@pytest.mark.parametrize("inv_method", ["power_exp", "true_inv"])
def test_step1c_inv_methods(col, inv_method):
    args = (col["y"], col["x1"], col["yend"], col["q"], col["w"])
    kw = dict(step1c=True, inv_method=inv_method, slx_lags=1)
    # with W_INC added, spreg clips the CRIME coefficient (-1.09) to -0.9
    ref, ours = _parity(
        spreg.GM_Endog_Error_Het,
        GM_Endog_Error_Het,
        args,
        kw,
        our_kw=dict(spreg_compat=True),
    )
    assert ref.betas[-2, 0] == -0.9
    free = GM_Endog_Error_Het(*args, **kw)
    assert free.betas[-2, 0] == pytest.approx(-1.094, abs=1e-3)


@pytest.mark.parametrize("step1c", [False, True])
@pytest.mark.parametrize("max_iter", [1, 5])
@pytest.mark.parametrize("w_lags", [1, 2])
def test_gm_combo_het_parity(col, w_lags, max_iter, step1c):
    args = (col["y"], col["x1"], col["yend"], col["q"], col["w"])
    kw = dict(w_lags=w_lags, max_iter=max_iter, step1c=step1c, vm=True, **ENDOG_NAMES)
    ref, ours = _parity(
        spreg.GM_Combo_Het,
        GM_Combo_Het,
        args,
        kw,
        our_args=(*args[:4], col["graph"]),
    )
    assert ours.rho.shape == (1,)


@pytest.mark.parametrize(
    "kw",
    [dict(slx_lags=1, step1c=True), dict(slx_lags=1, slx_vars=[False, True])],
)
def test_gm_combo_het_gns_parity(columbus, kw):
    y, x = columbus["y"], columbus["x"]
    _parity(spreg.GM_Combo_Het, GM_Combo_Het, (y, x), dict(w=columbus["w"], **kw))


@pytest.fixture
def clip_data():
    """Endogenous coefficient 2 (spreg clips it to 0.9), lambda 0.4."""
    rng = np.random.default_rng(3)
    w = lat2W(20, 20)
    w.transform = "r"
    n = w.n
    q, v, x = (rng.normal(size=(n, 1)) for _ in range(3))
    yend = q + v
    e = 0.5 * v + rng.normal(size=(n, 1))
    A = sp.identity(n, format="csc") - 0.4 * sp.csc_matrix(w.sparse)
    y = 1 + x + 2 * yend + sp.linalg.spsolve(A, e).reshape(-1, 1)
    return y, x, yend, q, w


def test_endog_het_clipping(clip_data):
    y, x, yend, q, w = clip_data
    ref = spreg.GM_Endog_Error_Het(y, x, yend, q, w)
    assert ref.betas[2, 0] == 0.9  # the spreg defect
    ours = GM_Endog_Error_Het(y, x, yend, q, w)
    assert ours.betas[2, 0] == pytest.approx(2.0, abs=0.1)
    assert ours.betas[-1, 0] == pytest.approx(0.4, abs=0.1)
    _parity(
        spreg.GM_Endog_Error_Het,
        GM_Endog_Error_Het,
        (y, x, yend, q, w),
        dict(step1c=True, max_iter=3),
        our_kw=dict(spreg_compat=True),
    )


def test_het_hard_bound():
    """lambda at the bound: a warning by default, an error with hard_bound."""
    w = lat2W(20, 20)
    w.transform = "r"
    rng = np.random.default_rng(0)
    i, j = np.divmod(np.arange(w.n), 20)
    x = rng.normal(size=(w.n, 1))
    # checkerboard errors: W u is close to -u, so lambda goes to -0.99
    u = ((-1.0) ** (i + j)).reshape(-1, 1) * (5 + 0.1 * rng.normal(size=(w.n, 1)))
    y = 1 + x + u
    ref, ours = _parity(spreg.GM_Error_Het, GM_Error_Het, (y, x, w), {})
    assert "outside the bounds" in ours.warning
    with pytest.raises(ValueError, match="outside the bounds"):
        GM_Error_Het(y, x, w, hard_bound=True)


def test_het_input_errors(col):
    y, x, w = col["y"], col["x"], col["graph"]
    with pytest.raises(ValueError, match="max_iter"):
        GM_Error_Het(y, x, w, max_iter=0)
    with pytest.raises(ValueError, match="epsilon"):
        GM_Endog_Error_Het(y, col["x1"], col["yend"], col["q"], w, epsilon=-1.0)
    # spreg crashes (UnboundLocalError) when epsilon >= 1; here one pass runs
    loose = GM_Error_Het(y, x, w, epsilon=1.0, max_iter=5)
    assert loose.iteration == 1
    np.testing.assert_allclose(loose.betas, GM_Error_Het(y, x, w).betas)


# ---------------------------------------------------------------------------
# GMM_Error
# ---------------------------------------------------------------------------
DISPATCH = [
    ("het", {}, GM_Error_Het),
    ("het", {"endog": True}, GM_Endog_Error_Het),
    ("het", {"add_wy": True}, GM_Combo_Het),
    ("het", {"add_wy": True, "endog": True, "step1c": True}, GM_Combo_Het),
    ("kp98", {}, GM_Error),
    ("kp98", {"endog": True}, GM_Endog_Error),
    ("kp98", {"add_wy": True, "endog": True}, GM_Combo),
]


@pytest.mark.parametrize(("estimator", "opts", "cls"), DISPATCH)
def test_gmm_error_dispatch(col, estimator, opts, cls):
    opts = dict(opts)
    kw = dict(estimator=estimator, vm=True, name_y="HOVAL")
    if opts.pop("endog", False):
        kw.update(yend=col["yend"], q=col["q"], name_yend=["CRIME"])
    kw.update(opts)
    args = (col["y"], col["x1"], col["w"])
    ref, ours = _parity(
        spreg.GMM_Error, GMM_Error, args, kw, our_args=(*args[:2], col["graph"])
    )
    assert isinstance(ours, cls) and type(ours).__name__ == "GMM_Error"
    assert ours.title == ref.title


def test_gmm_error_fallback_and_unsupported(col):
    args = (col["y"], col["x"], col["w"])
    ref, ours = _parity(spreg.GMM_Error, GMM_Error, args, dict(estimator="magic"))
    assert "not allowed" in ours.warning
    with pytest.raises(NotImplementedError, match="hom"):
        GMM_Error(*args, estimator="hom")
    with pytest.raises(NotImplementedError, match="regimes"):
        GMM_Error(*args, regimes=np.zeros(49))


# ---------------------------------------------------------------------------
# scale
# ---------------------------------------------------------------------------
def _raster(side, device, rho=None, lam=0.4, seed=0):
    op = RasterWeights(np.ones((side, side), bool), "queen")
    x = dgp.make_x(seed, op.n, mu=[0, 0], varu=[1, 1], method="normal")
    xb = dgp.make_xb(x, [1.0, 2.0, -1.0])
    # heteroskedastic innovations: variance grows with the first regressor
    u = dgp.make_error(seed + 1, op.n) * (1 + x[:, :1].abs())
    if rho is None:
        y = dgp.dgp_sperror(u, xb, op, lam=lam, imethod="cheb")
    else:
        y = dgp.dgp_lagerr(u, xb, op, rho=rho, lam=lam, imethod="cheb")
    return op.to(device, device_dtype(device)), y.numpy(), x.numpy()


@pytest.mark.slow
@pytest.mark.parametrize("device", ["cpu", *ACCEL])
def test_scale_raster(device):
    """GM_Error_Het and GM_Combo_Het at n = 10^6 (queen raster)."""
    op, y, x = _raster(1000, device)
    m = GM_Error_Het(y, x, op)
    assert m.n == 10**6 and m.device.type == device
    assert m.betas[-1, 0] == pytest.approx(0.4, abs=0.01)
    assert np.all(np.isfinite(m.std_err))
    op, y, x = _raster(1000, device, rho=0.5, lam=0.3)
    m = GM_Combo_Het(y, x, w=op, step1c=True)
    assert m.rho[0] == pytest.approx(0.5, abs=0.02)
    assert m.betas[-1, 0] == pytest.approx(0.3, abs=0.03)
    assert np.all(np.isfinite(m.std_err))


_PEAK = textwrap.dedent(
    """
    import json, resource, sys
    import numpy as np
    from torchspreg import RasterWeights, SpatialLag, dgp
    from torchspreg.error_sp_het import GM_Combo_Het, GM_Error_Het

    op = RasterWeights(np.ones((1000, 1000), bool), "queen")
    x = dgp.make_x(0, op.n, mu=[0, 0], varu=[1, 1], method="normal")
    y = dgp.dgp_lagerr(
        dgp.make_error(1, op.n), dgp.make_xb(x, [1.0, 2.0, -1.0]), op,
        rho=0.5, lam=0.3, imethod="cheb",
    ).numpy()
    x = x.numpy()
    base = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    which = sys.argv[1]
    if which == "lag":
        X = np.hstack([np.ones((op.n, 1)), x])
        SpatialLag(op, method="cheb").fit(y, X)
    elif which == "error_het":
        GM_Error_Het(y, x, op)
    else:
        GM_Combo_Het(y, x, w=op)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps(peak - base))
    """
)


@pytest.mark.slow
@pytest.mark.skipif(sys.platform == "win32", reason="resource is POSIX only")
@pytest.mark.skipif(
    "PYTEST_XDIST_WORKER" in os.environ,
    reason="peak memory is only meaningful without parallel test workers",
)
def test_peak_memory_at_most_ml_cheb():
    """n = 10^6 on the CPU: the het models peak no higher than ML cheb."""

    def peak(which):
        out = subprocess.run(
            [sys.executable, "-c", _PEAK, which],
            capture_output=True,
            text=True,
            check=True,
            env=os.environ.copy(),
        )
        return json.loads(out.stdout.strip().splitlines()[-1])

    lag = peak("lag")
    assert peak("error_het") <= lag
    assert peak("combo_het") <= lag
