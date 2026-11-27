"""Specification search against spreg.spsearch (#23)."""

import contextlib
import functools
import io

import geopandas as gpd
import libpysal
import numpy as np
import pytest
import scipy.sparse as sp
import spreg
import torch
from _parity import assert_summary_close
from _utils import ACCEL, device_dtype
from libpysal.graph import Graph
from libpysal.weights import lat2W
from scipy.sparse.linalg import spsolve

import torchspreg
from torchspreg import RasterWeights, dgp, spsearch

STRATEGIES = ("stge_classic", "stge_kb", "stge_pre", "gets_gns", "gets_sdm")
#: spreg's output.py prints the class name of every non-OLS fit it summarizes
_SPREG_DEBUG = {"GM_Lag", "GMM_Error"}


@functools.cache
def _real(name):
    if name == "baltim":
        gdf = gpd.read_file(libpysal.examples.get_path("baltim.shp"))
        g = Graph.build_knn(gdf, k=4).transform("r")
        y, xs = "PRICE", ["NROOM", "AGE", "SQFT"]
    else:
        gdf = gpd.read_file(libpysal.examples.get_path("columbus.shp"))
        g = Graph.build_contiguity(gdf, rook=True).transform("r")
        y, xs = {
            "crime": ("CRIME", ["INC", "HOVAL"]),
            "hoval": ("HOVAL", ["INC", "CRIME"]),
        }[name]
    names = dict(name_y=y, name_x=xs, name_w="rook", name_ds=name)
    return gdf[[y]].to_numpy(float), gdf[xs].to_numpy(float), g, names


@functools.cache
def _lattice(seed, rho, lam, gam):
    """SARAR with SLX terms on a 12 x 12 rook lattice (NumPy/SciPy, as spreg)."""
    w = lat2W(12, 12, rook=True)
    w.transform = "r"
    W, n = w.sparse.tocsc(), w.n
    eye = sp.identity(n, format="csc")
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 2))
    xb = 1 + x.sum(1, keepdims=True) + gam * (W @ x).sum(1, keepdims=True)
    e = rng.normal(size=(n, 1))
    u = spsolve(eye - lam * W, e).reshape(-1, 1) if lam else e
    y = spsolve(eye - rho * W, xb + u).reshape(-1, 1) if rho else xb + u
    return y, x, w


def _run(module, f, args, **kw):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        result, finreg = getattr(module, f)(*args, **kw)
    return result, finreg, out.getvalue()


def _check(f, ref_args, our_args, label=None, **kw):
    """Same label, final model and printed output as spreg."""
    la, ra, outa = _run(spreg, f, ref_args, **kw)
    lb, rb, outb = _run(spsearch, f, our_args, **kw)
    assert lb == la
    if label is not None:
        assert la == label
    assert type(rb).__name__ == type(ra).__name__
    if ra is not False:
        np.testing.assert_allclose(rb.betas, ra.betas, rtol=1e-6, atol=1e-10)
    outa = "".join(
        line for line in outa.splitlines(True) if line.strip() not in _SPREG_DEBUG
    )
    assert_summary_close(outa, outb)
    return lb, rb


@pytest.mark.parametrize("f", STRATEGIES)
@pytest.mark.parametrize("p_value", [0.01, 0.05])
@pytest.mark.parametrize("data", ["crime", "hoval", "baltim"])
def test_parity_example_data(data, p_value, f):
    """Columbus (rook, both models) and baltim (knn4); our weights are a Graph."""
    y, x, g, names = _real(data)
    kw = dict(p_value=p_value) | (names if data != "hoval" else {})
    _check(f, (y, x, g.to_W()), (y, x, g), **kw)


#: (strategy, (seed, rho, lambda, gamma), p_value, spreg's label) reaching the
#: branches the example data do not
SIM = [
    ("stge_classic", (0, 0, 0.5, 0), 0.05, "ERRORr"),
    ("stge_classic", (0, 0, 0.5, 0.3), 0.01, "LAGr"),
    ("stge_classic", (1, 0.2, 0.8, 0.3), 0.05, "ERROR_Br"),
    ("stge_classic", (1, 0.5, 0.5, 0), 0.05, "LAG_BR"),
    ("stge_classic", (0, 0.2, 0.5, 0), 0.01, "ERROR_Nr"),
    ("stge_classic", (0, 0, 0.5, -0.8), 0.05, "SARSAR"),
    (
        "stge_classic",
        (0, 0.5, 0.8, -0.8),
        0.01,
        "SARSAR -- Exception: SARSAR parameters outside bounds",
    ),
    ("stge_kb", (0, 0, 0.5, -0.8), 0.01, "SDM"),
    ("stge_kb", (0, 0, 0, 0.3), 0.01, "SLX"),
    (
        "stge_kb",
        (0, 0, 0.8, 0),
        0.01,
        "SDM -- Exception: SDM parameters outside bounds",
    ),
    ("stge_pre", (2, 0, 0.8, 0.3), 0.05, "SARSAR"),
    ("stge_pre", (0, 0, 0.5, -0.8), 0.01, "SDM"),
    ("stge_pre", (0, 0, 0, 0.3), 0.05, "SLX-ERR"),
    (
        "stge_pre",
        (0, 0.2, 0.5, 0),
        0.05,
        "SDM -- Exception: GM LAG parameters outside bounds",
    ),
    # spreg labels LAG (models[1]) when the SLX lag model fails in the AK step
    (
        "stge_pre",
        (15, 0.2, 0.2, -0.5),
        0.1,
        "LAG -- Exception: GM LAG parameters outside bounds",
    ),
    ("gets_gns", (0, 0.5, 0, -0.8), 0.01, "GNS"),
    ("gets_gns", (0, 0.2, 0.8, -0.8), 0.01, "SDM"),
    ("gets_gns", (0, 0, 0.8, -0.8), 0.01, "SLX-ERR"),
    ("gets_gns", (0, 0.5, 0, 0.3), 0.01, "SARSAR"),
    ("gets_gns", (0, 0.5, 0.2, 0.3), 0.01, "LAG"),
    ("gets_gns", (0, 0.5, 0.2, -0.8), 0.01, "ERROR"),
    ("gets_gns", (0, 0, 0, -0.8), 0.01, "SLX"),
    ("gets_gns", (0, 0, 0.8, 0), 0.01, "Exception: SDM parameters out of bounds"),
    ("gets_sdm", (5, 0.5, 0.3, 0.5), 0.1, "GNS"),
    ("gets_sdm", (0, 0, 0.8, -0.8), 0.05, "SDM"),
    ("gets_sdm", (0, 0, 0.5, -0.8), 0.01, "SLX-Err"),
    ("gets_sdm", (0, 0, 0, -0.8), 0.01, "SLX"),
    ("gets_sdm", (0, 0.5, 0, 0.3), 0.01, "SARSAR"),
    ("gets_sdm", (0, 0.5, 0, 0), 0.05, "LAG"),
    ("gets_sdm", (0, 0, 0.5, 0.3), 0.01, "ERROR"),
    ("gets_sdm", (0, 0, 0.2, 0), 0.01, "Exception: SDM parameters out of bounds"),
]


@pytest.mark.parametrize(("f", "dgp_args", "p_value", "label"), SIM)
def test_parity_branches(f, dgp_args, p_value, label):
    y, x, w = _lattice(*dgp_args)
    _check(f, (y, x, w), (y, x, w), label=label, p_value=p_value)


def test_finmod_false():
    y, x, g, _ = _real("crime")
    for f in STRATEGIES:
        result, finreg, out = _run(spsearch, f, (y, x, g), finmod=False)
        assert finreg is False and out == ""
        assert result == _run(spreg, f, (y, x, g.to_W()), finmod=False)[0]


@pytest.mark.parametrize(
    ("f", "dgp_args", "p_value", "label", "cls", "slx_lags"),
    [
        ("stge_classic", (0, 0, 0.5, 0), 0.05, "ERRORr", "ML_Error", 0),
        ("stge_classic", (0, 0, 0.5, 0.3), 0.01, "LAGr", "ML_Lag", 0),
        ("gets_gns", (0, 0.2, 0.8, -0.8), 0.01, "SDM", "ML_Lag", 1),
        ("gets_gns", (0, 0, 0.8, -0.8), 0.01, "SLX-ERR", "ML_Error", 1),
        ("gets_sdm", (0, 0.5, 0, 0), 0.05, "LAG", "ML_Lag", 0),
        ("gets_sdm", (0, 0, 0.5, -0.8), 0.01, "SLX-Err", "ML_Error", 1),
        ("gets_sdm", (0, 0.5, 0, 0.3), 0.01, "SARSAR", "GMM_Error", 0),
    ],
)
def test_ml_path(f, dgp_args, p_value, label, cls, slx_lags):
    """Same search; LAG, SDM, ERROR and SLX-Error final models by ML."""
    y, x, w = _lattice(*dgp_args)
    result, finreg = getattr(spsearch, f)(
        y, x, w, p_value=p_value, mprint=False, estimator="ml"
    )
    assert result == label and type(finreg).__name__ == cls
    if cls != "GMM_Error":
        ref = getattr(torchspreg, cls)(y, x, w, slx_lags=slx_lags)
        np.testing.assert_allclose(finreg.betas, ref.betas, rtol=1e-10)


def test_ml_kwargs():
    y, x, w = _lattice(0, 0.5, 0, 0)
    _, finreg = spsearch.gets_sdm(
        y, x, w, p_value=0.05, mprint=False, estimator="ml", ml_kwargs={"method": "lu"}
    )
    ref = torchspreg.ML_Lag(y, x, w, method="lu")
    assert finreg.method == ref.method == "LU"


def test_ml_errors_propagate():
    """A failed ML fit is an error, not spreg's out-of-bounds label."""
    y, x, w = _lattice(0, 0, 0.5, 0.3)
    with pytest.raises(ValueError, match="method"):
        spsearch.stge_classic(
            y, x, w, mprint=False, estimator="ml", ml_kwargs={"method": "bogus"}
        )


def test_forward_robust():
    """spreg ignores robust; forward_robust passes it to GM_Lag."""
    y, x, g, names = _real("crime")
    kw = dict(mprint=False, robust="white", **names)
    _, ignored = spsearch.stge_classic(y, x, g, **kw)
    _, forwarded = spsearch.stge_classic(y, x, g, forward_robust=True, **kw)
    plain = torchspreg.GM_Lag(y, x, w=g, w_lags=2, **names)
    white = torchspreg.GM_Lag(
        y, x, w=g, w_lags=2, robust="white", sig2n_k=True, **names
    )
    np.testing.assert_allclose(ignored.vm, plain.vm, rtol=1e-12)
    np.testing.assert_allclose(forwarded.vm, white.vm, rtol=1e-12)
    assert not np.allclose(forwarded.vm, plain.vm)


def test_bad_estimator():
    y, x, g, _ = _real("crime")
    with pytest.raises(ValueError, match="estimator"):
        spsearch.stge_kb(y, x, g, estimator="bayes")


def test_top_level_exports():
    for f in STRATEGIES:
        assert getattr(torchspreg, f) is getattr(spsearch, f)


def _raster(side, seed=0):
    op = RasterWeights(np.ones((side, side), bool), "rook")
    x = dgp.make_x(seed, op.n, mu=[0, 0], varu=[1, 1], method="normal")
    xb = dgp.make_xb(x, [1.0, 2.0, -1.0])
    u = dgp.make_error(seed + 1, op.n)
    ys = {
        "LAG": dgp.dgp_lag(u, xb, op, rho=0.4, imethod="cheb"),
        "ERROR": dgp.dgp_sperror(u, xb, op, lam=0.4, imethod="cheb"),
        "SARSAR": dgp.dgp_lagerr(u, xb, op, rho=0.4, lam=0.4, imethod="cheb"),
    }
    return op, {k: v.numpy() for k, v in ys.items()}, x.numpy()


def _recovers(op, ys, x, atol):
    for truth, y in ys.items():
        result, finreg = spsearch.stge_classic(y, x, op, mprint=False)
        assert result.startswith(truth) and "Exception" not in result, (truth, result)
        assert finreg.device.type == op.device.type
        np.testing.assert_allclose(finreg.betas[-1], 0.4, atol=atol)


def test_raster_small():
    op, ys, x = _raster(60)
    _recovers(op, ys, x, atol=0.05)


@pytest.mark.slow
@pytest.mark.parametrize("device", ["cpu", *ACCEL])
def test_scale_raster(device):
    """stge_classic recovers SAR, SEM and SARAR at n = 10^6 (rook raster)."""
    op, ys, x = _raster(1000)
    acc = op.to(device, device_dtype(device))
    assert acc.n == 10**6 and acc.dtype in (torch.float32, torch.float64)
    _recovers(acc, ys, x, atol=0.01)
